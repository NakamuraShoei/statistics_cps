#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
3-hourly (UTC) RRJ-Conv5km track builder:
- BestTrackの中心位置（10倍整数）を読み込み
- 3時間ごとに線形補間した中心を基点に半径250 kmでMSLP極小を探索
- 既存フォーマットで /output/txt/{TY}/{TY}_track_RRA5km_5km.txt に出力（時刻はUTC）

使い方:
python make_rra5km_track_3hour.py 6118 RRA5km
"""

import os
import sys
import math
from datetime import datetime, timedelta
import numpy as np
import pygrib

# ===== 引数 =====
TY_id = sys.argv[1]            # 例: "6118"
DATA_TYPE = sys.argv[2]        # "RRA5km" を想定

# ===== 入出力・データ配置（あなたの環境に合わせて固定） =====
BT_ALL_RRA = f"/mnt/jet12/nakamura/search/track_plot/track_data/{TY_id}_bst_all_rra.txt"
BT_BEST    = f"/mnt/jet12/nakamura/search/track_plot/track_data_besttrack/{TY_id}_besttrack.txt"
OUT_TXT    = f"/mnt/jet12/nakamura/search/3track_data/output/txt/{TY_id}/{TY_id}_track_{DATA_TYPE}_5km_3h.txt"
GRIB_SFC_BASE = "/mnt/hail1/regional_RA/GRIB2/sfc"   # fcst_sfc_YYYYMMDDHHMM.grib2

# ★追加：このファイルが存在する台風のみ処理する
REQUIRED_TRACK_TXT = f"/mnt/jet12/nakamura/search/3track_data/output/txt/{TY_id}/{TY_id}_track_RRA5km_5km.txt"

# ===== ユーティリティ =====
def yynnnn_to_yyyy(s2):
    yy = int(s2)
    return 1900 + yy if yy >= 50 else 2000 + yy

def parse_bt_line(line):
    # "YYMMDDHH ..." を UTC のdatetime として返す
    parts = line.strip().split()
    t8 = parts[0]                  # 例: 61091415
    yyyy = yynnnn_to_yyyy(t8[:2])
    dt = datetime.strptime(f"{yyyy}{t8[2:]}", "%Y%m%d%H")
    lat10 = int(parts[3])          # 10倍整数
    lon10 = int(parts[4])          # 10倍整数
    return dt, lat10/10.0, lon10/10.0

def read_besttrack_positions(path):
    times, lats, lons = [], [], []
    with open(path, "r") as f:
        for line in f:
            if line.startswith("66666") or not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 6:     # フォーマット最低限
                continue
            dt, la, lo = parse_bt_line(line)
            times.append(dt)
            lats.append(la)
            lons.append(lo)
    return np.array(times, dtype="datetime64[s]"), np.array(lats), np.array(lons)

def dt_range_3hour(dt0, dt1):
    # [ceil to next 3h, floor to 3h] の3時間刻み
    def ceil_3h(dt):
        h = dt.hour
        add = (3 - (h % 3)) % 3
        base = dt.replace(minute=0, second=0, microsecond=0)
        return base + timedelta(hours=add)
    def floor_3h(dt):
        base = dt.replace(minute=0, second=0, microsecond=0)
        return base - timedelta(hours=base.hour % 3)

    s = ceil_3h(dt0)
    e = floor_3h(dt1)
    out = []
    cur = s
    while cur <= e:
        out.append(cur)
        cur += timedelta(hours=3)
    return out

def interp_linear(tq, t0, t1, v0, v1):
    # tq, t0, t1 は datetime
    dt = (t1 - t0).total_seconds()
    if dt <= 0:
        return v0
    w = (tq - t0).total_seconds() / dt
    return (1.0 - w)*v0 + w*v1

def find_brackets(ts_list, tq):
    # ts_list: 昇順のdatetime配列; tqの左右のインデックスを返す
    # 見つからなければ (None, None)
    lo = None
    for i in range(len(ts_list)-1):
        if ts_list[i] <= tq <= ts_list[i+1]:
            lo = i
            break
    if lo is None:
        return None, None
    return lo, lo+1

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians((lon2 - lon1 + 180.0) % 360.0 - 180.0)
    a = np.sin(dlat/2.0)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2.0)**2
    return 2.0*R*np.arcsin(np.sqrt(a))

def get_grib2_path(dt_utc):
    # あなたの既存実装と同じ年ディレクトリ則・命名を踏襲
    yyyymmddHHMM = dt_utc.strftime("%Y%m%d%H%M")
    yyyy_dir = dt_utc.year if dt_utc.month >= 7 else dt_utc.year - 1
    return f"{GRIB_SFC_BASE}/{yyyy_dir}/ctrl/fcst_sfc_{yyyymmddHHMM}.grib2"

def ensure_dir(p):
    os.makedirs(os.path.dirname(p), exist_ok=True)

# ==== ここから追加（utilitiesの最後あたりに置く） =========================
def _parse_time_YYMMDDHH_to_dt(s8: str) -> datetime:
    yy = int(s8[:2])
    yyyy = 1900 + yy if yy >= 50 else 2000 + yy
    return datetime.strptime(f"{yyyy}{s8[2:]}", "%Y%m%d%H")

def _ceil_to_3h(dt: datetime) -> datetime:
    base = dt.replace(minute=0, second=0, microsecond=0)
    add = (3 - (base.hour % 3)) % 3
    return base + timedelta(hours=add)

def _floor_to_3h(dt: datetime) -> datetime:
    base = dt.replace(minute=0, second=0, microsecond=0)
    return base - timedelta(hours=(base.hour % 3))

def extract_valid_datetimes_from_all_rra(track_path: str):
    """
    /mnt/.../{TY}_bst_all_rra.txt から:
    - 先頭/末尾 '66666' 行は読み飛ばし
    - parts[6] == 'rra' かつ 'no_lm' を含まない行のみ採用
    の YYMMDDHH を datetime に変換して昇順リストで返す
    """
    dts = []
    with open(track_path, "r") as f:
        for line in f:
            if line.startswith("66666") or not line.strip():
                continue
            if "no_lm" in line:
                continue
            parts = line.strip().split()
            if len(parts) >= 7 and parts[6] == "rra":
                dts.append(_parse_time_YYMMDDHH_to_dt(parts[0]))
    dts.sort()
    return dts
# ==== 追加ここまで ==========================================================

# ===== メイン処理 =====
def main():
    # ★追加：前提ファイルの存在チェック（無ければスキップ）
    if not (os.path.isfile(REQUIRED_TRACK_TXT) and os.path.getsize(REQUIRED_TRACK_TXT) > 0):
        print(f"[SKIP] required file not found: {REQUIRED_TRACK_TXT}")
        # バッチ側で“スキップ”扱いにしたいなら 0 を返す／“実行対象外”としてログだけ残すなら 2 などにする
        sys.exit(0)

    # 1) ベストトラックの時刻・中心列（不規則: 6h/3h混在）を取得
    bt_t, bt_lat, bt_lon = read_besttrack_positions(BT_BEST)

    if bt_t.size == 0:
        raise RuntimeError("BestTrackが空です")

    # # 2) 3時間ごとの等間隔UTC時系列を作る（観測期間内）
    # tmin = bt_t.min().astype("datetime64[s]").astype(datetime)
    # tmax = bt_t.max().astype("datetime64[s]").astype(datetime)
    # grid3h = dt_range_3hour(tmin, tmax)

    # 2) 3時間ごとの等間隔UTC時系列を作る
    #    優先: BT_ALL_RRA の rra/no_lm 条件で得た期間
    #    代替: BT_BEST の最小〜最大
    dts_all_rra = extract_valid_datetimes_from_all_rra(BT_ALL_RRA)
    if dts_all_rra:
        tmin_src = dts_all_rra[0]
        tmax_src = dts_all_rra[-1]
    else:
        # フォールバック（従来どおり）
        tmin_src = bt_t.min().astype("datetime64[s]").astype(datetime)
        tmax_src = bt_t.max().astype("datetime64[s]").astype(datetime)

    start_3h = _ceil_to_3h(tmin_src)
    end_3h   = _floor_to_3h(tmax_src)
    grid3h = []
    cur = start_3h
    while cur <= end_3h:
        grid3h.append(cur)
        cur += timedelta(hours=3)

    if not grid3h:
        raise RuntimeError("3時間グリッドが空です（ALL_RRA/BT_BESTの期間が短すぎる可能性）")

    # 3) 各3h時刻について中心を線形補間（間が広すぎる場合はスキップ）
    #    例: 片側間隔 > 12h なら補間を行わない（安全）
    interp_centers = {}
    for tq in grid3h:
        # もしBTにtqが(ほぼ)一致（3h刻みで一致）していればそのまま使う
        idx_exact = np.where(np.abs((bt_t - np.datetime64(tq)).astype("timedelta64[h]")) == np.timedelta64(0, "h"))[0]
        if idx_exact.size > 0:
            la = float(bt_lat[idx_exact[0]])
            lo = float(bt_lon[idx_exact[0]])
            interp_centers[tq] = (la, lo)
            continue

        i0, i1 = find_brackets([t.astype(datetime) for t in bt_t], tq)
        if i0 is None:
            # 期間外はスキップ
            continue
        left_dt = bt_t[i0].astype("datetime64[s]").astype(datetime)
        right_dt= bt_t[i1].astype("datetime64[s]").astype(datetime)
        if (tq - left_dt) > timedelta(hours=12) or (right_dt - tq) > timedelta(hours=12):
            # 端から遠すぎる補間はやめる
            continue

        la = interp_linear(tq, left_dt, right_dt, float(bt_lat[i0]), float(bt_lat[i1]))
        lo = interp_linear(tq, left_dt, right_dt, float(bt_lon[i0]), float(bt_lon[i1]))
        interp_centers[tq] = (la, lo)

    # 4) 各3h中心の250 km内でMSLP極小をRRJ-Conv5kmから探索
    ensure_dir(OUT_TXT)
    lines = []
    # 先頭ヘッダ行（UTC日付でOK）
    head_date_utc = grid3h[0].strftime("%Y%m%d")
    lines.append(f"66666 {TY_id}   55      {TY_id} 1 0                          {head_date_utc}\n")

    for tq in grid3h:
        if tq not in interp_centers:
            # 中心が定まらないときは999で刻印して続行
            yyMMddHH = tq.strftime("%y%m%d%H")
            lines.append(f"{yyMMddHH} 999 9 999 9999  999 rra\n")
            continue

        la_c, lo_c = interp_centers[tq]
        grib_path = get_grib2_path(tq)

        try:
            grbs = pygrib.open(grib_path)
            psea = grbs.select(name="Pressure reduced to MSL")[0]
            data = psea.values * 0.01  # hPa
            lats, lons = psea.latlons()
            grbs.close()

            # 250 km円内マスク（大円距離）
            dist = haversine_km(la_c, lo_c, lats, lons)
            mask = dist <= 250.0

            if not np.any(mask):
                raise RuntimeError("250 km内に格子が見つかりません")

            masked = np.where(mask, data, np.nan)
            pmin = np.nanmin(masked)
            iy, ix = np.where(masked == pmin)
            lat_min = float(lats[iy[0], ix[0]])
            lon_min = float(lons[iy[0], ix[0]])
            pr_min  = int(round(pmin))

        except Exception as e:
            # 欠測・ファイルなし・変数なし等は 999 で出力して続行
            lat_min, lon_min, pr_min = 999.9, 999.9, 999

        # 出力はUTCで yyMMddHH・緯度経度は10倍整数・末尾 "rra"
        yyMMddHH = tq.strftime("%y%m%d%H")
        lines.append(
            f"{yyMMddHH} 999 9 "
            f"{int(round(lat_min*10)):03d} {int(round(lon_min*10)):04d} "
            f"{pr_min:4d} rra\n"
        )

    with open(OUT_TXT, "w") as f:
        f.writelines(lines)

    print(f"[DONE] wrote: {OUT_TXT}")

if __name__ == "__main__":
    main()
