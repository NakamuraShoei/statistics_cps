#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RRJ-Conv（RRA5km）のトラックtxtからCPSを計算し、
台風ごとに代表値＋ETイベント時刻をCSVに集計するスクリプト。

使い方:
nice -n 19 ionice -c3 python make_cps_summary_csv.py
"""

import os
import re
import sys
import csv
import glob
import time
import math
import traceback
from typing import Optional, Tuple, List, Dict
from datetime import datetime, timezone, timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed
# import multiprocessing as mp

import numpy as np
import pandas as pd

# === 既存CPSコードの関数を利用 ===
#   - read_track(file_path) -> (times(list of 'YYMMDDHH'), lats, lons)  ※'rra'行のみ抽出済み
#   - get_date_str('YYMMDDHH') -> 'YYYYMMDDHH'
#   - compute_CPS(grib_path, lat_c, lon_c, lat_next, lon_next) -> (B, VT_L, VT_U, err_str or None)
from CPSanalysis1_for_statistics2 import read_track, get_date_str, compute_CPS

# ====== 設定 ==========================================================
BASE = "/mnt/jet12/nakamura/search/3track_data/output/txt"   # txt親ディレクトリ
DATA_TYPE = "RRA5km"                                          # ファイル名の一部
OUT_CSV = os.path.join(BASE, "cps_summary_all3.csv")           # 出力CSV（追記）
SLEEP_SEC = 0                                                  # 1台風ごとに小休止（I/O緩和）
USE_EMA = False                                                # 平滑化が必要なら True（今回はデフォOff）
EMA_ALPHA = 0.2

FULL_RECALC = True
PRINT_EVERY = 10
# RRA prs のGRIB配置（CPSanalysisで参照している想定と揃える）
RRA_PRS_BASE = "/mnt/hail1/regional_RA/GRIB2/prs"             # <YYYY>/ctrl/fcst_prs_YYYYMMDDHHMM.grib2
# NPROC = max(1, mp.cpu_count()//3)  # 余力を1残す（サーバ共有ならさらに絞って）

# 低負荷化（内部並列停止）
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
# ======================================================================

# -----------------------------
#  ET抽出ロジック（Evans & Hart）
# -----------------------------
def find_et_times(time_list, B_series, VTL_series, min_sustain_hours=12):
    """
    ET開始: B>10 を 'min_sustain_hours' 以上連続で満たし始めた最初の時刻
    ET完了: VT_L<0 に初めて到達した時刻（onset以降に限定）
    """
    if len(time_list) == 0:
        return pd.NaT, pd.NaT

    idx = pd.to_datetime(pd.Series(time_list))
    # 代表時間間隔（中央値）。None回避の保険として6hを使用
    dt = idx.diff().median() or pd.Timedelta(hours=6)
    need_n = max(1, int(round(pd.Timedelta(hours=min_sustain_hours) / dt)))

    B = pd.Series(B_series, index=idx, dtype="float64")
    VTL = pd.Series(VTL_series, index=idx, dtype="float64")

    # onset: B>10 の連続 need_n 本の先頭
    over = B > 10.0
    grp = (over != over.shift()).cumsum()
    runlen = over.groupby(grp).transform("sum")  # True区間の長さ（本数）
    onset_idx = np.where((over.values) & (runlen.values >= need_n))[0]
    t_onset = idx.iloc[onset_idx[0]] if len(onset_idx) else pd.NaT

    # completion: onset以降で VT_L<0 に初めて到達
    sub = VTL.loc[t_onset:] if pd.notna(t_onset) else VTL
    comp_idx = np.where((sub.values) < 0.0)[0]
    t_completion = sub.index[comp_idx[0]] if len(comp_idx) else pd.NaT

    return t_onset, t_completion

def classify_order(t_onset, t_VTL0, t_B10):
    """遷移順序の分類"""
    if pd.isna(t_VTL0) or pd.isna(t_B10):
        return "NO_ET"
    if t_B10 < t_VTL0:
        return "ASYM→COLD"
    elif t_VTL0 < t_B10:
        return "COLD→ASYM"
    else:
        return "SIMULTANEOUS"

# -----------------------------
#  I/Oユーティリティ
# -----------------------------
def is_synoptic_6h(utc_YYYYMMDDHH: str) -> bool:
    hh = utc_YYYYMMDDHH[8:10]
    return hh in ("00", "06", "12", "18")

def utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def find_track_txt(ty_id: str) -> Optional[str]:
    p = os.path.join(BASE, ty_id, f"{ty_id}_track_{DATA_TYPE}_5km.txt")
    return p if os.path.isfile(p) else None

def ydir_for_rra_prs(yyyy: int, mm: int) -> int:
    """RRA prs の年ディレクトリ切替ポリシー。7月境界（FY）想定。"""
    return yyyy if mm >= 7 else (yyyy - 1)

def build_rra_prs_path(yyyymmddhh: str) -> str:
    """RRA prs のファイルパスを生成: <base>/<YYYY>/ctrl/fcst_prs_YYYYMMDDHHMM.grib2"""
    dt = datetime.strptime(yyyymmddhh, "%Y%m%d%H")
    yyyy_dir = ydir_for_rra_prs(dt.year, dt.month)
    ts = dt.strftime("%Y%m%d%H") + "00"
    return os.path.join(RRA_PRS_BASE, f"{yyyy_dir}", "ctrl", f"fcst_prs_{ts}.grib2")

# -----------------------------
#  トラック→CPS時系列
# -----------------------------
def compute_cps_timeseries_with_adapter(ty_id: str, track_txt: str) -> pd.DataFrame:
    """
    あなたのCPS計算関数（compute_CPS）を用いて時系列を計算し、DataFrameにまとめる。
    必須列: time(pd.Timestamp, UTC), B, VT_L, VT_U
    """
    times_yy, lats, lons = read_track(track_txt)  # times: 'YYMMDDHH'
    if not times_yy:
        return pd.DataFrame(columns=["time", "B", "VT_L", "VT_U"])

    times_full = [get_date_str(t) for t in times_yy]
    rows = []
    N = len(times_full)

    for i in range(N):
        t = times_full[i]  # 'YYYYMMDDHH'
        if not is_synoptic_6h(t):
            continue

        grib_path = build_rra_prs_path(t)
        lat_c, lon_c = float(lats[i]), float(lons[i])
        if i < N - 1:
            lat_next, lon_next = float(lats[i+1]), float(lons[i+1])
        else:
            lat_next, lon_next = (float(lats[i-1]), float(lons[i-1])) if N >= 2 else (lat_c, lon_c)

        B, VT_L, VT_U, err = compute_CPS(grib_path, lat_c, lon_c, lat_next, lon_next)

        if err is None:
            rows.append({
                "time": pd.Timestamp(datetime.strptime(t, "%Y%m%d%H"), tz=timezone.utc),
                "B": float(B), "VT_L": float(VT_L), "VT_U": float(VT_U)
            })
        else:
            rows.append({
                "time": pd.Timestamp(datetime.strptime(t, "%Y%m%d%H"), tz=timezone.utc),
                "B": np.nan, "VT_L": np.nan, "VT_U": np.nan
            })

    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)

    # Optional: 単純指数移動平均で平滑（必要なら）
    if USE_EMA and not df.empty:
        for col in ["B", "VT_L", "VT_U"]:
            df[col] = df[col].ewm(alpha=EMA_ALPHA, adjust=False).mean()

    return df

# -----------------------------
#  代表値・イベント抽出
# -----------------------------
def summarize_cps(df: pd.DataFrame) -> Dict[str, float]:
    """台風1本のCPS時系列から代表値を抽出。"""
    if df.empty:
        return dict(min_B=np.nan, mean_B=np.nan,
                    max_VT_L=np.nan, mean_VT_L=np.nan,
                    max_VT_U=np.nan, mean_VT_U=np.nan)
    return {
        "min_B":    float(np.nanmin(df["B"].values)),
        "mean_B":   float(np.nanmean(df["B"].values)),
        "max_VT_L": float(np.nanmax(df["VT_L"].values)),
        "mean_VT_L":float(np.nanmean(df["VT_L"].values)),
        "max_VT_U": float(np.nanmax(df["VT_U"].values)),
        "mean_VT_U":float(np.nanmean(df["VT_U"].values)),
    }

def first_cross_time(ts: pd.Series, cond) -> pd.Timestamp:
    hit = ts[cond(ts)]
    return hit.index[0] if len(hit) else pd.NaT

# -----------------------------
#  トラックから付帯情報
# -----------------------------
def parse_minp_and_times_from_track(track_txt: str) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    """
    track txt から:
        min_p(int or None), first_time('YYYYMMDDHH' or None), last_time('YYYYMMDDHH' or None)
    を抽出（観測区間長は first/last から計算）
    """
    min_p = None
    times: List[str] = []
    with open(track_txt, "r") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("66666"):
                continue
            parts = ln.split()
            if len(parts[0]) >= 8:
                yy = int(parts[0][:2])
                yyyy = (1900 + yy) if yy >= 50 else (2000 + yy)
                full = str(yyyy) + parts[0][2:10]  # YYYYMMDDHH
                times.append(full)
            if len(parts) >= 6:
                try:
                    p = int(parts[5])
                    min_p = p if (min_p is None or p < min_p) else min_p
                except Exception:
                    pass
    first_time = times[0] if times else None
    last_time  = times[-1] if times else None
    return min_p, first_time, last_time

# -----------------------------
#  台風1本処理
# -----------------------------
def process_one_typhoon(ty: str) -> Optional[list]:
    try:
        track_txt = find_track_txt(ty)
        if not track_txt:
            return None

        # トラックから min_p / first/last を取得
        min_p, first_time_str, last_time_str = parse_minp_and_times_from_track(track_txt)
        if not first_time_str or not last_time_str:
            return None

        first_dt = datetime.strptime(first_time_str, "%Y%m%d%H").replace(tzinfo=timezone.utc)
        last_dt  = datetime.strptime(last_time_str,  "%Y%m%d%H").replace(tzinfo=timezone.utc)
        year = first_dt.year

        # 観測区間長（h）（RRA5km領域内で観測できた区間）
        duration_obs_h = (last_dt - first_dt).total_seconds() / 3600.0
        # 時系列CPSを計算
        df_cps = compute_cps_timeseries_with_adapter(ty, track_txt)

        # 観測本数（6h間隔のみを数える）
        n_obs = int(df_cps.shape[0]) if not df_cps.empty else 0

        # 代表値
        cps_stats = summarize_cps(df_cps)

        # イベント抽出（Evans & Hart）
        if df_cps.empty:
            t_B10 = t_VTL0 = t_onset = t_comp = pd.NaT
            order_type = "NO_ET"
            lag_B_to_cold_h = lag_cold_to_B_h = np.nan
        else:
            ts = df_cps.set_index("time")
            t_B10  = first_cross_time(ts["B"],    lambda s: s > 10.0)
            t_VTL0 = first_cross_time(ts["VT_L"], lambda s: s < 0.0)
            # onset/complete（持続12hは引数で可変）
            t_onset, t_comp = find_et_times(ts.index.to_pydatetime(), ts["B"].to_numpy(),
                                            ts["VT_L"].to_numpy(), min_sustain_hours=12)

            # 順序とラグ
            order_type = classify_order(t_onset if pd.notna(t_onset) else t_B10, t_VTL0, t_B10)

            def rel_hours(t1, t0):
                if pd.isna(t1) or pd.isna(t0):
                    return np.nan
                return (t1 - t0).total_seconds()/3600.0

            lag_B_to_cold_h = rel_hours(t_VTL0, t_B10) if order_type == "ASYM→COLD" else np.nan
            lag_cold_to_B_h = rel_hours(t_B10, t_VTL0) if order_type == "COLD→ASYM" else np.nan

        # 右切断フラグ（RRA5kmは日本域のみ→保守的に1。後でBestTrackで更新可）
        is_right_censored = 1

        # 出力行
        row = [
            ty,
            year,
            min_p if min_p is not None else "",
            round(duration_obs_h, 2),
            n_obs,
            cps_stats["min_B"], cps_stats["mean_B"],
            cps_stats["max_VT_L"], cps_stats["mean_VT_L"],
            cps_stats["max_VT_U"], cps_stats["mean_VT_U"],
            t_B10.isoformat() if isinstance(t_B10, pd.Timestamp) and pd.notna(t_B10) else "",
            t_VTL0.isoformat() if isinstance(t_VTL0, pd.Timestamp) and pd.notna(t_VTL0) else "",
            t_onset.isoformat() if isinstance(t_onset, pd.Timestamp) and pd.notna(t_onset) else "",
            t_comp.isoformat()  if isinstance(t_comp,  pd.Timestamp) and pd.notna(t_comp)  else "",
            order_type,
            round(lag_B_to_cold_h, 2) if np.isfinite(lag_B_to_cold_h) else "",
            round(lag_cold_to_B_h, 2) if np.isfinite(lag_cold_to_B_h) else "",
            first_dt.isoformat(),
            last_dt.isoformat(),
            is_right_censored,
            DATA_TYPE,
            utc_now_iso()
        ]

        if SLEEP_SEC > 0:
            time.sleep(SLEEP_SEC)

        return row

    except Exception as e:
        sys.stderr.write(f"[{ty}] ERROR: {e}\n{traceback.format_exc()}\n")
        return None

# -----------------------------
#  メイン
# -----------------------------
def main():
    header = [
        "ty_id", "year", "min_p",
        "duration_obs_h", "n_obs",
        "min_B", "mean_B", "max_VT_L", "mean_VT_L", "max_VT_U", "mean_VT_U",
        "t_B10", "t_VTL0", "t_ET_onset", "t_ET_completion",
        "order_type", "lag_B_to_cold_h", "lag_cold_to_B_h",
        "first_time", "last_time", "is_right_censored",
        "data_type", "created_utc"
    ]

    ty_ids = sorted([
        os.path.basename(d) for d in glob.glob(os.path.join(BASE, "*"))
        if os.path.isdir(d) and re.fullmatch(r"\d{4}", os.path.basename(d))
    ])

    # CSVを新規作成（上書き）
    with open(OUT_CSV, "w", newline="") as f:
        csv.writer(f).writerow(header)

    rows_buffer = []
    with ProcessPoolExecutor(max_workers=NPROC) as ex:
        futures = {ex.submit(process_one_typhoon, ty): ty for ty in ty_ids}
        for i, fut in enumerate(as_completed(futures), 1):
            ty = futures[fut]
            row = fut.result()
            if row is not None:
                rows_buffer.append(row)

            # バッファが溜まったらまとめて書く
            if len(rows_buffer) >= 200 or i == len(futures):
                with open(OUT_CSV, "a", newline="") as f:
                    w = csv.writer(f)
                    w.writerows(rows_buffer)
                rows_buffer.clear()

            if i % PRINT_EVERY == 0 or i == len(futures):
                print(f"[{i}/{len(futures)}] done")

if __name__ == "__main__":
    main()
