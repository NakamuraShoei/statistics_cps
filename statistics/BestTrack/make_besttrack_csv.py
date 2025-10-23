#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, glob, csv, re
from datetime import datetime, timezone

# ====== 設定 ======
BEST_DIR = "/mnt/jet12/nakamura/search/track_plot/track_data_besttrack"      # ★Best Track txt が並ぶディレクトリ
OUT_CSV  = "/mnt/jet12/nakamura/search/3track_data/output/csv/besttrack_min.csv"

# ====== ユーティリティ ======
def yymmddhh_to_dt(yymmddhh: str) -> datetime:
    """'YYMMDDHH' -> UTC datetime(YYYY-MM-DD HH:00Z), 1950〜2049を1950–2049にマッピング"""
    yy = int(yymmddhh[:2])
    yyyy = 1900 + yy if yy >= 50 else 2000 + yy
    return datetime(yyyy, int(yymmddhh[2:4]), int(yymmddhh[4:6]), int(yymmddhh[6:8]), tzinfo=timezone.utc)

def parse_header(line: str):
    """
    例: '66666 1321  022 0026 1321 0 6   WUTIP              20131028'
    から (ty_id, name) をざっくり抜く。失敗時は None。
    """
    if not line.startswith("66666"):
        return None, None
    parts = line.rstrip("\n")
    # 台風番号（2番目のトークンが多い）
    toks = parts.split()
    ty_id = None
    if len(toks) >= 2 and toks[0] == "66666" and re.fullmatch(r"\d{3,4}", toks[1]):
        ty_id = toks[1]
    # 名前は行の中ほどに大文字英字が並ぶケースが多いので雑に抽出
    m = re.search(r"\s([A-Z0-9\-]{3,})\s+\d{8}\s*$", parts)
    name = m.group(1).strip() if m else ""
    return ty_id, name

def parse_data_line(line: str):
    """
    例: '13092706 002 3 168 1163 1000     035     00000 0000 80180 0090'
    戻り値: (dtUTC, lat, lon, pres) or None
    想定:
    col0: YYMMDDHH
    col3: 緯度*10 (N 正)
    col4: 経度*10 (E 正)
    col5: 中心気圧(hPa) 3〜4桁
    """
    s = line.strip()
    if not s or s.startswith("66666"):
        return None
    toks = s.split()
    if len(toks) < 6 or not re.fullmatch(r"\d{8}", toks[0]):
        return None
    try:
        dt = yymmddhh_to_dt(toks[0])
        # 緯度・経度（10分解能を度に換算）
        lat10 = int(toks[3])
        lon10 = int(toks[4])
        lat = lat10 / 10.0
        lon = lon10 / 10.0
        # 中心気圧（欠測は 9999/0/空白等の可能性を排除）
        pres = int(toks[5])
        if pres <= 0 or pres >= 2000:
            return None
        return (dt, lat, lon, pres)
    except Exception:
        return None

def process_one_file(path: str):
    """
    1ファイル（=1台風）について、最低中心気圧とその位置・時刻・名前を返す。
    戻り値: dict or None
    """
    ty_id_from_fn = re.findall(r"(\d{3,4})_besttrack\.txt$", os.path.basename(path))
    ty_id_from_fn = ty_id_from_fn[0] if ty_id_from_fn else None

    bt_name = ""
    ty_id_header = None
    min_pres = None
    min_lat = None
    min_lon = None
    min_time = None

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("66666"):
                tid, name = parse_header(ln)
                ty_id_header = tid or ty_id_header
                bt_name = name or bt_name
                continue
            rec = parse_data_line(ln)
            if rec is None:
                continue
            dt, lat, lon, pres = rec
            # min pres 更新（小さいほど強い）
            if (min_pres is None) or (pres < min_pres):
                min_pres = pres
                min_lat  = lat
                min_lon  = lon
                min_time = dt

    ty_id = ty_id_header or ty_id_from_fn
    if (ty_id is None) or (min_pres is None):
        return None

    return dict(
        ty_id=ty_id,
        bt_min_p=min_pres,
        bt_min_time=min_time.isoformat(),
        bt_min_lat=round(min_lat, 2),
        bt_min_lon=round(min_lon, 2),
        bt_name=bt_name,
        year=min_time.year
    )

def main():
    files = sorted(glob.glob(os.path.join(BEST_DIR, "*_besttrack.txt")))
    out_header = ["ty_id","bt_min_p","bt_min_time","bt_min_lat","bt_min_lon","bt_name","year"]
    rows = []
    for fp in files:
        rec = process_one_file(fp)
        if rec:
            rows.append(rec)

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_header)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {OUT_CSV}")

if __name__ == "__main__":
    main()
