#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
実行例 ET 完了（VT_L<0）で 0/-24/-48h を抜く（標準・3時間間隔）
python3 composit_prepare.py \
    --in-csv /mnt/jet12/nakamura/search/3track_data/output/csv/cps_RRA5km_z_smooth50_3h.csv \
    --out-events /mnt/jet12/nakamura/search/3track_data/output/csv/et_events.csv \
    --out-extract /mnt/jet12/nakamura/search/3track_data/output/csv/et_completion_rows.csv \
    --mode completion \
    --lead-hours 0 -24 -48 \
    --cadence-hour 3
"""



import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import argparse

def parse_time(s):
    # s: 'YYYYMMDDHH'
    return datetime.strptime(str(s), "%Y%m%d%H")

def fmt_time(dt):
    return dt.strftime("%Y%m%d%H")

def find_event_row(df_ty, mode, th_B=10.0):
    """
    mode: 'completion' => first VT_L < 0
        'onset'      => first B > th_B
    戻り値：行（Series）または None
    """
    if mode == "completion":
        cand = df_ty[df_ty["VT_L"].astype(float) < 0]
    elif mode == "onset":
        cand = df_ty[df_ty["B"].astype(float) > th_B]
    else:
        raise ValueError("mode must be 'completion' or 'onset'")
    if cand.empty:
        return None
    # 最初の時刻
    return cand.sort_values("time").iloc[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", required=True, help="cps_RRA5km.csv など")
    ap.add_argument("--out-events", default="et_events.csv")
    ap.add_argument("--out-extract", default="et_completion_rows.csv")
    ap.add_argument("--mode", choices=["completion","onset"], default="completion",
                    help="completion=VT_L>0, onset=B>th_B")
    ap.add_argument("--th-B", type=float, default=10.0, help="ET開始判定の閾値 B>th")
    ap.add_argument("--lead-hours", nargs="+", type=int, default=[0,-24,-48],
                    help="抽出するリードタイム（例 0,-24,-48）")
    ap.add_argument("--cadence-hour", type=int, default=3, help="時系列の時間間隔（3h想定）")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv, dtype={"ty_id": str, "time": str})
    # 欠損・文字列化整形
    for c in ["B","VT_L","VT_U","lat","lon","pmin"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # time列をdatetime化（検索用）
    df["dt"] = df["time"].apply(parse_time)

    events = []
    extracts = []

    for ty, g in df.groupby("ty_id"):
        g = g.sort_values("dt").reset_index(drop=True)
        evt = find_event_row(g, mode=args.mode, th_B=args.th_B)
        if evt is None:
            continue

        evt_row = {
            "ty_id": ty,
            "event_mode": args.mode,
            "event_time": evt["time"],
            "event_lat": evt["lat"],
            "event_lon": evt["lon"],
            "event_pmin": evt["pmin"]
        }
        events.append(evt_row)

        # 指定した lead-hours（0, -24, -48）を抽出
        t0 = evt["dt"]
        for lh in args.lead_hours:
            target_dt = t0 + timedelta(hours=lh)
            # そのまま一致する時刻があるか（厳密一致）
            hit = g[g["dt"] == target_dt]
            if hit.empty:
                # 近傍に丸め（±cadence/2 以内で最も近い時刻を許容）
                half = timedelta(hours=args.cadence_hour/2)
                near = g.iloc[(g["dt"]-target_dt).abs().argsort()].head(1)
                if not near.empty and abs(near.iloc[0]["dt"] - target_dt) <= half:
                    hit = near
            if hit.empty:
                continue
            row = hit.iloc[0].to_dict()
            row["ty_id"] = ty
            row["lead_h"] = lh
            row["event_mode"] = args.mode
            extracts.append(row)

    pd.DataFrame(events).to_csv(args.out_events, index=False)
    pd.DataFrame(extracts).to_csv(args.out_extract, index=False)

if __name__ == "__main__":
    main()
