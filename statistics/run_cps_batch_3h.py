
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_cps_batch.py  (compute_CPS接続版)
  - RRJ-Conv領域内を通った「対象台風のみ」を読み、各時刻のCPS(B, VT_L, VT_U)をCSVに逐次追記。
  - 対象台風は cps_summary_all3.csv の1列目(台風番号)で指定。
  - 各台風のトラックtxt (例: 6118_track_RRA5km_5km_3h.txt) を開き、各時刻の中心位置・気圧を読み出し、
    あなたの関数 compute_CPS(grib_path, lat_c, lon_c, lat_next, lon_next) を呼び出してCPSを算出します。

使い方(例):
  python run_cps_batch.py \
    --summary-csv /mnt/jet12/nakamura/search/3track_data/output/csv/cps_summary_all3.csv \
    --track-dir   /mnt/jet12/nakamura/search/3track_data/output/txt  \
    --out-csv     /mnt/jet12/nakamura/search/3track_data/output/csv/cps_RRA5km_z_smooth50_3h.csv \
    --data        RRA5km \
    --grib-root   /mnt/hail1/regional_RA/GRIB2/prs

  ※ --data=RRA5km のときは、GRIBパスを
     {grib_root}/{YYYY}/ctrl/fcst_prs_{YYYYMMDDHH}00.grib2
     に解決します(分=00固定)。必要に応じてテンプレートを調整してください。

ジョブアレイ:
  #SBATCH --array=0-49
  srun python run_cps_batch.py ... --num-shards 50 --shard-index ${SLURM_ARRAY_TASK_ID}
"""

import os
import sys
import csv
import math
import argparse
import logging
from datetime import datetime
from typing import Dict, List
import logging
import numpy as np
import pandas as pd

# ---- あなたの実装をimport ----
from CPSanalysis1_weighted_mean_statistics_z_smooth50 import compute_CPS

LOG_FMT = "[%(asctime)s] %(levelname)s: %(message)s"
# DEFAULT_TRACK_BASENAME = "/mnt/jet12/nakamura/search/3track_data/output/txt/{ty}/{ty}_track_RRA5km_5km.txt"  # 例: 6118_track_RRA5km_5km.txt
DEFAULT_TRACK_BASENAME = "/mnt/jet12/nakamura/search/3track_data/output/txt/{ty}/{ty}_track_RRA5km_5km_3h.txt"  # 例: 6118_track_RRA5km_5km_3h.txt

# ================= ユーティリティ =================

# 修正用に追加
def collect_repair_targets(out_csv: str, window: int = 0) -> dict:
    """
    out_csv を読み、error='grib_not_found' の (ty_id, time) を収集。
    window>0 のときは同一台風について ±window 本の近傍時刻も対象に加える。
    戻り値: {ty_id: set([time1, time2, ...])}
    """
    if not os.path.exists(out_csv):
        return {}
    df = pd.read_csv(out_csv, dtype={"ty_id": str, "time": str})
    repair = {}
    for ty, g in df.groupby("ty_id"):
        g = g.sort_values("time").reset_index(drop=True)
        idx_miss = g.index[g["error"] == "grib_not_found"].tolist()
        if not idx_miss:
            continue
        idx_set = set(idx_miss)
        if window > 0:
            for i in idx_miss:
                for j in range(max(0, i - window), min(len(g), i + window + 1)):
                    idx_set.add(j)
        times = set(g.loc[list(idx_set), "time"].astype(str).tolist())
        repair[ty] = times
    return repair

def yymmddhh_to_yyyymmddhh(yymmddhh: str) -> str:
    yy = int(yymmddhh[:2])
    prefix = "19" if yy >= 50 else "20"
    return prefix + yymmddhh

def safe_makedirs(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def load_target_ty_ids(summary_csv: str) -> List[str]:
    df = pd.read_csv(summary_csv)
    first_col = df.columns[0]
    ty_ids = df[first_col].astype(str).str.zfill(4).tolist()
    seen, uniq = set(), []
    for ty in ty_ids:
        if ty not in seen:
            seen.add(ty); uniq.append(ty)
    return uniq

def parse_track_file(path_txt: str) -> List[Dict]:
    rows = []
    with open(path_txt, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("66666 "):
                continue
            parts = s.split()
            if len(parts) < 6:
                continue
            yymmddhh = parts[0]
            lat10 = parts[3]; lon10 = parts[4]; pmin = parts[5]
            try:
                lat = float(lat10)/10.0
                lon = float(lon10)/10.0
                if lon > 180.0:
                    lon = ((lon + 180.0) % 360.0) - 180.0
                t = yymmddhh_to_yyyymmddhh(yymmddhh)
                rows.append({"time": t, "lat": lat, "lon": lon, "pmin": float(pmin)})
            except Exception:
                continue
    return rows

def load_done_pairs(out_csv: str) -> set:
    done = set()
    if not os.path.exists(out_csv):
        return done
    try:
        df = pd.read_csv(out_csv)
        if {"ty_id","time"}.issubset(df.columns):
            for ty, t in zip(df["ty_id"].astype(str), df["time"].astype(str)):
                done.add((ty, t))
    except Exception:
        pass
    return done

# # ================= GRIB パス解決 =================
# def resolve_grib_path(time_yyyymmddhh: str, data: str, grib_root: str) -> str:
#     yyyy = time_yyyymmddhh[:4]
#     ymdh = time_yyyymmddhh
#     if data == "RRA5km":
#         return os.path.join(grib_root, f"{yyyy}", "ctrl", f"fcst_prs_{ymdh}00.grib2")
#     elif data == "RRA25km":
#         return os.path.join(grib_root, f"{yyyy}", "ctrl", f"fcst_prs_{ymdh}00.grib2")
#     elif data == "JRA55":
#         return os.path.join(grib_root, f"{yyyy}", f"prs_{ymdh}.grib2")
#     else:
#         raise ValueError(f"Unknown data type: {data}")


def resolve_grib_path(time_yyyymmddhh: str, data: str, grib_root: str) -> str:
    """
    /prs/{year}/ctrl/fcst_prs_{YYYYMMDDHH}00.grib2 を
    [year, year-1, year+1] で探索。
    複数存在時:
    - realpath が同一のものは重複排除
    - 実体が異なればサイズ比較で警告しつつ 優先順位: year > year-1 > year+1 を採用
    """
    yyyy = int(time_yyyymmddhh[:4])
    ymdh = time_yyyymmddhh

    def _cands_rra():
        return [
            (yyyy,   os.path.join(grib_root, f"{yyyy}",   "ctrl", f"fcst_prs_{ymdh}00.grib2")),
            (yyyy-1, os.path.join(grib_root, f"{yyyy-1}", "ctrl", f"fcst_prs_{ymdh}00.grib2")),
            (yyyy+1, os.path.join(grib_root, f"{yyyy+1}", "ctrl", f"fcst_prs_{ymdh}00.grib2")),
        ]

    if data in ("RRA5km", "RRA25km"):
        cands = _cands_rra()
    elif data == "JRA55":
        # JRAは年ズレしない想定（必要なら同様に広げてください）
        cands = [(yyyy, os.path.join(grib_root, f"{yyyy}", f"prs_{ymdh}.grib2"))]
    else:
        raise ValueError(f"Unknown data type: {data}")

    # 存在するものを収集（realpath で実体を特定）
    exists = []
    for y, p in cands:
        if os.path.exists(p):
            try:
                rp = os.path.realpath(p)
                sz = os.path.getsize(p)
            except Exception:
                rp, sz = os.path.realpath(p), -1
            exists.append((y, p, rp, sz))

    if not exists:
        return ""  # 呼び出し側で 'grib_not_found' などにする

    # 同一実体の重複排除（realpathでユニーク化）。優先順位は year > year-1 > year+1
    uniq = {}
    for y, p, rp, sz in exists:
        # 既に同一実体が登録済みならスキップ（先に入った方=高優先度を採用）
        if rp not in uniq:
            uniq[rp] = (y, p, sz)

    if len(uniq) == 1:
        # 1実体だけ → そのまま採用
        return list(uniq.values())[0][1]

    # 実体が複数（=ファイルが本当に違う）場合：サイズ差があれば警告
    sizes = {sz for (_, _, sz) in uniq.values()}
    if len(sizes) > 1:
        logging.warning(
            f"[resolve_grib_path] Multiple distinct GRIBs for {time_yyyymmddhh} under {grib_root}. "
            f"Sizes={sorted(sizes)}. Choosing by year priority (year > year-1 > year+1)."
        )
    else:
        # 実体違いだがサイズ同一 → 念のため情報ログのみ
        logging.info(
            f"[resolve_grib_path] Multiple GRIB files (same size) for {time_yyyymmddhh}. "
            f"Choosing by year priority."
        )

    # 優先順位に基づき選択
    # （exact year があればそれ、なければ year-1、次いで year+1）
    # uniq は rp -> (y, p, sz)
    prefer_order = [yyyy, yyyy-1, yyyy+1]
    best = None
    for pref in prefer_order:
        # 同一実体群の中から優先yearに合致するものを探す
        for (y, p, sz) in uniq.values():
            if y == pref:
                best = p
                break
        if best:
            break

    # 念のためフォールバック（ここに来ることは稀）
    if not best:
        best = list(uniq.values())[0][1]

    return best

# ================= メイン処理 =================
def process_one_ty(ty_id: str, args, done_pairs: set, repair_targets_for_ty: set=None) -> List[dict]:
    track_txt = os.path.join(args.track_dir, DEFAULT_TRACK_BASENAME.format(ty=ty_id))
    if not os.path.exists(track_txt):
        logging.warning(f"Track file not found for {ty_id}: {track_txt}")
        return []

    rows = parse_track_file(track_txt)
    if not rows:
        logging.warning(f"No time rows in track: {os.path.basename(track_txt)}")
        return []

    out_records = []
    n = len(rows)
    for i, r in enumerate(rows):
        t = r["time"]

        # ★ 修復モード：対象時刻だけ再計算（欠測＋近傍）。通常モード：done_pairsでスキップ
        if args.repair_missing:
            if not (repair_targets_for_ty and (t in repair_targets_for_ty)):
                continue
        else:
            if (ty_id, t) in done_pairs:
                continue

        # 並進方向（既存ロジック踏襲）
        if i < n - 1:
            lat_next = rows[i+1]["lat"]; lon_next = rows[i+1]["lon"]
        else:
            lat_next = r["lat"]; lon_next = r["lon"]

        # === 年ズレ吸収版のGRIB解決（あなたの resolve_grib_path を呼ぶ）===
        grib_path = resolve_grib_path(t, args.data, args.grib_root)

        if not grib_path or not os.path.exists(grib_path):
            logging.warning(f"[{ty_id} {t}] GRIB not found (searched year±1): {grib_path}")
            B=VTL=VTU=np.nan; err="grib_not_found"
        else:
            B, VTL, VTU, err = compute_CPS(grib_path, r["lat"], r["lon"], lat_next, lon_next)

        if i == n - 1:
            B = np.nan  # 末尾のBはNaNにする方針を踏襲

        out_records.append({
            "ty_id": ty_id, "time": t, "lat": r["lat"], "lon": r["lon"], "pmin": r["pmin"],
            "B": B, "VT_L": VTL, "VT_U": VTU, "data": args.data,
            "grib": grib_path, "error": ("" if not err else str(err))
        })
    return out_records


# def process_one_ty(ty_id: str, args, done_pairs: set) -> List[dict]:
#     track_txt = os.path.join(args.track_dir, DEFAULT_TRACK_BASENAME.format(ty=ty_id))
#     if not os.path.exists(track_txt):
#         logging.warning(f"Track file not found for {ty_id}: {track_txt}")
#         return []

#     rows = parse_track_file(track_txt)
#     if not rows:
#         logging.warning(f"No time rows in track: {os.path.basename(track_txt)}")
#         return []

#     out_records = []
#     n = len(rows)
#     for i, r in enumerate(rows):
#         t = r["time"]

#         # 並進方向: 次時刻があれば next、最終時刻は「自分自身」
#         if i < n - 1:
#             lat_next = rows[i+1]["lat"]; lon_next = rows[i+1]["lon"]
#         else:
#             lat_next = r["lat"]; lon_next = r["lon"]   # ← prev ではなく self を渡す

#         try:
#             grib_path = resolve_grib_path(t, args.data, args.grib_root)
#         except Exception as e:
#             logging.error(f"[{ty_id} {t}] GRIB path resolve error: {e}")
#             B=VTL=VTU=np.nan; err=str(e)
#         else:
#             if not os.path.exists(grib_path):
#                 logging.warning(f"[{ty_id} {t}] GRIB not found: {grib_path}")
#                 B=VTL=VTU=np.nan; err="grib_not_found"
#             else:
#                 B, VTL, VTU, err = compute_CPS(grib_path, r["lat"], r["lon"], lat_next, lon_next)

#             if i == n - 1:
#                 B = np.nan

#         out_records.append({
#             "ty_id": ty_id, "time": t, "lat": r["lat"], "lon": r["lon"], "pmin": r["pmin"],
#             "B": B, "VT_L": VTL, "VT_U": VTU, "data": args.data, "grib": grib_path if 'grib_path' in locals() else "",
#             "error": ("" if err in (None, "") else str(err))
#         })
#     return out_records

#修正用に追加
def merge_write_csv(out_csv: str, recs_new: List[dict], pk=("ty_id","time","data")):
    df_new = pd.DataFrame(recs_new)
    if os.path.exists(out_csv):
        df_old = pd.read_csv(out_csv, dtype={"ty_id": str, "time": str})
        df_cat = pd.concat([df_old, df_new], ignore_index=True)
        df_out = df_cat.drop_duplicates(subset=list(pk), keep="last")
    else:
        df_out = df_new
    df_out.to_csv(out_csv, index=False)


def shard(ty_ids: List[str], num_shards: int, shard_index: int) -> List[str]:
    if num_shards <= 1:
        return ty_ids
    return [ty for i, ty in enumerate(ty_ids) if (i % num_shards) == shard_index]

def _fmt(x):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return ""
        return f"{float(x):.3f}"
    except Exception:
        return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-csv", required=True)
    ap.add_argument("--track-dir",   required=True)
    ap.add_argument("--out-csv",     required=True)
    ap.add_argument("--data",        default="RRA5km", choices=["RRA5km","RRA25km","JRA55"])
    ap.add_argument("--grib-root",   required=True, help="GRIB年別ディレクトリのルート(例: /mnt/hail2/RRA5km/GRIB2/prs)")
    ap.add_argument("--num-shards",  type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--log",         default=None)
    ap.add_argument("--repair-missing", action="store_true",
                help="既存CSV内の grib_not_found（とその近傍）だけ再計算して上書きする")
    ap.add_argument("--repair-window", type=int, default=0,
                help="欠測時刻の近傍も再計算する幅（単位=レコード本数、0なら欠測のみ）")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, filename=args.log, format=LOG_FMT)
    if not args.log:
        import sys as _sys
        console = logging.StreamHandler(_sys.stderr)
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter(LOG_FMT))
        logging.getLogger().addHandler(console)

    ty_all  = load_target_ty_ids(args.summary_csv)
    ty_part = shard(ty_all, args.num_shards, args.shard_index)
    logging.info(f"Loaded {len(ty_all)} typhoons. This shard: {len(ty_part)} ({args.shard_index}/{args.num_shards})")

    done_pairs = set() if args.repair_missing else load_done_pairs(args.out_csv)

# 既存の safe_makedirs はパスでなく "ディレクトリ" を作るように注意
# ファイルパスが渡っている場合は:
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

# 修復ターゲットの収集（通常モードでは空）
    repair_targets = collect_repair_targets(args.out_csv, window=args.repair_window) if args.repair_missing else {}

    all_new = []
    for idx, ty in enumerate(ty_part, 1):
        recs = process_one_ty(ty, args, done_pairs, repair_targets_for_ty=repair_targets.get(ty, set()))
        all_new.extend(recs)
        if idx % 10 == 0:
            logging.info(f"[{idx}/{len(ty_part)}] {ty}: produced {len(recs)} rows")

# ★ ここがポイント：一括で既存CSVにマージ（主キー重複は今回計算で上書き）
    merge_write_csv(args.out_csv, all_new, pk=("ty_id","time","data"))
    logging.info(f"更新完了: 追記/上書き {len(all_new)} 行 → {args.out_csv}")

# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--summary-csv", required=True)
#     ap.add_argument("--track-dir",   required=True)
#     ap.add_argument("--out-csv",     required=True)
#     ap.add_argument("--data",        default="RRA5km", choices=["RRA5km","RRA25km","JRA55"])
#     ap.add_argument("--grib-root",   required=True, help="GRIB年別ディレクトリのルート(例: /mnt/hail2/RRA5km/GRIB2/prs)")
#     ap.add_argument("--num-shards",  type=int, default=1)
#     ap.add_argument("--shard-index", type=int, default=0)
#     ap.add_argument("--log",         default=None)
#     ap.add_argument("--repair-missing", action="store_true",
#                 help="既存CSV内の grib_not_found（とその近傍）だけ再計算して上書きする")
#     ap.add_argument("--repair-window", type=int, default=0,
#                 help="欠測時刻の近傍も再計算する幅（単位=レコード本数、0なら欠測のみ）")
#     args = ap.parse_args()

#     logging.basicConfig(level=logging.INFO, filename=args.log, format=LOG_FMT)
#     if not args.log:
#         import sys as _sys
#         console = logging.StreamHandler(_sys.stderr)
#         console.setLevel(logging.INFO)
#         console.setFormatter(logging.Formatter(LOG_FMT))
#         logging.getLogger().addHandler(console)

#     ty_all  = load_target_ty_ids(args.summary_csv)
#     ty_part = shard(ty_all, args.num_shards, args.shard_index)
#     logging.info(f"Loaded {len(ty_all)} typhoons. This shard: {len(ty_part)} ({args.shard_index}/{args.num_shards})")

#     done_pairs = load_done_pairs(args.out_csv)
#     need_header = not os.path.exists(args.out_csv)
#     safe_makedirs(args.out_csv)

#     n_written = 0
#     with open(args.out_csv, "a", newline="", encoding="utf-8") as fw:
#         writer = csv.writer(fw)
#         if need_header:
#             writer.writerow(["ty_id","time","lat","lon","pmin","B","VT_L","VT_U","data","grib","error"])
#         for idx, ty in enumerate(ty_part, 1):
#             recs = process_one_ty(ty, args, done_pairs)
#             for rec in recs:
#                 writer.writerow([rec["ty_id"], rec["time"], f"{rec['lat']:.3f}", f"{rec['lon']:.3f}", f"{rec['pmin']:.1f}",
#                                 _fmt(rec["B"]), _fmt(rec["VT_L"]), _fmt(rec["VT_U"]), rec["data"], rec["grib"], rec["error"]])
#             n_written += len(recs)
#             if idx % 10 == 0:
#                 logging.info(f"[{idx}/{len(ty_part)}] {ty}: wrote {len(recs)}, total={n_written}")
#     logging.info(f"Done. total_written={n_written}")

if __name__ == "__main__":
    main()
