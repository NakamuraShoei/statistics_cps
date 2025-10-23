#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
/mnt/jet12/nakamura/search/3track_data/output/txt/ 以下にある
台風IDディレクトリ（例: 6118, 0418, ...）を自動列挙して、
make_rra5km_track_3h.py を“逐次”で実行します。

特徴:
- 既存の出力TXTがあればスキップ
- 失敗しても続行（台風ごとのログを保存）
- 低負荷運転（内部BLASの並列OFF、任意のスリープ）
- 進捗表示（k/N, 1件あたりの処理時間, ETA）
- サマリCSV出力
"""
DECADE_FILTER = None

import os
import sys
import time
import csv
import glob
import shutil
import subprocess
from datetime import datetime, timezone
try:
    # Python 3.11+
    from datetime import UTC as _UTC
    _TZ_UTC = _UTC
except Exception:
    # Python 3.10以下
    _TZ_UTC = timezone.utc

def utc_now():
    """タイムゾーン付きUTCの現在時刻（aware）"""
    return datetime.now(_TZ_UTC)         # これが utcnow() の後継

# ===== 設定（必要に応じて編集）========================================
BASE = "/mnt/jet12/nakamura/search/3track_data/output/txt"  # 台風IDディレクトリが並ぶ場所
MAKE = "/mnt/jet12/nakamura/search/3track_data/script/statistics/RRJ-Conv/every3h/make_rra5km_track_3h.py"
DATA_TYPE = "RRA5km"
# 追加の設定
PARALLEL_N = 1          # まずは 1（逐次）。速くしたい時は 2〜4 くらいに。
FAST_MODE  = True       # Trueで早回し

# SLEEP_SEC = 10                                              # 各ジョブ後の小休止（I/O抑制）
SUMMARY_CSV = os.path.join(BASE, "track_build_summary_3h.csv") # サマリ
# USE_NICE_IONICE = True
SLEEP_SEC = 0 if FAST_MODE else 10
USE_NICE_IONICE = False if FAST_MODE else True                                      # Linuxで nice/ionice を試す
# ======================================================================

def newest_mtime(paths):
    ts = [os.path.getmtime(p) for p in paths if p and os.path.exists(p)]
    return max(ts) if ts else 0.0

def inputs_for(ty_id: str):
    bt1 = f"/mnt/jet12/nakamura/search/track_plot/track_data/{ty_id}_bst_all_rra.txt"
    bt2 = f"/mnt/jet12/nakamura/search/track_plot/track_data_besttrack/{ty_id}_besttrack.txt"
    return [MAKE, bt1, bt2]

def needs_rebuild(out_txt: str, ty_id: str) -> bool:
    if not os.path.exists(out_txt) or os.path.getsize(out_txt) == 0:
        return True
    out_t = os.path.getmtime(out_txt)
    in_t  = newest_mtime(inputs_for(ty_id))
    return in_t > out_t

def list_ty_ids_from_dirs(base: str):
    ids = []
    for p in glob.glob(os.path.join(base, "*")):
        if os.path.isdir(p):
            name = os.path.basename(p)
            if len(name) == 4 and name.isdigit():  # 4桁数字 = YYNN 想定
                ids.append(name)
    ids.sort()
    return ids


def year_from_ty(ty_id: str) -> int:
    # 例: 6118 → 1961、 9313 → 1993
    yy = int(ty_id[:2])
    return 1900 + yy if yy >= 50 else 2000 + yy

ty_ids = [ty for ty in list_ty_ids_from_dirs(BASE)
            if not DECADE_FILTER or (DECADE_FILTER[0] <= year_from_ty(ty) <= DECADE_FILTER[1])]

def have_valid_output(out_txt: str, strict: bool = False) -> bool:
    """出力が既に妥当かを判定。strict=Trueなら ヘッダ+1行以上 を要求。"""
    if not os.path.isfile(out_txt):
        return False
    if os.path.getsize(out_txt) <= 0:
        return False
    if strict:
        try:
            with open(out_txt, "r") as f:
                lines = [ln for ln in f if ln.strip()]
            return len(lines) >= 2
        except Exception:
            return False
    return True

def make_env_for_low_load():
    env = os.environ.copy()
    # 内部並列を抑制（CPU配慮）
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_MAX_THREADS"] = "1"
    return env

def build_command(python_exe: str, make_py: str, ty_id: str, data_type: str):
    """nice/ionice が使えるならコマンドリストで直接実行（安全）。"""
    if USE_NICE_IONICE and shutil.which("nice") and shutil.which("ionice"):
        return ["nice", "-n", "19", "ionice", "-c3",
                python_exe, make_py, ty_id, data_type]
    return [python_exe, make_py, ty_id, data_type]

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def main():
    # 前提チェック
    if not os.path.isdir(BASE):
        print(f"[ERR] BASE not found: {BASE}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(MAKE):
        print(f"[ERR] MAKE not found: {MAKE}", file=sys.stderr)
        sys.exit(1)

    # Python実行ファイル
    python_exe = shutil.which("python3") or shutil.which("python") or sys.executable

    all_ids = list_ty_ids_from_dirs(BASE)
    ty_ids = all_ids[:]  # ← そのまま全件

    if not ty_ids:
        print("[ERR] 対象台風がありません（DECADE_FILTERの条件に一致せず）。", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] 対象台風: {len(ty_ids)} 件")
    t0 = time.time()
    total_elapsed = 0.0

    # サマリCSVの準備
    ensure_dir(BASE)
    write_header = not os.path.exists(SUMMARY_CSV)
    with open(SUMMARY_CSV, "a", newline="") as sf:
        writer = csv.writer(sf)
        if write_header:
            writer.writerow(["ty", "data_type", "status", "out_txt", "start_utc", "end_utc", "log_path", "rc", "seconds"])

        for i, ty in enumerate(ty_ids, start=1):
            out_dir = os.path.join(BASE, ty)
            out_txt = os.path.join(out_dir, f"{ty}_track_{DATA_TYPE}_5km.txt")
            log_path = os.path.join(out_dir, f"run_{DATA_TYPE}.log")
            ensure_dir(out_dir)

            # 実行
            print(f"[{i}/{len(ty_ids)} run ] {ty}  ({utc_now().strftime('%F %T %Z')})")
            cmd = build_command(python_exe, MAKE, ty, DATA_TYPE)
            env = make_env_for_low_load()
            t1 = time.time()
            start_iso = utc_now().isoformat(timespec="seconds")

            try:
                with open(log_path, "w") as lf:
                    proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, text=True)
                rc = proc.returncode
            except Exception as e:
                rc = 997
                with open(log_path, "a") as lf:
                    lf.write(f"\n[batch] EXCEPTION: {e}\n")

            end_iso = utc_now().isoformat(timespec="seconds")
            t2 = time.time()
            dt = t2 - t1
            total_elapsed += dt

            # 成否判定
            if rc == 0 and have_valid_output(out_txt, strict=True):
                print(f"[{i}/{len(ty_ids)}  OK ] {ty} -> {out_txt}  (took {int(dt)}s)")
                writer.writerow([ty, DATA_TYPE, "ok", out_txt, start_iso, end_iso, log_path, rc, round(dt, 1)])
            else:
                print(f"[{i}/{len(ty_ids)} FAIL] {ty} -> {log_path}  (rc={rc})")
                # 失敗でも続行
                writer.writerow([ty, DATA_TYPE, f"fail(rc={rc})", out_txt, start_iso, end_iso, log_path, rc, round(dt, 1)])

            # 進捗・ETA
            avg = total_elapsed / i
            remain = len(ty_ids) - i
            eta = int(avg * remain)
            print(f"        avg={int(avg)}s | remain={remain} | ETA≈{eta//60}m{eta%60}s")

            # I/O控えめに
            time.sleep(SLEEP_SEC)

    print(f"[DONE] total elapsed: {int(time.time()-t0)}s  | summary -> {SUMMARY_CSV}")

if __name__ == "__main__":
    main()
