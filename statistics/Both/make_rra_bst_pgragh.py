#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone
from readcsv import getRow  # 同じフォルダ or PYTHONPATH に readcsv.py を置く

# ===== 設定（この2つのファイル名を同じディレクトリに置く） =====
RRA_CSV = "/mnt/jet12/nakamura/search/3track_data/output/csv/cps_summary_all3.csv"      # あなたのRRA出力CSV（min_p列がある）
BT_CSV  = "/mnt/jet12/nakamura/search/3track_data/output/csv/besttrack_min.csv"      # 先に作成したBest Track最小値CSV（bt_min_p列がある）
OUT_PNG = "/mnt/jet12/nakamura/search/3track_data/output/fig/cps_stats/2/scatter_minp_RRA_vs_BT.png"

# --------------------------------------------------------------

def align_by_id(ids_src, vals_src, ids_target):
    """ids_target の順に vals_src を並べ替える（共通ID前提）"""
    pos = {tid: i for i, tid in enumerate(ids_src)}
    return np.array([vals_src[pos[tid]] for tid in ids_target], dtype=float)

def main():
    # 入力チェック
    for p in (RRA_CSV, BT_CSV):
        if not os.path.exists(p):
            sys.exit(f"入力CSVが見つかりません: {p}\n同じフォルダに置くか、スクリプト冒頭のファイル名を修正してください。")

    # --- 読み込み（readcsv.getRow） ---
    try:
        ty_rra = getRow(RRA_CSV, "ty_id", str)
        p_rra  = getRow(RRA_CSV, "min_p", float)

        ty_bt  = getRow(BT_CSV,  "ty_id", str)
        p_bt   = getRow(BT_CSV,  "bt_min_p", float)
    except Exception as e:
        sys.exit(f"CSVの列名が見つかりません。必要列:\n"
                f"  RRA: ty_id, min_p  /  BT: ty_id, bt_min_p\n詳細: {e}")

    # --- 共通IDだけを使う ---
    common = np.intersect1d(ty_rra, ty_bt)
    if common.size == 0:
        sys.exit("共通の ty_id が見つかりません。入力CSVのIDを確認してください。")

    x_bt = align_by_id(ty_bt,  p_bt,  common)  # 横軸：Best Track
    y_rr = align_by_id(ty_rra, p_rra, common)  # 縦軸：RRA5km

    # 欠損除去
    mask = np.isfinite(x_bt) & np.isfinite(y_rr)
    x_bt = x_bt[mask]
    y_rr = y_rr[mask]
    npts = len(x_bt)
    if npts == 0:
        sys.exit("共通IDはありますが、値が欠損です。列の中身（空白/NaN）を確認してください。")

    # 統計量（RRA - BT）
    diff = y_rr - x_bt
    bias = float(np.nanmean(diff))
    rmse = float(np.sqrt(np.nanmean(diff**2)))

    # 軸範囲を少し余裕をもたせる
    mn = float(np.nanmin([x_bt.min(), y_rr.min()])) - 2
    mx = float(np.nanmax([x_bt.max(), y_rr.max()])) + 2

    # --- 図 ---
    plt.figure(figsize=(6.4, 6.4))  # 少し大きめに
    plt.scatter(x_bt, y_rr, s=28, alpha=0.75)

    ax = plt.gca()
    plt.plot([mn, mx], [mn, mx], ls="--", lw=1, color="k")  # 1:1 線
    ax.set_xlim(mn, mx); ax.set_ylim(mn, mx)

    # ← ラベル/タイトルのフォントサイズを明示
    ax.set_xlabel("Best Track minimum central pressure (hPa)", fontsize=18)
    ax.set_ylabel("RRA5km minimum central pressure (hPa)", fontsize=18)
    ax.set_title("Min CP: Best Track (x) vs RRA5km (y)", fontsize=18)

    # ← 目盛りラベル（tick）のサイズ
    ax.tick_params(axis='both', which='major', labelsize=18)

    # 注記（テキスト）のサイズ
    txt = f"N={npts}\nBias (RRA-BT) = {bias:.1f} hPa\nRMSE = {rmse:.1f} hPa"
    # ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="bottom", ha="right", fontsize=14)
    ax.text(
        0.97, 0.03, txt,
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=18,
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=2.5)  # 読みやすさ用(任意)
    )
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")  # 大きなフォントでのはみ出し対策
    print(f"Saved: {OUT_PNG}")

if __name__ == "__main__":
    main()
