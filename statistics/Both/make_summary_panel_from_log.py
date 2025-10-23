#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
log.txt をパースして 4枚の図を別々に保存
- A: lag_B_to_cold_h 平均±95%CI（ALL vs |ΔP|≤TH）
- B: lag_cold_to_B_h 平均±95%CI（ALL vs |ΔP|≤TH）
- C: order_type 構成比（NO_ET除外）
- D: ET率
"""

import os, re
import numpy as np

# ヘッドレス保存
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datetime import datetime, timezone

# ========= 設定 =========
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH   = os.path.join(SCRIPT_DIR, "log.txt")  # ← log.txt の場所
OUTDIR     = os.path.join(SCRIPT_DIR, "fig_summary")
os.makedirs(OUTDIR, exist_ok=True)

# フォントサイズ
FONT_TITLE = 18
FONT_LABEL = 16
FONT_TICK  = 12
# =======================

def parse_log(text: str):
    out = {}
    # 閾値（表記ゆれに強く）
    m = re.search(r"一致閾値.*?([0-9]+(?:\.[0-9]+)?)\s*hPa", text)
    out["agree_th"] = float(m.group(1)) if m else np.nan
    # 件数
    m = re.search(r"総件数（突合後）\s*:\s*(\d+)\s*/\s*一致件数\s*:\s*(\d+)", text)
    if m:
        out["n_total"] = int(m.group(1)); out["n_agree"] = int(m.group(2))

    # ブロック抽出
    def block(name):
        m = re.search(rf"===\s*{re.escape(name)}.*?===\s*\n(.*?)(?:\n===|\Z)", text, re.S)
        return m.group(1) if m else ""

    # 統計パーサ
    def stats(txt):
        d = {}
        for tag in ("ALL","AGREE20"):
            mN  = re.search(rf"\[{tag}\]\s*N=(\d+)", txt)
            mm  = re.search(rf"\[{tag}\].*?mean=([0-9.\-]+)\s+ 95%CI\[\s*([0-9.\-]+),\s*([0-9.\-]+)\]", txt, re.S)
            md  = re.search(r"median=([0-9.\-]+)\s+ 95%CI\[\s*([0-9.\-]+),\s*([0-9.\-]+)\]", txt)
            iq  = re.search(r"IQR=\[\s*([0-9.\-]+),\s*([0-9.\-]+)\]", txt)
            sd  = re.search(r"std=([0-9.\-]+)", txt)
            d[tag] = dict(
                N=int(mN.group(1)) if mN else 0,
                mean=float(mm.group(1)) if mm else np.nan,
                ci_lo=float(mm.group(2)) if mm else np.nan,
                ci_hi=float(mm.group(3)) if mm else np.nan,
                median=float(md.group(1)) if md else np.nan,
                p25=float(iq.group(1)) if iq else np.nan,
                p75=float(iq.group(2)) if iq else np.nan,
                std=float(sd.group(1)) if sd else np.nan,
            )
        return d

    out["lag_B"] = stats(block("lag_B_to_cold_h"))
    out["lag_U"] = stats(block("lag_cold_to_B_h"))

    # order_type
    sec = re.search(r"===\s*順序タイプの比率\s*===\s*\n(.*?)(?:\n===|\Z)", text, re.S)
    if sec:
        t = sec.group(1)
        m_all = re.search(r"\bALL\s*:\s*(\{.*\})", t)
        m_ag  = re.search(r"\bAGREE20\s*:\s*(\{.*\})", t)
        out["order_all"] = eval(m_all.group(1)) if m_all else {}
        out["order_ag"]  = eval(m_ag.group(1))  if m_ag  else {}

    # ET率
    sec = re.search(r"===\s*ET率（完了あり）\s*===\s*\n(.*?)(?:\n===|\Z)", text, re.S)
    if sec:
        t = sec.group(1)
        m1 = re.search(r"ALL\s*:\s*([0-9.]+)", t)
        m2 = re.search(r"AGREE20\s*:\s*([0-9.]+)", t)
        out["et_all"] = float(m1.group(1)) if m1 else np.nan
        out["et_ag"]  = float(m2.group(1)) if m2 else np.nan

    return out

def fig_lag_mean_ci(stats_dict, title, label_ag, outpng):
    plt.figure(figsize=(5.2, 4.2))
    ax = plt.gca()
    for i, tag in enumerate(["ALL","AGREE20"]):
        s = stats_dict[tag]
        mean, lo, hi, N = s["mean"], s["ci_lo"], s["ci_hi"], s["N"]
        # CI
        ax.errorbar(i, mean, yerr=[[mean-lo], [hi-mean]], fmt="o", capsize=5)
        # うっすらバー
        ax.bar(i, mean, width=0.45, alpha=0.15)
        ax.text(i, mean, f"N={N}", ha="center", va="top", fontsize=FONT_TICK, color="dimgray")
    ax.set_xticks([0,1])
    ax.set_xticklabels(["ALL", label_ag], fontsize=FONT_TICK)
    ax.set_ylabel("hours", fontsize=FONT_LABEL)
    ax.set_title(title, fontsize=FONT_TITLE)
    ax.tick_params(axis="y", labelsize=FONT_TICK)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, outpng), dpi=300)
    plt.close()
    print("[SAVED]", os.path.join(OUTDIR, outpng))

def fig_order_type_bars(order_all, order_ag, label_ag, outpng):
    cats = ["ASYM→COLD","COLD→ASYM","SIMULTANEOUS"]
    y1 = [order_all.get(c, np.nan) for c in cats]
    y2 = [order_ag.get(c,  np.nan) for c in cats]
    x  = np.arange(len(cats)); w=0.38
    plt.figure(figsize=(7.2, 4.6))
    ax = plt.gca()
    b1 = ax.bar(x-w/2, y1, width=w, label="ALL")
    b2 = ax.bar(x+w/2, y2, width=w, label=f"{label_ag} hPa")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=FONT_TICK)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share (fraction)", fontsize=FONT_LABEL)
    ax.set_title("order_type composition (NO_ET excluded)", fontsize=FONT_TITLE)
    ax.legend(fontsize=FONT_TICK)
    ax.tick_params(axis="y", labelsize=FONT_TICK)
    for bars in (b1,b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x()+bar.get_width()/2, h+0.015, f"{100*h:.1f}%",
                        ha="center", va="bottom", fontsize=FONT_TICK)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, outpng), dpi=300)
    plt.close()
    print("[SAVED]", os.path.join(OUTDIR, outpng))

def fig_et_rate(et_all, et_ag, label_ag, outpng):
    vals = [et_all, et_ag]
    plt.figure(figsize=(5.0, 4.2))
    ax = plt.gca()
    bars = ax.bar([0,1], vals, width=0.55)
    ax.set_xticks([0,1])
    ax.set_xticklabels(["ALL", label_ag], fontsize=FONT_TICK)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ET completion rate", fontsize=FONT_LABEL)
    ax.set_title("ET rate", fontsize=FONT_TITLE)
    ax.tick_params(axis="y", labelsize=FONT_TICK)
    for i,b in enumerate(bars):
        v = vals[i]
        if np.isfinite(v):
            ax.text(b.get_x()+b.get_width()/2, v+0.015, f"{100*v:.1f}%",
                    ha="center", va="bottom", fontsize=FONT_TICK)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, outpng), dpi=300)
    plt.close()
    print("[SAVED]", os.path.join(OUTDIR, outpng))

def main():
    with open(LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    d = parse_log(text)

    th = d.get("agree_th", np.nan)
    if not np.isfinite(th):
        th = 20.0
        d["agree_th"] = th
        print("[WARN] agree_th が取得できなかったため 20.0 hPa を使用します。")
    label_ag = f"|ΔP|≤{th:.0f}"

    # A
    fig_lag_mean_ci(d["lag_B"], "lag_B_to_cold_h: mean ± 95%CI", label_ag,
                    "panel_A_lagB_mean_CI.png")
    # B
    fig_lag_mean_ci(d["lag_U"], "lag_cold_to_B_h: mean ± 95%CI", label_ag,
                    "panel_B_lagU_mean_CI.png")
    # C
    fig_order_type_bars(d.get("order_all", {}), d.get("order_ag", {}), label_ag,
                        "panel_C_order_type_bars.png")
    # D
    fig_et_rate(d.get("et_all", np.nan), d.get("et_ag", np.nan), label_ag,
                "panel_D_ET_rate.png")

    print("[DONE] OUTDIR:", OUTDIR)

if __name__ == "__main__":
    main()
