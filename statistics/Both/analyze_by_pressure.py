#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RRA_CSV = "/mnt/jet12/nakamura/search/3track_data/output/csv/cps_summary_all3.csv"     # 既存のRRA出力
BT_CSV  = "/mnt/jet12/nakamura/search/3track_data/output/csv/besttrack_min.csv"     # 先に作成したBestTrack最小値CSV
AGREE_TH = 20.0  # |RRA - BT| <= 20 hPa

def bootstrap_ci(x, stat_fn, n=10000, alpha=0.05, random_state=42):
    """x(1D array, finiteのみ), stat_fn(np.array->float)のブートストラップCI"""
    rng = np.random.default_rng(random_state)
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (np.nan, np.nan)
    vals = np.empty(n, dtype=float)
    for i in range(n):
        sample = rng.choice(x, size=x.size, replace=True)
        vals[i] = stat_fn(sample)
    lo = np.quantile(vals, alpha/2)
    hi = np.quantile(vals, 1 - alpha/2)
    return (lo, hi)

def describe_series(x):
    x = np.asarray(x)
    m = np.isfinite(x)
    x = x[m]
    if x.size == 0:
        return dict(N=0, mean=np.nan, std=np.nan, med=np.nan, p25=np.nan, p75=np.nan,
                    ci_mean=(np.nan,np.nan), ci_med=(np.nan,np.nan))
    mean = float(np.mean(x))
    std  = float(np.std(x, ddof=1)) if x.size>1 else np.nan
    med  = float(np.median(x))
    p25, p75 = np.quantile(x, [0.25, 0.75])
    ci_mean = bootstrap_ci(x, np.mean)
    ci_med  = bootstrap_ci(x, np.median)
    return dict(N=x.size, mean=mean, std=std, med=med, p25=float(p25), p75=float(p75),
                ci_mean=ci_mean, ci_med=ci_med)

def safe_rate(mask):
    n = int(np.sum(~pd.isna(mask))) if isinstance(mask, pd.Series) else None
    v = float(np.mean(mask)) if np.sum(~pd.isna(mask))>0 else np.nan
    return v

def main():
    # 入力確認
    for p in (RRA_CSV, BT_CSV):
        if not os.path.exists(p):
            sys.exit(f"入力が見つかりません: {p}")

    # 読み込み
    parse_cols = ["t_ET_onset","t_ET_completion","first_time","last_time","created_utc"]
    rra = pd.read_csv(RRA_CSV, parse_dates=[c for c in parse_cols if c in open(RRA_CSV).readline()])
    bt  = pd.read_csv(BT_CSV,  parse_dates=["bt_min_time"])

    # 必須列チェック
    need_rra = {"ty_id","min_p","lag_B_to_cold_h","lag_cold_to_B_h","order_type","t_ET_onset","t_ET_completion"}
    if not need_rra.issubset(set(rra.columns)):
        sys.exit(f"RRA CSV に必要列が足りません: {need_rra - set(rra.columns)}")
    need_bt = {"ty_id","bt_min_p"}
    if not need_bt.issubset(set(bt.columns)):
        sys.exit(f"BestTrack CSV に必要列が足りません: {need_bt - set(bt.columns)}")

    # 突合
    df = pd.merge(
        rra[["ty_id","min_p","lag_B_to_cold_h","lag_cold_to_B_h","order_type","t_ET_onset","t_ET_completion"]],
        bt[["ty_id","bt_min_p"]],
        on="ty_id", how="inner"
    )

    # 差分とフィルタ
    df["dP_RRA_minus_BT"] = df["min_p"] - df["bt_min_p"]
    df["agree20"] = df["dP_RRA_minus_BT"].abs() <= AGREE_TH

    # ET率（完了あり）フラグ
    df["et_flag"] = df["t_ET_completion"].notna()

    # ラグの配列
    L1_all = df["lag_B_to_cold_h"].to_numpy(dtype=float)
    L2_all = df["lag_cold_to_B_h"].to_numpy(dtype=float)

    L1_ag = df.loc[df["agree20"], "lag_B_to_cold_h"].to_numpy(dtype=float)
    L2_ag = df.loc[df["agree20"], "lag_cold_to_B_h"].to_numpy(dtype=float)

    # 記述統計
    s_L1_all = describe_series(L1_all)
    s_L1_ag  = describe_series(L1_ag)
    s_L2_all = describe_series(L2_all)
    s_L2_ag  = describe_series(L2_ag)

    # その他：順序比率とET率の比較
    def share(series, key):
        sub = series.dropna()
        return float((sub == key).mean()) if len(sub)>0 else np.nan

    order_all = {k: share(df["order_type"], k) for k in ["ASYM→COLD","COLD→ASYM","SIMULTANEOUS","NO_ET"]}
    order_ag  = {k: share(df.loc[df["agree20"],"order_type"], k) for k in ["ASYM→COLD","COLD→ASYM","SIMULTANEOUS","NO_ET"]}

    etrate_all = float(df["et_flag"].mean())
    etrate_ag  = float(df.loc[df["agree20"],"et_flag"].mean())

    # dP と各ラグの相関（スピアマン：順位相関をpandasで）
    def spearman(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 3: return np.nan
        rx = pd.Series(x[m]).rank(method="average").to_numpy()
        ry = pd.Series(y[m]).rank(method="average").to_numpy()
        return float(np.corrcoef(rx, ry)[0,1])
    sp_L1 = spearman(df["dP_RRA_minus_BT"].to_numpy(float), L1_all)
    sp_L2 = spearman(df["dP_RRA_minus_BT"].to_numpy(float), L2_all)

    # 出力（標準出力）
    print("=== 設定 ===")
    print(f"一致閾値: |RRA - BT| <= {AGREE_TH:.1f} hPa")
    print(f"総件数（突合後）: {len(df)}  / 一致件数: {int(df['agree20'].sum())}")

    def fmt_stats(tag, s):
        print(f"\n[{tag}] N={s['N']}")
        print(f"  mean={s['mean']:.2f}  95%CI[{s['ci_mean'][0]:.2f}, {s['ci_mean'][1]:.2f}]")
        print(f"  median={s['med']:.2f}  95%CI[{s['ci_med'][0]:.2f}, {s['ci_med'][1]:.2f}]")
        print(f"  IQR=[{s['p25']:.2f}, {s['p75']:.2f}]  std={s['std']:.2f}")

    print("\n=== lag_B_to_cold_h（B先行ケース）===")
    fmt_stats("ALL", s_L1_all)
    fmt_stats("AGREE20", s_L1_ag)

    print("\n=== lag_cold_to_B_h（寒核先行ケース）===")
    fmt_stats("ALL", s_L2_all)
    fmt_stats("AGREE20", s_L2_ag)

    print("\n=== 順序タイプの比率 ===")
    print(" ALL    :", order_all)
    print(" AGREE20:", order_ag)

    print("\n=== ET率（完了あり） ===")
    print(f" ALL    : {etrate_all:.3f}")
    print(f" AGREE20: {etrate_ag:.3f}")

    print("\n=== 相関（Spearman: dP と各ラグ） ===")
    print(f"  dP vs lag_B_to_cold_h : {sp_L1:.3f}")
    print(f"  dP vs lag_cold_to_B_h : {sp_L2:.3f}")

    # 図：ラグの分布（ヒスト）をALLとAGREEで重ね
    def hist_overlay(data_all, data_ag, title, fname):
        a = data_all[np.isfinite(data_all)]
        b = data_ag[np.isfinite(data_ag)]
        if a.size == 0 and b.size == 0:
            return
        # 共同ビン
        both = np.concatenate([a, b]) if a.size>0 and b.size>0 else (a if a.size>0 else b)
        bins = np.histogram_bin_edges(both, bins="auto")
        plt.figure(figsize=(6.4,3.8))
        if a.size>0: plt.hist(a, bins=bins, alpha=0.5, label="ALL")
        if b.size>0: plt.hist(b, bins=bins, alpha=0.5, label=f"|ΔP|≤{AGREE_TH:.0f} hPa")
        plt.xlabel("hours")
        plt.ylabel("Count")
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"Saved: {fname}")

    hist_overlay(L1_all, L1_ag, "lag_B_to_cold_h distribution", "/mnt/jet12/nakamura/search/3track_data/output/fig/cps_stats/2/hist_lag_B_to_cold_h.png")
    hist_overlay(L2_all, L2_ag, "lag_cold_to_B_h distribution", "/mnt/jet12/nakamura/search/3track_data/output/fig/cps_stats/2/hist_lag_cold_to_B_h.png")

    # 箱ひげ（ALL vs AGREE）
    def boxplot_pair(a_all, a_ag, title, fname):
        dat = [a_all[np.isfinite(a_all)], a_ag[np.isfinite(a_ag)]]
        labels = ["ALL", f"|ΔP|≤{AGREE_TH:.0f}"]
        plt.figure(figsize=(4.8,4.2))
        plt.boxplot(dat, labels=labels, showfliers=False)
        plt.ylabel("hours")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"Saved: {fname}")

    boxplot_pair(L1_all, L1_ag, "lag_B_to_cold_h (ALL vs agreement)", "/mnt/jet12/nakamura/search/3track_data/output/fig/cps_stats/2/box_lag_B_to_cold_h.png")
    boxplot_pair(L2_all, L2_ag, "lag_cold_to_B_h (ALL vs agreement)", "/mnt/jet12/nakamura/search/3track_data/output/fig/cps_stats/2/box_lag_cold_to_B_h.png")

if __name__ == "__main__":
    main()
