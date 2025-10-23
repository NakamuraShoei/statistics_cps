#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RRA_CSV = "/mnt/jet12/nakamura/search/3track_data/output/csv/cps_summary_all3.csv"
BT_CSV  = "/mnt/jet12/nakamura/search/3track_data/output/csv/besttrack_min.csv"

# 追加：まとめて評価する閾値（必要なら順番や値を変えてOK）
TH_LIST = [10.0, 20.0, 30.0]

# 既存（後方互換のため残す）
AGREE_TH = 20.0  # |RRA - BT| <= 20 hPa

def bootstrap_ci(x, stat_fn, n=10000, alpha=0.05, random_state=42):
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

def main():
    # 入力確認
    for p in (RRA_CSV, BT_CSV):
        if not os.path.exists(p):
            sys.exit(f"入力が見つかりません: {p}")

    # 読み込み
    parse_cols = ["t_ET_onset","t_ET_completion","first_time","last_time","created_utc"]
    with open(RRA_CSV, "r") as fh:
        head = fh.readline()
    rra = pd.read_csv(RRA_CSV, parse_dates=[c for c in parse_cols if c in head])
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

    # 差分・フラグ
    df["dP_RRA_minus_BT"] = df["min_p"] - df["bt_min_p"]
    df["abs_dP"] = df["dP_RRA_minus_BT"].abs()
    df["agree20"] = df["abs_dP"] <= AGREE_TH  # 後方互換

    # ここで|ΔP|≤10/20/30のマスクを作る
    masks = {thr: (df["abs_dP"] <= thr) for thr in TH_LIST}

    # ET完了フラグ
    df["et_flag"] = df["t_ET_completion"].notna()

    # 配列
    L1_all = df["lag_B_to_cold_h"].to_numpy(dtype=float)
    L2_all = df["lag_cold_to_B_h"].to_numpy(dtype=float)
    L_by_thr = {
        "L1": {thr: df.loc[masks[thr], "lag_B_to_cold_h"].to_numpy(dtype=float) for thr in TH_LIST},
        "L2": {thr: df.loc[masks[thr], "lag_cold_to_B_h"].to_numpy(dtype=float) for thr in TH_LIST},
    }

    # 記述統計をALLと各閾値で出力
    def dump_stats(name, arr_all, arr_by_thr):
        s_all = describe_series(arr_all)
        print(f"\n=== {name}（ALL）===")
        _print_stats(s_all)
        for thr in TH_LIST:
            s_thr = describe_series(arr_by_thr[thr])
            print(f"\n=== {name}（|ΔP|≤{int(thr)}）===")
            _print_stats(s_thr)

    def _print_stats(s):
        print(f"N={s['N']}")
        print(f"  mean={s['mean']:.2f}  95%CI[{s['ci_mean'][0]:.2f}, {s['ci_mean'][1]:.2f}]")
        print(f"  median={s['med']:.2f}  95%CI[{s['ci_med'][0]:.2f}, {s['ci_med'][1]:.2f}]")
        print(f"  IQR=[{s['p25']:.2f}, {s['p75']:.2f}]  std={s['std']:.2f}")

    print("=== 設定 ===")
    print(f"総件数（突合後）: {len(df)}")
    for thr in TH_LIST:
        print(f"一致件数（|ΔP|≤{int(thr)}）: {int(masks[thr].sum())}")

    dump_stats("lag_B_to_cold_h", L1_all, L_by_thr["L1"])
    dump_stats("lag_cold_to_B_h", L2_all, L_by_thr["L2"])

    # 順序タイプとET率（ALLと各閾値）
    def share(series, key):
        sub = series.dropna()
        return float((sub == key).mean()) if len(sub)>0 else np.nan

    order_keys = ["ASYM→COLD","COLD→ASYM","SIMULTANEOUS","NO_ET"]

    def dump_rates():
        print("\n=== 順序タイプの比率 ===")
        print(" ALL:", {k: share(df["order_type"], k) for k in order_keys})
        for thr in TH_LIST:
            print(f" |ΔP|≤{int(thr)}:", {k: share(df.loc[masks[thr], "order_type"], k) for k in order_keys})
        print("\n=== ET率（完了あり） ===")
        print(f" ALL     : {float(df['et_flag'].mean()):.3f}")
        for thr in TH_LIST:
            print(f" |ΔP|≤{int(thr)}: {float(df.loc[masks[thr], 'et_flag'].mean()):.3f}")

    dump_rates()

    # 相関（Spearman）: dP と各ラグ
    def spearman(x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 3: return np.nan
        rx = pd.Series(x[m]).rank(method="average").to_numpy()
        ry = pd.Series(y[m]).rank(method="average").to_numpy()
        return float(np.corrcoef(rx, ry)[0,1])

    sp_L1 = spearman(df["dP_RRA_minus_BT"], L1_all)
    sp_L2 = spearman(df["dP_RRA_minus_BT"], L2_all)
    print("\n=== 相関（Spearman: dP と各ラグ） ===")
    print(f"  dP vs lag_B_to_cold_h : {sp_L1:.3f}")
    print(f"  dP vs lag_cold_to_B_h : {sp_L2:.3f}")

    outdir = "/mnt/jet12/nakamura/search/3track_data/output/fig/cps_stats/2"
    os.makedirs(outdir, exist_ok=True)

    # ===== 図作成（ALL + 各しきい値の多重オーバーレイ） =====
    colors = {10: "tab:green", 20: "tab:orange", 30: "tab:purple"}

    def hist_overlay_multi(data_all, data_by_thr, title, fname):
        a = data_all[np.isfinite(data_all)]
        if a.size == 0 and all(len(v[np.isfinite(v)])==0 for v in data_by_thr.values()):
            return
        # 共同ビン
        concat = [a]
        for thr in TH_LIST:
            b = data_by_thr[thr][np.isfinite(data_by_thr[thr])]
            concat.append(b)
        concat = np.concatenate([x for x in concat if x.size>0])
        bins = np.histogram_bin_edges(concat, bins="auto")

        plt.figure(figsize=(7.2,4.2))
        if a.size>0: plt.hist(a, bins=bins, alpha=0.45, label="ALL")
        for thr in TH_LIST:
            b = data_by_thr[thr][np.isfinite(data_by_thr[thr])]
            if b.size>0:
                plt.hist(b, bins=bins, alpha=0.45, label=f"|ΔP|≤{int(thr)}", color=colors.get(thr, None))
        plt.xlabel("hours")
        plt.ylabel("Count")
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"Saved: {fname}")

    def boxplot_multi(arr_all, arr_by_thr, title, fname):
        dat = [arr_all[np.isfinite(arr_all)]]
        labels = ["ALL"]
        for thr in TH_LIST:
            dat.append(arr_by_thr[thr][np.isfinite(arr_by_thr[thr])])
            labels.append(f"|ΔP|≤{int(thr)}")
        plt.figure(figsize=(6.0,4.6))
        bp = plt.boxplot(dat, labels=labels, showfliers=False)
        # しきい値ごとに箱ひげの色を少し変える（見やすさ向上）
        for i, thr in enumerate([None] + TH_LIST):
            if i == 0: continue
            for elem in ['boxes','whiskers','caps','medians']:
                for artist in np.atleast_1d(bp[elem])[2*(i-1):2*(i-1)+2 if elem!='boxes' and elem!='medians' else (i,)]:
                    try:
                        artist.set(color=colors.get(thr, None))
                    except Exception:
                        pass
        plt.ylabel("hours")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"Saved: {fname}")

    # L1（B→COLDラグ）
    hist_overlay_multi(L1_all, L_by_thr["L1"],
        "lag_B_to_cold_h distribution (ALL vs |ΔP| thresholds)",
        f"{outdir}/hist_lag_B_to_cold_h_multi.png")
    boxplot_multi(L1_all, L_by_thr["L1"],
        "lag_B_to_cold_h (ALL vs |ΔP| thresholds)",
        f"{outdir}/box_lag_B_to_cold_h_multi.png")

    # L2（COLD→Bラグ）
    hist_overlay_multi(L2_all, L_by_thr["L2"],
        "lag_cold_to_B_h distribution (ALL vs |ΔP| thresholds)",
        f"{outdir}/hist_lag_cold_to_B_h_multi.png")
    boxplot_multi(L2_all, L_by_thr["L2"],
        "lag_cold_to_B_h (ALL vs |ΔP| thresholds)",
        f"{outdir}/box_lag_cold_to_B_h_multi.png")

    # 既存の「20 hPaだけ」の2枚を残したい場合は以下をそのまま残す
    def hist_overlay_legacy(data_all, data_ag, title, fname):
        a = data_all[np.isfinite(data_all)]
        b = data_ag[np.isfinite(data_ag)]
        if a.size == 0 and b.size == 0:
            return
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

    def boxplot_pair_legacy(a_all, a_ag, title, fname):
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

    # レガシー用（任意）
    L1_ag20 = df.loc[df["agree20"], "lag_B_to_cold_h"].to_numpy(float)
    L2_ag20 = df.loc[df["agree20"], "lag_cold_to_B_h"].to_numpy(float)
    hist_overlay_legacy(L1_all, L1_ag20, "lag_B_to_cold_h distribution (20hPa legacy)", f"{outdir}/hist_lag_B_to_cold_h_20.png")
    hist_overlay_legacy(L2_all, L2_ag20, "lag_cold_to_B_h distribution (20hPa legacy)", f"{outdir}/hist_lag_cold_to_B_h_20.png")
    boxplot_pair_legacy(L1_all, L1_ag20, "lag_B_to_cold_h (ALL vs 20hPa)", f"{outdir}/box_lag_B_to_cold_h_20.png")
    boxplot_pair_legacy(L2_all, L2_ag20, "lag_cold_to_B_h (ALL vs 20hPa)", f"{outdir}/box_lag_cold_to_B_h_20.png")

if __name__ == "__main__":
    main()
