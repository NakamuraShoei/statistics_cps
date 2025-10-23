import os
import sys
import numpy as np
import pygrib
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# === 年号補正関数 ===
def get_date_str(time_str):
    yy = int(time_str[:2])
    prefix = "19" if yy >= 50 else "20"
    return prefix + time_str  # 例: '79101006' → '1979101006'

# 球面三角法による距離（Great-circle distance）
def make_distance_mask(lats, lons, lat_c, lon_c, radius_km=500):
    """
    緯度経度の2次元配列から中心点(lat_c, lon_c)までの球面距離を計算し、
    指定半径以内をTrueとするマスクを返す。
    """
    R = 6371.0  # 地球半径 [km]
    deg2rad = np.pi / 180.0

    lat1 = lat_c * deg2rad
    lon1 = lon_c * deg2rad
    lat2 = lats * deg2rad
    lon2 = lons * deg2rad

    d = np.arccos(
        np.sin(lat1) * np.sin(lat2) +
        np.cos(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    ) * R

    return d <= radius_km

# === トラック読み込み ===
def read_track(file_path):
    times, lats, lons = [], [], []
    with open(file_path, "r") as f:
        for line in f:
            if line.startswith("66666") or line.strip() == "":
                continue
            parts = line.strip().split()
            # 形式は: YYMMDDHH 999 9 lat*10 lon*10 pmin 'rra' など
            if len(parts) >= 5:
                lat = float(parts[3]) / 10.0
                lon = float(parts[4]) / 10.0
                times.append(parts[0])
                lats.append(lat)
                lons.append(lon)
    return times, lats, lons

# ===== 50km 粗視化ユーティリティ =====
def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(((lon2 - lon1 + 180) % 360) - 180)
    a = np.sin(dlat/2.0)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2.0)**2
    return 2.0*R*np.arcsin(np.sqrt(a))

def _estimate_dxdy_km(lats, lons):
    """格子の東西/南北隣接距離[km]を場の中央で概算"""
    cy, cx = lats.shape[0]//2, lats.shape[1]//2
    dy = _haversine_km(lats[cy-1, cx], lons[cy-1, cx], lats[cy, cx], lons[cy, cx])
    dx = _haversine_km(lats[cy, cx-1], lons[cy, cx-1], lats[cy, cx], lons[cy, cx])
    # 念のためゼロ割防止
    dy = dy if np.isfinite(dy) and dy > 0 else 5.0
    dx = dx if np.isfinite(dx) and dx > 0 else 5.0
    return dy, dx

def _block_weighted_mean(field, weights, by, bx):
    """(by, bx) ブロックの面積重み平均。端の余りは切り捨て。"""
    ny, nx = field.shape
    ny2, nx2 = ny - ny % by, nx - nx % bx
    F = field[:ny2, :nx2].reshape(ny2//by, by, nx2//bx, bx)
    W = weights[:ny2, :nx2].reshape(ny2//by, by, nx2//bx, bx)
    num = np.nansum(F * W, axis=(1,3))
    den = np.nansum(np.where(np.isnan(F), 0.0, W), axis=(1,3))
    out = num / den
    return out

def coarsen_latlon_fields_to_km(z_list, lats, lons, target_km=50):
    """
    z_list: 同じ格子の2D配列のリスト [z300, z600, z900]
    lats, lons: 2D配列
    target_km: 目標粗視化スケール（約）
    戻り値: (coarsened_z_list, lats_c, lons_c)
    """
    # ブロックサイズ推定
    dy, dx = _estimate_dxdy_km(lats, lons)
    by = max(1, int(round(target_km / dy)))
    bx = max(1, int(round(target_km / dx)))

    # 面積重み（緯度依存）
    W = np.cos(np.deg2rad(lats))
    W = np.where(np.isfinite(W), W, 0.0)

    coarsened = [_block_weighted_mean(Z, W, by, bx) for Z in z_list]
    lats_c = _block_weighted_mean(lats, W, by, bx)
    lons_c = _block_weighted_mean(lons, W, by, bx)
    return coarsened, lats_c, lons_c


# === CPS解析（入出力はそのまま） ===
def compute_CPS(grib_path, lat_c, lon_c, lat_next, lon_next, coarsen_km=0):
    grbs = None
    try:
        grbs = pygrib.open(grib_path)
        hgt_gribs = grbs.select(name='Geopotential height')

        z_dict = {grb.level: grb.values for grb in hgt_gribs if grb.level in (300, 600, 900)}
        if not all(k in z_dict for k in (300, 600, 900)):
            missing = [lv for lv in (300, 600, 900) if lv not in z_dict]
            raise ValueError(f"missing Z-levels: {missing}")

        z300 = z_dict[300]
        z600 = z_dict[600]
        z900 = z_dict[900]

        g600 = grbs.select(name='Geopotential height', level=600)[0]
        lats, lons = g600.latlons()
        grbs.close(); grbs = None

        # ★ ここで粗視化（RRA5kmのみ coarsen_km=50 を想定）★
        if coarsen_km and coarsen_km > 0:
            (z300, z600, z900), lats, lons = coarsen_latlon_fields_to_km(
                [z300, z600, z900], lats, lons, target_km=coarsen_km
            )

        # 半径500 kmマスク
        mask = make_distance_mask(lats, lons, lat_c, lon_c, radius_km=500)
        if mask.sum() == 0:
            raise ValueError("distance mask empty")

        # 並進方向（左右判定用に cosφ 補正）
        u = (lon_next - lon_c) * np.cos(np.deg2rad(lat_c))
        v = (lat_next - lat_c)
        if u == 0 and v == 0:
            v = 1e-6
        normal_u, normal_v = v, -u

        dx = (lons - lon_c) * np.cos(np.deg2rad(lat_c))
        dy =  (lats - lat_c)
        dot = dx * normal_u + dy * normal_v

        dz = z600 - z900
        mask_r = mask & (dot > 0)
        mask_l = mask & (dot <= 0)

        # 加重平均（cosφ）
        weights = np.cos(np.deg2rad(lats))
        weights = np.where(np.isfinite(weights), weights, 0.0)

        def wmean(arr, m):
            arr_m = np.where(m, arr, np.nan)
            w_m   = np.where(m, weights, 0.0)
            den = np.nansum(w_m)
            if not np.isfinite(den) or den == 0.0:
                return np.nan
            num = np.nansum(arr_m * weights)
            return num / den

        mean_r = wmean(dz, mask_r)
        mean_l = wmean(dz, mask_l)
        B = mean_r - mean_l

        # VT_L, VT_U：レンジ差 / log(…) を粗視化後の場で
        def span_valid(arr):
            mx = np.nanmax(arr); mn = np.nanmin(arr)
            if not np.isfinite(mx) or not np.isfinite(mn):
                return np.nan
            return mx - mn

        z600_m = np.where(mask, z600, np.nan)
        z900_m = np.where(mask, z900, np.nan)
        z300_m = np.where(mask, z300, np.nan)

        dz600 = span_valid(z600_m)
        dz900 = span_valid(z900_m)
        dz300 = span_valid(z300_m)

        denom_L = np.log(600.0 / 900.0)
        denom_U = np.log(300.0 / 600.0)
        VT_L = (dz600 - dz900) / denom_L if np.isfinite(dz600) and np.isfinite(dz900) else np.nan
        VT_U = (dz300 - dz600) / denom_U if np.isfinite(dz300) and np.isfinite(dz600) else np.nan

        return float(B), float(VT_L), float(VT_U), None

    except Exception as e:
        return float('nan'), float('nan'), float('nan'), str(e)

    finally:
        try:
            if grbs is not None:
                grbs.close()
        except Exception:
            pass


# === 図作成ユーティリティ（ライブラリとしても使えるよう関数化） ===
def safe_plot_with_lines_multi(data_list, title, xlabel, ylabel, output_path,
                                threshold_lines=None, center_origin=False):
    plt.figure(figsize=(6, 6))

    all_X, all_Y = [], []

    for data in data_list:
        x_list = data['x']
        y_list = data['y']
        label = data.get('label', None)
        color = data.get('color', 'black')
        marker = data.get('marker', 'o')
        start_label = data.get('start_label', None)
        end_label = data.get('end_label', None)

        X, Y = [], []
        for x, y in zip(x_list, y_list):
            if np.isfinite(x) and np.isfinite(y):
                X.append(x); Y.append(y)

        all_X.extend(X); all_Y.extend(Y)
        plt.plot(X, Y, color=color, linestyle='-', linewidth=1, label=label)
        for i in range(len(X)):
            if i == 0 and start_label:
                plt.plot(X[i], Y[i], marker=marker, color='purple', markersize=8)
            elif i == len(X)-1 and end_label:
                plt.plot(X[i], Y[i], marker=marker, color='red', markersize=8)
            else:
                plt.plot(X[i], Y[i], marker=marker, color=color, markersize=8)

    if threshold_lines:
        for line in threshold_lines:
            if line["orientation"] == "v":
                plt.axvline(x=line["value"], color='gray', linestyle='--', linewidth=2)
            elif line["orientation"] == "h":
                plt.axhline(y=line["value"], color='gray', linestyle='--', linewidth=2)

    if center_origin and all_X and all_Y:
        x_margin = max(abs(min(all_X)), abs(max(all_X))) * 1.1
        y_margin = max(abs(min(all_Y)), abs(max(all_Y))) * 1.1
        plt.xlim(-x_margin, x_margin)
        plt.ylim(-y_margin, y_margin)

    plt.xlabel(xlabel, fontsize=16)
    plt.ylabel(ylabel, fontsize=16)
    plt.tick_params(labelsize=12)
    plt.grid(True)
    plt.legend(loc='lower left', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

# === ここから下は「CLI実行専用」：import時は一切動かない ===
def main():
    if len(sys.argv) < 3:
        print("Usage: python CPSanalysis1_weighted_mean_statistics.py <TY_id> <data_type(RRA5km|JRA55)>")
        sys.exit(1)

    TY_id = sys.argv[1]              # 台風ID（例: 6118）
    data_type = sys.argv[2]          # RRA5km / JRA55
    if data_type not in ("RRA5km", "JRA55"):
        raise ValueError("Invalid data type")

    # === パス定義 ===
    if data_type == "RRA5km":
        grib_dir = "/mnt/hail1/regional_RA/GRIB2/prs"
        track_file = f"/mnt/jet12/nakamura/search/3track_data/output/txt/{TY_id}/{TY_id}_track_RRA5km_5km.txt"
    else:  # JRA55
        grib_dir = "/mnt/jet12/JRA55/Daily/anl_p125"
        track_file = f"/mnt/jet12/nakamura/search/3track_data/output/txt/{TY_id}/{TY_id}_track_JRA55.txt"

    # === トラック読込 ===
    times, lats, lons = read_track(track_file)

    # === 出力バッファ ===
    B_vals, VTL_vals, VTU_vals = [], [], []
    valid_times_b_vtl, valid_times_vtl_vtu = [], []

    for i in range(len(times)):
        time_str = times[i]
        date_str = get_date_str(time_str)
        yyyy     = date_str[:4]
        yyyymm   = date_str[:6]
        yyyymmddHH = date_str

        is_last = (i == len(times) - 1)

        # GRIBファイルの実パス（環境に合わせて調整）
        if data_type == "JRA55":
            grib_file = f"{grib_dir}/{yyyymm}/anl_p125_hgt.{yyyymmddHH}"
        else:  # RRA5km
            grib_file = f"{grib_dir}/{yyyy}/ctrl/fcst_prs_{yyyymmddHH}00.grib2"

        # 次時刻（終端は前時刻を代用）
        if i < len(times) - 1:
            lat_next, lon_next = lats[i+1], lons[i+1]
        else:
            lat_next, lon_next =  lats[i], lons[i]

        coarsen_km = 50 if data_type == "RRA5km" else 0
        B, VT_L, VT_U, error_msg = compute_CPS(
            grib_file, lats[i], lons[i], lat_next, lon_next, coarsen_km=coarsen_km
        )
        if is_last:
            B = np.nan

        # B, VT_L, VT_U, error_msg = compute_CPS(grib_file, lats[i], lons[i], lat_next, lon_next)

        if np.isfinite(VT_L) and np.isfinite(VT_U):
            valid_times_vtl_vtu.append(time_str)
        if np.isfinite(B) and np.isfinite(VT_L) and (i < len(times) - 1):
            valid_times_b_vtl.append(time_str)

        B_vals.append(B); VTL_vals.append(VT_L); VTU_vals.append(VT_U)

    # === 図出力（任意） ===
    out_dir = f"/mnt/jet12/nakamura/search/3track_data/output/fig/cps/{TY_id}"
    os.makedirs(out_dir, exist_ok=True)

    safe_plot_with_lines_multi(
        data_list=[{'x': VTL_vals, 'y': VTU_vals, 'label': data_type, 'color': 'orange', 'marker': '^',
                    'start_label': valid_times_vtl_vtu[0] if valid_times_vtl_vtu else "",
                    'end_label':   valid_times_vtl_vtu[-1] if valid_times_vtl_vtu else ""}],
        title=r"CPS: $-V_T^L$ vs $-V_T^U$",
        xlabel=r"$-V_T^L$ (Lower-tropospheric Thermal Wind )",
        ylabel=r"$-V_T^U$ (Upper-tropospheric Thermal Wind )",
        output_path=os.path.join(out_dir, f"{TY_id}_{data_type}_cps_vtl_vtu.png"),
        threshold_lines=[{"orientation": "v", "value": 0}, {"orientation": "h", "value": 0}],
        center_origin=True
    )
    safe_plot_with_lines_multi(
        data_list=[{'x': VTL_vals, 'y': B_vals, 'label': data_type, 'color': 'blue', 'marker': 's',
                    'start_label': valid_times_b_vtl[0] if valid_times_b_vtl else "",
                    'end_label':   valid_times_b_vtl[-1] if valid_times_b_vtl else ""}],
        title=r"CPS: $-V_T^L$ vs $B$",
        xlabel=r"$-V_T^L$ (Lower-tropospheric Thermal Wind )",
        ylabel=r"$B$ (Lower-tropospheric Thermal Asymmetry)",
        output_path=os.path.join(out_dir, f"{TY_id}_{data_type}_cps_vtl_B.png"),
        threshold_lines=[{"orientation": "v", "value": 0}, {"orientation": "h", "value": 10}],
        center_origin=True
    )

if __name__ == "__main__":
    main()
