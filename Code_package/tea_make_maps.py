#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
tea_make_maps.py - Chỉ tạo bản đồ dự báo (tách từ tea_pipeline_main_4_models.py), nền ảnh RGB
==============================================================================================
  python tea_make_maps.py           # dùng GPU nếu có
  python tea_make_maps.py --cpu
Cần: raster_features.py cùng thư mục, mô hình trong out_dir/Results.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import math
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", message=".*fitted without feature names.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from raster_features import (
    GLCM_MEASURES,
    TOPO_MEASURES,
    VI_NAMES,
    compute_vi,
    free_gpu_memory,
    gpu_available,
    pixel_size_m,
    valid_mask_multi,
    write_glcm_raster,
    write_topo_raster,
)

try:
    import cupy as cp
    HAS_CUPY = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    cp = None
    HAS_CUPY = False

CONFIG = dict(
    use_gpu=True,
    data_dir=r"C:\Users\Kokyuda\Desktop\Paper2",  # đọc GeoTIFF GLCM/Topo có sẵn
    out_dir=r"C:\Users\Kokyuda\Desktop\Paper3",   # ghi mọi kết quả
    seasons={
        "2024": {
            "multi_tif": r"D:\TamNong_20241011\Multispectral\Multi_TamNong_20241011_0.8cm.tif",
            "dsm_tif": r"D:\TamNong_20241011\DSM\DEM_TamNong_20241011_0.6cm_vertical.tif",
            "shp_multi": r"D:\TamNong_20241011\20241011multi_Shapefile.shp",
            "shp_dsm": r"D:\TamNong_20241011\20241011_Shapefile.shp",
            "field_data": r"C:\Users\Kokyuda\Desktop\Tea\20241011_fieldstats.xlsx",
            "field_sheet": "Sheet1",
        },
        "2025": {
            "multi_tif": r"D:\TamNong_20250510\Multispectral\Multi_TamNong20250510_1cm.tif",
            "dsm_tif": r"D:\TamNong_20250510\DSM\DEM_TamNong_20250510_0.67cm_vertical.tif",
            "shp_multi": r"C:\Users\Kokyuda\Desktop\Tea\20250510_shapefile.shp",
            "shp_dsm": r"C:\Users\Kokyuda\Desktop\Tea\20250510_shapefile.shp",
            "field_data": r"C:\Users\Kokyuda\Desktop\Tea\20250510_fieldstats.xlsx",
            "field_sheet": "Sheet1",
        },
    },
    id_col="Name",
    band_names=["Blue", "Green", "Red", "RedEdge", "NIR"],
    targets=["Mass", "Count"],
    all_targets=["Height", "Mass", "Chlorophyll", "Count"],
    reflectance_scale=1.0,
    fill_values=[0, 65535],
    glcm_range_percentile=[0, 100],
    drop_band_pattern=r"Band\s*6",
    glcm_window=7,
    glcm_levels=64,
    glcm_offsets=[[0, 1], [1, 1], [1, 0], [1, -1]],
    glcm_symmetric=True,
    glcm_workers=min(6, max(1, (os.cpu_count() or 2) - 1)),
    topo_kernel=7,
    # Mô hình & Repeated Stratified 10-Fold Nested CV (10 repeats -> Median)
    random_state=42,
    n_jobs=min(6, max(1, (os.cpu_count() or 2) - 1)),
    k_folds=10,
    k_repeats=10,
    inner_folds=5,
    lasso_max_iter=200000,
    lasso_n_alphas=200,
    lasso_eps=1e-4,
    lasso_n_alphas_override={"Count|VI + Texture": 500},
    lasso_threshold=1e-10,
    max_pls_components=10,
    models=["PLSR", "GPR", "RFR", "KRR"],
    rfr_trees=500,
    gpr_restarts=5,
    # Bản đồ dự báo (tính đặc trưng ở độ phân giải gốc -> trung bình khung mẫu 40x40 cm)
    tile_size=2048,
    map_predict_batch=500000,
    map_unit_factor=6.25,
    map_units={"Mass": "g m$^{-2}$", "Count": "tea buds m$^{-2}$"},
    map_labels={"Mass": "Fresh tea mass", "Count": "Number of tea buds"},
    map_titles={"Mass": "Predicted fresh tea mass (g m$^{-2}$)", "Count": "Predicted number of tea buds (tea buds m$^{-2}$)"},
    draft_maps=[
        ["Mass", "AUTO", "AUTO"],
        ["Count", "AUTO", "AUTO"],
    ],
    map_quadrat_size_m=0.40,
    map_grid_res_m=0.04,
    map_min_valid_fraction=0.50,
    map_ndvi_red_band=3,
    map_ndvi_nir_band=5,
    map_ndvi_threshold=0.35,
    map_drop_zero_by_target={"Mass": True, "Count": True},
    map_min_display={"Mass": 1e-3, "Count": 200.0},
    map_gamma_by_target={"Mass": 1.0, "Count": 2.5},
    map_pct_by_target={"Mass": [2.0, 98.0], "Count": [2.0, 95.0]},
    # --- Nền ảnh RGB từ ảnh đa phổ (B, G, R, RE, NIR) ---
    map_rgb_bands=[3, 2, 1],       # R, G, B (đánh số từ 1)
    map_rgb_stretch=[2.0, 98.0],   # kéo giãn tương phản theo phân vị
    map_rgb_gamma=0.8,             # < 1 làm sáng vùng tối
)


def P(name, sub=None):
    base = CONFIG["out_dir"]
    if sub:
        base = os.path.join(base, sub)
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, name)


def results_dir():
    return P("", "Results")


def season_dir(season):
    return P("", f"Season_{season}")


def _raster_path(season, kind):
    """Ưu tiên file có sẵn trong data_dir; nếu không có thì dùng đường dẫn trong out_dir."""
    name = f"Season_{season}_{kind}.tif"
    src = os.path.join(CONFIG["data_dir"], f"Season_{season}", name)
    if os.path.exists(src) and os.path.getsize(src) > 0:
        return src
    return os.path.join(season_dir(season), name)


def glcm_tif_path(season):
    return _raster_path(season, "GLCM")


def topo_tif_path(season):
    return _raster_path(season, "Topographic")


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def banner(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def _import_geo():
    global rasterio, gpd, Window, geometry_mask, from_bounds, rio_transform
    import rasterio
    import geopandas as gpd
    from rasterio.windows import Window, from_bounds
    from rasterio.windows import transform as rio_transform
    from rasterio.features import geometry_mask


def ensure_glcm_tif(season, force=False):
    out_tif = glcm_tif_path(season)
    if not force and os.path.exists(out_tif) and os.path.getsize(out_tif) > 0:
        print(f"  [Dùng sẵn GLCM GeoTIFF] {out_tif}")
        return out_tif
    scfg = CONFIG["seasons"][season]
    write_glcm_raster(scfg["multi_tif"], out_tif, only=None, cfg=CONFIG)
    return out_tif


def ensure_topo_tif(season, force=False):
    out_tif = topo_tif_path(season)
    if not force and os.path.exists(out_tif) and os.path.getsize(out_tif) > 0:
        print(f"  [Dùng sẵn Topographic GeoTIFF] {out_tif}")
        return out_tif
    scfg = CONFIG["seasons"][season]
    write_topo_raster(scfg["dsm_tif"], out_tif, cfg=CONFIG)
    return out_tif


FEAT_RE = re.compile(r"^(?P<m>.+?) \(Band (?P<b>\d+)\)_mean$")


def parse_feature(name):
    if name in VI_NAMES:
        return "vi", name, None
    mm = FEAT_RE.match(name)
    if mm:
        m, b = mm.group("m"), int(mm.group("b"))
        if m in GLCM_MEASURES:
            return "glcm", m, b
        if m in TOPO_MEASURES:
            return "topo", m, b
    raise ValueError(f"Không nhận diện được feature: {name}")


def _resolve_draft_maps():
    res_path = os.path.join(results_dir(), "Model_Results.xlsx")
    perf = pd.read_excel(res_path, sheet_name="Performance") if os.path.exists(res_path) else None
    resolved = []
    for t, g, m in CONFIG["draft_maps"]:
        if (g == "AUTO" or m == "AUTO") and perf is not None:
            sub = perf[perf["Target"] == t].sort_values(by=["R2", "RMSE"], ascending=[False, True])
            if not sub.empty:
                best = sub.iloc[0]
                g_use = best["Feature_Group"] if g == "AUTO" else g
                m_use = best["Model"] if m == "AUTO" else m
                print(f"  [AUTO Map] {t}: Chọn mô hình tốt nhất -> {g_use} + {m_use} (R2={best['R2']:.4f})")
                resolved.append((t, g_use, m_use))
                continue
        resolved.append((t, g, m))
    return resolved


class GPUPredictor:
    """Bộ bọc suy luận tốc độ cao trên GPU cho 4 mô hình (PLSR, GPR, RFR, KRR)."""

    def __init__(self, model, model_name, use_gpu=True):
        self.cpu_model = model
        self.model_name = model_name
        self.use_gpu = bool(use_gpu) and HAS_CUPY
        self.mode = "CPU"
        self._prepare()

    def _prepare(self):
        if self.model_name == "RFR":
            try:
                est = self.cpu_model.named_steps.get("randomforestregressor")
                if est is not None:
                    est.set_params(n_jobs=-1)
                    self.mode = "CPU Multi-core (n_jobs=-1)"
            except Exception:
                pass
            return

        if not self.use_gpu:
            return

        try:
            if self.model_name == "KRR":
                scaler_x = self.cpu_model.regressor_.named_steps["standardscaler"]
                krr = self.cpu_model.regressor_.named_steps["kernelridge"]
                scaler_y = self.cpu_model.transformer_
                self.mean_x = cp.asarray(scaler_x.mean_, dtype=cp.float32)
                self.scale_x = cp.asarray(scaler_x.scale_, dtype=cp.float32)
                self.X_fit = cp.asarray(krr.X_fit_, dtype=cp.float32)
                self.X_fit_norm = cp.sum(self.X_fit ** 2, axis=1)
                self.dual_coef = cp.asarray(krr.dual_coef_.ravel(), dtype=cp.float32)
                self.gamma = float(krr.gamma)
                self.mean_y = float(scaler_y.mean_[0])
                self.scale_y = float(scaler_y.scale_[0])
                self.mode = "GPU (CuPy RBF Kernel)"
            elif self.model_name == "GPR":
                scaler_x = self.cpu_model.named_steps["standardscaler"]
                gpr = self.cpu_model.named_steps["gaussianprocessregressor"]
                self.mean_x = cp.asarray(scaler_x.mean_, dtype=cp.float32)
                self.scale_x = cp.asarray(scaler_x.scale_, dtype=cp.float32)
                self.X_train = cp.asarray(gpr.X_train_, dtype=cp.float32)
                self.X_train_norm = cp.sum(self.X_train ** 2, axis=1)
                self.alpha = cp.asarray(gpr.alpha_.ravel(), dtype=cp.float32)
                k_prod = gpr.kernel_.k1
                self.const_val = float(k_prod.k1.constant_value)
                self.length_scale = cp.asarray(k_prod.k2.length_scale, dtype=cp.float32)
                self.y_train_mean = float(gpr._y_train_mean)
                self.y_train_std = float(gpr._y_train_std)
                self.mode = "GPU (CuPy GPR Kernel)"
            elif self.model_name == "PLSR":
                scaler_x = self.cpu_model.named_steps["standardscaler"]
                pls = self.cpu_model.named_steps["plsregression"]
                self.mean_x = cp.asarray(scaler_x.mean_, dtype=cp.float32)
                self.scale_x = cp.asarray(scaler_x.scale_, dtype=cp.float32)
                self.coef = cp.asarray(pls.coef_.ravel(), dtype=cp.float32)
                self.intercept = float(np.asarray(pls.intercept_).ravel()[0])
                self.mode = "GPU (CuPy Linear)"
        except Exception as e:
            print(f"  [Cảnh báo GPU Predictor -> dùng CPU]: {e}")
            self.mode = "CPU"

    def predict(self, X_np):
        if self.mode.startswith("GPU (CuPy"):
            Xg = (cp.asarray(X_np, dtype=cp.float32) - self.mean_x) / self.scale_x
            if self.model_name == "KRR":
                x_norm = cp.sum(Xg ** 2, axis=1, keepdims=True)
                dist2 = cp.maximum(x_norm + self.X_fit_norm[None, :] - 2.0 * (Xg @ self.X_fit.T), 0.0)
                K = cp.exp(-self.gamma * dist2)
                y_scaled = K @ self.dual_coef
                return cp.asnumpy(y_scaled * self.scale_y + self.mean_y).astype(np.float32)
            if self.model_name == "GPR":
                Xs = Xg / self.length_scale
                Xt = self.X_train / self.length_scale
                x_norm = cp.sum(Xs ** 2, axis=1, keepdims=True)
                xt_norm = cp.sum(Xt ** 2, axis=1)[None, :]
                dist2 = cp.maximum(x_norm + xt_norm - 2.0 * (Xs @ Xt.T), 0.0)
                K = self.const_val * cp.exp(-0.5 * dist2)
                y_norm = K @ self.alpha
                return cp.asnumpy(y_norm * self.y_train_std + self.y_train_mean).astype(np.float32)
            if self.model_name == "PLSR":
                return cp.asnumpy(Xg @ self.coef + self.intercept).astype(np.float32)

        return np.asarray(self.cpu_model.predict(X_np), dtype=np.float32).ravel()


def _predict_in_batches(predictor, X_mat, batch_size):
    n = X_mat.shape[0]
    if n <= batch_size:
        return predictor.predict(X_mat)
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        out[start:end] = predictor.predict(X_mat[start:end])
    return out


def _block_mean_2d(arr2d, step):
    """Trung bình khối chính xác step x step từ độ phân giải gốc (khớp 100% zonal_mean)."""
    if step <= 1:
        return arr2d.astype(np.float32)
    bh = arr2d.shape[0] // step
    bw = arr2d.shape[1] // step
    reshaped = arr2d[:bh * step, :bw * step].reshape(bh, step, bw, step)
    with np.errstate(invalid="ignore"):
        return np.nanmean(reshaped, axis=(1, 3)).astype(np.float32)


def _nan_box_mean(arr, ksize, min_valid_frac=0.50):
    """Trung bình trượt trên cửa sổ khung mẫu ksize x ksize (tính trên toàn bộ pixel hợp lệ)."""
    ksize = max(1, int(ksize))
    if ksize <= 1:
        return arr.astype(np.float32)
    valid = np.isfinite(arr).astype(np.float32)
    filled = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
    area = float(ksize * ksize)
    sum_v = uniform_filter(filled, size=ksize, mode="constant", cval=0.0) * area
    cnt_v = uniform_filter(valid, size=ksize, mode="constant", cval=0.0) * area
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    ok = cnt_v >= max(1.0, min_valid_frac * area)
    out[ok] = sum_v[ok] / cnt_v[ok]
    return out


def _rgb_stretch(rgb):
    """(3, H, W) -> ảnh RGBA đã kéo giãn tương phản; ô không có dữ liệu thì trong suốt."""
    lo_p, hi_p = CONFIG["map_rgb_stretch"]
    valid = np.all(np.isfinite(rgb), axis=0)
    out = np.zeros(rgb.shape[1:] + (4,), dtype=np.float32)
    if not valid.any():
        return out
    for k in range(3):
        v = rgb[k][valid]
        v = v[:: max(1, v.size // 500000)]
        lo, hi = np.percentile(v, [lo_p, hi_p])
        band = np.clip((rgb[k] - lo) / max(hi - lo, 1e-12), 0, 1)
        out[..., k] = np.where(valid, band, 0) ** float(CONFIG["map_rgb_gamma"])
    out[..., 3] = valid
    return out


def _render_single_map(season, fig_num, t, g, m):
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    from matplotlib import font_manager
    from matplotlib.colors import PowerNorm
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    _import_geo()

    t0_map = time.time()
    has_tnr = any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist)
    plt.rcParams["font.family"] = "Times New Roman" if has_tnr else "DejaVu Serif"

    scfg = CONFIG["seasons"][season]
    model_path = os.path.join(results_dir(), f"final_model_{t.lower()}_{slug(g)}_{m}.joblib")
    pkg = joblib.load(model_path)
    model, feats, train_mean = pkg["model"], list(pkg["features"]), pkg.get("train_mean", {})
    predictor = GPUPredictor(model, m, use_gpu=CONFIG.get("use_gpu", True))
    parsed = {f: parse_feature(f) for f in feats}

    need_vi = [p[1] for p in parsed.values() if p[0] == "vi"]
    glcm_feats = [f for f, p in parsed.items() if p[0] == "glcm"]
    topo_feats = [f for f, p in parsed.items() if p[0] == "topo"]

    out_tif = os.path.join(results_dir(), f"{t}_Prediction_FullMap_{season}.tif")
    out_tif_m2 = os.path.join(results_dir(), f"{t}_Prediction_FullMap_{season}_per_m2.tif")
    out_jpg = os.path.join(results_dir(), f"Figure_{fig_num}_{t}_Map_{m}_{season}.jpg")

    quadrat_m = float(CONFIG.get("map_quadrat_size_m", 0.40))
    grid_res_m = float(CONFIG.get("map_grid_res_m", 0.04))
    min_valid_frac = float(CONFIG.get("map_min_valid_fraction", 0.50))
    ndvi_thr = float(CONFIG.get("map_ndvi_threshold", 0.35))
    factor = float(CONFIG["map_unit_factor"])

    with rasterio.open(scfg["multi_tif"]) as src:
        px_info = pixel_size_m(src)
        px_m = float(np.mean(px_info)) if isinstance(px_info, (tuple, list, np.ndarray)) else float(px_info)
        step_px = max(1, int(round(grid_res_m / px_m)))
        out_w = max(1, src.width // step_px)
        out_h = max(1, src.height // step_px)
        usable_w = out_w * step_px
        usable_h = out_h * step_px
        out_tr = src.transform * src.transform.scale(step_px, step_px)
        actual_res_m = px_m * step_px
        ksize = max(1, int(round(quadrat_m / actual_res_m)))

        print(
            f"  -> Tạo bản đồ {t} ({season}) [{g} | {m}] | Tính đặc trưng gốc -> "
            f"Khung mẫu {quadrat_m*100:.0f}x{quadrat_m*100:.0f} cm (lưới {actual_res_m*100:.1f} cm, kernel={ksize}x{ksize}) | "
            f"Predict: {predictor.mode}"
        )

        # 1. Tính VI và GLCM ở đúng độ phân giải gốc (0.8-1.0 cm) theo từng tile rồi tổng hợp về lưới 4 cm
        vi_grid = {name: np.full((out_h, out_w), np.nan, dtype=np.float32) for name in need_vi}
        glcm_grid = {f: np.full((out_h, out_w), np.nan, dtype=np.float32) for f in glcm_feats}
        ndvi_grid = np.full((out_h, out_w), np.nan, dtype=np.float32)

        rgb_idx = [int(b) - 1 for b in CONFIG["map_rgb_bands"]]
        rgb_grid = np.full((3, out_h, out_w), np.nan, dtype=np.float32)

        glcm_src = None
        glcm_band_list = []
        if glcm_feats:
            g_tif = ensure_glcm_tif(season, force=False)
            glcm_src = rasterio.open(g_tif)
            gdesc = list(glcm_src.descriptions)
            for f in glcm_feats:
                _, m_name, b_num = parsed[f]
                b_idx = next(i for i, d in enumerate(gdesc) if d == f"{m_name} (Band {b_num})") + 1
                glcm_band_list.append(b_idx)

        tile_px = max(step_px, (int(CONFIG["tile_size"]) // step_px) * step_px)
        n_bands = len(CONFIG["band_names"])
        scale = float(CONFIG["reflectance_scale"])
        red_idx = int(CONFIG["map_ndvi_red_band"]) - 1
        nir_idx = int(CONFIG["map_ndvi_nir_band"]) - 1

        for r0 in range(0, usable_h, tile_px):
            r1 = min(usable_h, r0 + tile_px)
            th = r1 - r0
            bh = th // step_px
            br0 = r0 // step_px
            for c0 in range(0, usable_w, tile_px):
                c1 = min(usable_w, c0 + tile_px)
                tw = c1 - c0
                bw = tw // step_px
                bc0 = c0 // step_px
                w = Window(c0, r0, tw, th)

                core = src.read(indexes=list(range(1, n_bands + 1)), window=w).astype(np.float32)
                valid = valid_mask_multi(core, cfg=CONFIG)
                if not valid.any():
                    continue

                for bi in range(n_bands):
                    core[bi][~valid] = np.nan

                for k, bidx in enumerate(rgb_idx):
                    rgb_grid[k, br0:br0 + bh, bc0:bc0 + bw] = _block_mean_2d(core[bidx], step_px)

                red = core[red_idx] / scale
                nir = core[nir_idx] / scale
                with np.errstate(divide="ignore", invalid="ignore"):
                    ndvi_tile = (nir - red) / (nir + red)
                ndvi_grid[br0:br0 + bh, bc0:bc0 + bw] = _block_mean_2d(ndvi_tile, step_px)

                if need_vi:
                    vi_tile = compute_vi(core[0], core[1], core[2], core[3], core[4], need=need_vi, cfg=CONFIG)
                    for name in need_vi:
                        arr_v = vi_tile[name].astype(np.float32)
                        arr_v[~valid] = np.nan
                        vi_grid[name][br0:br0 + bh, bc0:bc0 + bw] = _block_mean_2d(arr_v, step_px)

                if glcm_feats:
                    g_cube = glcm_src.read(glcm_band_list, window=w).astype(np.float32)
                    for idx_g, f in enumerate(glcm_feats):
                        arr_g = g_cube[idx_g]
                        arr_g[(arr_g == -9999) | (~valid)] = np.nan
                        glcm_grid[f][br0:br0 + bh, bc0:bc0 + bw] = _block_mean_2d(arr_g, step_px)

        if glcm_src is not None:
            glcm_src.close()

        # 2. Đọc Topographic từ DSM gốc bằng area-weighted average (Resampling.average)
        topo_grid = {}
        if topo_feats:
            t_tif = ensure_topo_tif(season, force=False)
            with rasterio.open(t_tif) as tsrc:
                tdesc = list(tsrc.descriptions)
                with WarpedVRT(
                    tsrc,
                    crs=src.crs,
                    transform=out_tr,
                    width=out_w,
                    height=out_h,
                    resampling=Resampling.average,
                    nodata=-9999,
                ) as vrt:
                    for f in topo_feats:
                        _, m_name, _ = parsed[f]
                        b_idx = next(i for i, d in enumerate(tdesc) if d and d.startswith(m_name + " (")) + 1
                        arr_t = vrt.read(b_idx).astype(np.float32)
                        arr_t[arr_t == -9999] = np.nan
                        topo_grid[f] = arr_t

        # 3. Trung bình trượt theo khung mẫu 40x40 cm trên toàn bộ pixel hợp lệ (khớp 100% lúc huấn luyện)
        feat_stack = []
        for f in feats:
            src_type, m_name, _ = parsed[f]
            raw_layer = vi_grid[m_name] if src_type == "vi" else (glcm_grid[f] if src_type == "glcm" else topo_grid[f])
            agg_layer = _nan_box_mean(raw_layer, ksize=ksize, min_valid_frac=min_valid_frac)
            feat_stack.append(agg_layer)

        feat_cube = np.stack(feat_stack, axis=-1)
        # Chỉ giữ hiển thị tại vùng tán thực vật (NDVI > ngưỡng)
        veg_mask = np.isfinite(ndvi_grid) & (ndvi_grid > ndvi_thr)
        pred_mask = veg_mask & np.any(np.isfinite(feat_cube), axis=-1)

        X_valid = feat_cube[pred_mask].copy()
        for j, f in enumerate(feats):
            bad = ~np.isfinite(X_valid[:, j])
            if bad.any():
                X_valid[bad, j] = float(train_mean.get(f, 0.0))

        # 4. Dự báo bằng mô hình tốt nhất & loại bỏ giá trị âm / 0
        y_pred_raw = _predict_in_batches(predictor, X_valid, int(CONFIG["map_predict_batch"]))
        ymap_raw = np.full((out_h, out_w), np.nan, dtype=np.float32)
        ymap_raw[pred_mask] = y_pred_raw
        if CONFIG["map_drop_zero_by_target"].get(t, True):
            ymap_raw[np.isfinite(ymap_raw) & (ymap_raw <= 0.0)] = np.nan

        ymap = ymap_raw * factor
        lo = CONFIG["map_min_display"].get(t)
        lo_val = max(float(lo), 1e-6) if lo is not None else 1e-6
        ymap[np.isfinite(ymap) & (ymap < lo_val)] = np.nan
        ymap_raw[np.isnan(ymap)] = np.nan

        # Lưu cả 2 file GeoTIFF (đơn vị khung mẫu & đơn vị /m2)
        prof = src.profile.copy()
        prof.update(
            height=out_h,
            width=out_w,
            transform=out_tr,
            count=1,
            dtype="float32",
            nodata=-9999,
            compress="deflate",
        )
        with rasterio.open(out_tif, "w", **prof) as dst_raw:
            dst_raw.write(np.where(np.isfinite(ymap_raw), ymap_raw, -9999).astype(np.float32), 1)
        with rasterio.open(out_tif_m2, "w", **prof) as dst_m2:
            dst_m2.write(np.where(np.isfinite(ymap), ymap, -9999).astype(np.float32), 1)

        xmin = out_tr.c
        ymax = out_tr.f
        xmax = xmin + out_w * out_tr.a
        ymin = ymax + out_h * out_tr.e
        geographic = src.crs is not None and src.crs.is_geographic
        dx_m = 111320 * np.cos(np.deg2rad((ymin + ymax) / 2)) if geographic else 1.0

    free_gpu_memory()

    # 5. Cắt sát vùng dữ liệu & xuất ảnh JPEG 300 DPI
    # cắt khung theo toàn bộ ruộng (nền RGB), không chỉ vùng được dự báo
    mask = np.isfinite(ymap) | np.all(np.isfinite(rgb_grid), axis=0)
    H, W = mask.shape
    r = np.where(mask.any(1))[0][[0, -1]]
    c = np.where(mask.any(0))[0][[0, -1]]
    pad = max(2, int(0.02 * max(H, W)))
    r0, r1 = max(r[0] - pad, 0), min(r[1] + pad, H - 1)
    c0, c1 = max(c[0] - pad, 0), min(c[1] + pad, W - 1)
    crop = ymap[r0:r1 + 1, c0:c1 + 1]
    cx0, cx1 = xmin + c0 / W * (xmax - xmin), xmin + (c1 + 1) / W * (xmax - xmin)
    cy1, cy0 = ymax - r0 / H * (ymax - ymin), ymax - (r1 + 1) / H * (ymax - ymin)

    pct_lo, pct_hi = CONFIG.get("map_pct_by_target", {}).get(t, [2.0, 98.0])
    gamma = float(CONFIG.get("map_gamma_by_target", {}).get(t, 1.0))
    vmin = max(float(np.nanpercentile(crop, pct_lo)), 0.0)
    vmax = float(np.nanpercentile(crop, pct_hi))

    fig, ax = plt.subplots(figsize=(16, 11))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad((1, 1, 1, 0))   # ô không dự báo: trong suốt để thấy nền RGB
    ax.imshow(_rgb_stretch(rgb_grid[:, r0:r1 + 1, c0:c1 + 1]), extent=[cx0, cx1, cy0, cy1],
              interpolation="nearest", zorder=1)
    im = ax.imshow(
        np.ma.masked_invalid(crop),
        extent=[cx0, cx1, cy0, cy1],
        cmap=cmap,
        interpolation="nearest",
        norm=PowerNorm(gamma, vmin=vmin, vmax=vmax),
        zorder=2,
    )
    ax.set_title(f"{CONFIG['map_titles'].get(t, f'Predicted {t}')} ({season})", fontsize=20, weight="bold")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", location="bottom", fraction=0.045, pad=0.07, shrink=0.5, aspect=28)
    cb.set_label(f"{CONFIG['map_labels'].get(t, t)} ({CONFIG['map_units'].get(t, '')})", fontsize=15)
    ax.set_xlabel("Longitude (°)" if geographic else "Easting (m)", fontsize=17)
    ax.set_ylabel("Latitude (°)" if geographic else "Northing (m)", fontsize=17)
    fmt = "%.4f" if geographic else "%.0f"
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
    ax.grid(ls="--", lw=0.5, color="gray", alpha=0.5)
    cw, ch = cx1 - cx0, cy1 - cy0
    ax.set_xlim(cx0 - 0.05 * cw, cx1 + 0.05 * cw)
    ax.set_ylim(cy0 - 0.06 * ch, cy1 + 0.20 * ch)

    halo = [pe.withStroke(linewidth=3, foreground="white")]
    nx, y0, y1, hw = 0.05, 0.85, 0.94, 0.018
    ax.add_patch(mpatches.Polygon([(nx, y1), (nx + hw, y0), (nx, y0 + 0.35 * (y1 - y0)), (nx - hw, y0)],
                                  closed=True, transform=ax.transAxes, fc="black", ec="black", zorder=8))
    ax.text(nx, y1 + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=18, fontweight="bold", path_effects=halo)

    def frac(meters):
        p0, p1 = ax.transData.transform((0, 0)), ax.transData.transform((meters / dx_m, 0))
        return ax.transAxes.inverted().transform((p1[0] - p0[0], 0))[0] - ax.transAxes.inverted().transform((0, 0))[0]
    segs, bh, by = [0, 10, 20, 30, 40, 50], 0.015, 0.05
    bx = 0.97 - frac(50)
    for i in range(5):
        ax.add_patch(mpatches.Rectangle((bx + frac(segs[i]), by), frac(10), bh, transform=ax.transAxes,
                                        fc=["black", "white"][i % 2], ec="black", lw=1.1, zorder=7))
    for s in segs:
        ax.text(bx + frac(s), by - 0.016, str(s), transform=ax.transAxes, ha="center", va="top", fontsize=18, zorder=7, path_effects=halo)
    ax.text(bx + frac(50) / 2, by + bh + 0.02, "meters", transform=ax.transAxes, ha="center", va="bottom", fontsize=18, path_effects=halo)

    fig.savefig(out_jpg, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Đã lưu bản đồ ({time.time() - t0_map:.1f}s | gamma={gamma}, vmin={vmin:.1f}, vmax={vmax:.1f}):", out_jpg)


def step_maps():
    banner("XUẤT BẢN ĐỒ DỰ BÁO (NỀN ẢNH RGB)")
    resolved_maps = _resolve_draft_maps()
    for season in CONFIG["seasons"]:
        for i, (t, g, m) in enumerate(resolved_maps, 7):
            _render_single_map(season, i, t, g, m)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    if "--cpu" in sys.argv:
        CONFIG["use_gpu"] = False
    step_maps()
    print("\nHOÀN TẤT.")
