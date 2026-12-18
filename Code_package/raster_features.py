#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
raster_features.py - Thư viện tính Vegetation Indices (VI) & Topographic Features
==================================================================================
Tương thích 100% với tea_pipeline_main_3.py và tea_create_tiffs.py (GPU CuPy + CPU).
"""

import gc
import math
import os
import numpy as np

try:
    import cupy as cp
    _HAS_CUPY = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    cp = None
    _HAS_CUPY = False

# ============================================================================
# DANH SÁCH ĐẶC TRƯNG CHUẨN
# ============================================================================
VI_NAMES = ["RDVI", "MCARI", "OSAVI", "NDVI", "GNDVI", "EVI", "NDRE"]

GLCM_MEASURES = [
    "Mean",
    "Variance",
    "Homogeneity",
    "Contrast",
    "Dissimilarity",
    "Entropy",
    "Second Moment",
    "Correlation",
]

TOPO_MEASURES = [
    "Elevation",
    "Slope",
    "Aspect",
    "Roughness",
    "TPI",
    "TRI",
    "Profile_Curvature",
    "Plan_Curvature",
    "Total_Curvature",
    "Mean_Curvature",
    "Gaussian_Curvature",
    "Min_Curvature",
    "Max_Curvature",
]


# ============================================================================
# TIỆN ÍCH GPU & TILING
# ============================================================================
def gpu_available(cfg=None):
    if cfg is not None and not bool(cfg.get("use_gpu", True)):
        return False
    return _HAS_CUPY


def free_gpu_memory():
    gc.collect()
    if _HAS_CUPY and cp is not None:
        try:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass


def tile_windows(width, height, tile_size):
    from rasterio.windows import Window
    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            yield Window(
                col, row,
                min(tile_size, width - col),
                min(tile_size, height - row),
            )


def pixel_size_m(src):
    dx = abs(float(src.transform.a))
    dy = abs(float(src.transform.e))
    if src.crs is not None and src.crs.is_geographic:
        lat_mid = 0.5 * (src.bounds.bottom + src.bounds.top)
        dx_m = dx * 111320.0 * math.cos(math.radians(lat_mid))
        dy_m = dy * 111320.0
        return dx_m, dy_m
    return dx, dy


def valid_mask_multi(arr, cfg=None):
    n_bands = len(cfg["band_names"]) if cfg and "band_names" in cfg else 5
    fill_vals = cfg["fill_values"] if cfg and "fill_values" in cfg else [0, 65535]
    sub = arr[:n_bands]
    finite = np.isfinite(sub).all(axis=0)
    filled = np.isin(sub, fill_vals).all(axis=0)
    return finite & ~filled


# ============================================================================
# TÍNH 7 CHỈ SỐ THỰC VẬT (VEGETATION INDICES)
# ============================================================================
def compute_vi(blue, green, red, rededge, nir, need=None, cfg=None):
    scale = float(cfg.get("reflectance_scale", 1.0)) if cfg else 1.0
    need_set = set(need) if need is not None else set(VI_NAMES)
    use_gpu = gpu_available(cfg)

    xp = cp if use_gpu else np
    b = xp.asarray(blue, dtype=xp.float32) / scale
    g = xp.asarray(green, dtype=xp.float32) / scale
    r = xp.asarray(red, dtype=xp.float32) / scale
    re = xp.asarray(rededge, dtype=xp.float32) / scale
    n = xp.asarray(nir, dtype=xp.float32) / scale

    eps = xp.float32(1e-8)
    out = {}

    if "NDVI" in need_set:
        out["NDVI"] = (n - r) / (n + r + eps)
    if "GNDVI" in need_set:
        out["GNDVI"] = (n - g) / (n + g + eps)
    if "NDRE" in need_set:
        out["NDRE"] = (n - re) / (n + re + eps)
    if "RDVI" in need_set:
        diff = n - r
        summ = xp.maximum(n + r, eps)
        out["RDVI"] = diff / xp.sqrt(summ)
    if "OSAVI" in need_set:
        out["OSAVI"] = 1.16 * (n - r) / (n + r + xp.float32(0.16))
    if "MCARI" in need_set:
        ratio = r / (xp.abs(g) + eps)
        out["MCARI"] = ((rededge - red) - 0.2 * (rededge - green)) * (rededge / np.maximum(red, 1e-6))
    if "EVI" in need_set:
        denom = n + xp.float32(6.0) * r - xp.float32(7.5) * b + xp.float32(1.0)
        out["EVI"] = xp.float32(2.5) * (n - r) / (denom + eps)

    if use_gpu:
        return {k: cp.asnumpy(v).astype(np.float32) for k, v in out.items()}
    return {k: v.astype(np.float32) for k, v in out.items()}


# ============================================================================
# TÍNH 13 ĐẶC TRƯNG ĐỊA HÌNH TỪ DSM (TOPOGRAPHIC FEATURES)
# ============================================================================
def topographic_features(dsm, dx, dy, kernel=7):
    from scipy.ndimage import uniform_filter, maximum_filter, minimum_filter

    z = np.asarray(dsm, dtype=np.float32)
    valid = np.isfinite(z)
    z_fill = np.where(valid, z, np.nanmedian(z) if valid.any() else 0.0)

    dz_dy, dz_dx = np.gradient(z_fill, dy, dx)
    d2z_dy2, d2z_dxy = np.gradient(dz_dy, dy, dx)
    _, d2z_dx2 = np.gradient(dz_dx, dx, dy)

    p = dz_dx * dz_dx + dz_dy * dz_dy
    q = p + 1.0
    sqrt_p = np.sqrt(p)
    sqrt_q = np.sqrt(q)

    slope = np.degrees(np.arctan(sqrt_p))
    aspect = (np.degrees(np.arctan2(-dz_dx, dz_dy)) + 360.0) % 360.0

    k = int(kernel) if int(kernel) % 2 == 1 else int(kernel) + 1
    mean_local = uniform_filter(z_fill, size=k, mode="nearest")
    tpi = z_fill - mean_local
    roughness = maximum_filter(z_fill, size=k, mode="nearest") - minimum_filter(z_fill, size=k, mode="nearest")

    diff_sq = np.zeros_like(z_fill, dtype=np.float32)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            if oy == 0 and ox == 0:
                continue
            shifted = np.roll(np.roll(z_fill, oy, axis=0), ox, axis=1)
            diff_sq += (z_fill - shifted) ** 2
    tri = np.sqrt(diff_sq / 8.0)

    p_safe = np.where(p > 1e-12, p, 1e-12)
    prof_curv = -(d2z_dx2 * dz_dx**2 + 2.0 * d2z_dxy * dz_dx * dz_dy + d2z_dy2 * dz_dy**2) / (p_safe * (q ** 1.5))
    plan_curv = -(d2z_dx2 * dz_dy**2 - 2.0 * d2z_dxy * dz_dx * dz_dy + d2z_dy2 * dz_dx**2) / (p_safe * sqrt_q)
    total_curv = d2z_dx2**2 + 2.0 * d2z_dxy**2 + d2z_dy2**2

    mean_curv = -((1.0 + dz_dy**2) * d2z_dx2 - 2.0 * dz_dx * dz_dy * d2z_dxy + (1.0 + dz_dx**2) * d2z_dy2) / (2.0 * (q ** 1.5))
    gauss_curv = (d2z_dx2 * d2z_dy2 - d2z_dxy**2) / (q ** 2)
    disc = np.maximum(mean_curv**2 - gauss_curv, 0.0)
    max_curv = mean_curv + np.sqrt(disc)
    min_curv = mean_curv - np.sqrt(disc)

    feats = {
        "Elevation": z,
        "Slope": slope,
        "Aspect": aspect,
        "Roughness": roughness,
        "TPI": tpi,
        "TRI": tri,
        "Profile_Curvature": prof_curv,
        "Plan_Curvature": plan_curv,
        "Total_Curvature": total_curv,
        "Mean_Curvature": mean_curv,
        "Gaussian_Curvature": gauss_curv,
        "Min_Curvature": min_curv,
        "Max_Curvature": max_curv,
    }
    for name in feats:
        arr = feats[name].astype(np.float32)
        arr[~valid] = np.nan
        feats[name] = arr
    return feats


def write_topo_raster(dsm_tif, output_tif, cfg=None):
    import rasterio
    kernel = int(cfg.get("topo_kernel", 7)) if cfg else 7
    os.makedirs(os.path.dirname(output_tif), exist_ok=True)
    with rasterio.open(dsm_tif) as src:
        dsm = src.read(1).astype(np.float32)
        if src.nodata is not None:
            dsm[dsm == src.nodata] = np.nan
        dx, dy = pixel_size_m(src)
        feats = topographic_features(dsm, dx, dy, kernel=kernel)

        prof = src.profile.copy()
        prof.update(
            driver="GTiff",
            count=len(TOPO_MEASURES),
            dtype="float32",
            nodata=-9999.0,
            compress="deflate",
            tiled=True,
            blockxsize=256,
            blockysize=256,
            BIGTIFF="IF_SAFER",
        )
        with rasterio.open(output_tif, "w", **prof) as dst:
            for idx, m in enumerate(TOPO_MEASURES, 1):
                dst.set_band_description(idx, f"{m} (Band 1)")
                band_data = np.where(np.isfinite(feats[m]), feats[m], -9999.0).astype(np.float32)
                dst.write(band_data, idx)


def write_glcm_raster(multi_tif, output_tif, only=None, cfg=None):
    raise FileNotFoundError(
        f"Không tìm thấy file GLCM precomputed tại '{output_tif}'. "
        "Hãy chạy tea_create_tiffs.py trước để tạo file này."
    )