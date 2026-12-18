#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
tea_pipeline_main_3.py - Quy trình dự báo Mass/Count chè Tam Nông (4 mô hình: PLSR, GPR, RFR, KRR)
==================================================================================================
Sử dụng precomputed GLCM & Topographic GeoTIFF + Repeated Stratified 10-Fold CV (10 repeats, Median) + GPU (CuPy).
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import math
import re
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

# ============================================================================
# 0. CẤU HÌNH DUY NHẤT (4 MÔ HÌNH + 10-FOLD x 10 REPEATS MEDIAN)
# ============================================================================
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
    map_units={"Mass": "g m⁻²", "Count": "tea buds m⁻²"},
    map_labels={"Mass": "Fresh tea mass", "Count": "Number of tea buds"},
    map_titles={"Mass": "Predicted fresh tea mass (g m⁻²)", "Count": "Predicted number of tea buds (tea buds m⁻²)"},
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


# ============================================================================
# 1. TIỆN ÍCH VECTOR & ZONAL STATISTICS
# ============================================================================
def _import_geo():
    global rasterio, gpd, Window, geometry_mask, from_bounds, rio_transform
    import rasterio
    import geopandas as gpd
    from rasterio.windows import Window, from_bounds
    from rasterio.windows import transform as rio_transform
    from rasterio.features import geometry_mask


def iter_polygons(src, gdf, halo=0, fill=0):
    idc = CONFIG["id_col"]
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            yield row[idc], None, None
            continue
        w = from_bounds(*geom.bounds, transform=src.transform)
        c0 = int(math.floor(w.col_off)) - halo
        r0 = int(math.floor(w.row_off)) - halo
        c1 = int(math.ceil(w.col_off + w.width)) + halo
        r1 = int(math.ceil(w.row_off + w.height)) + halo
        win = Window(c0, r0, max(c1 - c0, 1), max(r1 - r0, 1))
        arr = src.read(window=win, boundless=True, fill_value=fill).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        tr = rio_transform(win, src.transform)
        pm = geometry_mask([geom], out_shape=arr.shape[1:], transform=tr, invert=True)
        yield row[idc], arr, pm


def zonal_mean(values):
    v = values[np.isfinite(values)]
    return float(v.mean()) if v.size > 0 else np.nan


def read_shapefile(path, ref_crs):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(ref_crs)
    elif gdf.crs != ref_crs:
        gdf = gdf.to_crs(ref_crs)
    if CONFIG["id_col"] not in gdf.columns:
        if "name" in gdf.columns:
            gdf = gdf.rename(columns={"name": CONFIG["id_col"]})
        else:
            raise ValueError(f"Shapefile {path} thiếu cột '{CONFIG['id_col']}'.")
    bad = gdf.geometry.isna() | gdf.geometry.is_empty
    if bad.any():
        print(f"  [CẢNH BÁO] {path}: bỏ {int(bad.sum())} dòng không có polygon: "
              f"{gdf.loc[bad, CONFIG['id_col']].tolist()}")
        gdf = gdf[~bad].copy()
    return gdf


# ============================================================================
# 2. BƯỚC 0 & BƯỚC 1: KIỂM TRA RASTER GLCM/TOPO & ZONAL STATISTICS
# ============================================================================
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


def step_glcm():
    banner("BƯỚC 0: KIỂM TRA / TẠO RASTER GLCM GEOTIFF")
    for s in CONFIG["seasons"]:
        ensure_glcm_tif(s, force=False)


def _extract_season(season):
    _import_geo()
    scfg = CONFIG["seasons"][season]
    idc = CONFIG["id_col"]

    banner(f"TRÍCH XUẤT & ZONAL MÙA {season}")

    with rasterio.open(scfg["multi_tif"]) as src:
        gdf_m = read_shapefile(scfg["shp_multi"], src.crs)
        vi_rows = []
        for name, arr, pm in iter_polygons(src, gdf_m):
            vrec = {idc: name}
            if arr is not None:
                ok = pm & valid_mask_multi(arr, cfg=CONFIG)
                vi = compute_vi(*[arr[i] for i in range(5)], cfg=CONFIG)
                for k, v in vi.items():
                    vrec[k] = zonal_mean(v[ok])
            vi_rows.append(vrec)
    df_vi = pd.DataFrame(vi_rows)

    g_tif = ensure_glcm_tif(season, force=False)
    with rasterio.open(g_tif) as gsrc:
        gdf_m = read_shapefile(scfg["shp_multi"], gsrc.crs)
        band_descs = list(gsrc.descriptions)
        tf_rows = []
        for name, arr, pm in iter_polygons(gsrc, gdf_m, halo=0, fill=np.nan):
            rec = {idc: name}
            if arr is not None:
                for bi, desc in enumerate(band_descs):
                    col_name = f"{desc}_mean" if desc else f"GLCM_Band_{bi+1}_mean"
                    rec[col_name] = zonal_mean(arr[bi][pm])
            tf_rows.append(rec)
    df_tf = pd.DataFrame(tf_rows)
    df_tf = df_tf.loc[:, ~df_tf.columns.str.contains(CONFIG["drop_band_pattern"], case=False, regex=True)]
    print(f"  [{season}] Đã zonal {len(df_tf)} ô mẫu từ {os.path.basename(g_tif)}")

    t_tif = ensure_topo_tif(season, force=False)
    with rasterio.open(t_tif) as tsrc:
        gdf_d = read_shapefile(scfg["shp_dsm"], tsrc.crs)
        tdescs = list(tsrc.descriptions)
        topo_rows = []
        for name, arr, pm in iter_polygons(tsrc, gdf_d, halo=0, fill=np.nan):
            rec = {idc: name}
            if arr is not None:
                for bi, desc in enumerate(tdescs):
                    measure_name = desc.split(" (Band")[0] if desc else f"Topo_{bi+1}"
                    rec[f"{measure_name} (Band 1)_mean"] = zonal_mean(arr[bi][pm])
            topo_rows.append(rec)
    df_topo = pd.DataFrame(topo_rows)
    print(f"  [{season}] Đã zonal {len(df_topo)} ô mẫu từ {os.path.basename(t_tif)}")

    field = pd.read_excel(scfg["field_data"], sheet_name=scfg.get("field_sheet", 0))
    field.columns = [str(c).strip() for c in field.columns]
    if "name" in field.columns and idc not in field.columns:
        field = field.rename(columns={"name": idc})

    col_alias = {
        "weight_mean": "Mass",
        "mass": "Mass",
        "số búp": "Count",
        "so bup": "Count",
        "count": "Count",
        "height_mean": "Height",
        "height": "Height",
        "chl non": "Chlorophyll",
        "chlorophyll": "Chlorophyll",
    }
    rename_map = {}
    for col in field.columns:
        key = col.lower()
        if key in col_alias and col_alias[key] not in field.columns:
            rename_map[col] = col_alias[key]
    if rename_map:
        field = field.rename(columns=rename_map)

    missing = [t for t in CONFIG["targets"] if t not in field.columns]
    if missing:
        raise KeyError(
            f"[Mùa {season}] File '{scfg['field_data']}' thiếu cột {missing}. "
            f"Các cột hiện có: {list(field.columns)}"
        )

    cleaned = []
    for d in (df_vi, df_tf, df_topo, field):
        d = d.drop(columns=["Id"], errors="ignore").copy()
        d[idc] = d[idc].astype(str).str.strip()
        cleaned.append(d)
    df_vi, df_tf, df_topo, field = cleaned

    merged = (df_vi
              .merge(field, on=idc, how="inner")
              .merge(df_tf, on=idc, how="inner")
              .merge(df_topo, on=idc, how="inner"))
    merged = merged.dropna(subset=CONFIG["targets"]).copy()
    merged["Season"] = str(season)
    merged[idc] = f"{season}_" + merged[idc]
    print(f"  -> Mùa {season}: {len(merged)} ô mẫu")
    return merged


def step_extract():
    banner("BƯỚC 1: TRÍCH XUẤT & GỘP DỮ LIỆU TẤT CẢ CÁC MÙA (TỪ RASTER GLCM & TOPO)")
    frames = [_extract_season(s) for s in CONFIG["seasons"]]
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined.to_excel(P("merged_dataset.xlsx"), index=False)
    print(f"\nĐã gộp tổng cộng {len(combined)} ô mẫu -> {P('merged_dataset.xlsx')}")


def load_dataset():
    path = P("merged_dataset.xlsx")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Chưa có {path}. Hãy chạy bước 'extract' trước.")
    df = pd.read_excel(path)
    if df.isnull().sum().sum() > 0:
        df = df.fillna(df.mean(numeric_only=True))
    return df


def feature_groups(df):
    mean_cols = [c for c in df.columns if str(c).endswith("_mean")]
    tex = list(dict.fromkeys(c for c in mean_cols if c.split(" (Band")[0] in GLCM_MEASURES))
    topo = list(dict.fromkeys(c for c in mean_cols if c.split(" (Band")[0] in TOPO_MEASURES))
    return {
        "VI": VI_NAMES,
        "VI + Texture": VI_NAMES + tex,
        "VI + Texture + Topographic": VI_NAMES + tex + topo,
    }


# ============================================================================
# 3. BƯỚC 2: TƯƠNG QUAN PEARSON
# ============================================================================
def step_corr():
    banner("BƯỚC 2: PHÂN TÍCH TƯƠNG QUAN PEARSON")
    df = load_dataset()
    tg = [t for t in CONFIG["all_targets"] if t in df.columns]
    mean_cols = [c for c in df.columns if str(c).endswith("_mean")]
    tex_cols = [c for c in mean_cols if c.split(" (Band")[0] in GLCM_MEASURES]
    topo_cols = [c for c in mean_cols if c.split(" (Band")[0] in TOPO_MEASURES]

    for xlsx, cols in [
        ("VI_Correlation_Results.xlsx", VI_NAMES),
        ("TF_Correlation_Results.xlsx", tex_cols),
        ("Topographic_Correlation_Results.xlsx", topo_cols),
    ]:
        with pd.ExcelWriter(P(xlsx)) as w:
            for t in tg:
                rk = pd.DataFrame([{"Feature": c, "Correlation": r, "AbsCorrelation": abs(r)}
                                   for c in cols for r in [df[c].corr(df[t])]])
                rk.sort_values("AbsCorrelation", ascending=False).to_excel(w, sheet_name=t[:31], index=False)
        print("Đã lưu:", P(xlsx))


# ============================================================================
# 4. BƯỚC 3: REPEATED STRATIFIED 10-FOLD CV (10 REPEATS, MEDIAN) - 4 MÔ HÌNH
# ============================================================================
def _alpha_grid(Xs, yc, n_alphas):
    amax = max(float(np.max(np.abs(Xs.T @ yc))) / Xs.shape[0], 1e-12)
    return np.logspace(np.log10(amax), np.log10(amax * CONFIG["lasso_eps"]), int(n_alphas))


def lasso_cv_fit(X, y, n_alphas, cv):
    from sklearn.linear_model import LassoCV
    from sklearn.preprocessing import StandardScaler
    X, y = np.asarray(X, float), np.asarray(y, float)
    Xs = StandardScaler().fit_transform(X)
    sd = float(y.std())
    yc = (y - y.mean()) / (sd if sd > 0 else 1.0)
    grid = _alpha_grid(Xs, yc, n_alphas)
    return LassoCV(alphas=grid, cv=cv, max_iter=CONFIG["lasso_max_iter"]).fit(Xs, yc)


def fallback_idx(X, y):
    r = [abs(np.corrcoef(X[:, j], y)[0, 1]) if X[:, j].std() > 0 else 0.0 for j in range(X.shape[1])]
    return int(np.nanargmax(np.nan_to_num(r)))


def build_estimator(name, n_pls=2, params=None):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rs = CONFIG["random_state"]
    params = params or {}

    if name == "PLSR":
        return make_pipeline(StandardScaler(), PLSRegression(n_components=n_pls))
    if name == "GPR":
        k = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-3, 1e3)) + WhiteKernel(1.0, (1e-5, 1e3))
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(
            kernel=k, normalize_y=True, n_restarts_optimizer=CONFIG["gpr_restarts"], random_state=rs))
    if name == "RFR":
        return make_pipeline(StandardScaler(), RandomForestRegressor(
            n_estimators=params.get("n_estimators", CONFIG["rfr_trees"]),
            max_depth=params.get("max_depth", None),
            random_state=rs, n_jobs=1))
    if name == "KRR":
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), KernelRidge(
                kernel="rbf", alpha=params.get("alpha", 1.0), gamma=params.get("gamma", 0.1))),
            transformer=StandardScaler())
    raise ValueError(f"Mô hình không hợp lệ: {name}")


def fit_inner_best(name, Xtr, ytr, inner_cv):
    from sklearn.model_selection import GridSearchCV, cross_val_predict

    if name == "PLSR":
        best, bn = np.inf, 1
        for n in range(1, min(CONFIG["max_pls_components"], Xtr.shape[1], len(ytr) - 2) + 1):
            p = np.asarray(cross_val_predict(build_estimator("PLSR", n), Xtr, ytr, cv=inner_cv)).ravel()
            r = float(np.sqrt(np.mean((ytr - p) ** 2)))
            if r < best:
                best, bn = r, n
        est = build_estimator("PLSR", bn).fit(Xtr, ytr)
        return est, {"n_components": bn}

    if name == "KRR":
        grid = GridSearchCV(
            build_estimator("KRR"),
            {"regressor__kernelridge__alpha": [0.01, 0.1, 1, 10, 100],
             "regressor__kernelridge__gamma": [0.001, 0.01, 0.1, 1]},
            cv=inner_cv, scoring="neg_mean_squared_error", n_jobs=1
        ).fit(Xtr, ytr)
        info = {"alpha": grid.best_params_["regressor__kernelridge__alpha"],
                "gamma": grid.best_params_["regressor__kernelridge__gamma"]}
        return grid.best_estimator_, info

    est = build_estimator(name).fit(Xtr, ytr)
    return est, {}


def metrics(y, p):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return r2_score(y, p), float(np.sqrt(mean_squared_error(y, p))), mean_absolute_error(y, p)


def _iqr(arr):
    arr = np.asarray(arr, dtype=float)
    return float(np.nanpercentile(arr, 75) - np.nanpercentile(arr, 25))


def _run_fold(X, y, tr, te, n_alphas, inner_cv):
    """Xử lý 1 fold ngoài: LASSO chọn biến rồi train các mô hình (chạy trong tiến trình con)."""
    warnings.filterwarnings("ignore")
    lasso_in = lasso_cv_fit(X[tr], y[tr], n_alphas, cv=inner_cv)
    idx = np.flatnonzero(np.abs(lasso_in.coef_) > CONFIG["lasso_threshold"])
    if idx.size == 0:
        idx = np.array([fallback_idx(X[tr], y[tr])])
    preds = {}
    for m in CONFIG["models"]:
        est_in, _ = fit_inner_best(m, X[tr][:, idx], y[tr], inner_cv)
        preds[m] = np.asarray(est_in.predict(X[te][:, idx])).ravel()
    return len(idx), preds


def step_train():
    import joblib
    from joblib import Parallel, delayed
    from sklearn.model_selection import KFold, RepeatedStratifiedKFold
    df = load_dataset()
    seasons_arr = df["Season"].astype(str).values
    k_outer = min(int(CONFIG["k_folds"]), len(df))
    k_repeats = int(CONFIG.get("k_repeats", 10))
    total_splits = k_outer * k_repeats

    banner(
        f"BƯỚC 3: REPEATED STRATIFIED {k_outer}-FOLD CV ({k_repeats} REPEATS = {total_splits} FOLDS) "
        f"- LẤY MEDIAN ({len(df)} MẪU)"
    )

    groups = feature_groups(df)
    rs, n, thr = CONFIG["random_state"], len(df), CONFIG["lasso_threshold"]
    rskf = RepeatedStratifiedKFold(n_splits=k_outer, n_repeats=k_repeats, random_state=rs)
    outer_splits = list(rskf.split(df, seasons_arr))
    inner_cv = KFold(int(CONFIG["inner_folds"]), shuffle=True, random_state=rs)

    perf_rows, rep_rows, lasso_rows, oof_rows = [], [], [], []

    for t in CONFIG["targets"]:
        y = df[t].astype(float).values
        for g, feats in groups.items():
            t0_grp = time.time()
            X = df[feats].astype(float).values
            n_alphas = CONFIG["lasso_n_alphas_override"].get(f"{t}|{g}", CONFIG["lasso_n_alphas"])

            preds_rep = {m: np.full((k_repeats, n), np.nan, dtype=float) for m in CONFIG["models"]}
            nsel_folds = []

            fold_results = Parallel(n_jobs=CONFIG["n_jobs"], verbose=5)(
                delayed(_run_fold)(X, y, tr, te, n_alphas, inner_cv) for tr, te in outer_splits
            )
            for split_idx, ((tr, te), (nsel, preds)) in enumerate(zip(outer_splits, fold_results)):
                rep_idx = split_idx // k_outer
                nsel_folds.append(nsel)
                for m in CONFIG["models"]:
                    preds_rep[m][rep_idx, te] = preds[m]

            lasso_full = lasso_cv_fit(X, y, n_alphas, cv=inner_cv)
            sel_idx = np.flatnonzero(np.abs(lasso_full.coef_) > thr)
            if sel_idx.size == 0:
                sel_idx = np.array([fallback_idx(X, y)])
            sel_names = [feats[i] for i in sel_idx]

            lasso_rows.append({
                "Targets": t,
                "Feature Group": g,
                "Initial Features": len(feats),
                "Median Nested Features": round(float(np.median(nsel_folds)), 1),
                "Nested Features Range": f"{int(np.min(nsel_folds))}-{int(np.max(nsel_folds))}",
                "Selected Features": len(sel_names),
                "Selection Ratio": round(100 * len(sel_names) / len(feats), 2),
                "Optimal LASSO Alpha": round(float(lasso_full.alpha_), 4),
                "Selected Feature List": ", ".join(sel_names),
            })

            print(
                f"\n--- {t} | {g} (LASSO chọn {len(sel_names)}/{len(feats)} biến | "
                f"Median nested: {np.median(nsel_folds):.1f} | {time.time() - t0_grp:.1f}s) ---"
            )
            for m in CONFIG["models"]:
                oof_median_pred = np.nanmedian(preds_rep[m], axis=0)
                r2_oof_med, rmse_oof_med, mae_oof_med = metrics(y, oof_median_pred)

                rep_r2, rep_rmse, rep_mae = [], [], []
                for r_i in range(k_repeats):
                    r2_i, rmse_i, mae_i = metrics(y, preds_rep[m][r_i])
                    rep_r2.append(r2_i)
                    rep_rmse.append(rmse_i)
                    rep_mae.append(mae_i)
                    rep_rows.append({
                        "Target": t,
                        "Feature_Group": g,
                        "Model": m,
                        "Repeat": r_i + 1,
                        "R2": round(float(r2_i), 4),
                        "RMSE": round(float(rmse_i), 4),
                        "MAE": round(float(mae_i), 4),
                    })

                med_r2 = float(np.median(rep_r2))
                med_rmse = float(np.median(rep_rmse))
                med_mae = float(np.median(rep_mae))

                est_full, info = fit_inner_best(m, X[:, sel_idx], y, inner_cv)
                pkg = {
                    "model": est_full,
                    "features": sel_names,
                    "target": t,
                    "group": g,
                    "model_name": m,
                    "train_mean": {fn: float(v) for fn, v in zip(sel_names, np.nanmean(X[:, sel_idx], axis=0))},
                    **info,
                }
                joblib.dump(pkg, os.path.join(results_dir(), f"final_model_{t.lower()}_{slug(g)}_{m}.joblib"))

                perf_rows.append({
                    "Target": t,
                    "Feature_Group": g,
                    "Model": m,
                    "Samples": n,
                    "Repeats": k_repeats,
                    "Median_Nested_Features": round(float(np.median(nsel_folds)), 1),
                    "Final_Selected_Features": len(sel_names),
                    "R2": round(med_r2, 4),
                    "R2_IQR": round(_iqr(rep_r2), 4),
                    "R2_Mean": round(float(np.mean(rep_r2)), 4),
                    "R2_SD": round(float(np.std(rep_r2, ddof=1)), 4),
                    "R2_Min": round(float(np.min(rep_r2)), 4),
                    "R2_Max": round(float(np.max(rep_r2)), 4),
                    "RMSE": round(med_rmse, 4),
                    "RMSE_IQR": round(_iqr(rep_rmse), 4),
                    "RMSE_Mean": round(float(np.mean(rep_rmse)), 4),
                    "RMSE_SD": round(float(np.std(rep_rmse, ddof=1)), 4),
                    "MAE": round(med_mae, 4),
                    "MAE_IQR": round(_iqr(rep_mae), 4),
                    "MAE_Mean": round(float(np.mean(rep_mae)), 4),
                    "MAE_SD": round(float(np.std(rep_mae, ddof=1)), 4),
                    "OOF_MedianPred_R2": round(r2_oof_med, 4),
                    "OOF_MedianPred_RMSE": round(rmse_oof_med, 4),
                    "OOF_MedianPred_MAE": round(mae_oof_med, 4),
                    "Params": str(info),
                })

                for i_row in range(n):
                    sample_preds = preds_rep[m][:, i_row]
                    rec_pred = {
                        "Sample_ID": df[CONFIG["id_col"]].iloc[i_row],
                        "Season": seasons_arr[i_row],
                        "Target": t,
                        "Feature_Group": g,
                        "Model": m,
                        "Observed": y[i_row],
                        "Predicted_Median": oof_median_pred[i_row],
                        "Predicted_IQR": _iqr(sample_preds),
                        "Predicted_Mean": float(np.nanmean(sample_preds)),
                        "Predicted_SD": float(np.nanstd(sample_preds, ddof=1)),
                    }
                    for r_i in range(k_repeats):
                        rec_pred[f"Pred_Rep_{r_i + 1}"] = float(sample_preds[r_i])
                    oof_rows.append(rec_pred)

                print(
                    f"  {m:4s}: Median R2={med_r2:.4f} (IQR={_iqr(rep_r2):.4f}) | "
                    f"Median RMSE={med_rmse:.4f} | Median MAE={med_mae:.4f} "
                    f"(OOF-Med R2={r2_oof_med:.4f}) {info}"
                )

    perf_df = pd.DataFrame(perf_rows)
    rep_df = pd.DataFrame(rep_rows)
    lasso_df = pd.DataFrame(lasso_rows)
    oof_df = pd.DataFrame(oof_rows)

    out_path = os.path.join(results_dir(), "Model_Results.xlsx")
    with pd.ExcelWriter(out_path) as w:
        perf_df.to_excel(w, sheet_name="Performance", index=False)
        rep_df.to_excel(w, sheet_name="Repeat_Metrics", index=False)
        lasso_df.to_excel(w, sheet_name="LASSO_Summary", index=False)
        oof_df.to_excel(w, sheet_name="Predictions", index=False)
    print("\nĐã lưu đầy đủ 4 sheet kết quả Repeated 10-Fold (10 repeats, Median):", out_path)


# ============================================================================
# 5. BƯỚC 4 & 5: XUẤT BẢNG BÁO CÁO (TABLE 3/4) & BIỂU ĐỒ (FIGURE 4)
# ============================================================================
GROUP_LABEL = {
    "VI": "VI",
    "VI + Texture": "VI + texture features",
    "VI + Texture + Topographic": "VI + texture features + topographic",
}
MODEL_LABEL = {
    "PLSR": "Partial Least Squares Regression (PLSR)",
    "GPR": "Gaussian Process Regression (GPR)",
    "RFR": "Random Forest Regressor (RFR)",
    "KRR": "Kernel Ridge Regression (KRR)",
}


def step_tables():
    banner("BƯỚC 4: XUẤT TABLE 3 & TABLE 4 (10 REPEATS MEDIAN & IQR)")
    res_path = os.path.join(results_dir(), "Model_Results.xlsx")
    res = pd.read_excel(res_path, sheet_name="Performance")
    lasso_df = pd.read_excel(res_path, sheet_name="LASSO_Summary")
    f = CONFIG["map_unit_factor"]
    spec = {
        "Mass": ("Table 3: Performance of Yield machine learning estimation models", "RMSE (g/m²)"),
        "Count": ("Table 4: Performance of Tea count machine learning estimation models", "RMSE (tea buds/m²)"),
    }
    path = P("Draft_Tables.xlsx")
    with pd.ExcelWriter(path) as w:
        lasso_df.to_excel(w, sheet_name="Table_LASSO", index=False)
        for t, (title, rcol) in spec.items():
            rows = []
            for m in CONFIG["models"]:
                first = True
                for g in ["VI", "VI + Texture", "VI + Texture + Topographic"]:
                    r = res[(res.Target == t) & (res.Model == m) & (res.Feature_Group == g)]
                    if r.empty:
                        continue
                    row_dict = {
                        "Model": MODEL_LABEL.get(m, m) if first else "",
                        "Features Type": GROUP_LABEL[g],
                        "Median R²": round(float(r.R2.iloc[0]), 4),
                        f"Median {rcol}": round(float(r.RMSE.iloc[0]) * f, 2),
                    }
                    if "R2_IQR" in r.columns:
                        row_dict["R² (IQR)"] = round(float(r.R2_IQR.iloc[0]), 4)
                    if "RMSE_IQR" in r.columns:
                        row_dict[f"{rcol} (IQR)"] = round(float(r.RMSE_IQR.iloc[0]) * f, 2)
                    rows.append(row_dict)
                    first = False
            tab = pd.DataFrame(rows)
            tab.to_excel(w, sheet_name=("Table 3 Yield" if t == "Mass" else "Table 4 Count"), index=False)
            print("\n" + title + "\n" + tab.to_string(index=False))
    print("\nĐã lưu:", path)


def step_fig4():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    banner("BƯỚC 5: VẼ FIGURE 4")
    fm = load_dataset()
    order = ["RDVI", "MCARI", "OSAVI", "NDVI", "GNDVI", "EVI", "NDRE"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax, t, lab in zip(axes, ["Mass", "Count"], ["(a)", "(b)"]):
        r = fm[order + [t]].corr()[[t]].loc[order]
        sns.heatmap(r, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax, cbar=ax is axes[1],
                    annot_kws={"fontsize": 12})
        ax.set_title(f"{lab} {t} (n={len(fm)})", fontsize=14)
    fig.suptitle("Pearson correlation: vegetation indices vs field-measured variables", fontsize=14)
    fig.tight_layout()
    out = os.path.join(results_dir(), "Figure_4_VI_Correlation.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Đã lưu:", out)


# ============================================================================
# 6. BƯỚC 6: DỰ BÁO VÀ VẼ BẢN ĐỒ KHÔNG GIAN (ĐỒNG BỘ THANG ĐO KHUNG MẪU 40x40 CM)
# ============================================================================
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


def _render_single_map(season, fig_num, t, g, m):
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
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
    mask = np.isfinite(ymap)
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
    cmap.set_bad("white")
    im = ax.imshow(
        np.ma.masked_invalid(crop),
        extent=[cx0, cx1, cy0, cy1],
        cmap=cmap,
        interpolation="nearest",
        norm=PowerNorm(gamma, vmin=vmin, vmax=vmax),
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

    nx, y0, y1, hw = 0.05, 0.85, 0.94, 0.018
    ax.add_patch(mpatches.Polygon([(nx, y1), (nx + hw, y0), (nx, y0 + 0.35 * (y1 - y0)), (nx - hw, y0)],
                                  closed=True, transform=ax.transAxes, fc="black", ec="black", zorder=8))
    ax.text(nx, y1 + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=18, fontweight="bold")

    def frac(meters):
        p0, p1 = ax.transData.transform((0, 0)), ax.transData.transform((meters / dx_m, 0))
        return ax.transAxes.inverted().transform((p1[0] - p0[0], 0))[0] - ax.transAxes.inverted().transform((0, 0))[0]
    segs, bh, by = [0, 10, 20, 30, 40, 50], 0.015, 0.05
    bx = 0.97 - frac(50)
    for i in range(5):
        ax.add_patch(mpatches.Rectangle((bx + frac(segs[i]), by), frac(10), bh, transform=ax.transAxes,
                                        fc=["black", "white"][i % 2], ec="black", lw=1.1, zorder=7))
    for s in segs:
        ax.text(bx + frac(s), by - 0.016, str(s), transform=ax.transAxes, ha="center", va="top", fontsize=18, zorder=7)
    ax.text(bx + frac(50) / 2, by + bh + 0.02, "meters", transform=ax.transAxes, ha="center", va="bottom", fontsize=18)

    fig.savefig(out_jpg, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Đã lưu bản đồ ({time.time() - t0_map:.1f}s | gamma={gamma}, vmin={vmin:.1f}, vmax={vmax:.1f}):", out_jpg)


def step_maps():
    banner("BƯỚC 6: XUẤT BẢN ĐỒ DỰ BÁO CHO CẢ 2 MÙA (4 MÔ HÌNH + GPU)")
    resolved_maps = _resolve_draft_maps()
    for season in CONFIG["seasons"]:
        for i, (t, g, m) in enumerate(resolved_maps, 7):
            _render_single_map(season, i, t, g, m)


# ============================================================================
# CHẠY (TỰ ĐỘNG KIỂM TRA ĐỦ 10 REPEATS MỚI BỎ QUA)
# ============================================================================
def _is_train_valid_10_repeats(res_path):
    if not (os.path.exists(res_path) and os.path.getsize(res_path) > 0):
        return False
    try:
        xl = pd.ExcelFile(res_path)
        if "Repeat_Metrics" not in xl.sheet_names:
            return False
        perf = xl.parse("Performance")
        if "Repeats" not in perf.columns:
            return False
        return bool((perf["Repeats"] == int(CONFIG["k_repeats"])).all())
    except Exception:
        return False


def _step_outputs(step_name):
    if step_name == "glcm":
        return [glcm_tif_path(s) for s in CONFIG["seasons"]]
    if step_name == "extract":
        outs = [P("merged_dataset.xlsx")]
        for s in CONFIG["seasons"]:
            outs.append(glcm_tif_path(s))
            outs.append(topo_tif_path(s))
        return outs
    if step_name == "corr":
        return [
            P("VI_Correlation_Results.xlsx"),
            P("TF_Correlation_Results.xlsx"),
            P("Topographic_Correlation_Results.xlsx"),
        ]
    if step_name == "train":
        outs = [os.path.join(results_dir(), "Model_Results.xlsx")]
        for t in CONFIG["targets"]:
            for g in ["VI", "VI + Texture", "VI + Texture + Topographic"]:
                for m in CONFIG["models"]:
                    outs.append(os.path.join(results_dir(), f"final_model_{t.lower()}_{slug(g)}_{m}.joblib"))
        return outs
    if step_name == "tables":
        return [P("Draft_Tables.xlsx")]
    if step_name == "fig4":
        return [os.path.join(results_dir(), "Figure_4_VI_Correlation.png")]
    if step_name == "maps":
        outs = []
        resolved_maps = _resolve_draft_maps()
        for s in CONFIG["seasons"]:
            for i, (t, g, m) in enumerate(resolved_maps, 7):
                outs.append(os.path.join(results_dir(), f"{t}_Prediction_FullMap_{s}.tif"))
                outs.append(os.path.join(results_dir(), f"{t}_Prediction_FullMap_{s}_per_m2.tif"))
                outs.append(os.path.join(results_dir(), f"Figure_{i}_{t}_Map_{m}_{s}.jpg"))
        return outs
    return []


def is_step_done(step_name):
    if step_name == "train":
        res_path = os.path.join(results_dir(), "Model_Results.xlsx")
        if not _is_train_valid_10_repeats(res_path):
            return False
    outs = _step_outputs(step_name)
    return bool(outs) and all(os.path.exists(p) and os.path.getsize(p) > 0 for p in outs)


STEPS = {
    "glcm": step_glcm,
    "extract": step_extract,
    "corr": step_corr,
    "train": step_train,
    "tables": step_tables,
    "fig4": step_fig4,
    "maps": step_maps,
}


def main():
    default_steps = ["extract", "corr", "train", "tables", "fig4", "maps"]
    ap = argparse.ArgumentParser(
        description="Quy trình thống nhất dự báo Mass/Count chè Tam Nông - 4 mô hình (PLSR, GPR, RFR, KRR) - Repeated 10-Fold Median"
    )
    ap.add_argument("--steps", nargs="+", default=default_steps, choices=list(STEPS.keys()),
                    help="Các bước cần chạy (mặc định: extract -> corr -> train -> tables -> fig4 -> maps)")
    ap.add_argument("--force", action="store_true",
                    help="Bắt buộc chạy lại kể cả khi bước đó đã có file kết quả")
    ap.add_argument("--no-gpu", action="store_true",
                    help="Tắt tăng tốc GPU, ép chạy bằng CPU")
    args = ap.parse_args()

    if args.no_gpu:
        CONFIG["use_gpu"] = False

    for s in args.steps:
        if not args.force and is_step_done(s):
            print(f"[BỎ QUA] Bước '{s}' đã hoàn thành (đã tồn tại đủ file kết quả).")
            continue
        STEPS[s]()
    print("\nHOÀN TẤT.")


if __name__ == "__main__":
    main()