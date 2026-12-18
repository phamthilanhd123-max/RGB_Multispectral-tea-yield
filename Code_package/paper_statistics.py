#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
paper_statistics.py - supporting statistics reported in the manuscript
======================================================================
Reproduces the numbers that are not produced by tea_pipeline_main_4_models444.py
or tea_campaign_checks.py:

  1. Table 5 and Section 3.1: descriptive statistics of fresh tea yield and
     shoot count by campaign (per m2) and Welch's t-test between campaigns.
  2. Section 4.5: mean shoot mass per campaign, Mass-Count correlation within
     each campaign, VI correlations within each campaign, RDVI-yield regression
     slope and intercept per campaign.
  3. Table 9 and Sections 3.4.1-3.4.2: linear baselines (univariate linear
     regression on RDVI, multiple linear regression on the seven VIs) with the
     same repeated stratified 10-fold CV, and Wilcoxon signed-rank tests
     against the machine learning models.
  4. Section 4.2: Wilcoxon signed-rank test of the gain from adding slope
     (VI + Texture vs VI + Texture + Topographic), per model and target.
  5. Section 4.6: local recalibration of models transferred between campaigns
     (offset or linear correction with k local plots, 500 random draws).
  6. Table A1: standardized LASSO coefficients of the full-dataset runs.

Inputs
  --data      merged_dataset.xlsx (one row per plot, written by the pipeline)
  --results   Model_Results.xlsx written by tea_pipeline_main_4_models444.py
              (sheet 'Repeat_Metrics')
  --campaign  folder written by tea_campaign_checks.py
              (file 'cross_campaign_predictions.csv')
  --out       output folder for the CSV files

Run from the folder that holds tea_pipeline_main_4_models444.py and
raster_features.py:
    python paper_statistics.py --data merged_dataset.xlsx \
        --results Results/Model_Results.xlsx --campaign Campaign_checks --out Paper_statistics
"""
import argparse
import importlib.util
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, wilcoxon
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
AREA = 0.16                    # m2 of one 40 cm x 40 cm plot
TO_M2 = 1.0 / AREA             # 6.25
VI = ["RDVI", "MCARI", "OSAVI", "NDVI", "GNDVI", "EVI", "NDRE"]
MODELS = ["PLSR", "GPR", "RFR", "KRR"]
GROUPS = ["VI", "VI + Texture", "VI + Texture + Topographic"]


def load_pipeline():
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("pipe", HERE / "tea_pipeline_main_4_models444.py")
    pipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipe)
    return pipe


# --------------------------------------------------------------------------
# 1-2. Field data
# --------------------------------------------------------------------------
def field_statistics(df, out):
    rows = []
    for var in ["Mass", "Count"]:
        groups = list(df.groupby("Season")) + [("Pooled", df)]
        for season, g in groups:
            x = g[var] * TO_M2
            rows.append(dict(Variable=var, Campaign=season, n=len(x), Mean=x.mean(), SD=x.std(),
                             CV_percent=100 * x.std() / x.mean(), Min=x.min(), Median=x.median(), Max=x.max()))
    t5 = pd.DataFrame(rows).round(1)
    t5.to_csv(out / "table5_descriptive_statistics.csv", index=False)

    tests = []
    for var in ["Mass", "Count"]:
        a = df.loc[df.Season == "2024", var] * TO_M2
        b = df.loc[df.Season == "2025", var] * TO_M2
        tests.append(dict(Variable=var, Welch_t=ttest_ind(a, b, equal_var=False).statistic,
                          p_value=ttest_ind(a, b, equal_var=False).pvalue))
    pd.DataFrame(tests).to_csv(out / "campaign_difference_welch.csv", index=False)

    rows = []
    for season, g in df.groupby("Season"):
        shoot_mass = g.Mass / g.Count
        b, a = np.polyfit(g.RDVI, g.Mass * TO_M2, 1)
        rec = dict(Campaign=season, mean_shoot_mass_g=shoot_mass.mean(), sd_shoot_mass_g=shoot_mass.std(),
                   r_Mass_Count=g.Mass.corr(g.Count), RDVI_slope_g_m2=b, RDVI_intercept_g_m2=a)
        for v in VI:
            rec[f"r_{v}_Mass"] = g[v].corr(g.Mass)
            rec[f"r_{v}_Count"] = g[v].corr(g.Count)
        rows.append(rec)
    pd.DataFrame(rows).round(3).to_csv(out / "campaign_field_relationships.csv", index=False)
    print(t5.to_string(index=False))


# --------------------------------------------------------------------------
# 3. Linear baselines (Table 9)
# --------------------------------------------------------------------------
def baselines(df, repeat_metrics, out, seed=42):
    splits = list(RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=seed).split(df, df.Season))
    specs = {"LR (RDVI)": ["RDVI"], "MLR (7 VIs)": VI}
    rows = []
    for t in ["Mass", "Count"]:
        y = df[t].to_numpy(float)
        for name, cols in specs.items():
            X = df[cols].to_numpy(float)
            for rep in range(10):
                p = np.zeros(len(y))
                for tr, te in splits[rep * 10:(rep + 1) * 10]:
                    m = make_pipeline(StandardScaler(), LinearRegression()).fit(X[tr], y[tr])
                    p[te] = m.predict(X[te])
                rows.append(dict(Target=t, Model=name, Repeat=rep + 1, R2=r2_score(y, p),
                                 RMSE=np.sqrt(mean_squared_error(y, p)) * TO_M2,
                                 MAE=np.mean(np.abs(y - p)) * TO_M2))
    rep = pd.DataFrame(rows)
    rep.to_csv(out / "table9_baselines_repeats.csv", index=False)
    summ = rep.groupby(["Target", "Model"])[["R2", "RMSE", "MAE"]].median().round(3)
    summ.to_csv(out / "table9_baselines_summary.csv")

    tests = []
    for t, m, g in [("Mass", "GPR", "VI"), ("Mass", "KRR", "VI + Texture + Topographic"),
                    ("Count", "GPR", "VI"), ("Count", "PLSR", "VI + Texture + Topographic")]:
        b = repeat_metrics.query("Target == @t and Model == @m and Feature_Group == @g").sort_values("Repeat").R2.to_numpy()
        a = rep.query("Target == @t and Model == 'MLR (7 VIs)'").sort_values("Repeat").R2.to_numpy()
        tests.append(dict(Target=t, Model=m, Feature_Group=g, versus="MLR (7 VIs)",
                          median_diff=np.median(b - a), wins=int((b > a).sum()), p_value=wilcoxon(b, a).pvalue))
    pd.DataFrame(tests).round(4).to_csv(out / "table9_wilcoxon_vs_MLR.csv", index=False)
    print(summ)


# --------------------------------------------------------------------------
# 4. Gain from slope (Section 4.2)
# --------------------------------------------------------------------------
def slope_gain(repeat_metrics, out):
    rows = []
    for t in ["Mass", "Count"]:
        for m in MODELS:
            q = repeat_metrics.query("Target == @t and Model == @m")
            tf = q[q.Feature_Group == "VI + Texture"].sort_values("Repeat").R2.to_numpy()
            tt = q[q.Feature_Group == "VI + Texture + Topographic"].sort_values("Repeat").R2.to_numpy()
            rows.append(dict(Target=t, Model=m, R2_VI_TF=np.median(tf), R2_VI_TF_Topo=np.median(tt),
                             median_gain=np.median(tt - tf), repeats_higher=int((tt > tf).sum()),
                             p_value=wilcoxon(tt, tf).pvalue))
    o = pd.DataFrame(rows).round(4)
    o.to_csv(out / "slope_gain_wilcoxon.csv", index=False)
    print(o.to_string(index=False))


# --------------------------------------------------------------------------
# 5. Local recalibration of transferred models (Section 4.6)
# --------------------------------------------------------------------------
def local_recalibration(pred, out, n_draws=500, ks=(0, 3, 5, 10, 15), seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    pred = pred.copy()
    pred["Train"] = pred.Train.astype(str)
    for (t, g, m, tr), s in pred.groupby(["Target", "Feature_Group", "Model", "Train"]):
        y, p, n = s.Observed.to_numpy(), s.Predicted.to_numpy(), len(s)
        for k in ks:
            for meth in (["none"] if k == 0 else ["offset", "linear", "local_mean"]):
                if meth == "linear" and k < 5:
                    continue
                r2s = []
                for _ in range(1 if k == 0 else n_draws):
                    idx = rng.permutation(n)
                    cal, ev = idx[:k], idx[k:]
                    if meth == "none":
                        q = p[ev]
                    elif meth == "offset":
                        q = p[ev] + np.mean(y[cal] - p[cal])
                    elif meth == "linear":
                        b, a = np.polyfit(p[cal], y[cal], 1)
                        q = a + b * p[ev]
                    else:
                        q = np.full(len(ev), y[cal].mean())
                    r2s.append(r2_score(y[ev], q))
                rows.append(dict(Target=t, Feature_Group=g, Model=m, Train=tr, k=k, method=meth,
                                 R2_median=np.median(r2s), R2_p05=np.percentile(r2s, 5), R2_p95=np.percentile(r2s, 95)))
    pd.DataFrame(rows).round(3).to_csv(out / "local_recalibration.csv", index=False)


# --------------------------------------------------------------------------
# 6. Full-dataset LASSO coefficients (Table A1)
# --------------------------------------------------------------------------
def lasso_full(df, pipe, out):
    C = pipe.CONFIG
    groups = pipe.feature_groups(df)
    inner = KFold(int(C["inner_folds"]), shuffle=True, random_state=C["random_state"])
    rows = []
    for t in ["Mass", "Count"]:
        y = df[t].to_numpy(float)
        for g in GROUPS:
            feats = groups[g]
            na = C["lasso_n_alphas_override"].get(f"{t}|{g}", C["lasso_n_alphas"])
            las = pipe.lasso_cv_fit(df[feats].to_numpy(float), y, na, cv=inner)
            for j in np.flatnonzero(np.abs(las.coef_) > C["lasso_threshold"]):
                rows.append(dict(Target=t, Feature_Group=g, Predictor=feats[j],
                                 Standardized_coefficient=las.coef_[j], alpha=las.alpha_))
    o = pd.DataFrame(rows)
    o.to_csv(out / "tableA1_lasso_full_coefficients.csv", index=False)
    print(o.groupby(["Target", "Feature_Group"]).agg(n_selected=("Predictor", "size"), alpha=("alpha", "first")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "merged_dataset.xlsx"))
    ap.add_argument("--results", default=str(HERE / "Model_Results.xlsx"))
    ap.add_argument("--campaign", default=str(HERE / "Campaign_checks"))
    ap.add_argument("--out", default=str(HERE / "Paper_statistics"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(a.data)
    df["Season"] = df["Season"].astype(str)
    rm = pd.read_excel(a.results, sheet_name="Repeat_Metrics")

    field_statistics(df, out)
    baselines(df, rm, out)
    slope_gain(rm, out)
    pred_file = Path(a.campaign) / "cross_campaign_predictions.csv"
    if pred_file.exists():
        local_recalibration(pd.read_csv(pred_file), out)
    else:
        print(f"Skipping local recalibration: {pred_file} not found (run tea_campaign_checks.py first).")
    lasso_full(df, load_pipeline(), out)
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
