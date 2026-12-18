#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tea_campaign_checks.py - Kiểm định theo đợt (Section 3.5) và hình minh hoạ
==========================================================================
1) R² trong từng đợt: tách dự đoán out-of-fold (10 lần lặp) trong sheet
   'Predictions' của Model_Results.xlsx theo Season, tính R² cho từng đợt,
   lấy trung vị và IQR qua 10 lần lặp. Kèm R² tham chiếu khi chỉ dự báo
   bằng trung bình của mỗi đợt.
2) Chuyển giao giữa hai đợt: huấn luyện toàn bộ quy trình (LASSO + chọn
   siêu tham số, đúng các hàm trong tea_pipeline_main_4_models444.py) trên
   một đợt rồi dự báo đợt kia, cả hai chiều. Báo cáo R², RMSE, bias, Pearson r.
3) Vẽ Figure (6 ô) cho Mass và Count, nhóm VI + Texture + Topographic:
   (a, d) R² gộp và trong từng đợt, trung vị và IQR qua 10 lần lặp;
   (b, e) quan sát – dự đoán out-of-fold (trung vị 10 lần lặp) của mô hình tốt nhất,
          tô màu theo đợt; (c, f) bias trung bình khi chuyển giao giữa hai đợt.

Chạy (cùng thư mục với tea_pipeline_main_4_models444.py và raster_features.py):
    python tea_campaign_checks.py --data merged_dataset.xlsx \
        --results Model_Results.xlsx --out Campaign_checks
"""
import argparse
import importlib.util
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
AREA = 0.16                      # m² of one 40 x 40 cm plot
MODELS = ["PLSR", "GPR", "RFR", "KRR"]
GROUP = "VI + Texture + Topographic"
BEST = {"Mass": "KRR", "Count": "PLSR"}           # best pooled model per target (Tables 6-7)
UNIT = {"Mass": "g m$^{-2}$", "Count": "shoots m$^{-2}$"}
LABEL = {"Mass": "Fresh tea yield", "Count": "Shoot count"}
C24, C25, CPOOL = "#2F6DB5", "#D9822B", "#5A5A5A"   # 2024, 2025, pooled (colour-blind safe pair)


def load_pipeline():
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("pipe", HERE / "tea_pipeline_main_4_models444.py")
    pipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipe)
    return pipe


def within_campaign(pred):
    """Repeat-level R² pooled and within each campaign, from the Predictions sheet."""
    rows = []
    pred = pred.copy()
    pred["Season"] = pred["Season"].astype(str)
    reps = [c for c in pred.columns if c.startswith("Pred_Rep_")]
    for (t, g, m), s in pred.groupby(["Target", "Feature_Group", "Model"]):
        for c in reps:
            rec = dict(Target=t, Feature_Group=g, Model=m, Repeat=int(c.split("_")[-1]),
                       R2_pooled=r2_score(s.Observed, s[c]))
            for se in ["2024", "2025"]:
                ss = s[s.Season == se]
                rec[f"R2_{se}"] = r2_score(ss.Observed, ss[c])
            rows.append(rec)
    return pd.DataFrame(rows)


def transfer(pipe, df):
    """Train on one campaign, predict the other, with the pipeline's own LASSO and tuning."""
    C = pipe.CONFIG
    groups = pipe.feature_groups(df)
    inner = KFold(int(C["inner_folds"]), shuffle=True, random_state=C["random_state"])
    rows, preds = [], []
    season = df["Season"].astype(str).values
    for t in ["Mass", "Count"]:
        y = df[t].astype(float).values
        for g, feats in groups.items():
            X = df[feats].astype(float).values
            n_alphas = C["lasso_n_alphas_override"].get(f"{t}|{g}", C["lasso_n_alphas"])
            for tr_s, te_s in [("2024", "2025"), ("2025", "2024")]:
                tr, te = season == tr_s, season == te_s
                lasso = pipe.lasso_cv_fit(X[tr], y[tr], n_alphas, cv=inner)
                idx = np.flatnonzero(np.abs(lasso.coef_) > C["lasso_threshold"])
                if idx.size == 0:
                    idx = np.array([pipe.fallback_idx(X[tr], y[tr])])
                for m in C["models"]:
                    est, _ = pipe.fit_inner_best(m, X[tr][:, idx], y[tr], inner)
                    p = np.asarray(est.predict(X[te][:, idx])).ravel()
                    r = pearsonr(y[te], p)[0] if np.std(p) > 0 else np.nan
                    rows.append(dict(Target=t, Feature_Group=g, Model=m, Train=tr_s, Test=te_s,
                                     n_features=len(idx), R2=r2_score(y[te], p),
                                     RMSE=np.sqrt(mean_squared_error(y[te], p)) / AREA,
                                     Bias=np.mean(p - y[te]) / AREA, r=r))
                    preds.append(pd.DataFrame(dict(Target=t, Feature_Group=g, Model=m, Train=tr_s,
                                                   Name=df["Name"].values[te],
                                                   Observed=y[te] / AREA, Predicted=p / AREA)))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def draw(wc, tr, pred, df, out_png):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400})
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.0), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    letters = iter("abcdef")
    season = df.set_index("Name")["Season"].astype(str)
    short = {"Mass": "Yield", "Count": "Shoot count"}
    x = np.arange(len(MODELS))
    for row, t in enumerate(["Mass", "Count"]):
        # (1) R² pooled and within each campaign, median and IQR over the ten repetitions
        ax = axes[row, 0]
        s = wc[(wc.Target == t) & (wc.Feature_Group == GROUP)]
        w = 0.26
        for k, (col, colr) in enumerate([("R2_pooled", CPOOL), ("R2_2024", C24), ("R2_2025", C25)]):
            med = np.array([s[s.Model == m][col].median() for m in MODELS])
            q1 = np.array([s[s.Model == m][col].quantile(0.25) for m in MODELS])
            q3 = np.array([s[s.Model == m][col].quantile(0.75) for m in MODELS])
            ax.bar(x + (k - 1) * w, med, w, color=colr)
            ax.errorbar(x + (k - 1) * w, med, yerr=[med - q1, q3 - med],
                        fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
        base = r2_score(df[t], df.groupby("Season")[t].transform("mean"))
        ax.axhline(base, color="black", ls="--", lw=0.8)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS)
        ax.set_ylabel("Median R²")
        ax.set_ylim(-0.3, 0.75)
        ax.set_title(f"{short[t]}: R²", loc="left")
        ax.text(-0.22, 1.04, next(letters), transform=ax.transAxes, fontweight="bold", fontsize=10)

        # (2) observed vs out-of-fold prediction (median of the ten repetitions) of the best model
        ax = axes[row, 1]
        m = BEST[t]
        p = pred[(pred.Target == t) & (pred.Feature_Group == GROUP) & (pred.Model == m)].copy()
        p["Season"] = p["Sample_ID"].map(season)
        obs, est = p.Observed / AREA, p.Predicted_Median / AREA
        lo, hi = min(obs.min(), est.min()), max(obs.max(), est.max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=0.7, ls="--")
        txt = [f"All: R² = {r2_score(obs, est):.2f}"]
        for se, colr in [("2024", C24), ("2025", C25)]:
            k = (p.Season == se).values
            ax.scatter(obs[k], est[k], s=12, color=colr, alpha=0.85, edgecolor="white", linewidth=0.3)
            txt.append(f"{se}: R² = {r2_score(obs[k], est[k]):.2f}")
        ax.text(0.97, 0.03, "\n".join(txt), transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - 4 * pad, hi + pad)
        ax.set_xlabel(f"Observed ({UNIT[t]})")
        ax.set_ylabel(f"Predicted ({UNIT[t]})")
        ax.set_title(f"{short[t]}: {m}", loc="left")
        ax.text(-0.27, 1.04, next(letters), transform=ax.transAxes, fontweight="bold", fontsize=10)

        # (3) mean bias when a model trained on one campaign predicts the other
        ax = axes[row, 2]
        s = tr[(tr.Target == t) & (tr.Feature_Group == GROUP)]
        b1 = [s[(s.Model == mm) & (s.Train == "2024")].Bias.iloc[0] for mm in MODELS]
        b2 = [s[(s.Model == mm) & (s.Train == "2025")].Bias.iloc[0] for mm in MODELS]
        w = 0.38
        ax.bar(x - w / 2, b1, w, color=C25)
        ax.bar(x + w / 2, b2, w, color=C24)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS)
        ax.set_ylabel(f"Mean bias ({UNIT[t]})")
        ax.set_title(f"{short[t]}: transfer", loc="left")
        ax.text(-0.3, 1.04, next(letters), transform=ax.transAxes, fontweight="bold", fontsize=10)

    h1 = [Patch(color=CPOOL, label="Pooled"), Patch(color=C24, label="Within 2024"),
          Patch(color=C25, label="Within 2025"),
          Line2D([], [], color="black", ls="--", lw=0.8, label="Campaign means only")]
    h2 = [Patch(color=C25, label="Trained 2024, tested 2025"), Patch(color=C24, label="Trained 2025, tested 2024")]
    fig.legend(handles=h1, loc="upper left", ncol=4, bbox_to_anchor=(0.0, 1.06), handlelength=1.2, columnspacing=1.0)
    fig.legend(handles=h2, loc="upper right", ncol=1, bbox_to_anchor=(1.0, 1.08), handlelength=1.2)
    fig.tight_layout(w_pad=1.0, h_pad=1.8)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "merged_dataset.xlsx"))
    ap.add_argument("--results", default=str(HERE / "Model_Results.xlsx"))
    ap.add_argument("--out", default=str(HERE / "Campaign_checks"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_excel(a.data)
    df["Season"] = df["Season"].astype(str)
    pred = pd.read_excel(a.results, sheet_name="Predictions")

    wc = within_campaign(pred)
    wc.to_csv(os.path.join(a.out, "within_campaign_repeats.csv"), index=False)
    summ = wc.groupby(["Target", "Feature_Group", "Model"])[["R2_pooled", "R2_2024", "R2_2025"]].median().round(3)
    summ.to_csv(os.path.join(a.out, "within_campaign_summary.csv"))
    print(summ)
    for t in ["Mass", "Count"]:
        print(t, "campaign-mean R²:", round(r2_score(df[t], df.groupby("Season")[t].transform("mean")), 3))

    pipe = load_pipeline()
    tr, tr_pred = transfer(pipe, df)
    tr.round(3).to_csv(os.path.join(a.out, "cross_campaign_transfer.csv"), index=False)
    tr_pred.to_csv(os.path.join(a.out, "cross_campaign_predictions.csv"), index=False)
    print(tr[tr.Feature_Group == GROUP].round(3).to_string(index=False))

    draw(wc, tr, pred, df, os.path.join(a.out, "Figure_campaign_checks.png"))
    print("Saved to", a.out)


if __name__ == "__main__":
    main()
