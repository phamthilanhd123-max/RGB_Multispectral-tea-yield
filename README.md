[README.md](https://github.com/user-attachments/files/36535332/README.md)
# Code for: UAV multispectral vegetation indices, Haralick texture and DSM-derived slope for estimating fresh tea yield and shoot count

Python code used for feature extraction, model evaluation, campaign checks and
mapping in the manuscript. Field measurements and UAV imagery are available
from the corresponding author on reasonable request.

## Environment

Python 3.13, scikit-learn 1.9.1. Install the packages with

    pip install -r requirements.txt

`cupy` is optional (GPU acceleration of texture and map computation);
without it every script runs on the CPU (`--no-gpu` / `--cpu`).

## Files

| File | Purpose | Manuscript |
|---|---|---|
| `raster_features.py` | Vegetation indices (Table 2), GLCM Haralick texture (Table 3, 7 × 7 window, 64 grey levels, distance 1, four directions) and topographic attributes (Table 4, 7 × 7 kernel). Imported by the other scripts. | Sections 2.3.2–2.3.4 |
| `tea_pipeline_main_4_models444.py` | Main pipeline: plot-level feature extraction (`extract`), Pearson correlations (`corr`), nested repeated stratified 10-fold CV with LASSO selection and PLSR/GPR/RFR/KRR (`train`), result tables (`tables`), Figure 4 (`fig4`). Writes `merged_dataset.xlsx` and `Results/Model_Results.xlsx` and the final models. | Sections 2.4, 3.1–3.4; Tables 6–8; Figure 4 |
| `tea_campaign_checks.py` | Accuracy within each campaign (split of the out-of-fold predictions) and transfer between campaigns (whole pipeline trained on one campaign, applied to the other). | Section 3.5; Figure 9 |
| `paper_statistics.py` | Descriptive statistics and Welch's test (Table 5), shoot mass and within-campaign relationships (Section 4.5), linear baselines and Wilcoxon tests (Table 9), Wilcoxon test of the slope gain (Section 4.2), local recalibration (Section 4.6), full-dataset LASSO coefficients (Table A1). | Tables 5, 9, A1; Sections 4.2, 4.5, 4.6 |
| `tea_make_maps.py` | Prediction maps on a 4 cm grid with a 40 cm × 40 cm moving window, using the final models saved by the pipeline. | Figures 7–8 |

Not included: the comparison of DSM-derived features between the Vertical and
the 3D DSM (Section 3.3, Figures 5–6).

## Order of execution

1. Set the paths in `CONFIG` at the top of `tea_pipeline_main_4_models444.py`
   and `tea_make_maps.py` (orthomosaics, DSMs, plot shapefiles, field data,
   `data_dir`, `out_dir`).
2. Pipeline (feature extraction, correlations, model evaluation):

        python tea_pipeline_main_4_models444.py --steps extract corr train tables fig4

3. Campaign checks and Figure 9:

        python tea_campaign_checks.py --data <out_dir>/merged_dataset.xlsx \
            --results <out_dir>/Results/Model_Results.xlsx --out Campaign_checks

4. Supporting statistics:

        python paper_statistics.py --data <out_dir>/merged_dataset.xlsx \
            --results <out_dir>/Results/Model_Results.xlsx \
            --campaign Campaign_checks --out Paper_statistics

5. Prediction maps:

        python tea_make_maps.py

All random procedures use `random_state = 42` (folds, LASSO inner CV, model
fitting, recalibration draws). Keep the four scripts in the same folder,
because `tea_campaign_checks.py`, `paper_statistics.py` and `tea_make_maps.py`
import functions and settings from the pipeline and from `raster_features.py`.
