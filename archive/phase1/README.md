# Phase 1 Legacy Archive (`archive/phase1/`)

This directory preserves historical Phase 1 exploratory artifacts archived out of the active `v3.x` production repository layout:

- `notebooks/` — Original exploratory Jupyter notebooks (`cleaning.ipynb`, `eda.ipynb`, `merge.ipynb`, `modeling.ipynb`) and baseline plot (`xgb_results_fixed.png`).
- `picture/` — Static EDA and SHAP figures generated during Phase 1 single-model exploration.
- `data/pm25_features.json` — Legacy single-model feature list export (active 59-feature schema is maintained in `src/preprocessing/build_features.py`).
- `data/xgb_predictions_test.csv` — Legacy Phase 1 single-model test predictions CSV.

## Active Production Locations

- Trained models & conformal calibration: `artifacts/` (`*.ubj`, `conformal_calibration.json`, `model_manifest.json`)
- Active processed datasets & telemetry: `data/processed/`
- Daily forecasts, history, metrics, and ACI state: `predictions/`
