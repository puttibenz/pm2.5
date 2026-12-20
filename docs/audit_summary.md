# Repository Baseline Audit Summary (`puttibenz/pm2.5`)

> [!WARNING]
> **Historical Pre-v3 Snapshot (`f041f3c`, 2026-12-13):** This document records the read-only pre-upgrade repository state prior to the `v3.0.0` probabilistic upgrade and `v3.0.1` hardening pass. Legacy findings below (such as `.json` point models, missing `scipy`/local `geopandas`, legacy `±15%` bands, and old `[25, 37, 50, 90]` UI cutoffs) have since been resolved — see [PROGRESS.md](../PROGRESS.md) and [README.md](../README.md) for current `v3.0.1` status.

> **Audit Date:** `2026-12-13` | **Branch:** `main` (`main...origin/main`) | **HEAD Commit:** `f041f3c` (`data/metrics: auto-fetch & evaluation 2026-12-11`)  
> **Scope:** Read-only pre-upgrade audit conducted prior to modifying any code files.

---

## 1. Runtime Environment & Dependencies Audit

| Component | `requirements.txt` (CI) | Local Machine (`Python 3.11.9`) | Audit Finding |
|---|---|---|---|
| `xgboost` | `3.2.0` | `3.2.0` | Exact match. Verified support for multi-quantile `objective="reg:quantileerror"` with `quantile_alpha=[0.05, 0.25, 0.50, 0.75, 0.95]` and `.ubj` binary serialization. |
| `pandas` | `2.3.3` | `3.0.6` | Minor local version newer than pinned CI version; avoid pandas 3-only APIs so CI (`2.3.3`) stays green. |
| `numpy` | `2.4.6` | `2.4.2` | Compatible. |
| `scikit-learn` | `1.9.1` | `1.8.0` | Compatible. |
| `scipy` | *(not pinned)* | `1.17.1` | **Action required:** Pin `scipy` explicitly in `requirements.txt` for Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`). |
| `shap` | `0.51.0` | `0.51.0` | Exact match. |
| `streamlit` / `plotly` | `1.68.0` / `5.24.1` | `1.57.0` / `6.7.0` | Compatible; stick to stable Plotly `go.Scatter(fill="toself")` APIs. |
| `geopandas` / `shapely` | `1.2.1` / `2.2.0` | **Missing locally** | Causes `ModuleNotFoundError` when collecting `tests/test_geo_and_sanity.py` locally; present in GitHub Actions CI. |
| `pytest` | `9.2.0` (`requirements-dev.txt`) | `9.1.1` | Run via `python -m pytest` on Windows (not bare `pytest` on PATH). |

---

## 2. Current Model Artifacts & `.ubj` Compression Benchmark

Active bundle defined in `artifacts/model_manifest.json` (`model_type="direct_residual"`, 59 `DIRECT_FEATURES` in `artifacts/feature_list.json`):

| File | Current Size (`.json`) | Notes |
|---|---:|---|
| `artifacts/models/xgb_h1_6.json` | `1,712,892 B` (`1.63 MiB`) | Horizons 1–6h |
| `artifacts/models/xgb_h7_24.json` | `1,274,456 B` (`1.22 MiB`) | Horizons 7–24h |
| `artifacts/models/xgb_h25_48.json` | `1,329,486 B` (`1.27 MiB`) | Horizons 25–48h |
| `artifacts/models/xgb_h49_72.json` | `1,677,793 B` (`1.60 MiB`) | Horizons 49–72h |
| `artifacts/models/xgb_h73_168.json` | `1,860,585 B` (`1.77 MiB`) | Horizons 73–168h |
| `artifacts/feature_list.json` + `model_manifest.json` | `2,440 B` | Metadata |
| **Total `artifacts/`** | **`7,857,551 B` (`7.49 MiB`)** | CI Gate in `tests/test_model_and_predict.py:161`: **`<= 15.00 MiB`** |

- **`.ubj` Compression Test (XGBoost 3.2.0):** Converting `xgb_h73_168.json` (`1.77 MiB`) to `.ubj` reduced size to **`1.29 MiB` (`0.728x`)**. Converting all 5 point models to `.ubj` frees `~2.04 MiB`, bringing the point bundle down to `~5.45 MiB` and leaving `~9.55 MiB` of headroom for the 5 multi-quantile `.ubj` models + calibration metadata.
- **Test Compatibility Finding:** `tests/test_model_and_predict.py:184` currently hardcodes `artifacts_dir / "models" / "xgb_h1_6.json"` when testing explicit single-model override; this path must be updated to `.ubj` in Phase 2/6.

---

## 3. Historical Dataset & PM2.5 Regime Distribution Audit

Dataset: `data/processed/openmeteo_firms_merged.csv`
- **Shape:** `210,432` rows × `13` columns, **0 missing values**.
- **Time Span:** `2023-01-01 00:00:00` → `2025-12-31 23:00:00` (`26,304` hourly rows × `8` provinces).
- **Columns:** `Datetime`, `PM25`, `Province`, `temperature_2m`, `relative_humidity_2m`, `precipitation`, `surface_pressure`, `wind_speed_10m`, `wind_direction_10m`, `date`, `hotspot_count`, `frp_sum`, `frp_mean`.

### Half-Year PM2.5 Regime Counts (Thailand Thresholds)
| Period | `< 37.5` µg/m³ | `37.5–75.0` µg/m³ | `> 75.0` µg/m³ | Total Rows | Regime Character |
|---|---:|---:|---:|---:|---|
| `2023-H1` | 28,939 | 5,494 | **319** | 34,752 | Severe burning season |
| `2023-H2` | 35,256 | 72 | **0** | 35,328 | Clean / monsoon |
| `2024-H1` | 31,835 | 3,108 | **1** | 34,944 | Mild burning season |
| `2024-H2` | 34,949 | 379 | **0** | 35,328 | Clean / monsoon *(Phase 2 Val)* |
| `2025-H1` | 29,093 | 5,203 | **456** | 34,752 | Severe burning season (Mar max `138.8`) |
| `2025-H2` | 34,967 | 361 | **0** | 35,328 | Clean / monsoon |
| **Total** | **195,039** | **14,617** | **776** | **210,432** | **2025 shares: `91.41%` / `7.94%` / `0.65%`** |

### Key Analytical Findings from Data Audit
1. **Why `Train 2023 / Cal 2024 / Test 2025` is Superior:** Phase 2's validation split (`2024-H2`) contains **zero** `> 75.0` samples and almost no haze episodes (`379` in `37.5–75.0`). Using full-year `2024` as Calibration gives Static CQR a full seasonal cycle (`3,487` moderate haze hours) as a fair baseline, while still exposing the real inter-annual severity shift between mild `2024` (only `1` hour `> 75.0`) and severe `2025` (`456` hours `> 75.0`, peak March `138.8` µg/m³ with `456,720` province-hour hotspot sum) where **Delayed-Feedback ACI + Hotspot-Weighted Volatility** must adapt online.
2. **Calibration Out-of-Sample Leakage Prevention:** Existing Phase 2 point models were trained through `2024-06-30`. Therefore, for offline ablation (`M0`–`M4`) using `Cal 2024`, all evaluated point and quantile models MUST be trained strictly on `Train 2023` so `2024-H1` is never in-sample during calibration.

---

## 4. Production CSV Schemas & Phase 2 Baseline Metrics

### Operational CSV Inventory
| File | Rows × Cols | Date Range | Columns |
|---|---:|---|---|
| `predictions/predictions_7d.csv` | `1,192 × 3` | `2026-12-11 19:00` → `2026-12-17 23:00` | `Province, Datetime, Predicted_PM25` |
| `predictions/predictions_history.csv` | `392 × 7` | origins `2026-12-08` → `2026-12-11` | `origin_datetime, target_datetime, Province, horizon_h, predicted_pm25, openmeteo_aq_pred, persistence_pred` (`HISTORY_HORIZONS = [1, 6, 12, 24, 48, 72, 120, 168]`) |
| `predictions/model_metrics.csv` | `12 × 10` | `2026-12-08` → `2026-12-11` | `date, horizon_h, n_samples, mae_xgb, rmse_xgb, bias_xgb, mae_persistence, rmse_persistence, mae_openmeteo, rmse_openmeteo` |
| `data/processed/dashboard_data.csv` | `2,696 × 69` | `2026-12-03 23:00` → `2026-12-17 23:00` | `Datetime, Province, PM25, predicted, is_predicted`, meteorology, hotspots, 59 `DIRECT_FEATURES` |
| `data/processed/shap_latest.csv` | `472 × 7` | `2026-12-11 20:00` → `2026-12-12 08:00` | `Province, target_datetime, feature_name, shap_value, feature_value, base_value, predicted_pm25` (`8 × 59 = 472`) |
| `data/processed/firms_daily_by_province.csv` | `9,616 × 5` | `2023-01-01` → `2026-12-11` | `date, Province, hotspot_count, frp_sum, frp_mean` |

### Phase 2 Point Forecast Baseline (`data/processed/backtest_metrics.json`, 2025 Rolling-Origin)
| Horizon Window | Direct Residual XGBoost MAE (RMSE / R²) | Diurnal Persistence MAE | Persistence MAE |
|---|---:|---:|---:|
| Day 1 (`1–24h`) | **`4.300`** (`6.586` / `0.7833`) | `5.896` | `6.622` |
| Day 3 (`49–72h`) | **`6.214`** (`9.410` / `0.5572`) | `7.501` | `9.044` |
| Day 7 (`145–168h`) | **`6.680`** (`10.359` / `0.4628`) | `8.507` | `10.050` |

---

## 5. Architectural Edge Cases Identified for Upgrade

1. **Workflow Reorder Data Dependency (`fetch_daily.py` vs. `evaluate_daily.py`):**
   - `app/fetch_daily.py` appends newly observed hourly PM2.5 to `data/raw/openmeteo_all_provinces.csv` (which contains `past_days=10` + `forecast_days=7`), whereas `data/processed/dashboard_data.csv` is only updated later by `app/predict.py`.
   - **Resolution:** When moving `evaluate_daily.py` to run **before** `predict.py` in `.github/workflows/daily_fetch.yml`, `evaluate_daily.py` must read observed actuals (`Datetime < now_th`) from `data/raw/openmeteo_all_provinces.csv` when available, falling back to `data/processed/dashboard_data.csv` (`is_predicted == False`) when absent or explicitly overridden via `--data-path`.
2. **Hardcoded `±15%` Band in Dashboard (`app/components.py:356-357`):**
   - `plot_7day_forecast()` currently draws `upper = fore["predicted"] * 1.15` and `lower = fore["predicted"] * 0.85`. Replacing this with calibrated `ci50` / `ci90` Fan Bands centered on `pm25_p50` (with graceful fallback to legacy behavior when columns are absent) directly addresses the core uncertainty gap.
3. **TreeSHAP Additivity Gate (`app/predict.py:580`, `app/sanity_check.py:305-330`):**
   - `sanity_check.py` enforces `|base_value + sum(shap) - predicted_pm25| <= 0.5`. Keeping separate Point `.ubj` models for `Predicted_PM25` and `TreeSHAP` preserves this gate with zero risk of multi-output `TreeExplainer` incompatibility.
4. **Threshold Discrepancy in Legacy UI vs. Config:**
   - `app/components.py:48-54` defines `LEVELS` cutoffs at `[25, 37, 50, 90]`, whereas chart reference lines and `app/config.py:8-14` use `37.5` and `75`, and `app/notify.py:130` defaults to `50`. The upgraded risk-based alerting and regime evaluation strictly standardize on Thailand's `37.5` (Orange) and `75.0` (Red) thresholds.
5. **CI Auto-Commit Scope (`.github/workflows/daily_fetch.yml:75`):**
   - GitHub Actions runs `git add data/ predictions/`. Storing the 40-state ACI tracker at `predictions/aci_state.json` guarantees automatic daily persistence without altering gitignore or exposing `artifacts/` to daily bot commits.
