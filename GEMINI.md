# GEMINI.md — Engineering Contract & Guardrails (`puttibenz/pm2.5`)

> Working agreement for AI agents and contributors upgrading the Northern Thailand PM2.5 Early Warning System (`v2.0.0` → `v3.0.0` Probabilistic Forecasting) on branch `main`.

---

## 1. Mission & Non-Negotiable Architecture Rules

We are upgrading the existing production **5-Bucket Direct Multi-Horizon Residual XGBoost** system (1–168h forecasts across 8 Northern Thailand provinces) into a **distribution-free probabilistic forecasting & risk-based alerting system** using:

1. **Multi-Horizon Asymmetric Conformalized Quantile Regression (CQR)** on top of Multi-Quantile XGBoost (`reg:quantileerror`, $\tau \in \{0.05, 0.25, 0.50, 0.75, 0.95\}$).
2. **Delayed-Feedback Adaptive Conformal Inference (ACI)** + **Hotspot-Weighted Local Volatility Scaling** for online regime-shift adaptation during Northern Thailand burning seasons.
3. **Rigorous Ablation Benchmark (`M0`–`M4`)** stratified by Thailand PM2.5 thresholds (`< 37.5`, `37.5–75.0`, `> 75.0` µg/m³).
4. **Backward-Compatible Production Integration** across GitHub Actions, CSV artifacts, Streamlit Dashboard Fan Charts, and Telegram/LINE risk alerts.

### Hard Constraints (NEVER Violate)
- **Active Branch & Local Checkpoint Commits:** All work happens on the current active branch (`main`). After completing each verified Phase and updating `PROGRESS.md`, create a local Conventional Commit (e.g., `feat(benchmark): ...`, `feat(pipeline): ...`) so development history stays modular and traceable. Do **not** `git push` intermediate Phases (`0`–`4`) until Phases `5`–`6` pass CI completely. Do not switch to Deep Learning models—keep the XGBoost tabular tree backbone.
- **Separate Point + Multi-Quantile Models (`.ubj`):**
  - Keep the **5 Point Forecast models** (converted losslessly from `.json` to `.ubj`, predicting `Predicted_PM25` via `reg:absoluteerror`) **separate** from the **5 Multi-Quantile models** (`xgb_q_{bucket}.ubj`, predicting $\tau \in \{0.05, 0.25, 0.50, 0.75, 0.95\}$).
  - This guarantees **100% preservation** of existing point forecasts (`Predicted_PM25`), `TreeSHAP` waterfall explanations (`base_value + sum(shap) ≈ predicted_pm25`), and existing `M0/M1` baselines.
- **Artifact Size CI Gate (`<= 15 MiB`):**
  - Total disk size of **every file under `artifacts/`** (`sum(p.stat().st_size for p in Path("artifacts").rglob("*") if p.is_file())`) MUST remain **`<= 15 * 1024 * 1024` bytes (15.0 MiB)**.
  - Store all XGBoost models in compact Universal Binary JSON (`.ubj`) format and tune multi-quantile tree budgets (`max_depth`, `n_estimators`) so total `artifacts/` stays comfortably under 15 MiB (target `<= 13.5 MiB`).
- **Zero Future Leakage (Strict Causality):**
  - **Chronological Split:** `Train: 2023`, `Calibration: 2024`, `Online Test: 2025` (strictly non-overlapping target timestamps $t_0 + h$).
  - **Offline Ablation Parity:** In `M0`–`M4` benchmarks, every model evaluated on `Cal 2024` → `Test 2025` (including point models for `M0`/`M1`) MUST be trained strictly on `Train 2023` so `Cal 2024` is 100% out-of-sample.
  - **Delayed-Feedback ACI:** At origin $t_0$, ACI updates and local residual volatility MUST ONLY consume matured errors whose `target_datetime <= t_0`. Never peek at $t_{\text{target}} > t_0$.
  - **Hotspot Proxy:** Future days ($> t_0$) MUST keep the causal 3-day trailing mean proxy matching `app/predict.py` and `src/modeling/evaluate.py`.
- **Monotonic & Non-Negative Quantile Bands:**
  - Every forecast row MUST satisfy:
    $$0 \le \text{ci90\_lower} \le \text{ci50\_lower} \le \text{p50} \le \text{ci50\_upper} \le \text{ci90\_upper}$$
  - Fan Charts in `app/components.py` use `p50` as the centerline paired with `ci50` (50% inner band) and `ci90` (90% outer band) to guarantee zero crossing visually and numerically.

---

## 2. Locked Design Specifications

| Area | Locked Specification |
|---|---|
| **Split (`M0`–`M4`)** | `Train: 2023` (`2023-01-01`..`2023-12-31`) → `Cal: 2024` (`2024-01-01`..`2024-12-31`) → `Online Test: 2025` (`2025-01-01`..`2025-12-31`). Covers a full seasonal cycle in Calibration for a fair Static CQR baseline. |
| **Model Bundle** | Separate Point `.ubj` (5 buckets) + Multi-Quantile `.ubj` (5 buckets, $\tau \in \{0.05, 0.25, 0.50, 0.75, 0.95\}$) + calibration artifact `artifacts/conformal_calibration.json`, registered in `artifacts/model_manifest.json` (MUST keep `"model_type": "direct_residual"` for backward compatibility with existing tests). |
| **ACI State** | **40 independent states** (`8 provinces × 5 horizon buckets`), persisted at `predictions/aci_state.json`. |
| **Daily Workflow Order** | `fetch_daily.py` → **`evaluate_daily.py`** → **`predict.py`** → `sanity_check.py --check-freshness --require-probabilistic` → `git add data/processed/ predictions/` & push → `notify.py --daily-summary` (`continue-on-error: true`). |
| **Actuals Source for `evaluate_daily.py`** | Read freshly fetched observed PM2.5 (`Datetime < now_th`) from `data/raw/openmeteo_all_provinces.csv` when present; fall back cleanly to `data/processed/dashboard_data.csv` (`is_predicted == False`) when absent or overridden via `--data-path`. |
| **Alerting (`app/notify.py`)** | Trigger on conformal `ci90_upper` + `p50` at thresholds `37.5` (Orange) and `75.0` (Red): **Watch** (`p50 < T` and `ci90_upper >= T`), **Confirmed Alert** (`p50 >= T`). Compute interpolated $P(\text{PM2.5} > T)$ as **display-only** context in alert text (never a trigger). |

---

## 3. Data & Artifact Schema Contracts (Backward-Compatible)

Existing column names MUST NEVER be renamed or dropped. Append new probabilistic columns only:

- **`predictions/predictions_7d.csv`**
  - Existing: `Province, Datetime, Predicted_PM25`
  - Added: `pm25_p50, ci50_lower, ci50_upper, ci90_lower, ci90_upper, prob_gt_37_5, prob_gt_75_0`
- **`data/processed/dashboard_data.csv`**
  - Existing: `Datetime, Province, PM25, predicted, is_predicted, ...` (69 cols)
  - Added (forecast rows; `NaN` on historical actual rows): `pm25_p50, ci50_lower, ci50_upper, ci90_lower, ci90_upper, prob_gt_37_5, prob_gt_75_0`
- **`predictions/predictions_history.csv`**
  - Existing: `origin_datetime, target_datetime, Province, horizon_h, predicted_pm25, openmeteo_aq_pred, persistence_pred`
  - Added: `horizon_bucket, pm25_p50, ci50_lower, ci50_upper, ci90_lower, ci90_upper, alpha_lo_used, alpha_hi_used, sigma_used`
- **`predictions/model_metrics.csv`**
  - Existing: `date, horizon_h, n_samples, mae_xgb, rmse_xgb, bias_xgb, mae_persistence, rmse_persistence, mae_openmeteo, rmse_openmeteo`
  - Added: `picp_90, picp_50, mpiw_90, winkler_90`
- **`predictions/aci_state.json`**
  - Versioned JSON keyed by `provinces[province][bucket]`: `alpha_lo`, `alpha_hi`, `rolling_abs_residual_ema`, `last_matured_target_datetime`, `n_updates`, `rolling_picp_90`, plus top-level metadata (`schema_version`, `updated_at_utc`, `gamma_by_bucket`, `alpha_target`).

---

## 4. Codebase Map & Ownership

| Directory / File | Role |
|---|---|
| `src/preprocessing/build_features.py` | Shared 59 `DIRECT_FEATURES`, `HORIZON_BUCKETS`, diurnal baseline, `load_model_bundle()` (extended for `.ubj` + quantile bundle + calibration JSON) |
| `src/modeling/train_xgboost.py` | Existing point-model training/benchmarking (Phase 2) |
| `src/modeling/conformal.py` *(new)* | Pure mathematical core: quantile rearrangement, Asymmetric CQR, Hotspot-Weighted Volatility, Delayed-Feedback ACI state machine, piecewise-linear $P(\text{PM2.5} > T)$ |
| `src/modeling/train_quantile.py` *(new)* | Multi-quantile XGBoost training (`reg:quantileerror`, `.ubj`), Calibration 2024 fitting, artifact size gate verification & promotion |
| `src/modeling/benchmark_probabilistic.py` *(new)* | Offline chronological ablation (`M0`–`M4`), Thailand regime stratification, Winkler/PICP/MPIW, Wilcoxon tests, cost-sensitive alerting |
| `app/evaluate_daily.py` | Daily realized evaluation, rolling coverage metrics, and causal Delayed-Feedback ACI update to `predictions/aci_state.json` |
| `app/predict.py` | Generates point (`Predicted_PM25`) + calibrated probabilistic bands using `aci_state.json`, computes TreeSHAP on point model, saves CSVs |
| `app/sanity_check.py` | Post-prediction CI/pipeline gate (finite values, non-negativity, monotonicity `0 <= ci90_lower <= ci50_lower <= pm25_p50 <= ci50_upper <= ci90_upper`, TreeSHAP additivity `<= 0.5`) |
| `app/components.py` & `app/main.py` | Streamlit Fan Chart (50%/90% bands around `pm25_p50`), Light/Dark theme parity, Tab 5 calibration/coverage monitoring |
| `app/notify.py` | Telegram & LINE risk-based alerts (`Watch` vs `Confirmed Alert` at `37.5` / `75.0` µg/m³ + display-only $P(\text{PM2.5} > T)$) |

---

## 5. Standard Verification Commands

Run after every implementation milestone:
```powershell
# 1. Unit & integration tests (all suites)
python -m pytest -v

# 2. Artifact size gate (must be <= 15 MiB)
python -c "from pathlib import Path; b=sum(p.stat().st_size for p in Path('artifacts').rglob('*') if p.is_file()); print(f'{b:,} bytes ({b/1048576:.2f} MiB)'); assert b <= 15*1024*1024"

# 3. Pipeline sanity check
python app/sanity_check.py

# 4. Dry-run risk alert formatting
python app/notify.py --dry-run --daily-summary
```

> **Environment Notes:** Add `scipy` explicitly to `requirements.txt` when introducing Wilcoxon signed-rank tests. Ensure `geopandas` and `shapely` are installed in the local virtual environment before running `tests/test_geo_and_sanity.py`.
