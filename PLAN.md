# PLAN.md — Execution-Ready Implementation Blueprint (`v3.0.0` Probabilistic PM2.5 Forecasting)

> **Audience:** Designed as a self-contained, low-ambiguity step-by-step blueprint so a smaller coding model (e.g., Gemini 4 Hydrogen Extra High) can execute **one phase at a time** on branch `main` with zero architectural drift, zero data leakage, and zero test regressions.

---

## 0. Coding-Agent Execution Protocol (Read Before Every Phase)

Follow this exact loop for every phase:
1. **Read context first:** Read `GEMINI.md`, `MATH_SPEC.md`, the relevant phase section in this `PLAN.md`, and the target existing file(s) before making edits.
2. **Respect all Backward-Compatibility Traps:**
   - **NEVER change `manifest["model_type"]`** — it MUST stay `"direct_residual"` in `artifacts/model_manifest.json` (asserted by `tests/test_model_and_predict.py:164` and `tests/test_dashboard_theme.py:104`).
   - **NEVER rename or drop existing CSV columns** in `predictions_7d.csv`, `dashboard_data.csv`, `predictions_history.csv`, or `model_metrics.csv`. Only append new columns.
   - **NEVER break existing function signatures** (`load_model_bundle`, `run_predict`, `run_direct_predict`, `save_predictions`, `compute_shap_values`, `save_prediction_history`, `evaluate_predictions`, `build_alert_message`, `plot_7day_forecast`, `run_sanity_checks`). Add new parameters ONLY as optional keyword arguments with safe defaults.
   - **NEVER mutate `df_final` inside `save_predictions()`** (asserted by `tests/test_model_and_predict.py:398`).
   - **NEVER put placeholder URLs** (`pm25-warning.streamlit.app`, `notify-api.line.me`) anywhere in `app/notify.py` (asserted by `tests/test_notify.py:155-156`).
   - **NEVER use pandas 3.0-only APIs** — CI runs `pandas==2.3.3` on Python `3.11`.
   - **Windows PowerShell 5.1 shell note:** Use `python -m pytest` (not bare `pytest`), and use `;` instead of `&&`.
3. **One Phase at a Time:** Complete all sub-tasks + unit tests + verification commands for the current phase before updating checkboxes in `PROGRESS.md`.
4. **Hard Gates Checked After Every Model/Pipeline Edit:**
   - `artifacts/` total size `<= 15 * 1024 * 1024` bytes (`15.0 MiB`).
   - `0 <= ci90_lower <= ci50_lower <= pm25_p50 <= ci50_upper <= ci90_upper` for every forecast row.
   - TreeSHAP additivity `|base_value + sum(shap_value) - predicted_pm25| <= 0.5`.
   - Zero future leakage (`target_datetime <= origin_datetime` for all ACI updates & volatility updates; `Cal 2024` 100% out-of-sample).
5. **Local Git Commit Per Verified Phase (Never Push Until Phase 5–6):**
   - Right after all verification gates pass and `PROGRESS.md` is updated for a Phase, stage only that Phase's files and create one clean **local** Conventional Commit on `main` (Phase 3: `feat(benchmark): ...`, Phase 4: `feat(pipeline): ...`, Phase 5: `feat(ui,notify): ...`, Phase 6: `chore(release): ...`).
   - Keep commits local until Phases `5`–`6` resolve CI checks 100%; never commit unrelated files or raw temporary data.

---

## 1. Shared Constants, Schemas & Artifact Budget

### 1.1 Artifact Footprint Budget (`<= 15.0 MiB` Hard CI Gate)

| Artifact Group | Exact File Path(s) | Target Size | Tuning / Guardrail |
|---|---|---:|---|
| **Point Models (5)** | `artifacts/models/xgb_{bucket}.ubj` | `~5.45 MiB` | Lossless `.json` → `.ubj` conversion of Phase 2 point models (`0.728x` verified). Delete `.json` point models after parity check passes. |
| **Multi-Quantile Models (5)** | `artifacts/models/xgb_q_{bucket}.ubj` | `~6.00 – 8.30 MiB` | `objective="reg:quantileerror"`, `quantile_alpha=[0.05, 0.25, 0.50, 0.75, 0.95]`, `max_depth=4`, `min_child_weight=30`, `cv_cap=220`, `learning_rate=0.05`. If staged total `artifacts/` > `14.0 MiB`, step down cap `200` → `180` → `160` → `140` automatically in `train_quantile.py` (with emergency `max_depth=3, cap=160` fallback if still `> 14.5 MiB`). |
| **Calibration Metadata** | `artifacts/conformal_calibration.json` | `~0.30 MiB` | Store sorted calibration score quantiles on a compact 201-point or 501-point grid (or exact sorted arrays rounded to 4 decimals if `< 400 KB`; **recommended:** exact sorted subsample/quantile table of 1,001 points per score array → 5 buckets × 4 score arrays × 1,001 floats ≈ `~140 KB` total!). |
| **Manifest & Feature List** | `artifacts/model_manifest.json`, `artifacts/feature_list.json` | `~0.003 MiB` | Standard JSON. |
| **Total `artifacts/`** | **13 files** | **`~11.8 – 13.3 MiB`** | **Must assert `<= 15,728,640` bytes.** |

> **Critical Size Tip for `conformal_calibration.json`:** Each calibration bucket has up to `~275,000` raw hourly rows (`h73_168`: 359 origins × 8 provinces × 96h). **DO NOT** dump 275,000 raw float scores into JSON (that would be `~15 MiB` by itself!). Instead, store an exact **compact empirical CDF quantile lookup table** per `(bucket, band, side)` with `M = 1001` evenly spaced probability knots `p_grid = [0.000, 0.001, ..., 1.000]` (plus exact `n_cal`, `min`, `max`, `p995`, `p999`), which takes **`< 150 KB` total** across all 5 buckets and evaluates $\hat{Q}(1-\beta)$ to within `< 0.001` quantile accuracy in $O(1)$ time!

### 1.2 Exact JSON Schema Templates

#### A. `artifacts/model_manifest.json` (v3, Backward-Compatible)
```json
{
  "schema_version": 3,
  "model_type": "direct_residual",
  "architecture": "direct_multi_horizon_residual_xgboost_cqr_aci",
  "feature_list_path": "artifacts/feature_list.json",
  "horizon_buckets": [
    {"name": "h1_6", "min_h": 1, "max_h": 6},
    {"name": "h7_24", "min_h": 7, "max_h": 24},
    {"name": "h25_48", "min_h": 25, "max_h": 48},
    {"name": "h49_72", "min_h": 49, "max_h": 72},
    {"name": "h73_168", "min_h": 73, "max_h": 168}
  ],
  "models": {
    "h1_6": "artifacts/models/xgb_h1_6.ubj",
    "h7_24": "artifacts/models/xgb_h7_24.ubj",
    "h25_48": "artifacts/models/xgb_h25_48.ubj",
    "h49_72": "artifacts/models/xgb_h49_72.ubj",
    "h73_168": "artifacts/models/xgb_h73_168.ubj"
  },
  "quantiles": [0.05, 0.25, 0.5, 0.75, 0.95],
  "quantile_models": {
    "h1_6": "artifacts/models/xgb_q_h1_6.ubj",
    "h7_24": "artifacts/models/xgb_q_h7_24.ubj",
    "h25_48": "artifacts/models/xgb_q_h25_48.ubj",
    "h49_72": "artifacts/models/xgb_q_h49_72.ubj",
    "h73_168": "artifacts/models/xgb_q_h73_168.ubj"
  },
  "calibration_path": "artifacts/conformal_calibration.json",
  "promoted_at_utc": "2026-12-13T00:00:00+00:00",
  "artifact_size_bytes": 12800000
}
```

#### B. `artifacts/conformal_calibration.json`
```json
{
  "schema_version": 1,
  "fitted_at_utc": "2026-12-13T00:00:00+00:00",
  "train_period": ["2023-01-01 00:00:00", "2023-12-31 23:00:00"],
  "calibration_period": ["2024-01-01 00:00:00", "2024-12-31 23:00:00"],
  "alpha_target": 0.1,
  "quantiles": [0.05, 0.25, 0.5, 0.75, 0.95],
  "prob_grid_size": 1001,
  "volatility": {
    "eta": 0.15,
    "w_vol": 0.5,
    "eps_v": 1.0,
    "sigma_min": 0.5,
    "sigma_max": 3.0,
    "fire_clip_max": 2.0,
    "s_hs_cal": 3.5,
    "s_frp_cal": 6.2,
    "lambda_by_bucket": {"h1_6": 0.15, "h7_24": 0.20, "h25_48": 0.25, "h49_72": 0.25, "h73_168": 0.25},
    "v_cal_by_province_bucket": {
      "Chiang Mai": {"h1_6": 1.8, "h7_24": 4.2, "h25_48": 5.5, "h49_72": 6.0, "h73_168": 6.8}
    }
  },
  "aci": {
    "alpha_min": 0.0025,
    "alpha_max": 0.25,
    "gamma_by_bucket": {"h1_6": 0.02, "h7_24": 0.02, "h25_48": 0.01, "h49_72": 0.01, "h73_168": 0.005}
  },
  "buckets": {
    "h1_6": {
      "n_cal": 17232,
      "scores_90_lo_grid": [0.0],
      "scores_90_hi_grid": [0.0],
      "scores_50_lo_grid": [0.0],
      "scores_50_hi_grid": [0.0],
      "scores_90_lo_max": 5.0,
      "scores_90_hi_max": 6.0
    }
  }
}
```

#### C. `predictions/aci_state.json`
```json
{
  "schema_version": 1,
  "updated_at_utc": "2026-12-13T00:00:00+00:00",
  "alpha_target": 0.1,
  "alpha_min": 0.0025,
  "alpha_max": 0.25,
  "gamma_by_bucket": {"h1_6": 0.02, "h7_24": 0.02, "h25_48": 0.01, "h49_72": 0.01, "h73_168": 0.005},
  "provinces": {
    "Chiang Mai": {
      "h1_6": {
        "alpha_lo": 0.05,
        "alpha_hi": 0.05,
        "rolling_abs_residual_ema": 1.8,
        "last_matured_target_datetime": null,
        "n_updates": 0,
        "rolling_picp_90": null
      }
    }
  }
}
```

### 1.3 Shared Probabilistic Column Lists (Import From `src/modeling/conformal.py`)
Define these constants once in `src/modeling/conformal.py` and import everywhere to prevent typos:
```python
QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)
PROBABILISTIC_PRED_COLS: list[str] = [
    "pm25_p50",
    "ci50_lower",
    "ci50_upper",
    "ci90_lower",
    "ci90_upper",
    "prob_gt_37_5",
    "prob_gt_75_0",
]
PROBABILISTIC_HISTORY_COLS: list[str] = [
    "horizon_bucket",
    "pm25_p50",
    "ci50_lower",
    "ci50_upper",
    "ci90_lower",
    "ci90_upper",
    "alpha_lo_used",
    "alpha_hi_used",
    "sigma_used",
]
PROBABILISTIC_METRICS_COLS: list[str] = [
    "picp_90",
    "picp_50",
    "mpiw_90",
    "winkler_90",
]
```

---

## 2. Detailed Phase-by-Phase Blueprint

---

### Phase 1 — Conformal & Delayed-Feedback ACI Core Engine

**Objective:** Build and exhaustively unit-test the pure math engine before touching models or production scripts.

**Files to Modify / Create:**
1. `requirements.txt` — Add `scipy==1.17.1` (or `scipy>=1.14,<2.0`; keep exact pin style matching existing file: `scipy==1.17.1`).
2. `src/modeling/conformal.py` *(new)*
3. `tests/test_conformal_aci.py` *(new)*

#### Exact API to Implement in `src/modeling/conformal.py`

1. **`rearrange_quantiles(q_raw: np.ndarray) -> np.ndarray`**
   - Input: `q_raw` shape `(N, 5)` or `(5,)` (raw reconstructed PM2.5 quantiles for `[0.05, 0.25, 0.50, 0.75, 0.95]`).
   - Action: `np.clip(np.asarray(q_raw, dtype=float), 0.0, None)` then `np.sort(..., axis=-1)`.
   - Output: Same shape, guaranteed `>= 0` and non-decreasing along last axis.

2. **`compute_fire_intensity(hs_roll_72h: np.ndarray | float, frp_roll_72h: np.ndarray | float, s_hs_cal: float, s_frp_cal: float, clip_max: float = 2.0) -> np.ndarray`**
   - Formula:
     `h_hs = np.log1p(np.maximum(hs_roll_72h, 0.0)) / max(s_hs_cal, 1e-6)`
     `h_frp = np.log1p(np.maximum(frp_roll_72h, 0.0)) / max(s_frp_cal, 1e-6)`
     `return np.clip(0.5 * (h_hs + h_frp), 0.0, clip_max)`
   - Edge case: if inputs are `0.0` (or `NaN` -> treat as `0.0`), returns `0.0`.

3. **`compute_local_sigma(v_current: float, v_cal: float, fire_intensity: np.ndarray | float, lambda_b: float, *, w_vol: float = 0.5, eps_v: float = 1.0, sigma_min: float = 0.5, sigma_max: float = 3.0) -> np.ndarray`**
   - Formula:
     `r_vol = max(float(v_current), eps_v) / max(float(v_cal), eps_v)`
     `sigma = (w_vol * r_vol + (1.0 - w_vol)) * (1.0 + max(float(lambda_b), 0.0) * np.asarray(fire_intensity, dtype=float))`
     `return np.clip(sigma, sigma_min, sigma_max)`

4. **`build_score_grid(scores: np.ndarray, grid_size: int = 1001) -> list[float]` & `lookup_conformal_quantile(score_grid: Sequence[float], n_cal: int, beta: float, *, tail_cap_factor: float = 1.25, alpha_min: float = 0.0025) -> float`**
   - `build_score_grid`: Takes 1D finite calibration scores, computes `np.quantile(scores, np.linspace(0.0, 1.0, grid_size), method="higher")`, rounds to 5 decimals (`np.round(..., 5).tolist()`).
   - `lookup_conformal_quantile`:
     - Finite-sample adjusted level: `q_level = min(1.0, max(0.0, math.ceil((n_cal + 1) * (1.0 - beta)) / max(n_cal, 1)))`
     - Look up via `np.interp(q_level, np.linspace(0.0, 1.0, len(score_grid)), score_grid)`.
     - Tail safety: if `beta <= alpha_min`, allow bounded cushion `min(val * 1.10, score_grid[-1] * tail_cap_factor)` so output is always finite (never `inf` or `NaN`).

5. **`fit_cqr_bucket_calibration(y_true: np.ndarray, q_rearranged: np.ndarray, sigma: np.ndarray, *, grid_size: int = 1001) -> dict[str, Any]`**
   - Input: `y_true` shape `(N,)`, `q_rearranged` shape `(N, 5)`, `sigma` shape `(N,)` (`> 0`).
   - Computes:
     - `s90_lo = (q_rearranged[:, 0] - y_true) / sigma`
     - `s90_hi = (y_true - q_rearranged[:, 4]) / sigma`
     - `s50_lo = (q_rearranged[:, 1] - y_true) / sigma`
     - `s50_hi = (y_true - q_rearranged[:, 3]) / sigma`
   - Returns dict matching `artifacts/conformal_calibration.json["buckets"][b_name]`.

6. **`construct_conformal_bands(q_rearranged: np.ndarray, bucket_cal: Mapping[str, Any], sigma: np.ndarray | float, alpha_lo: float, alpha_hi: float, *, alpha_target: float = 0.10, alpha_min: float = 0.0025) -> dict[str, np.ndarray]`**
   - Computes:
     - `p50 = q_rearranged[:, 2]`
     - `q90_lo = lookup_conformal_quantile(bucket_cal["scores_90_lo_grid"], bucket_cal["n_cal"], alpha_lo, alpha_min=alpha_min)`
     - `q90_hi = lookup_conformal_quantile(bucket_cal["scores_90_hi_grid"], bucket_cal["n_cal"], alpha_hi, alpha_min=alpha_min)`
     - `ci90_lower = np.minimum(p50, np.maximum(0.0, q_rearranged[:, 0] - sigma * q90_lo))`
     - `ci90_upper = np.maximum(p50, q_rearranged[:, 4] + sigma * q90_hi)`
     - Coupled 50% side levels:
       `beta50_lo = float(np.clip(0.25 * (alpha_lo / (alpha_target / 2.0)), 0.05, 0.45))`
       `beta50_hi = float(np.clip(0.25 * (alpha_hi / (alpha_target / 2.0)), 0.05, 0.45))`
     - `q50_lo`, `q50_hi` via `lookup_conformal_quantile`
     - `ci50_lower = np.clip(q_rearranged[:, 1] - sigma * q50_lo, ci90_lower, p50)`
     - `ci50_upper = np.clip(q_rearranged[:, 3] + sigma * q50_hi, p50, ci90_upper)`
   - Returns `{"pm25_p50": p50, "ci50_lower": ci50_lower, "ci50_upper": ci50_upper, "ci90_lower": ci90_lower, "ci90_upper": ci90_upper}`.

7. **`compute_exceedance_prob(bands_matrix: np.ndarray, threshold: float) -> np.ndarray`**
   - Input: `bands_matrix` shape `(N, 5)` ordered `[ci90_lower, ci50_lower, pm25_p50, ci50_upper, ci90_upper]` corresponding to CDF knots `taus = [0.05, 0.25, 0.50, 0.75, 0.95]`.
   - Piecewise-linear interpolation per row:
     - `T < q[0]` → return `0.95` (formatted as `>95%` in UI/alerts).
     - `T > q[4]` → return `0.05` (formatted as `<5%` in UI/alerts).
     - `q[k] <= T <= q[k+1]` with `q[k+1] > q[k]` → `F(T) = taus[k] + (taus[k+1] - taus[k]) * (T - q[k]) / (q[k+1] - q[k])`, return `1.0 - F(T)`.
     - Tied knots (`q[k] == q[k+1] == T`) → take the highest index `j` where `q[j] == T`, so `F(T) = taus[j]`, return `1.0 - taus[j]`.
   - Output: 1D `np.ndarray` in `[0.05, 0.95]`.

8. **Probabilistic Metrics Helpers (reused by `benchmark_probabilistic.py` & `evaluate_daily.py`):**
   - `winkler_score(y_true, lower, upper, alpha=0.10) -> np.ndarray`
   - `pinball_loss(y_true, q_pred, tau) -> np.ndarray`
   - `summarize_interval_metrics(y_true, bands_dict, alpha=0.10) -> dict[str, float]` (returns `picp_90`, `picp_50`, `cov_err_90`, `lower_miss_90`, `upper_miss_90`, `mpiw_90`, `mpiw_50`, `winkler_90`, `winkler_50`, `avg_pinball`, `n_samples`).

9. **Class `DelayedFeedbackACI`**
   - `__init__(self, state_dict: dict[str, Any])`
   - `@classmethod def from_calibration(cls, calibration: Mapping[str, Any], provinces: Sequence[str] = PROVINCES) -> DelayedFeedbackACI`
   - `@classmethod def load(cls, path: Path | str, calibration: Mapping[str, Any] | None = None, provinces: Sequence[str] = PROVINCES) -> DelayedFeedbackACI` (gracefully initializes 40 states if file does not exist)
   - `save(self, path: Path | str) -> None` (atomic write via temp file or UTF-8 JSON with `indent=2`)
   - `get_state(self, province: str, bucket: str) -> dict[str, Any]`
   - `update_from_matured_df(self, matched_df: pd.DataFrame, now_dt: pd.Timestamp, *, eta: float = 0.15) -> int`
     - **Required input columns in `matched_df`:** `Province`, `horizon_bucket` (or derive from `horizon_h`), `target_datetime`, `PM25`, `pm25_p50`, `ci90_lower`, `ci90_upper`.
     - **Strict Causality Filter:** Filter `target_datetime <= now_dt` first!
     - Per `(province, bucket)`:
       - Read `last_dt = state["last_matured_target_datetime"]`.
       - Keep only rows with `target_datetime > pd.Timestamp(last_dt)` (if `last_dt` is not `None`). If none remain, skip (guarantees **100% idempotency**).
       - Group remaining rows chronologically by `target_date = target_datetime.dt.normalize()` (so multi-day catch-up applies one daily batch update per newly matured day in chronological order!).
       - For each day's batch:
         - `err_lo = float(np.mean(y_true < ci90_lower))`
         - `err_hi = float(np.mean(y_true > ci90_upper))`
         - `alpha_lo = np.clip(alpha_lo + gamma_b * (alpha_target / 2.0 - err_lo), alpha_min, alpha_max)`
         - `alpha_hi = np.clip(alpha_hi + gamma_b * (alpha_target / 2.0 - err_hi), alpha_min, alpha_max)`
         - `mae_batch = float(np.mean(np.abs(y_true - pm25_p50)))`
         - `v_ema = (1.0 - eta) * v_ema + eta * mae_batch`
         - `n_updates += 1`, update `rolling_picp_90` (EWMA of `1 - err_lo - err_hi`).
       - Set `state["last_matured_target_datetime"] = max(target_datetime).isoformat()`.
     - Returns total number of `(province, bucket, day)` updates applied.

#### Required Unit Tests in `tests/test_conformal_aci.py`
1. `test_rearrange_quantiles_non_negative_and_monotonic`: negative & reversed quantiles become `>= 0` and sorted.
2. `test_construct_conformal_bands_never_cross_extreme_alpha`: sweep `alpha_lo, alpha_hi` across `[0.0025, 0.05, 0.25]` and `sigma` across `[0.5, 3.0]` → assert `0 <= ci90_lower <= ci50_lower <= pm25_p50 <= ci50_upper <= ci90_upper`.
3. `test_delayed_feedback_aci_zero_future_leakage`: pass rows with `target_datetime <= t0` AND corrupted future rows (`PM25 = 9999.0`) with `target_datetime > t0`; assert ACI state is **bit-identical** to passing only rows `<= t0`.
4. `test_delayed_feedback_aci_idempotency_and_40_states`: assert `from_calibration()` creates `8 × 5 = 40` states; calling `update_from_matured_df()` twice with the same DataFrame returns `0` on the second call and leaves state unchanged; save/load round-trip matches exactly.
5. `test_hotspot_volatility_scaling_and_exceedance_prob`: verify zero fire gives multiplier `1.0`, high fire widens `sigma` capped at `sigma_max`, tied knots in `compute_exceedance_prob` never divide by zero, and probabilities stay in `[0.05, 0.95]`.

#### Phase 1 Verification Command
```powershell
python -m pytest tests/test_conformal_aci.py -v
```

---

### Phase 2 — Multi-Quantile XGBoost Training, `.ubj` Conversion & Calibration

**Objective:** Convert existing Phase 2 point models losslessly to `.ubj`, train the 5 multi-quantile `.ubj` models strictly on `Train 2023`, fit CQR + volatility calibration strictly on `Cal 2024`, update `load_model_bundle()`, verify total `artifacts/ <= 15.0 MiB`, and atomically stage + promote artifacts.

**Files to Create / Modify:**
1. `src/preprocessing/build_features.py` — Extend `load_model_bundle()` (backward-compatible!).
2. `src/modeling/train_quantile.py` *(new)*
3. `tests/test_train_quantile.py` *(new)* — Fast deterministic unit tests for blocked CV folds, causal ACI simulation, idempotent `.json`→`.ubj`, and live ACI protection.
4. `tests/test_model_and_predict.py` — Update line 184 (`xgb_h1_6.json` → `xgb_h1_6.ubj`), extend bundle/calibration assertions, and add v2 fallback unit test.
5. `artifacts/models/xgb_{bucket}.ubj` (5 converted point models; delete legacy `artifacts/models/xgb_{bucket}.json` only AFTER staged parity `< 1e-5`, size gate, and `load_model_bundle(staging_dir)` smoke test pass)
6. `artifacts/models/xgb_q_{bucket}.ubj` (5 multi-quantile models)
7. `artifacts/conformal_calibration.json` (generated by `train_quantile.py`)
8. `artifacts/model_manifest.json` (v3 manifest, keeping `"model_type": "direct_residual"`)
9. `predictions/aci_state.json` (initialized via safe `--init-aci-state` guard)

#### Exact Implementation Details

1. **In `src/preprocessing/build_features.py` (`load_model_bundle`):**
   - Keep ALL existing keys in the returned dict (`model_type`, `models`, `horizon_buckets`, `feature_list`, `manifest`).
   - Add 3 new keys (always present in **both** manifest and fallback paths, defaulting safely for v2 manifests):
     - `"quantiles"`: `[float(q) for q in manifest.get("quantiles", [])]` (else `[]`)
     - `"quantile_models"`: `dict[str, XGBRegressor]` loaded via `load_native_model()` if `"quantile_models"` is in manifest, else `{}`
     - `"calibration"`: parsed JSON dict from `manifest["calibration_path"]` via `_resolve_bundle_path()` if present and exists, else `None`
   - Note: `XGBRegressor().load_model(str(path))` natively reads both `.json` and `.ubj` in `xgboost==3.2.0`—no special loader needed! (`app/predict.py:load_artifacts()` wraps `dict(load_model_bundle(...))` so all 3 keys propagate automatically.)

2. **In `src/modeling/train_quantile.py` (Designed Also as Reusable Library for Phase 3):**
   - **Strict 2023 Train Split (zero 2024 leakage):**
     - `TRAIN_START_DATE = "2023-01-08 00:00:00"`, `TRAIN_LAST_ORIGIN = "2023-12-24 23:00:00"`, `freq="6h"`, so all target timestamps satisfy `t0 + 168h <= 2023-12-31 23:00:00`.
     - **Decision P2-1 (4-Fold Blocked Temporal CV inside `Train 2023`):** Because Nov–Dec 2023 has zero `> 75` µg/m³ hours while Mar–Apr 2023 has `318`, implement `make_blocked_temporal_folds(origins, n_folds=4, purge_hours=168)` splitting 2023 origins into 4 seasonal quarters with a strict 7-day target purge gap (`[t0+1h, t0+168h]` non-overlapping). Fit each fold up to `cv_cap = 220` trees **without `early_stopping_rounds`** (`eval_set=[(X_f_va, y_f_va)]`), read `m_fold.evals_result()["validation_0"]["quantile"]`, average across the 4 folds to pick `best_n = max(40, argmin(mean_curve) + 1)`, and **refit the final bucket model on 100% of `Train 2023`** with `n_estimators = best_n`.
     - **Decision P2-2 (Province Target Encoding Parameter):** For **production quantile models** (`xgb_q_{bucket}.ubj`), default to `province_mean_map=PROVINCE_MEAN_MAP, province_labels=PROVINCE_LABELS` from `app/config.py` (exact match with `app/predict.py` so inference uses one shared `X` matrix without train/serve skew). Expose `province_mean_map` and `province_labels` as explicit parameters on `train_quantile_models()` and `precompute_bucket_arrays()` so Phase 3 (`benchmark_probabilistic.py`) can pass strict 2023-only `province_mean_map_2023` without duplicating code!
   - **Quantile Model Hyperparameters (Budgeted for `<= 15 MiB`):**
     ```python
     XGBRegressor(
         objective="reg:quantileerror",
         quantile_alpha=[0.05, 0.25, 0.50, 0.75, 0.95],
         n_estimators=n_estimators,      # tuned via 2023 4-fold blocked CV (cap=220); auto-shrink [200, 180, 160, 140] -> depth=3 fallback
         max_depth=4,
         min_child_weight=30,
         learning_rate=0.05,
         subsample=0.8,
         colsample_bytree=0.8,
         colsample_bylevel=0.8,
         reg_alpha=0.5,
         reg_lambda=5.0,
         tree_method="hist",
         random_state=42,
         n_jobs=-1,
     )
     ```
     Use `DIRECT_TRAIN_HORIZONS` from `src/modeling/train_xgboost.py`.
   - **Calibration 2024 Fitting (`2024-01-01 00:00` .. `2024-12-24 00:00`, `freq="D"`, 359 origins × 8 provinces):**
     1. Use `precompute_bucket_arrays()` to predict raw residual quantiles `(N, 5)` for each bucket on all `Cal 2024` horizons `h_lo .. h_hi`, add `diurnal_baseline`, run `rearrange_quantiles()`, and reshape to `y_3d: (8, 359, n_h)` and `q_4d: (8, 359, n_h, 5)`.
     2. **Decision P2-3 — Out-of-Fold Blocked Temporal CV + Joint 2D Grid inside `Cal 2024` (Anti-In-Sample-Bias Rule):**
        - **NEVER** evaluate ACI simulation using a CQR score grid fitted in-sample on the same `Cal 2024` rows (in-sample score grids artificially achieve ~90% coverage at `alpha=0.05` and bias `gamma_b` toward being too small).
        - Split the 359 `Cal 2024` daily origins into `K = 4` quarterly chronological blocks via `make_blocked_temporal_folds(cal_origins, n_folds=4, purge_hours=168)` (strict 7-day purge gap). Fit fold `k`'s `s_hs_fold`, `s_frp_fold`, `v_cal_fold`, causal `v_traj_fold` (per contiguous segment of `train_cal_k`), causal `sigma_train_k`, and `fit_cqr_bucket_calibration()` **strictly on `train_cal_k`**.
        - **Joint 2D OOF Search via Single Causal Simulator (`simulate_causal_bucket_aci()`):** Sweep all `6 × 5 = 30` pairs of `lambda_b in [0.0, 0.05, 0.10, 0.15, 0.25, 0.40]` × `gamma_b in [0.005, 0.01, 0.02, 0.03, 0.05]` per bucket (fit CQR fold grids once per `lam` outer loop, then simulate all 5 `gamma` values on each held-out fold chronologically with `target_dt <= t0` strict maturity). Concatenate all 4 held-out folds and pick `(lambda_b, gamma_b)` minimizing **`Winkler_90 + 50.0 * |PICP_90 - 0.90|`** (tie-break: lower `Winkler_90`, then smaller `lambda_b`, then smaller `gamma_b`).
     3. **Final Full-`Cal 2024` Calibration Artifact Fit (only AFTER `(lambda_b, gamma_b)` are locked):**
        - Compute final `s_hs_cal = float(np.percentile(np.log1p(np.maximum(hs_72h_cal, 0.0)), 90))` (floor `1.0`) and `s_frp_cal = float(np.percentile(np.log1p(np.maximum(frp_72h_cal, 0.0)), 90))` (floor `1.0`) across full `Cal 2024`.
        - Compute final `v_cal_by_province_bucket[prov][bucket] = mean(|y_true - q50|)` across full `Cal 2024`.
        - With locked `lambda_b`, run `compute_causal_ewma_vol_trajectory()` chronologically on full `Cal 2024`, broadcast `sigma_full`, and call `fit_cqr_bucket_calibration()` on **full `Cal 2024`** for each bucket → build `conformal_calibration.json` payload.
   - **Idempotent Point Model `.json` → `.ubj` Conversion & Parity Gate (Decision P2-5):**
     - If `artifacts/models/xgb_{b}.json` exists: load `m_json`, save to staged `xgb_{b}.ubj`, reload `.ubj`, verify `np.max(np.abs(m_json.predict(X_sample) - m_ubj.predict(X_sample))) < 1e-5`.
     - If `.json` was already removed on a prior run and `artifacts/models/xgb_{b}.ubj` exists: load and verify `n_features_in_ == 59` and stage it cleanly (idempotent re-runs!).
   - **Atomic Staging, Auto-Shrink & Hard Artifact Size Gate (Decisions P2-4 & P2-5):**
     - Stage ALL 13 files into `tempfile.TemporaryDirectory()`.
     - Check `total_bytes <= 14.0 MiB` (`14,680,064 B`). If exceeded, step down `n_estimators` cap across `(200, 180, 160, 140)` (refitting only buckets above cap + re-calibrating on `Cal 2024` so score grids always match promoted models); if still `> 14.5 MiB`, run emergency fallback `max_depth=3, cap=160`.
     - Assert hard CI gate `total_bytes <= 15 * 1024 * 1024`, run `load_model_bundle(staging_dir)` smoke test (`5` point + `5` quantile + calibration), and ONLY when `--promote` is passed swap files into `artifacts/` and delete legacy `xgb_{b}.json`.
   - **Safe `predictions/aci_state.json` Initialization (`--init-aci-state`, `--force-reset-aci`):**
     - If `predictions/aci_state.json` is absent or all 40 states have `n_updates == 0`, initialize via `DelayedFeedbackACI.from_calibration(cal).save(...)`. If any state has `n_updates > 0` and `--force-reset-aci` is NOT set, refuse to overwrite (`RuntimeError` / non-zero exit).

#### Phase 2 Verification Commands
```powershell
python -m pytest tests/test_conformal_aci.py tests/test_train_quantile.py -v
python src/modeling/train_quantile.py --promote --init-aci-state
python -c "from pathlib import Path; b=sum(p.stat().st_size for p in Path('artifacts').rglob('*') if p.is_file()); print(f'{b:,} bytes ({b/1048576:.2f} MiB)'); assert b <= 15*1024*1024"
python -m pytest tests/test_conformal_aci.py tests/test_train_quantile.py tests/test_model_and_predict.py tests/test_dashboard_theme.py tests/test_notify.py -v
```

---

### Phase 3 — Offline Ablation Benchmark (`M0`–`M4`) & Regime Audit

**Objective:** Produce the complete, leak-free, reproducible scientific benchmark comparing `M0`–`M4` on `Online Test 2025` (`358` origins × `8` provinces × `168h` = `481,152` points) and save structured results to `data/processed/probabilistic_backtest_metrics.json`.

**Files to Create:**
1. `src/modeling/benchmark_probabilistic.py` *(new)*
2. `tests/test_benchmark_probabilistic.py` *(new)* — Fast deterministic unit tests (`< 2s`) for zero 2024–2025 leakage in `province_mean_map_2023`, `M0`/`M1` monotonicity, Wilcoxon Holm–Bonferroni + zero-diff safety, cost-sensitive alerting, and JSON schema integrity.
3. `data/processed/probabilistic_backtest_metrics.json` *(generated output, `< 500 KB`, 9 top-level keys)*

#### Exact Simulation Logic in `src/modeling/benchmark_probabilistic.py`
1. **Strict 2023-Only Encoders & Base Models (Zero 2024-H1 Leakage — Decision P3-1):**
   - Implement `compute_province_mean_map_2023(df)` strictly on `df[df["Datetime"] <= "2023-12-31 23:00:00"]` (NEVER use `PROVINCE_MEAN_MAP` from `app/config.py` in Phase 3!).
   - Train 5 **Benchmark Point Models** (`reg:absoluteerror`, `eval_metric="mae"`, `max_depth=5`, `min_child_weight=25`, `cv_cap=500`, `min_n_estimators=40`) in memory using **4-fold Blocked Temporal CV inside 2023 (7-day purge gap via `make_blocked_temporal_folds`, reading `evals_result()["validation_0"]["mae"]`) + full-2023 refit** — apples-to-apples parity with `M2–M4`.
   - Reuse `train_quantile_models(..., province_mean_map=province_mean_map_2023)` from `src/modeling/train_quantile.py` strictly on `Train 2023` — used for `M2`, `M3`, `M4`.
2. **Calibration on `Cal 2024` (359 daily origins × 8 provinces × 168h):**
   - Reuse `precompute_bucket_arrays(..., province_mean_map=province_mean_map_2023)`, `tune_and_fit_calibration()`, and `simulate_causal_bucket_aci()` from `src/modeling/train_quantile.py`:
   - `M0`: Per bucket `b`, compute `s_b = float(np.std(y_cal - y_hat_cal, ddof=1))`. 90% PI = `[max(0, y_hat - 1.6448536 * s_b), y_hat + 1.6448536 * s_b]`, 50% PI = `[max(0, y_hat - 0.6744898 * s_b), y_hat + 0.6744898 * s_b]`.
   - `M1`: Per bucket `b`, compute `q90_abs = finite_sample_quantile(|y_cal - y_hat_cal|, 0.90)` and `q50_abs = min(q90_abs, finite_sample_quantile(|y_cal - y_hat_cal|, 0.50))`. Symmetric conformal PI clipped `>= 0` and nested.
   - `M2`: Fit `fit_cqr_bucket_calibration(y_cal, q_cal, sigma=ones)` on full `Cal 2024` (`sigma == 1.0`, static `alpha_lo = alpha_hi = 0.05`, `gamma = 0.0`).
   - `M3`: Tune `gamma_b` (`use_volatility=False`, `lambda_grid=(0.0,)`) using `tune_and_fit_calibration()` (**4-fold OOF blocked temporal CV inside `Cal 2024`**), then run online `Test 2025` via `simulate_causal_bucket_aci(..., use_volatility=False)`.
   - `M4`: Tune `(lambda_b, gamma_b)` using `tune_and_fit_calibration()` (**4-fold OOF blocked temporal CV + Joint 2D Grid inside `Cal 2024`**), then run online `Test 2025` via `simulate_causal_bucket_aci(..., use_volatility=True)`.
3. **Online Chronological Simulation on `Test 2025` (358 daily 00:00 origins `2025-01-01` .. `2025-12-24` × 8 provinces — Decision P3-2):**
   - Clean Cold-Start at `2025-01-01 00:00` (`alpha_lo = alpha_hi = 0.05`, `v_ema = v_cal_by_prov`), invoking `simulate_causal_bucket_aci(..., origins=test_origins)` directly for `M2`/`M3`/`M4` with explicit causality assertions (`target_dt <= t0`).
   - Assemble all 5 buckets along `axis=2` into unified `(8, 358, 168)` arrays per model (`M0`–`M4`) and assert finiteness + non-negativity + monotonicity `0 <= ci90_lower <= ci50_lower <= pm25_p50 <= ci50_upper <= ci90_upper` on all `481,152` points.
4. **Metrics & Statistical Tests to Compute and Save in `probabilistic_backtest_metrics.json` (Decisions P3-3 & P3-4):**
   - Top-level keys (**9 keys**): `"metadata"`, `"overall"`, `"by_bucket"`, `"by_day"` (`day_1`: `1..24`, `day_3`: `49..72`, `day_7`: `145..168`), `"by_regime"` (`lt_37_5`, `37_5_to_75_0`, `gt_75_0`), `"by_season"` (`burning_jan_apr` & `non_burning_may_dec` classified strictly by **`target_dt = origin + h`** month), `"by_province"` (all 8 provinces), `"wilcoxon_tests"`, `"cost_sensitive_alerting"`.
   - **Wilcoxon Test Helper (`run_wilcoxon_suite`):** Compute daily-origin mean Winkler-90 vector `w_m` for each model across **3 scopes**: `overall` (358 days), `by_bucket` (358 days per bucket), and `burning_jan_apr` (120 daily origins in Jan–Apr 2025). Run `scipy.stats.wilcoxon(w_M4 - w_b, alternative="less", zero_method="wilcox")` for `b in ["M0", "M1", "M2", "M3"]` (zero-diff safe -> `p_value = 1.0`, `rank_biserial = 0.0`). Apply Holm–Bonferroni step-down correction (`p_holm`) and compute rank-biserial correlation `(W_neg - W_pos) / (W_pos + W_neg)` & median improvement.
   - **Cost-Sensitive Alerting (`evaluate_cost_sensitive_alerting`):** For all `2,864` `(origin_day, province)` events on 24h peaks (`h ∈ 1..24`), evaluate `y_peak >= T` against triggers `point`, `p50`, and `M0_ci90_upper` .. `M4_ci90_upper` for `T in [37.5, 75.0]` and `cost_ratio in [1, 2, 5, 10]`, logging `tp, fp, fn, tn, recall, precision, f1, expected_cost_by_ratio`.
   - Never touch `artifacts/` or `predictions/`; print clean Markdown summary tables to stdout.

#### Phase 3 Verification Commands
```powershell
python -m pytest tests/test_conformal_aci.py tests/test_train_quantile.py tests/test_benchmark_probabilistic.py -v
python src/modeling/benchmark_probabilistic.py
python -c "import json; from pathlib import Path; p=Path('data/processed/probabilistic_backtest_metrics.json'); d=json.loads(p.read_text(encoding='utf-8')); assert p.stat().st_size < 500*1024; assert {'metadata','overall','by_bucket','by_day','by_regime','by_season','by_province','wilcoxon_tests','cost_sensitive_alerting'}.issubset(d.keys()); assert set(d['overall'].keys())=={'M0','M1','M2','M3','M4'}; assert d['overall']['M4']['n_samples']==481152; print('Size:', p.stat().st_size, 'bytes | M4:', d['overall']['M4'])"
python -m pytest tests/test_conformal_aci.py tests/test_train_quantile.py tests/test_benchmark_probabilistic.py tests/test_model_and_predict.py tests/test_dashboard_theme.py -v
```

---

### Phase 4 — Production Pipeline Integration & Causal Workflow Reordering

**Objective:** Wire probabilistic forecasting, causal ACI updates, rolling coverage metrics, and extended sanity checks into daily production execution without breaking any legacy callers.

**Files to Modify:**
1. `app/evaluate_daily.py`
2. `app/predict.py`
3. `app/sanity_check.py`
4. `.github/workflows/daily_fetch.yml`

#### Exact File-by-File Edit Checklist

##### 4.1 `app/evaluate_daily.py`
- Keep `DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "dashboard_data.csv"`, add `DEFAULT_RAW_DATA_PATH = ROOT / "data" / "raw" / "openmeteo_all_provinces.csv"`, `DEFAULT_ACI_STATE_PATH = PREDICTIONS_DIR / "aci_state.json"`, `DEFAULT_CALIBRATION_PATH = ROOT / "artifacts" / "conformal_calibration.json"`.
- Append `PROBABILISTIC_METRICS_COLS` (`picp_90`, `picp_50`, `mpiw_90`, `winkler_90`) to `METRICS_COLUMNS`.
- Extend `evaluate_predictions()` signature **backward-compatibly**:
  ```python
  def evaluate_predictions(
      history_path: Path | str = DEFAULT_HISTORY_PATH,
      data_path: Path | str = DEFAULT_DATA_PATH,
      metrics_path: Path | str = DEFAULT_METRICS_PATH,
      *,
      raw_data_path: Path | str | None = None,
      aci_state_path: Path | str | None = None,
      calibration_path: Path | str | None = None,
      now_th: pd.Timestamp | None = None,
  ) -> pd.DataFrame:
  ```
- **Actuals Resolution Rule (CRITICAL — Decision P4-1 Union + Raw Override):**
  - Compute `cutoff_now` as naive Asia/Bangkok `(now_th or current Bangkok time).floor("h")`.
  - Case 1 (`raw_data_path is not None`): read ONLY `raw_data_path`, requiring `{"Province", "Datetime", "PM25"}`, filtering strictly `Datetime < cutoff_now` and `PM25.notna()` (do NOT require `data_path` to exist).
  - Case 2 (`raw_data_path is None` AND `Path(data_path).resolve() == DEFAULT_DATA_PATH.resolve()` AND `DEFAULT_RAW_DATA_PATH.exists()`): read `dashboard_data.csv` (`is_predicted` false/0, if present) as historical base and union with `DEFAULT_RAW_DATA_PATH` (`Datetime < cutoff_now`), deduplicating `(Province, Datetime)` with `keep="last"` so fresh raw actuals always override.
  - Case 3 (explicit custom `data_path` or default mode when `DEFAULT_RAW_DATA_PATH` is absent): read ONLY `data_path` (`is_predicted` false/0 and `PM25.notna()`) — 100% backward-compatible with existing tests and local environments without `data/raw/`.
- **Probabilistic Metrics in `model_metrics.csv`:**
  - Parse optional probabilistic columns in `hist` via `pd.to_numeric(..., errors="coerce")` without dropping legacy 7-column rows.
  - When `{"ci90_lower", "ci90_upper"}` exist and are non-null in a `(date, horizon_h)` group, compute `picp_90`, `mpiw_90`, `winkler_90` (and `picp_50` when `ci50_lower`/`ci50_upper` exist); otherwise store `np.nan`.
- **Causal ACI State Update (Decision P4-2):**
  - Target `aci_state_path` explicitly if passed, or `DEFAULT_ACI_STATE_PATH` ONLY when `metrics_p.resolve() == DEFAULT_METRICS_PATH.resolve()` (isolating `tmp_path` tests from live repo state).
  - Trigger only if probabilistic columns (`pm25_p50`, `ci90_lower`, `ci90_upper`) exist in `merged` and `target_aci_path is not None`.
  - Load `DelayedFeedbackACI.load(target_aci_path, calibration=cal_dict)`, call `updates_applied = aci.update_from_matured_df(merged, now_dt=cutoff_now, eta=eta)`, and call `aci.save(target_aci_path)` **ONLY when `updates_applied > 0 or not target_aci_path.exists()`** (prevents empty `updated_at_utc` diffs on Day 1 legacy rows or idempotent re-runs).
  - Avoid shadowing parameter `now_th` with a local log variable (use `eval_log_ts`).
- Add optional CLI args `--raw-data-path`, `--aci-state-path`, `--calibration-path` to `main()`.

##### 4.2 `app/predict.py`
- Keep `LEGACY_HISTORY_COLUMNS` (original 7 cols) and define `HISTORY_COLUMNS = LEGACY_HISTORY_COLUMNS + list(PROBABILISTIC_HISTORY_COLS)` (`horizon_bucket, pm25_p50, ci50_lower, ci50_upper, ci90_lower, ci90_upper, alpha_lo_used, alpha_hi_used, sigma_used`).
- Keep `run_direct_predict(df, bundle, feature_list=None, *, aci_state=None, aci_state_path=None)` and `run_predict(..., *, aci_state=None, aci_state_path=None)` backward-compatible:
  - Always compute `Predicted_PM25` from `bundle["models"][b_name]` (exact Phase 2 point model!).
  - If `bundle.get("quantile_models")` and `bundle.get("calibration")` are present:
    - Load `aci_state` (passed in or from `aci_state_path or DEFAULT_ACI_STATE_PATH`, fallback `DelayedFeedbackACI.from_calibration(calibration)`).
    - For each province `p` and bucket `b` (unified via `_resolve_horizon_bucket`):
      - Predict raw residual quantiles `(n_rows, 5)` from `bundle["quantile_models"][b]`, add `diurnal_base[:, None]`, run `rearrange_quantiles()`.
      - Read `(alpha_lo, alpha_hi, v_ema)` from `aci_state.get_state(prov, b)`.
      - Compute causal `fire_intensity` from `X_prov["origin_hotspot_roll_sum_72h"].iloc[0]` and `X_prov["origin_frp_roll_sum_72h"].iloc[0]` (strictly observed `<= t0` and matching `s_hs_cal`/`s_frp_cal` scale) and compute `sigma = compute_local_sigma(...)`.
      - Call `construct_conformal_bands(...)` → assign `pm25_p50`, `ci50_lower`, `ci50_upper`, `ci90_lower`, `ci90_upper`.
      - Compute `prob_gt_37_5` and `prob_gt_75_0` via `compute_exceedance_prob(...)`.
      - Also store `horizon_bucket`, `alpha_lo_used`, `alpha_hi_used`, `sigma_used` on forecast rows of `p` (for `save_prediction_history()`).
    - Append `PROBABILISTIC_PRED_COLS` to `results_df` (`predictions_7d.csv`, 10 columns).
  - If `bundle` has no `quantile_models` (legacy v2/unit test bundle): keep exact 3-column `results_df` (`Province, Datetime, Predicted_PM25`).
- In `save_predictions()`:
  - **DO NOT mutate `df_final`!** Work on `df_out = df_final.copy()`.
  - Include `[c for c in PROBABILISTIC_PRED_COLS if c in df_out.columns]` in `save_cols` for `dashboard_data.csv` and explicitly force historical rows (`is_predicted == False`) to `NaN` in `PROBABILISTIC_PRED_COLS`.
- In `compute_shap_values()`:
  - Keep computing TreeSHAP strictly on `bundle["models"][bucket_name]` (the point `.ubj` model) — zero change to TreeSHAP additivity!
- In `save_prediction_history()`:
  - **CRITICAL:** Check `set(LEGACY_HISTORY_COLUMNS).issubset(existing.columns)` (NOT `HISTORY_COLUMNS`), backfill any missing columns from `HISTORY_COLUMNS` with `np.nan` on `existing` before `pd.concat()`, so existing 7-column history rows (392 rows) are NEVER dropped!

##### 4.3 `app/sanity_check.py` (Decision P4-3 — 3-Point Backward-Compatible Validation)
- Inside `_check_predictions_7d(pred_path, recent_gt2, errors)`:
  - If any column of `PROBABILISTIC_PRED_COLS` is present in `pred_df.columns`:
    - Require ALL 7 columns of `PROBABILISTIC_PRED_COLS` to be present and finite (no `NaN`/`inf`).
    - Assert `(ci90_lower >= 0.0).all()`.
    - Assert strict monotonicity (within `1e-9` float tolerance):
      `ci90_lower <= ci50_lower + 1e-9`, `ci50_lower <= pm25_p50 + 1e-9`, `pm25_p50 <= ci50_upper + 1e-9`, `ci50_upper <= ci90_upper + 1e-9`.
    - Assert `(prob_gt_37_5 >= 0.0) & (prob_gt_37_5 <= 1.0)` and `(prob_gt_75_0 >= 0.0) & (prob_gt_75_0 <= 1.0)` and `(prob_gt_75_0 <= prob_gt_37_5 + 1e-9)`.
- Inside `_check_predictions_history(history_path, errors)`:
  - On `latest` origin slice, if probabilistic band columns are present and non-null, require all 5 bands + `alpha_lo_used`, `alpha_hi_used`, `sigma_used` to be finite, `ci90_lower >= 0.0`, monotonic (`1e-9` tol), `sigma_used > 0.0`, and `0.0 < alpha_lo_used/alpha_hi_used < 0.5`. Skip cleanly on legacy 7-col files.
- Add `_check_aci_state(aci_path, errors, *, require_exists=False)` and optional `aci_state_path` parameter / `--aci-state-path` CLI flag:
  - Auto-check `DEFAULT_ACI_STATE_PATH` ONLY when `aci_state_path is None and pred_path is None and DEFAULT_ACI_STATE_PATH.exists()` (isolating custom `tmp_path` tests) or when `aci_state_path` is passed explicitly (`require_exists=True`).
  - Validate JSON structure, `0 < alpha_min < alpha_max < 0.5`, all 40 states (`8 provinces × 5 buckets`), finite `alpha_lo`/`alpha_hi` within `[alpha_min - 1e-9, alpha_max + 1e-9]`, `rolling_abs_residual_ema > 0`, and `n_updates >= 0`.
- Keep all existing checks (TreeSHAP additivity `<= 0.5`, non-zero collapse, legacy history checks) untouched.

##### 4.4 `.github/workflows/daily_fetch.yml`
- Reorder steps 5–6 so `evaluate_daily.py` runs **BEFORE** `predict.py`:
  1. `python app/fetch_daily.py`
  2. `python src/data_collection/fetch_forecast.py`
  3. `python app/evaluate_daily.py` *(updates `predictions/model_metrics.csv` & `predictions/aci_state.json` using fresh actuals)*
  4. `python app/predict.py` *(uses updated `predictions/aci_state.json`)*
  5. `python app/sanity_check.py`
  6. `python app/notify.py --daily-summary`
  7. `git add data/ predictions/` & push *(automatically commits `predictions/aci_state.json`)*

##### 4.5 Phase 4 Tests & Live CSV Isolation (Decisions P4-4 & P4-5)
- Expand `tests/test_evaluate_daily.py` (raw actuals strict cutoff + Union override, probabilistic metrics & 10-col upsert, causal ACI updates & zero-update no-rewrite).
- Update & expand `tests/test_model_and_predict.py` (v3 10-col vs v2 3-col output, `dashboard_data.csv` `NaN` on actuals, 7-col `predictions_history.csv` backfill, and causal E2E `evaluate_daily -> predict -> sanity_check` test in `tmp_path`).
- Add `tests/test_sanity_check_probabilistic.py` *(new, zero `geopandas` dependency)* so every probabilistic failure mode of `sanity_check.py` runs locally and in CI.
- Do **NOT** overwrite live repo CSVs (`predictions/*.csv`, `data/processed/dashboard_data.csv`, `predictions/aci_state.json`) during Phase 4; verify `python app/sanity_check.py` passes cleanly on existing live files and create local commit `feat(pipeline): wire CQR/ACI probabilistic forecasting into daily workflow` (do not `git push`).

#### Phase 4 Verification Commands
```powershell
python -m pytest tests/test_conformal_aci.py tests/test_train_quantile.py tests/test_benchmark_probabilistic.py tests/test_evaluate_daily.py tests/test_model_and_predict.py tests/test_sanity_check_probabilistic.py tests/test_dashboard_theme.py -v
python app/sanity_check.py
python -c "import yaml; from pathlib import Path; d=yaml.safe_load(Path('.github/workflows/daily_fetch.yml').read_text(encoding='utf-8')); cmds=[s.get('run','') for s in d['jobs']['fetch']['steps']]; i_eval=next(i for i,c in enumerate(cmds) if 'evaluate_daily.py' in c); i_pred=next(i for i,c in enumerate(cmds) if 'predict.py' in c); i_san=next(i for i,c in enumerate(cmds) if 'sanity_check.py' in c); assert i_eval < i_pred < i_san; print('Order OK:', i_eval, '<', i_pred, '<', i_san)"
```

---

### Phase 5 — Streamlit Fan Chart & Risk-Based Alerting

**Objective:** Replace the fake `±15%` chart band with calibrated 50%/90% Fan Charts, surface probabilistic risk consistently across KPI Card #2 / Tab 0 / Tab 1 / Tab 5 (Live coverage + `M0`–`M4` backtest + 40-state ACI snapshot), upgrade `app/notify.py` to two-tier conformal risk alerting, and lock in full Phase 5 unit/AppTest coverage without modifying live repo CSVs (D17/D21).

**Locked Phase 5 Decisions (`D18`–`D21`):**
- **P5-1 (`D18` — `app/notify.py` Threshold Override & Daily Summary in v3):** Default v3 thresholds are `(37.5, 75.0)` (`>=`); explicit `threshold` arg or `NOTIFY_THRESHOLD` env overrides the Orange threshold (if `>= 75.0`, evaluates Red tier only at `>= override`). Keep v2 `--daily-summary` behavior (alert message lists only `WATCH`/`CONFIRMED` provinces; calm summary lists all 8 provinces when all are `NORMAL`). Legacy fallback (no prob cols) keeps `> 50.0` untouched.
- **P5-2 (`D19` — Dashboard Probabilistic UI Scope):** Upgrade **Tab 1** + **Tab 5** per spec, plus non-breaking probabilistic additions on **KPI Card #2** (sub-label `90% สูงสุด XX.X µg/m³`) and **Tab 0** (`render_province_overview`: 24h `90% สูงสุด` + `Watch`/`Confirmed` risk badge aligned with `notify.py`). Leave **Tab 2** unchanged in Phase 5.
- **P5-3 (`D20` — Tab 5 Probabilistic Layout):** Add 3 blocks below existing Point Evaluation: (1) Live Probabilistic KPIs (`PICP 90%` vs `90%`, `PICP 50%`, `MPIW 90%`, `Winkler 90%`, or clean `st.info` waiting notice while `NaN`), (2) Offline 2025 Probabilistic Backtest (`M0`–`M4`) chart + Overall table (column named `"Model"`, NEVER `"Method"`) with Wilcoxon `p_holm` badges + expanders for Thailand Regimes / Burning vs. Non-Burning and Cost-Sensitive 24h Alerting, and (3) `st.expander` for 40-State Live ACI Snapshot (`predictions/aci_state.json`).
- **P5-4 (`D21` — Live CSV Isolation & Phase 5 Test Coverage):** Keep live repo CSVs (`dashboard_data.csv`, `predictions/*.csv`, `aci_state.json`) untouched during Phase 5 (D17). Add optional `now_th` to `run_notify()` and `--data-path` CLI arg to `app/notify.py`; fix the pre-existing date-hardcoded test in `tests/test_notify.py`; expand `tests/test_notify.py` and `tests/test_dashboard_theme.py` in Phase 5 to cover v3 Fan Chart (Light/Dark), all 5 Risk Tiers, display-only `prob_gt_*` proof, and Tab 5 probabilistic backtest/ACI rendering.

**Files to Modify:**
1. `app/notify.py`
2. `app/components.py`
3. `app/main.py`
4. `tests/test_notify.py`
5. `tests/test_dashboard_theme.py`

#### Critical Implementation Guardrails (Verified Against Existing Code & Tests)
- **Tab 5 Live Metrics Clobber Prevention:** `app/main.py` merges `metrics_df` with `_compute_live_metrics_from_joined(live_joined)` using `drop_duplicates(["date", "horizon_h"], keep="last")`. You **MUST** extend `load_model_metrics()`, `load_predictions_history()`, AND `_compute_live_metrics_from_joined()` to parse/compute `PROBABILISTIC_METRICS_COLS` (`picp_90`, `picp_50`, `mpiw_90`, `winkler_90`), otherwise `keep="last"` overwrites `model_metrics.csv` probabilistic values with `NaN`.
- **`test_dashboard_theme.py` Table & Caption Assertions:**
  - `tests/test_dashboard_theme.py:194-198` asserts `len([d for d in at.dataframe if "Method" in d.value.columns]) == 1`. Therefore the new `M0`–`M4` Probabilistic Backtest dataframe in Tab 5 **MUST name its model column `"Model"`** (never `"Method"`).
  - `tests/test_dashboard_theme.py:190` asserts `"XGBoost Multi-Horizon (59 features)" in captions_text`. Keep `_format_model_caption()` preserving that exact substring (leave as-is or append ` + CQR-ACI`).
- **Fan Chart Geometry & Peak Guardrails:**
  - Use `shape="linear"` (NOT `shape="spline"`) for the 90%/50% fan polygons and `pm25_p50` line so cubic spline overshoot never dips below `0` or visually crosses bands.
  - Compute `peak_idx` strictly on forecast rows (`is_predicted == True`), excluding the stitched historical anchor point `hist.iloc[[-1]]` so the peak annotation never points to a past observation.
  - Guard `y_max` against all-`NaN` `PM25` slices before `max(...)`.

#### Exact File-by-File Edit Checklist

##### 5.1 `app/notify.py` (Implement First so `classify_risk_tier` Can Be Reused by `components.py` / `main.py`)
- Import `NOTIFY_THRESHOLD_MODERATE` alongside `NOTIFY_THRESHOLD_HIGH`, `NOTIFY_THRESHOLD_DANGER`, `TIMEZONE` from `app.config`.
- Extend `_resolve_threshold(threshold: float | None, default: float = float(NOTIFY_THRESHOLD_HIGH)) -> float` backward-compatibly so v3 mode passes `default=float(NOTIFY_THRESHOLD_MODERATE)` (`37.5`) while legacy mode keeps `default=float(NOTIFY_THRESHOLD_HIGH)` (`50.0`).
- Add pure helper `classify_risk_tier(p50_max: float, ci90_upper_max: float, *, orange_threshold: float = float(NOTIFY_THRESHOLD_MODERATE), red_threshold: float = float(NOTIFY_THRESHOLD_DANGER)) -> tuple[str, int]` strictly following `MATH_SPEC.md` Section 8.1 & Decision P5-1:
  - `eff_red = max(float(red_threshold), float(orange_threshold))`
  - `p50_max >= eff_red` → `("CONFIRMED_RED", 4)`
  - `ci90_upper_max >= eff_red` → `("WATCH_RED", 3)`
  - if `orange_threshold < eff_red`:
    - `p50_max >= orange_threshold` → `("CONFIRMED_ORANGE", 2)`
    - `ci90_upper_max >= orange_threshold` → `("WATCH_ORANGE", 1)`
  - else → `("NORMAL", 0)`
- Add pure helper `format_prob_display(prob: float | None) -> str`:
  - `None` or non-finite/`NaN` → `""`
  - `prob >= 0.95` → `">95%"`
  - `prob <= 0.05` → `"<5%"`
  - else → `f"{prob * 100:.0f}%"`
- Inside `build_alert_message(...)` (preserve exact signature):
  - Check `has_prob = {"pm25_p50", "ci90_upper"}.issubset(fore_24h.columns) and fore_24h[["pm25_p50", "ci90_upper"]].notna().all(axis=1).any()`.
  - **When `has_prob` is True (v3 Risk-Based Mode):**
    - Resolve `orange_thresh = _resolve_threshold(threshold, default=float(NOTIFY_THRESHOLD_MODERATE))` and `red_thresh = float(NOTIFY_THRESHOLD_DANGER)` (`eff_red = max(red_thresh, orange_thresh)`).
    - Aggregate per province over the 24h window (`dropna(subset=["pm25_p50", "ci90_upper"])`): `p50_max = max(pm25_p50)`, `ci90_upper_max = max(ci90_upper)`, plus optional `prob_37_5 = max(prob_gt_37_5)` and `prob_75_0 = max(prob_gt_75_0)` (numeric-coerced, `None` if absent/all-NaN).
    - Classify every province with `classify_risk_tier(p50_max, ci90_upper_max, orange_threshold=orange_thresh, red_threshold=red_thresh)`.
    - Sort descending by `(priority_rank, p50_max, ci90_upper_max)`.
    - Filter `alerts = ranking[ranking["priority_rank"] >= 1]`.
    - If `alerts` is non-empty: format alert message listing ONLY alerted provinces (matching v2 behavior per P5-1), showing Tier badge + `P50` + `ขอบบน 90%` + **display-only** $P(\text{PM2.5} > T)$ (show `โอกาส >75` only on Red tiers when `eff_red == 75.0` and `prob_75_0` is finite; show `โอกาส >37.5` only on Orange tiers when `orange_thresh == 37.5` and `prob_37_5` is finite):
      - `CONFIRMED_RED`: `🔴 [Confirmed] {prov}: P50 {p50:.1f} | 90% สูงสุด {u90:.1f} µg/m³ (โอกาส >75: {p75_txt})`
      - `WATCH_RED`: `⚠️🔴 [Watch] {prov}: P50 {p50:.1f} | 90% สูงสุด {u90:.1f} µg/m³ (โอกาส >75: {p75_txt})`
      - `CONFIRMED_ORANGE`: `🟠 [Confirmed] {prov}: P50 {p50:.1f} | 90% สูงสุด {u90:.1f} µg/m³ (โอกาส >37.5: {p37_txt})`
      - `WATCH_ORANGE`: `⚠️🟠 [Watch] {prov}: P50 {p50:.1f} | 90% สูงสุด {u90:.1f} µg/m³ (โอกาส >37.5: {p37_txt})`
      (Omit the parenthetical cleanly if the corresponding prob string is `""`.)
    - If `alerts` is empty: return `None` unless `include_summary` is True; when `include_summary` is True, format calm daily summary for all provinces using `P50` and `90% สูงสุด` (with `_format_calm_level(p50_max)` emoji/label and threshold note `orange_thresh:g`).
  - **When `has_prob` is False (Legacy Mode):** preserve the exact existing v2 logic (`> 50` default) untouched so all existing v2 tests stay 100% green.
- Extend `run_notify(..., now_th: pd.Timestamp | None = None) -> bool` (optional kwarg forwarded to `build_alert_message()`) and add optional `--data-path` (Path) CLI flag to `argparse` in `__main__` so v3 dry-runs can be invoked cleanly against synthetic/temp v3 CSVs without touching live repo files (P5-4).
- Never introduce placeholder URLs (`pm25-warning.streamlit.app`, `notify-api.line.me`).

##### 5.2 `app/components.py`
- In `get_theme_palette(dark_mode)`: add 3 new tokens (keeping all existing tokens unchanged!):
  - Dark mode: `"fan90_fill": "rgba(255, 138, 101, 0.14)"`, `"fan50_fill": "rgba(255, 138, 101, 0.30)"`, `"p50_line": "#ff8a65"`
  - Light mode: `"fan90_fill": "rgba(255, 112, 67, 0.14)"`, `"fan50_fill": "rgba(255, 112, 67, 0.28)"`, `"p50_line": "#ff7043"`
- In `plot_7day_forecast(prov_data, province, now=None, dark_mode=False)`:
  - Keep `fore_only = d[d["is_predicted"] == True].copy()` separate from stitched `fore` (which prepends `hist.iloc[[-1]]`).
  - Detect probabilistic columns on `fore_only`: `has_prob = {"pm25_p50", "ci50_lower", "ci50_upper", "ci90_lower", "ci90_upper"}.issubset(fore_only.columns) and fore_only["ci90_upper"].notna().any()`.
  - **If `has_prob` is True:**
    - When stitching anchor row `hist.iloc[[-1]]` onto `fore`, fill that anchor row's `pm25_p50`, `ci50_lower`, `ci50_upper`, `ci90_lower`, `ci90_upper`, and `predicted` with `hist.iloc[-1]["PM25"]` so both bands fan smoothly from the last observed value.
    - Trace order:
      1. Background danger zones (`37.5–75`, `75–500`).
      2. **90% Outer Fan Band** (`ci90_upper` → `ci90_lower`, `fill="toself"`, `fillcolor=pal["fan90_fill"]`, `line=dict(color="rgba(255,255,255,0)", shape="linear")`, `hoverinfo="skip"`, name `"ช่วงความเชื่อมั่น 90% (CQR-ACI)"`).
      3. **50% Inner Fan Band** (`ci50_upper` → `ci50_lower`, `fill="toself"`, `fillcolor=pal["fan50_fill"]`, `line=dict(color="rgba(255,255,255,0)", shape="linear")`, `hoverinfo="skip"`, name `"ช่วงความเชื่อมั่น 50%"`).
      4. **Historical Actual** (`hist["PM25"]`, `pal["actual_line"]`).
      5. **Median Forecast (`pm25_p50`)** (`pal["p50_line"]`, width `3.5`, `shape="linear"`, name `"พยากรณ์กลาง (Median P50)"`) with `customdata` carrying `(ci50_lower, ci50_upper, ci90_lower, ci90_upper, predicted)` so unified hover shows Median P50, 50% band, 90% band, and Point forecast.
    - Peak annotation computed strictly on `fore_only` (`fore_only["pm25_p50"].idxmax()`): e.g. `สูงสุด P50: {p50:.0f} (90% ถึง {u90:.0f} µg/m³)`.
    - NaN-safe `y_max = max(150.0, actual_max * 1.1, float(fore_only["ci90_upper"].max()) * 1.08)` so the 90% upper bound is never clipped.
  - **If `has_prob` is False (legacy fallback):** keep existing `±15%` rendering intact (with NaN-safe `actual_max`) so legacy CSVs and tests never regress.
- In `render_province_overview(all_data, now, dark_mode=False)` (Decision P5-2):
  - Detect `has_prob = {"pm25_p50", "ci90_upper"}.issubset(forecast_24h.columns) and forecast_24h[["pm25_p50", "ci90_upper"]].notna().all(axis=1).any()`.
  - When `has_prob` is True: aggregate per province `p50_max = max(pm25_p50)`, `ci90_upper_max = max(ci90_upper)`, classify via `classify_risk_tier(p50_max, ci90_upper_max)`, rank descending by `(priority_rank, p50_max, ci90_upper_max)`, and display `P50 สูงสุด` + sub-line `90% สูงสุด {u90:.1f} µg/m³` + compact risk tier badge (`Confirmed Red` / `Watch Red` / `Confirmed Orange` / `Watch Orange` / `ปกติ`) aligned with `app/notify.py`.
  - When `has_prob` is False: preserve exact existing point-forecast card layout.

##### 5.3 `app/main.py`
- **Cached Loaders & Live Metrics Fix (Critical Guardrail):**
  - Import `PROBABILISTIC_METRICS_COLS, winkler_score` from `src.modeling.conformal` and `classify_risk_tier` from `app.notify` (with `try/except ImportError` fallback).
  - Add `@st.cache_data` helpers `load_probabilistic_backtest_metrics() -> dict | None` (reads `data/processed/probabilistic_backtest_metrics.json`) and `load_aci_state() -> dict | None` (reads `predictions/aci_state.json`); both return `None` gracefully if missing/empty/malformed.
  - Extend `load_model_metrics()` to coerce `*PROBABILISTIC_METRICS_COLS` (`picp_90`, `picp_50`, `mpiw_90`, `winkler_90`) via `pd.to_numeric(..., errors="coerce")` (default `np.nan` if column absent).
  - Extend `load_predictions_history()` to coerce optional `("pm25_p50", "ci50_lower", "ci50_upper", "ci90_lower", "ci90_upper")` (default `np.nan`, never dropping legacy 7-column rows).
  - Extend `_compute_live_metrics_from_joined(joined)` to include `*PROBABILISTIC_METRICS_COLS` and compute `picp_90`, `picp_50`, `mpiw_90`, `winkler_90` whenever `ci90_lower`/`ci90_upper` (and `ci50_lower`/`ci50_upper` for `picp_50`) are non-null, matching `app/evaluate_daily.py` exactly so `keep="last"` never overwrites live probabilistic metrics with `NaN`.
  - Keep `_format_model_caption()` containing exact substring `"XGBoost Multi-Horizon (59 features)"` (optionally append `" + CQR-ACI"` when `model_bundle.get("quantile_models")` is non-empty).
- **KPI Card #2 (`สูงสุดพยากรณ์ 7 วัน`, Decision P5-2):**
  - Keep primary card rendering (`pm25_pred_max` or `pm25_p50` max); if `ci90_upper` exists and is non-null in `fore_period`, add a clean sub-line showing `ขอบบน 90%: {ci90_max:.1f} µg/m³`.
- **Tab 1 (`พยากรณ์ 7 วัน`):**
  - If `{"pm25_p50", "ci90_upper"}.issubset(fore_period.columns)` and `fore_period["ci90_upper"].notna().any()`: enrich daily 7-day summary table with `ค่ากลาง (P50 สูงสุด)`, `ขอบบน 90% (CI90 Upper)`, and risk tier badge from `classify_risk_tier(p50_max, ci90_upper_max)` (`🔴 Confirmed Red`, `⚠️🔴 Watch Red`, `🟠 Confirmed Orange`, `⚠️🟠 Watch Orange`, `✅ ปกติ`) alongside existing daily summary stats. Keep legacy table fallback when prob cols are absent.
- **Tab 5 (`Model Performance`, Decision P5-3):**
  - Keep existing Live Point Evaluation + Offline 2025 Point Backtest (`Method` column table + `Horizon h=1 Evaluation` expander) 100% intact.
  - **Block 1 — Live Probabilistic Calibration KPIs** (inside Live Forecast Evaluation section):
    - If `eval_df` has non-null `picp_90`/`winkler_90` (for `focus_df`, falling back to overall `eval_df`): display 4 KPI metrics (`PICP 90%` with delta vs `90.0%` target, `PICP 50%`, `MPIW 90%`, `Winkler Score 90%`).
    - Otherwise display a clean `st.info` note explaining live probabilistic coverage will populate after the first v3 forecasts mature (zero broken `N/A` cards).
  - **Block 2 — Offline 2025 Probabilistic Backtest (`M0`–`M4`)** (when `load_probabilistic_backtest_metrics()` is not `None`):
    - Render grouped Plotly comparison chart (`Winkler 90%` & `PICP 90%` with `90%` horizontal target line, themed via `_style_plotly_fig`) + Overall `M0`–`M4` summary dataframe using column name **`"Model"`** (NEVER `"Method"`!) with `PICP 90%`, `MPIW 90%`, `Winkler 90%`, `Avg Pinball`, and Wilcoxon `p_holm` (`wilcoxon_tests["overall"][f"M4_vs_{m}"]["p_holm"]`).
    - Expander 1: **Thailand PM2.5 Regimes (`lt_37_5`, `37_5_to_75_0`, `gt_75_0`) & Seasonal Split (`burning_jan_apr`, `non_burning_may_dec`)** tables (also using column `"Model"`).
    - Expander 2: **Cost-Sensitive 24h Peak Alerting (`37.5` & `75.0` µg/m³)** table from `cost_sensitive_alerting[T]["triggers"]` showing Recall, Precision, F1, and Expected Cost (`κ=5`, `κ=10`) across `point`, `p50`, and `M0_ci90_upper`..`M4_ci90_upper`.
  - **Block 3 — Live 40-State ACI Snapshot (`predictions/aci_state.json`)** (when `load_aci_state()` is not `None`):
    - Clean `st.expander("🎛️ สถานะ Adaptive Conformal Inference (40 States: 8 จังหวัด × 5 Buckets)", expanded=False)` displaying metadata (`updated_at_utc`, `alpha_target`) and a sortable dataframe of `(Province, Bucket, alpha_lo, alpha_hi, residual_ema, n_updates, rolling_picp_90, last_matured)`.

##### 5.4 `tests/test_notify.py` & `tests/test_dashboard_theme.py` (Decision P5-4)
- **`tests/test_notify.py`:**
  - Fix `test_daily_summary_mode_and_threshold_override` line 397 by passing `now_th=now_th` to `run_notify()` (eliminating the wall-clock date failure).
  - Add dedicated v3 tests covering:
    1. All 5 risk tiers (`CONFIRMED_RED`, `WATCH_RED`, `CONFIRMED_ORANGE`, `WATCH_ORANGE`, `NORMAL`) + descending priority ordering.
    2. **Display-only proof for `prob_gt_*`:** setting `prob_gt_75_0 = 0.99` when `ci90_upper = 70.0 < 75.0` MUST NOT trigger `WATCH_RED` (only conformal `p50`/`ci90_upper` triggers alerts).
    3. `format_prob_display()` edge cases (`0.95 -> ">95%"`, `0.05 -> "<5%"`, `0.684 -> "68%"`, `None`/`NaN -> ""`).
    4. Threshold override in v3 mode (`NOTIFY_THRESHOLD=50.0` overrides Orange threshold while keeping Red at `75.0`; `threshold=80.0` triggers Red only) + calm v3 `--daily-summary` when all provinces are `NORMAL`.
    5. Legacy v2 fallback tests remain 100% green without modification to legacy assertions.
- **`tests/test_dashboard_theme.py`:**
  - Add tests verifying `plot_7day_forecast()` with v3 probabilistic columns in both Light & Dark modes: renders 90% and 50% fan band traces + `pm25_p50` centerline (`shape="linear"`), stitches anchor cleanly, places peak annotation on forecast rows (not past anchor even when past `PM25` is higher), and sets `y_max >= ci90_upper.max()`.
  - Add test verifying `render_province_overview()` and Tab 5 helper builders (`_compute_live_metrics_from_joined` preserving `picp_90`/`winkler_90`, probabilistic backtest table using `"Model"` not `"Method"`, and ACI 40-state table) work cleanly.
  - Verify `test_streamlit_apptest_renders_light_and_dark_mode_without_errors()` passes cleanly in both Light & Dark modes with `probabilistic_backtest_metrics.json` and `aci_state.json` live on disk!

#### Phase 5 Verification Commands
```powershell
python -m pytest tests/test_notify.py tests/test_dashboard_theme.py -v
python app/notify.py --dry-run --daily-summary
python -c "import tempfile, pandas as pd; from pathlib import Path; from app.notify import build_alert_message; now=pd.Timestamp('2026-03-15 07:00:00'); df=pd.DataFrame([{'Datetime':'2026-03-15 15:00:00','Province':'Chiang Mai','PM25':float('nan'),'predicted':80.0,'is_predicted':True,'pm25_p50':82.4,'ci50_lower':70.0,'ci50_upper':92.0,'ci90_lower':60.0,'ci90_upper':104.2,'prob_gt_37_5':0.95,'prob_gt_75_0':0.68},{'Datetime':'2026-03-15 15:00:00','Province':'Nan','PM25':float('nan'),'predicted':31.0,'is_predicted':True,'pm25_p50':31.5,'ci50_lower':26.0,'ci50_upper':36.0,'ci90_lower':21.0,'ci90_upper':42.1,'prob_gt_37_5':0.24,'prob_gt_75_0':0.05}]); td=tempfile.TemporaryDirectory(); p=Path(td.name)/'v3.csv'; df.to_csv(p,index=False); msg=build_alert_message(data_path=p, now_th=now); td.cleanup(); print(msg); assert '[Confirmed]' in msg and '[Watch]' in msg"
```
Then update `PROGRESS.md` and create local commit `feat(ui,notify): add CQR-ACI fan charts, Tab 5 calibration views, and two-tier risk alerts` (do not `git push`).

---

### Phase 6 — Final Coverage Gaps, CI Hardening, E2E Verification & Docs Sync (`v3.0.0`)

**Objective:** Close the remaining local environment & E2E coverage gaps without duplicating Phase 2–5 tests, harden GitHub Actions CI, synchronize `README.md` and `PROGRESS.md` to verified `v3.0.0` results, and verify all 4 Exit Gates cleanly before user-approved `git push`.

**Locked Phase 6 Decisions (`D22`–`D25`):**
- **P6-1 (`D22` — Local Geo Dependencies for Full `pytest -v`):** Install pinned `geopandas==1.2.1` and `shapely==2.2.0` (matching `requirements.txt`) into the local Python `3.11.9` environment so bare `python -m pytest -v` executes 100% of all 9 test files (including `tests/test_geo_and_sanity.py`) with exact CI parity.
- **P6-2 (`D23` — Targeted Coverage Gaps & CI Gate):** Do **NOT** duplicate Phase 2–5 unit tests already passing across `test_model_and_predict.py`, `test_evaluate_daily.py`, `test_notify.py`, `test_sanity_check_probabilistic.py`, and `test_dashboard_theme.py`. Close only the 2 genuine gaps:
  1. Add a full v3 `AppTest` test in `tests/test_dashboard_theme.py` running `app/main.py` against temporary v3 `dashboard_data.csv` & `model_metrics.csv` (using optional cache-keyed env overrides `PM25_DASHBOARD_DATA_PATH` / `PM25_MODEL_METRICS_PATH` in `app/main.py`, zero production behavior change when unset) so KPI Card #2 `ขอบบน 90%`, Tab 0 risk cards, Tab 1 Fan Chart + daily risk table, and Tab 5 Live Probabilistic KPIs are verified end-to-end inside Streamlit `AppTest` in Light & Dark modes.
  2. Add a zero-dependency (plain-text, no `PyYAML`) regression test in `tests/test_sanity_check_probabilistic.py` locking the causal step order in `.github/workflows/daily_fetch.yml` (`app/evaluate_daily.py` < `app/predict.py` < `app/sanity_check.py` < `app/notify.py`).
  3. Add a `python app/sanity_check.py` verification step to `.github/workflows/ci.yml` right after `pytest -v`.
- **P6-3 (`D24` — `README.md` `v3.0.0` Upgrade & Engineering Docs):** Upgrade `README.md` cleanly to `v3.0.0` while preserving Phase 2 point backtest tables intact:
  - Update title/summary, architecture table (`.ubj` Dual Point + Multi-Quantile bundle, `13` files, `11,855,122` bytes / `11.31 MiB`), project tree (add `conformal.py`, `train_quantile.py`, `benchmark_probabilistic.py`, `xgb_q_*.ubj`, `conformal_calibration.json`, `probabilistic_backtest_metrics.json`, `aci_state.json`, and all 9 test files), Tech Stack (`scipy`, Universal Binary JSON `.ubj`), and links to engineering specs (`MATH_SPEC.md`, `docs/audit_summary.md`, `PROGRESS.md`).
  - Update CLI commands & Daily Pipeline order to the causal v3 sequence (`fetch_daily.py` → `fetch_forecast.py` → `evaluate_daily.py` → `predict.py` → `sanity_check.py` → `notify.py --daily-summary` → commit `data/` & `predictions/`), plus training/benchmark commands (`train_quantile.py`, `benchmark_probabilistic.py`).
  - Update the alerting section to document two-tier conformal risk alerting (`Confirmed` / `Watch` at `37.5` & `75.0` µg/m³ using `p50` + `ci90_upper`, with display-only $P(\text{PM2.5} > T)$).
  - Add a dedicated **`v3.0.0` Probabilistic Benchmark (`M0`–`M4`)** section populated strictly from `data/processed/probabilistic_backtest_metrics.json` (Overall + Wilcoxon `p_holm`, Thailand Regimes `<37.5` / `37.5–75.0` / `>75.0`, Burning vs. Non-Burning season, and 24h Peak Cost-Sensitive Alerting recall/cost improvements) and a **`v2.0.0` → `v3.0.0` Changelog**.
- **P6-4 (`D25` — Release Commit & Push Policy):** Keep live repo CSVs untouched (D17). Finish Phase 6 with one clean **local** commit `chore(release): finalize v3.0.0 tests, CI gate, and documentation` on `main` (do **NOT** `git push` automatically). Report the full 7-commit summary and Exit Gate evidence so the user can approve `git push origin main` and trigger `Daily PM2.5 Data Fetch` on GitHub Actions to generate the first live v3 CSVs.

**Files to Modify:**
1. `app/main.py` — Add cache-keyed optional env overrides `PM25_DASHBOARD_DATA_PATH` / `PM25_MODEL_METRICS_PATH` on `load_dashboard_data()` & `load_model_metrics()` (100% backward-compatible).
2. `tests/test_dashboard_theme.py` — Add `test_streamlit_apptest_v3_probabilistic_views(tmp_path, monkeypatch)` covering Light & Dark modes on v3 probabilistic `dashboard_data.csv` + `model_metrics.csv`.
3. `tests/test_sanity_check_probabilistic.py` — Add `test_daily_fetch_workflow_enforces_causal_order()` (zero external deps, checks `evaluate_daily.py` < `predict.py` < `sanity_check.py` < `notify.py`).
4. `.github/workflows/ci.yml` — Add `python app/sanity_check.py` step after `pytest -v`.
5. `README.md` — Full `v3.0.0` documentation sync with verified numbers from `data/processed/probabilistic_backtest_metrics.json` & `artifacts/model_manifest.json`.
6. `PROGRESS.md` — Mark all Phase 6 items & Verification Gates green and record final `pytest -v` counts and resolved `geopandas`/`shapely` local env note.

#### Final Exit Gate Commands (ALL MUST PASS — ZERO SKIPS / ZERO ERRORS)
```powershell
python -m pip install geopandas==1.2.1 shapely==2.2.0
python -m pytest -v
python -c "from pathlib import Path; b=sum(p.stat().st_size for p in Path('artifacts').rglob('*') if p.is_file()); print(f'{b:,} bytes ({b/1048576:.2f} MiB)'); assert b <= 15*1024*1024"
python app/sanity_check.py
python app/notify.py --dry-run --daily-summary
```
Then update `PROGRESS.md` and create local commit `chore(release): finalize v3.0.0 tests, CI gate, and documentation` (do **not** `git push`).
