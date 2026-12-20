"""Offline leak-free probabilistic ablation benchmark (M0-M4) on Online Test 2025.

Phase 3 of the Northern Thailand PM2.5 probabilistic forecasting upgrade:
  - Strictly isolates Train 2023 encoders (province_mean_map_2023 <= 2023-12-31 23:00:00)
    with zero 2024-2025 data leakage and without touching artifacts/ or predictions/.
  - Trains 5 Point XGBoost models (reg:absoluteerror) on Train 2023 via 4-fold Blocked
    Temporal CV (7-day purge gap) + full-2023 refit for apples-to-apples M0/M1 baselines.
  - Reuses train_quantile_models(), precompute_bucket_arrays(), tune_and_fit_calibration(),
    and simulate_causal_bucket_aci() from src/modeling/train_quantile.py for M2, M3, and M4
    with clean cold-start Online Test 2025 simulation (358 origins x 8 provinces x 168h).
  - Evaluates overall, per-bucket, per-day (Day 1/3/7), Thailand PM2.5 threshold regimes,
    target-date season (Burning Jan-Apr vs Non-Burning May-Dec), per-province slices,
    paired Wilcoxon + Holm-Bonferroni tests, and cost-sensitive alerting.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import PROVINCE_LABELS, PROVINCES  # noqa: E402
from src.modeling.conformal import (  # noqa: E402
    summarize_interval_metrics,
    winkler_score,
)
from src.modeling.train_quantile import (  # noqa: E402
    CAL_END,
    CAL_LAST_ORIGIN,
    CAL_START_ORIGIN,
    N_CV_FOLDS_TRAIN,
    PURGE_GAP_HOURS,
    TRAIN_END,
    TRAIN_LAST_ORIGIN,
    TRAIN_START_DATE,
    _lookup_origin_positions,
    make_blocked_temporal_folds,
    precompute_bucket_arrays,
    simulate_causal_bucket_aci,
    train_quantile_models,
    tune_and_fit_calibration,
)
from src.modeling.train_quantile import CV_N_ESTIMATORS_CAP as QUANTILE_CV_CAP
from src.modeling.train_quantile import DEFAULT_MAX_DEPTH as QUANTILE_MAX_DEPTH
from src.modeling.train_xgboost import DIRECT_TRAIN_HORIZONS  # noqa: E402
from src.preprocessing.build_features import (  # noqa: E402
    DIRECT_FEATURES,
    HORIZON_BUCKETS,
    build_direct_matrix_from_arrays,
    prepare_direct_feature_arrays,
    resolve_merged_dataset_path,
)

DEFAULT_DATA_PATH = resolve_merged_dataset_path(REPO_ROOT)
DEFAULT_OUTPUT_JSON = REPO_ROOT / "data" / "processed" / "probabilistic_backtest_metrics.json"

TEST_START_ORIGIN = "2025-01-01 00:00:00"
TEST_LAST_ORIGIN = "2025-12-24 00:00:00"
TEST_END = "2025-12-31 23:00:00"

POINT_MAX_DEPTH = 5
POINT_MIN_CHILD_WEIGHT = 25
POINT_CV_CAP = 500
POINT_MIN_N_ESTIMATORS = 40

Z_90 = 1.6448536269514722  # scipy.stats.norm.ppf(0.95)
Z_50 = 0.6744897501960817  # scipy.stats.norm.ppf(0.75)

ALERT_THRESHOLDS: tuple[float, ...] = (37.5, 75.0)
COST_RATIOS: tuple[int, ...] = (1, 2, 5, 10)
MODEL_ORDER: tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4")
BAND_KEYS: tuple[str, ...] = (
    "pm25_p50",
    "ci50_lower",
    "ci50_upper",
    "ci90_lower",
    "ci90_upper",
)


def _resolve_path(path: Path | str) -> Path:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        candidate = REPO_ROOT / p
        if candidate.exists():
            return candidate
    return p


def _resolve_output_path(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def compute_province_mean_map_2023(
    df: pd.DataFrame,
    train_end: str = TRAIN_END,
) -> dict[str, float]:
    """Compute historical PM2.5 target-encoding means strictly from Train 2023 rows."""
    if df.empty:
        raise ValueError("Input dataframe is empty; cannot compute 2023 province means.")

    cutoff = pd.Timestamp(train_end)
    dt_series = pd.to_datetime(df["Datetime"])
    df_tr = df.loc[dt_series <= cutoff]
    if df_tr.empty:
        raise ValueError(f"No rows found on or before train_end={cutoff}.")

    observed_max = pd.to_datetime(df_tr["Datetime"]).max()
    if observed_max > cutoff:
        raise AssertionError(f"Leakage guard tripped: observed max {observed_max} > {cutoff}.")

    means = df_tr.groupby("Province", sort=True)["PM25"].mean()
    out = {str(prov): float(val) for prov, val in means.items()}
    if not out or any(not math.isfinite(v) for v in out.values()):
        raise ValueError(f"Invalid non-finite province mean map computed: {out}")
    return out


def _make_point_estimator(
    n_estimators: int,
    *,
    max_depth: int = POINT_MAX_DEPTH,
    min_child_weight: int = POINT_MIN_CHILD_WEIGHT,
    random_state: int = 42,
) -> XGBRegressor:
    """Construct benchmark point XGBRegressor matching Phase 2 production hyperparameters."""
    return XGBRegressor(
        objective="reg:absoluteerror",
        eval_metric="mae",
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        min_child_weight=int(min_child_weight),
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        colsample_bylevel=0.8,
        reg_alpha=0.5,
        reg_lambda=5.0,
        tree_method="hist",
        random_state=int(random_state),
        n_jobs=-1,
    )


def train_point_models_2023(
    prep: Mapping[str, Any],
    *,
    province_mean_map: Mapping[str, float],
    province_labels: Mapping[str, int] | Any = PROVINCE_LABELS,
    max_depth: int = POINT_MAX_DEPTH,
    cv_cap: int = POINT_CV_CAP,
    fixed_n_estimators_by_bucket: Mapping[str, int] | None = None,
) -> tuple[dict[str, XGBRegressor], dict[str, Any]]:
    """Train 5 benchmark point XGBoost bucket models strictly on Train 2023.

    Uses the exact same 4-fold Blocked Temporal CV (7-day purge gap) + full-2023 refit
    methodology as train_quantile_models() so M0/M1 and M2-M4 share identical data parity.
    """
    dt_index: pd.DatetimeIndex = prep["dt_index"]
    tr_origins = pd.date_range(start=TRAIN_START_DATE, end=TRAIN_LAST_ORIGIN, freq="6h")
    max_target_dt = tr_origins.max() + pd.Timedelta(hours=168)
    if max_target_dt > pd.Timestamp(TRAIN_END):
        raise AssertionError(f"Train 2023 target leaks past {TRAIN_END}: {max_target_dt}")

    tr_pos = _lookup_origin_positions(dt_index, tr_origins)
    folds = (
        make_blocked_temporal_folds(tr_origins, n_folds=N_CV_FOLDS_TRAIN, purge_hours=PURGE_GAP_HOURS)
        if fixed_n_estimators_by_bucket is None
        else []
    )

    models: dict[str, XGBRegressor] = {}
    bucket_info: dict[str, Any] = {}
    t_all = time.time()

    for b_name, h_lo, h_hi in HORIZON_BUCKETS:
        t_b = time.time()
        h_tr = DIRECT_TRAIN_HORIZONS[b_name]
        h_va = np.arange(h_lo, h_hi + 1, dtype=int)

        cv_min_mae: float | None = None
        if fixed_n_estimators_by_bucket is not None:
            best_n = max(POINT_MIN_N_ESTIMATORS, int(fixed_n_estimators_by_bucket[b_name]))
        else:
            fold_curves: list[np.ndarray] = []
            for train_idx, val_idx in folds:
                X_f_tr, y_f_tr, _, _ = build_direct_matrix_from_arrays(
                    prep,
                    tr_pos[train_idx],
                    h_tr,
                    province_mean_map=province_mean_map,
                    province_labels=province_labels,
                    feature_list=DIRECT_FEATURES,
                    use_proxy_for_future_day=True,
                    dtype=np.float32,
                )
                X_f_va, y_f_va, _, _ = build_direct_matrix_from_arrays(
                    prep,
                    tr_pos[val_idx],
                    h_va,
                    province_mean_map=province_mean_map,
                    province_labels=province_labels,
                    feature_list=DIRECT_FEATURES,
                    use_proxy_for_future_day=True,
                    dtype=np.float32,
                )
                # Deliberately omit early_stopping_rounds so all folds emit full length-cv_cap curves
                m_fold = _make_point_estimator(cv_cap, max_depth=max_depth)
                m_fold.fit(X_f_tr, y_f_tr, eval_set=[(X_f_va, y_f_va)], verbose=False)
                curve = np.asarray(m_fold.evals_result()["validation_0"]["mae"], dtype=float)
                fold_curves.append(curve)
                del X_f_tr, y_f_tr, X_f_va, y_f_va, m_fold

            mean_curve = np.mean(np.stack(fold_curves, axis=0), axis=0)
            best_idx = int(np.argmin(mean_curve))
            best_n = max(POINT_MIN_N_ESTIMATORS, best_idx + 1)
            cv_min_mae = float(mean_curve[best_idx])

        X_full, y_full, _, _ = build_direct_matrix_from_arrays(
            prep,
            tr_pos,
            h_tr,
            province_mean_map=province_mean_map,
            province_labels=province_labels,
            feature_list=DIRECT_FEATURES,
            use_proxy_for_future_day=True,
            dtype=np.float32,
        )
        final_model = _make_point_estimator(best_n, max_depth=max_depth)
        final_model.fit(X_full, y_full, verbose=False)
        n_rows_full = int(len(X_full))
        del X_full, y_full

        models[b_name] = final_model
        elapsed_b = round(time.time() - t_b, 2)
        bucket_info[b_name] = {
            "horizons": [int(h_lo), int(h_hi)],
            "n_train_rows": n_rows_full,
            "n_estimators": int(best_n),
            "max_depth": int(max_depth),
            "cv_min_mae": cv_min_mae,
            "train_seconds": elapsed_b,
        }
        cv_msg = f"{cv_min_mae:.4f}" if cv_min_mae is not None else "fixed"
        print(
            f"  [P:{b_name:7s}] h={h_lo:3d}..{h_hi:3d} | depth={max_depth} "
            f"n_est={best_n:3d} | CV MAE={cv_msg} | rows={n_rows_full:,} | {elapsed_b:.1f}s"
        )

    summary = {
        "n_train_origins": int(len(tr_origins)),
        "train_origin_range": [str(tr_origins.min()), str(tr_origins.max())],
        "max_depth": int(max_depth),
        "cv_cap": int(cv_cap),
        "total_train_seconds": round(time.time() - t_all, 2),
        "buckets": bucket_info,
    }
    return models, summary


def precompute_point_bucket_arrays(
    prep: Mapping[str, Any],
    origins: pd.DatetimeIndex,
    point_models: Mapping[str, XGBRegressor],
    *,
    province_mean_map: Mapping[str, float],
    province_labels: Mapping[str, int] | Any = PROVINCE_LABELS,
) -> dict[str, dict[str, np.ndarray]]:
    """Precompute reshaped (n_prov, n_orig, n_h) point predictions for an origin grid."""
    dt_index: pd.DatetimeIndex = prep["dt_index"]
    orig_idx = pd.DatetimeIndex(origins)
    orig_pos = _lookup_origin_positions(dt_index, orig_idx)

    n_prov = len(prep["provs"])
    n_orig = len(orig_idx)
    out: dict[str, dict[str, np.ndarray]] = {}

    for b_name, h_lo, h_hi in HORIZON_BUCKETS:
        h_arr = np.arange(h_lo, h_hi + 1, dtype=int)
        n_h = len(h_arr)
        X, _, y_true, diurnal_base = build_direct_matrix_from_arrays(
            prep,
            orig_pos,
            h_arr,
            province_mean_map=province_mean_map,
            province_labels=province_labels,
            feature_list=DIRECT_FEATURES,
            use_proxy_for_future_day=True,
            dtype=np.float32,
        )
        res_pred = np.asarray(point_models[b_name].predict(X), dtype=float)
        y_hat = np.clip(diurnal_base + res_pred, 0.0, None)
        del X, res_pred

        # build_direct_matrix_from_arrays flattens in exact (province, origin, horizon) order
        out[b_name] = {
            "horizons": h_arr,
            "y_3d": y_true.reshape(n_prov, n_orig, n_h),
            "pred_3d": y_hat.reshape(n_prov, n_orig, n_h),
        }

    return out


def _build_symmetric_bands(
    pred_test_3d: np.ndarray,
    half_width_90: float,
    half_width_50: float,
) -> dict[str, np.ndarray]:
    """Construct non-negative, strictly monotonic symmetric 50%/90% bands around p50."""
    p50 = np.maximum(0.0, np.asarray(pred_test_3d, dtype=float))
    w90 = max(0.0, float(half_width_90))
    w50 = float(np.clip(half_width_50, 0.0, w90))

    ci90_lower = np.maximum(0.0, p50 - w90)
    ci90_upper = np.maximum(p50, p50 + w90)
    ci50_lower = np.clip(p50 - w50, ci90_lower, p50)
    ci50_upper = np.clip(p50 + w50, p50, ci90_upper)

    return {
        "pm25_p50": p50,
        "ci50_lower": ci50_lower,
        "ci50_upper": ci50_upper,
        "ci90_lower": ci90_lower,
        "ci90_upper": ci90_upper,
    }


def fit_and_predict_m0_gaussian(
    y_cal_3d: np.ndarray,
    pred_cal_3d: np.ndarray,
    pred_test_3d: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Fit parametric homoscedastic Gaussian baseline (M0) on Cal 2024 residuals."""
    res = (np.asarray(y_cal_3d, dtype=float) - np.asarray(pred_cal_3d, dtype=float)).reshape(-1)
    ddof = 1 if len(res) > 1 else 0
    s_b = float(np.std(res, ddof=ddof))
    bands = _build_symmetric_bands(pred_test_3d, Z_90 * s_b, Z_50 * s_b)
    return bands, {"sigma_gaussian": round(s_b, 6)}


def fit_and_predict_m1_split_conformal(
    y_cal_3d: np.ndarray,
    pred_cal_3d: np.ndarray,
    pred_test_3d: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Fit distribution-free homoscedastic split conformal baseline (M1) on Cal 2024."""
    abs_res = np.abs(
        np.asarray(y_cal_3d, dtype=float) - np.asarray(pred_cal_3d, dtype=float)
    ).reshape(-1)
    n = len(abs_res)
    if n == 0:
        raise ValueError("Calibration residual array cannot be empty.")

    level_90 = min(1.0, math.ceil((n + 1) * 0.90) / n)
    level_50 = min(1.0, math.ceil((n + 1) * 0.50) / n)
    q90 = float(np.quantile(abs_res, level_90, method="higher"))
    q50 = min(q90, float(np.quantile(abs_res, level_50, method="higher")))

    bands = _build_symmetric_bands(pred_test_3d, q90, q50)
    return bands, {"q90_abs": round(q90, 6), "q50_abs": round(q50, 6)}


def _assert_bands_valid(model_name: str, bands: Mapping[str, np.ndarray], expected_shape: tuple[int, int, int]) -> None:
    """Enforce finiteness, non-negativity, and monotonic nesting on assembled tensors."""
    for key in BAND_KEYS:
        arr = bands[key]
        if arr.shape != expected_shape:
            raise AssertionError(f"{model_name}.{key} shape {arr.shape} != expected {expected_shape}")
        if not np.isfinite(arr).all():
            raise AssertionError(f"{model_name}.{key} contains non-finite values.")

    if not (bands["ci90_lower"] >= 0.0).all():
        raise AssertionError(f"{model_name} violated non-negativity (ci90_lower < 0).")
    if not (
        (bands["ci90_lower"] <= bands["ci50_lower"]).all()
        and (bands["ci50_lower"] <= bands["pm25_p50"]).all()
        and (bands["pm25_p50"] <= bands["ci50_upper"]).all()
        and (bands["ci50_upper"] <= bands["ci90_upper"]).all()
    ):
        raise AssertionError(f"{model_name} violated monotonic quantile ordering.")


def _summarize_mask_all_models(
    y_true_3d: np.ndarray,
    model_bands: Mapping[str, Mapping[str, np.ndarray]],
    mask_3d: np.ndarray | None = None,
) -> dict[str, dict[str, float | int]]:
    """Evaluate summarize_interval_metrics across M0-M4 for an optional boolean mask."""
    out: dict[str, dict[str, float | int]] = {}
    y_slice = y_true_3d if mask_3d is None else y_true_3d[mask_3d]
    for m_name in MODEL_ORDER:
        if mask_3d is None:
            b_slice = model_bands[m_name]
        else:
            b_slice = {k: model_bands[m_name][k][mask_3d] for k in BAND_KEYS}
        out[m_name] = summarize_interval_metrics(y_slice, b_slice, alpha=0.10)
    return out


def run_wilcoxon_suite(
    daily_winkler_by_model: Mapping[str, np.ndarray],
    *,
    target_model: str = "M4",
    baselines: Sequence[str] = ("M0", "M1", "M2", "M3"),
) -> dict[str, dict[str, Any]]:
    """Run paired one-sided Wilcoxon tests (target < baseline) with Holm-Bonferroni correction."""
    w_target = np.asarray(daily_winkler_by_model[target_model], dtype=float).reshape(-1)
    records: list[tuple[str, dict[str, Any]]] = []

    for base in baselines:
        w_base = np.asarray(daily_winkler_by_model[base], dtype=float).reshape(-1)
        if w_base.shape != w_target.shape:
            raise ValueError(
                f"Length mismatch in Wilcoxon suite: {target_model}={w_target.shape}, {base}={w_base.shape}"
            )

        diff = w_target - w_base
        nz = diff[diff != 0.0]
        if len(nz) == 0:
            stat = 0.0
            p_raw = 1.0
            rank_biserial = 0.0
        else:
            res = stats.wilcoxon(diff, alternative="less", zero_method="wilcox")
            stat = float(res.statistic)
            p_raw = float(res.pvalue)
            ranks = stats.rankdata(np.abs(nz))
            w_pos = float(np.sum(ranks[nz > 0.0]))
            w_neg = float(np.sum(ranks[nz < 0.0]))
            rank_biserial = float((w_neg - w_pos) / (w_pos + w_neg))

        records.append(
            (
                f"{target_model}_vs_{base}",
                {
                    "target_model": str(target_model),
                    "baseline": str(base),
                    "n_days": int(len(diff)),
                    "n_nonzero": int(len(nz)),
                    "statistic": stat,
                    "p_raw": p_raw,
                    "p_value": p_raw,
                    "rank_biserial": rank_biserial,
                    "mean_diff": float(np.mean(diff)) if len(diff) > 0 else 0.0,
                    "median_diff": float(np.median(diff)) if len(diff) > 0 else 0.0,
                },
            )
        )

    m = len(records)
    order = sorted(range(m), key=lambda i: records[i][1]["p_raw"])
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        adj = min(1.0, (m - rank_i) * float(records[idx][1]["p_raw"]))
        running_max = max(running_max, adj)
        p_holm = min(1.0, running_max)
        records[idx][1]["p_holm"] = p_holm
        records[idx][1]["significant_05"] = bool(p_holm < 0.05)

    return {key: val for key, val in records}


def _reduce_peak_24h(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim == 3:
        return np.max(a, axis=2).reshape(-1)
    if a.ndim == 2:
        return np.max(a, axis=1).reshape(-1)
    if a.ndim == 1:
        return a.reshape(-1)
    raise ValueError(f"Expected 1D/2D/3D array for 24h peak evaluation, got shape {a.shape}")


def evaluate_cost_sensitive_alerting(
    y_true_24h: np.ndarray,
    triggers_24h: Mapping[str, np.ndarray],
    *,
    thresholds: Sequence[float] = ALERT_THRESHOLDS,
    cost_ratios: Sequence[int] = COST_RATIOS,
) -> dict[str, Any]:
    """Evaluate 24h-peak exceedance confusion matrices and asymmetric decision costs."""
    y_peak = _reduce_peak_24h(y_true_24h)
    n_events = int(len(y_peak))
    trig_peaks = {str(name): _reduce_peak_24h(arr) for name, arr in triggers_24h.items()}

    for name, arr in trig_peaks.items():
        if len(arr) != n_events:
            raise ValueError(f"Trigger {name} event count {len(arr)} != ground truth {n_events}")

    out: dict[str, Any] = {}
    for thresh in thresholds:
        t_val = float(thresh)
        t_key = str(t_val)
        y_exceed = y_peak >= t_val

        trig_results: dict[str, Any] = {}
        for trig_name, trig_peak in trig_peaks.items():
            pred_alert = trig_peak >= t_val
            tp = int(np.sum(pred_alert & y_exceed))
            fp = int(np.sum(pred_alert & ~y_exceed))
            fn = int(np.sum(~pred_alert & y_exceed))
            tn = int(np.sum(~pred_alert & ~y_exceed))

            recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            f1 = (
                float(2.0 * precision * recall / (precision + recall))
                if (precision + recall) > 0.0
                else 0.0
            )
            cost_map = {
                str(int(kappa)): float((float(kappa) * fn + 1.0 * fp) / max(n_events, 1))
                for kappa in cost_ratios
            }
            trig_results[trig_name] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "recall": recall,
                "precision": precision,
                "f1": f1,
                "expected_cost_by_ratio": cost_map,
            }

        out[t_key] = {
            "threshold_ugm3": t_val,
            "n_events": n_events,
            "n_positives": int(np.sum(y_exceed)),
            "base_rate": float(np.mean(y_exceed)) if n_events > 0 else 0.0,
            "triggers": trig_results,
        }
    return out


def _sanitize_for_json(obj: Any, *, allow_non_finite_as_null: bool = True) -> Any:
    """Convert NumPy scalars/arrays recursively and validate finiteness before json.dumps."""
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_json(v, allow_non_finite_as_null=allow_non_finite_as_null) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v, allow_non_finite_as_null=allow_non_finite_as_null) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist(), allow_non_finite_as_null=allow_non_finite_as_null)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            if allow_non_finite_as_null:
                return None
            raise ValueError(f"Non-finite float encountered in JSON payload: {val}")
        return val
    return obj


def _assert_all_finite_metrics(section: Any, path: str = "root") -> None:
    """Verify every numeric scalar in the 2025 benchmark report is finite."""
    if isinstance(section, Mapping):
        for k, v in section.items():
            _assert_all_finite_metrics(v, f"{path}.{k}")
    elif isinstance(section, (list, tuple)):
        for i, v in enumerate(section):
            _assert_all_finite_metrics(v, f"{path}[{i}]")
    elif isinstance(section, (float, np.floating)):
        if not math.isfinite(float(section)):
            raise AssertionError(f"Non-finite metric at {path}: {section}")


def _simulate_quantile_models_test2025(
    cal_q_arrays: Mapping[str, Mapping[str, Any]],
    test_q_arrays: Mapping[str, Mapping[str, Any]],
    test_origins: pd.DatetimeIndex,
    provs: Sequence[str],
) -> tuple[
    dict[str, dict[str, dict[str, np.ndarray]]],
    dict[str, Any],
    dict[str, Any],
]:
    """Tune M3/M4 on Cal 2024 OOF CV and run clean cold-start Test 2025 simulation for M2/M3/M4."""
    print("\n[Cal 2024 OOF] Tuning M3 (CQR + Delayed ACI, sigma=1)...")
    cal_m3, diag_m3 = tune_and_fit_calibration(
        cal_q_arrays, lambda_grid=(0.0,), use_volatility=False
    )

    print("\n[Cal 2024 OOF] Tuning M4 (CQR + Delayed ACI + Hotspot Volatility)...")
    cal_m4, diag_m4 = tune_and_fit_calibration(cal_q_arrays, use_volatility=True)

    s_hs_cal = float(cal_m4["volatility"]["s_hs_cal"])
    s_frp_cal = float(cal_m4["volatility"]["s_frp_cal"])

    bucket_sims: dict[str, dict[str, dict[str, np.ndarray]]] = {m: {} for m in ("M2", "M3", "M4")}
    for b_name, _, _ in HORIZON_BUCKETS:
        tb = test_q_arrays[b_name]
        v_cal_m3 = np.asarray(
            [cal_m3["volatility"]["v_cal_by_province_bucket"][p][b_name] for p in provs],
            dtype=float,
        )
        v_cal_m4 = np.asarray(
            [cal_m4["volatility"]["v_cal_by_province_bucket"][p][b_name] for p in provs],
            dtype=float,
        )

        # M2: Static Asymmetric CQR fitted on full Cal 2024 (identical to cal_m3["buckets"] w/ gamma=0)
        bucket_sims["M2"][b_name] = simulate_causal_bucket_aci(
            tb["y_3d"],
            tb["q_4d"],
            tb["hs_72h"],
            tb["frp_72h"],
            tb["horizons"],
            cal_m3["buckets"][b_name],
            s_hs_cal=s_hs_cal,
            s_frp_cal=s_frp_cal,
            v_cal_by_prov=v_cal_m3,
            lambda_b=0.0,
            gamma_b=0.0,
            use_volatility=False,
            origins=test_origins,
        )
        # M3: CQR + Delayed ACI (cold-start alpha=0.05/0.05)
        bucket_sims["M3"][b_name] = simulate_causal_bucket_aci(
            tb["y_3d"],
            tb["q_4d"],
            tb["hs_72h"],
            tb["frp_72h"],
            tb["horizons"],
            cal_m3["buckets"][b_name],
            s_hs_cal=s_hs_cal,
            s_frp_cal=s_frp_cal,
            v_cal_by_prov=v_cal_m3,
            lambda_b=0.0,
            gamma_b=float(cal_m3["aci"]["gamma_by_bucket"][b_name]),
            use_volatility=False,
            origins=test_origins,
        )
        # M4: Proposed CQR + Delayed ACI + Causal Hotspot Volatility (cold-start)
        bucket_sims["M4"][b_name] = simulate_causal_bucket_aci(
            tb["y_3d"],
            tb["q_4d"],
            tb["hs_72h"],
            tb["frp_72h"],
            tb["horizons"],
            cal_m4["buckets"][b_name],
            s_hs_cal=s_hs_cal,
            s_frp_cal=s_frp_cal,
            v_cal_by_prov=v_cal_m4,
            lambda_b=float(cal_m4["volatility"]["lambda_by_bucket"][b_name]),
            gamma_b=float(cal_m4["aci"]["gamma_by_bucket"][b_name]),
            use_volatility=True,
            origins=test_origins,
        )

    return bucket_sims, {"cal": cal_m3, "oof": diag_m3}, {"cal": cal_m4, "oof": diag_m4}


def _print_markdown_summary(report: Mapping[str, Any]) -> None:
    """Print readable Markdown summary tables for overall, regimes, seasons, Wilcoxon, and alerting."""
    print("\n=== Probabilistic Ablation Benchmark (Test 2025: 481,152 points) ===")
    print("| Model | PICP_90 | CovErr_90 | LowerMiss | UpperMiss | MPIW_90 | Winkler_90 | PICP_50 | AvgPinball |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in MODEL_ORDER:
        r = report["overall"][m]
        print(
            f"| {m} | {r['picp_90']:.4f} | {r['cov_err_90']:.4f} | {r['lower_miss_90']:.4f} | "
            f"{r['upper_miss_90']:.4f} | {r['mpiw_90']:.2f} | {r['winkler_90']:.2f} | "
            f"{r['picp_50']:.4f} | {r['avg_pinball']:.3f} |"
        )

    print("\n=== By PM2.5 Regime (Winkler_90 / PICP_90 / MPIW_90) ===")
    print("| Regime | Model | n_samples | PICP_90 | UpperMiss | MPIW_90 | Winkler_90 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for reg in ("lt_37_5", "37_5_to_75_0", "gt_75_0"):
        for m in MODEL_ORDER:
            r = report["by_regime"][reg][m]
            print(
                f"| {reg} | {m} | {r['n_samples']:,} | {r['picp_90']:.4f} | "
                f"{r['upper_miss_90']:.4f} | {r['mpiw_90']:.2f} | {r['winkler_90']:.2f} |"
            )

    print("\n=== By Target Season ===")
    print("| Season | Model | n_samples | PICP_90 | MPIW_90 | Winkler_90 |")
    print("|---|---|---:|---:|---:|---:|")
    for seas in ("burning_jan_apr", "non_burning_may_dec"):
        for m in MODEL_ORDER:
            r = report["by_season"][seas][m]
            print(
                f"| {seas} | {m} | {r['n_samples']:,} | {r['picp_90']:.4f} | "
                f"{r['mpiw_90']:.2f} | {r['winkler_90']:.2f} |"
            )

    print("\n=== Paired Wilcoxon Signed-Rank Tests (M4 < Baseline, Holm-Bonferroni) ===")
    print("| Scope | Comparison | n_days | p_raw | p_holm | Sig(0.05) | RankBiserial | MedianDiff |")
    print("|---|---|---:|---:|---:|:---:|---:|---:|")
    for scope_name in ("overall", "burning_jan_apr"):
        for comp, r in report["wilcoxon_tests"][scope_name].items():
            print(
                f"| {scope_name} | {comp} | {r['n_days']} | {r['p_raw']:.3e} | {r['p_holm']:.3e} | "
                f"{r['significant_05']} | {r['rank_biserial']:.3f} | {r['median_diff']:.3f} |"
            )

    print("\n=== Cost-Sensitive 24h-Peak Alerting (Test 2025: 2,864 events) ===")
    print("| Threshold | Trigger | Recall | Precision | F1 | Cost(k=1) | Cost(k=2) | Cost(k=5) | Cost(k=10) |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for t_key in ("37.5", "75.0"):
        trigs = report["cost_sensitive_alerting"][t_key]["triggers"]
        for trig_name, r in trigs.items():
            c = r["expected_cost_by_ratio"]
            print(
                f"| {t_key} | {trig_name} | {r['recall']:.3f} | {r['precision']:.3f} | {r['f1']:.3f} | "
                f"{c['1']:.4f} | {c['2']:.4f} | {c['5']:.4f} | {c['10']:.4f} |"
            )


def run_benchmark_probabilistic(
    data_path: Path | str = DEFAULT_DATA_PATH,
    output_json: Path | str = DEFAULT_OUTPUT_JSON,
    *,
    point_max_depth: int = POINT_MAX_DEPTH,
    point_cv_cap: int = POINT_CV_CAP,
    quantile_max_depth: int = QUANTILE_MAX_DEPTH,
    quantile_cv_cap: int = QUANTILE_CV_CAP,
) -> dict[str, Any]:
    """Execute full leak-free M0-M4 offline ablation benchmark and save JSON summary."""
    t_start = time.time()
    resolved_data = _resolve_path(data_path)
    resolved_out = _resolve_output_path(output_json)

    print(f"[Load] Reading dataset from {resolved_data} ...")
    df = pd.read_csv(resolved_data, parse_dates=["Datetime"])
    province_mean_map_2023 = compute_province_mean_map_2023(df, train_end=TRAIN_END)
    print(f"[Encoder] Computed strict <= {TRAIN_END} province means for {len(province_mean_map_2023)} provinces.")

    prep = prepare_direct_feature_arrays(df, provinces=PROVINCES)
    provs: list[str] = list(prep["provs"])
    del df

    cal_origins = pd.date_range(start=CAL_START_ORIGIN, end=CAL_LAST_ORIGIN, freq="24h")
    test_origins = pd.date_range(start=TEST_START_ORIGIN, end=TEST_LAST_ORIGIN, freq="24h")

    # 1. Point XGBoost baseline (M0 & M1) trained strictly on Train 2023 via 4-fold Blocked CV
    print(f"\n[Train Point 2023] 4-fold Blocked CV (depth={point_max_depth}, cap={point_cv_cap})...")
    point_models, point_train_summary = train_point_models_2023(
        prep,
        province_mean_map=province_mean_map_2023,
        province_labels=PROVINCE_LABELS,
        max_depth=point_max_depth,
        cv_cap=point_cv_cap,
    )
    cal_pt_arrays = precompute_point_bucket_arrays(
        prep, cal_origins, point_models, province_mean_map=province_mean_map_2023
    )
    test_pt_arrays = precompute_point_bucket_arrays(
        prep, test_origins, point_models, province_mean_map=province_mean_map_2023
    )
    del point_models

    m0_params: dict[str, Any] = {}
    m1_params: dict[str, Any] = {}
    point_bucket_preds: dict[str, dict[str, dict[str, np.ndarray]]] = {"M0": {}, "M1": {}}
    for b_name, _, _ in HORIZON_BUCKETS:
        yc = cal_pt_arrays[b_name]["y_3d"]
        pc = cal_pt_arrays[b_name]["pred_3d"]
        pt = test_pt_arrays[b_name]["pred_3d"]
        m0_bands, m0_p = fit_and_predict_m0_gaussian(yc, pc, pt)
        m1_bands, m1_p = fit_and_predict_m1_split_conformal(yc, pc, pt)
        point_bucket_preds["M0"][b_name] = m0_bands
        point_bucket_preds["M1"][b_name] = m1_bands
        m0_params[b_name] = m0_p
        m1_params[b_name] = m1_p

    point_pred_24h = np.concatenate(
        [test_pt_arrays["h1_6"]["pred_3d"], test_pt_arrays["h7_24"]["pred_3d"]], axis=2
    )
    del cal_pt_arrays, test_pt_arrays

    # 2. Multi-Quantile XGBoost (M2, M3, M4) trained strictly on Train 2023
    print(
        f"\n[Train Quantile 2023] 4-fold Blocked CV "
        f"(depth={quantile_max_depth}, cap={quantile_cv_cap})..."
    )
    q_models, quantile_train_summary = train_quantile_models(
        prep,
        province_mean_map=province_mean_map_2023,
        province_labels=PROVINCE_LABELS,
        max_depth=quantile_max_depth,
        cv_cap=quantile_cv_cap,
    )
    cal_q_arrays = precompute_bucket_arrays(
        prep, cal_origins, q_models, province_mean_map=province_mean_map_2023
    )
    test_q_arrays = precompute_bucket_arrays(
        prep, test_origins, q_models, province_mean_map=province_mean_map_2023
    )
    del q_models, prep

    q_bucket_sims, m3_info, m4_info = _simulate_quantile_models_test2025(
        cal_q_arrays, test_q_arrays, test_origins, provs
    )
    del cal_q_arrays

    # 3. Assemble unified (n_prov, n_orig, 168) tensors across all 5 models
    y_true_3d = np.concatenate([test_q_arrays[b]["y_3d"] for b, _, _ in HORIZON_BUCKETS], axis=2)
    del test_q_arrays

    expected_shape = (len(provs), len(test_origins), 168)
    if y_true_3d.shape != expected_shape or not np.isfinite(y_true_3d).all():
        raise AssertionError(f"Unexpected or non-finite ground truth tensor: {y_true_3d.shape}")

    model_bands: dict[str, dict[str, np.ndarray]] = {}
    for m_name in MODEL_ORDER:
        src = point_bucket_preds[m_name] if m_name in ("M0", "M1") else q_bucket_sims[m_name]
        model_bands[m_name] = {
            k: np.concatenate([src[b][k] for b, _, _ in HORIZON_BUCKETS], axis=2)
            for k in BAND_KEYS
        }
        _assert_bands_valid(m_name, model_bands[m_name], expected_shape)
    del point_bucket_preds, q_bucket_sims

    # 4. Evaluate all stratification slices
    overall_metrics = _summarize_mask_all_models(y_true_3d, model_bands)

    by_bucket: dict[str, Any] = {}
    for b_name, h_lo, h_hi in HORIZON_BUCKETS:
        b_slice = {
            m: {k: model_bands[m][k][:, :, h_lo - 1 : h_hi] for k in BAND_KEYS}
            for m in MODEL_ORDER
        }
        by_bucket[b_name] = _summarize_mask_all_models(y_true_3d[:, :, h_lo - 1 : h_hi], b_slice)

    day_slices = {"day_1": slice(0, 24), "day_3": slice(48, 72), "day_7": slice(144, 168)}
    by_day: dict[str, Any] = {}
    for day_name, sl in day_slices.items():
        d_slice = {m: {k: model_bands[m][k][:, :, sl] for k in BAND_KEYS} for m in MODEL_ORDER}
        by_day[day_name] = _summarize_mask_all_models(y_true_3d[:, :, sl], d_slice)

    regime_masks = {
        "lt_37_5": y_true_3d < 37.5,
        "37_5_to_75_0": (y_true_3d >= 37.5) & (y_true_3d <= 75.0),
        "gt_75_0": y_true_3d > 75.0,
    }
    by_regime = {
        reg: _summarize_mask_all_models(y_true_3d, model_bands, mask)
        for reg, mask in regime_masks.items()
    }

    # Season classified strictly by target_datetime = origin + h month (Decision P3-3)
    target_dt_2d = (
        test_origins.to_numpy()[:, None]
        + pd.to_timedelta(np.arange(1, 169), unit="h").to_numpy()[None, :]
    )
    target_months_2d = pd.DatetimeIndex(target_dt_2d.reshape(-1)).month.to_numpy().reshape(len(test_origins), 168)
    burn_mask_3d = np.broadcast_to(np.isin(target_months_2d, [1, 2, 3, 4])[None, :, :], expected_shape)
    by_season = {
        "burning_jan_apr": _summarize_mask_all_models(y_true_3d, model_bands, burn_mask_3d),
        "non_burning_may_dec": _summarize_mask_all_models(y_true_3d, model_bands, ~burn_mask_3d),
    }

    by_province: dict[str, Any] = {}
    for p_idx, p_name in enumerate(provs):
        p_slice = {m: {k: model_bands[m][k][p_idx] for k in BAND_KEYS} for m in MODEL_ORDER}
        by_province[p_name] = _summarize_mask_all_models(y_true_3d[p_idx], p_slice)

    # 5. Paired Wilcoxon + Holm-Bonferroni tests over daily origin means
    winkler_3d_by_model = {
        m: winkler_score(
            y_true_3d, model_bands[m]["ci90_lower"], model_bands[m]["ci90_upper"], alpha=0.10
        )
        for m in MODEL_ORDER
    }
    daily_overall = {m: np.mean(winkler_3d_by_model[m], axis=(0, 2)) for m in MODEL_ORDER}
    burn_origin_mask = np.isin(test_origins.month.to_numpy(), [1, 2, 3, 4])
    daily_burning = {m: daily_overall[m][burn_origin_mask] for m in MODEL_ORDER}

    wilcoxon_tests = {
        "overall": run_wilcoxon_suite(daily_overall),
        "by_bucket": {
            b_name: run_wilcoxon_suite(
                {m: np.mean(winkler_3d_by_model[m][:, :, h_lo - 1 : h_hi], axis=(0, 2)) for m in MODEL_ORDER}
            )
            for b_name, h_lo, h_hi in HORIZON_BUCKETS
        },
        "burning_jan_apr": run_wilcoxon_suite(daily_burning),
    }
    del winkler_3d_by_model

    # 6. Cost-Sensitive 24h-peak exceedance alerting
    triggers_24h = {
        "point": point_pred_24h,
        "p50": model_bands["M4"]["pm25_p50"][:, :, :24],
    }
    for m_name in MODEL_ORDER:
        triggers_24h[f"{m_name}_ci90_upper"] = model_bands[m_name]["ci90_upper"][:, :, :24]
    cost_sensitive_alerting = evaluate_cost_sensitive_alerting(
        y_true_3d[:, :, :24], triggers_24h
    )

    elapsed = round(time.time() - t_start, 2)
    report_raw: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_period": ["2023-01-01 00:00:00", TRAIN_END],
            "calibration_period": ["2024-01-01 00:00:00", CAL_END],
            "test_period": ["2025-01-01 00:00:00", TEST_END],
            "n_test_origins": int(len(test_origins)),
            "n_provinces": int(len(provs)),
            "horizon_hours": 168,
            "n_total_points": int(y_true_3d.size),
            "province_mean_map_2023": province_mean_map_2023,
            "point_train_summary": point_train_summary,
            "quantile_train_summary": quantile_train_summary,
            "m0_params": m0_params,
            "m1_params": m1_params,
            "m3_gamma_by_bucket": m3_info["cal"]["aci"]["gamma_by_bucket"],
            "m4_lambda_by_bucket": m4_info["cal"]["volatility"]["lambda_by_bucket"],
            "m4_gamma_by_bucket": m4_info["cal"]["aci"]["gamma_by_bucket"],
            "elapsed_seconds": elapsed,
        },
        "overall": overall_metrics,
        "by_bucket": by_bucket,
        "by_day": by_day,
        "by_regime": by_regime,
        "by_season": by_season,
        "by_province": by_province,
        "wilcoxon_tests": wilcoxon_tests,
        "cost_sensitive_alerting": cost_sensitive_alerting,
    }

    report = _sanitize_for_json(report_raw, allow_non_finite_as_null=False)
    for section_key in (
        "overall",
        "by_bucket",
        "by_day",
        "by_regime",
        "by_season",
        "by_province",
        "wilcoxon_tests",
        "cost_sensitive_alerting",
    ):
        _assert_all_finite_metrics(report[section_key], section_key)

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    out_bytes = resolved_out.stat().st_size
    print(f"\n[Done] Wrote {resolved_out} ({out_bytes:,} bytes) in {elapsed:.1f}s")
    _print_markdown_summary(report)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run leak-free M0-M4 probabilistic ablation benchmark on Online Test 2025."
    )
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON))
    parser.add_argument("--point-max-depth", type=int, default=POINT_MAX_DEPTH)
    parser.add_argument("--point-cv-cap", type=int, default=POINT_CV_CAP)
    parser.add_argument("--quantile-max-depth", type=int, default=QUANTILE_MAX_DEPTH)
    parser.add_argument("--quantile-cv-cap", type=int, default=QUANTILE_CV_CAP)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_benchmark_probabilistic(
        data_path=args.data_path,
        output_json=args.output_json,
        point_max_depth=args.point_max_depth,
        point_cv_cap=args.point_cv_cap,
        quantile_max_depth=args.quantile_max_depth,
        quantile_cv_cap=args.quantile_cv_cap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
