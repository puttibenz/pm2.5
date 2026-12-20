"""Train Multi-Quantile XGBoost models, tune CQR/ACI out-of-fold, and promote .ubj bundle.

Phase 2 of the Northern Thailand PM2.5 probabilistic forecasting upgrade:
  1. Convert promoted Phase 2 point models (xgb_{bucket}.json) losslessly to .ubj
     with parity verification (< 1e-5) and idempotent re-run support.
  2. Train 5 Multi-Quantile XGBoost models (reg:quantileerror, tau={0.05,0.25,0.50,0.75,0.95})
     strictly on Train 2023 using 4-fold Blocked Temporal CV (7-day purge gap) to select
     best_n_estimators per bucket across burning & clean seasons, then refit on 100% of 2023.
  3. Precompute Cal 2024 quantile forecasts and tune (lambda_b, gamma_b) via 4-fold Quarterly
     Out-of-Fold Blocked Temporal CV + Joint 2D Grid inside Cal 2024 (zero in-sample CQR bias).
  4. Fit final conformal_calibration.json on full Cal 2024 with causal EWMA volatility.
  5. Stage all 13 artifacts in a temporary directory, enforce the <= 15.0 MiB size gate
     (with automatic n_estimators step-down), run load_model_bundle() smoke checks, and
     atomically promote on --promote (plus safe --init-aci-state).

Exports reusable pure functions (province_mean_map parameterized) for Phase 3 benchmarking.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import PROVINCE_LABELS, PROVINCE_MEAN_MAP, PROVINCES  # noqa: E402
from src.modeling.conformal import (  # noqa: E402
    DEFAULT_ALPHA_MAX,
    DEFAULT_ALPHA_MIN,
    DEFAULT_ALPHA_TARGET,
    DEFAULT_EPS_V,
    DEFAULT_ETA,
    DEFAULT_FIRE_CLIP_MAX,
    DEFAULT_SIGMA_MAX,
    DEFAULT_SIGMA_MIN,
    DEFAULT_W_VOL,
    QUANTILE_LEVELS,
    DelayedFeedbackACI,
    compute_fire_intensity,
    compute_local_sigma,
    construct_conformal_bands,
    fit_cqr_bucket_calibration,
    rearrange_quantiles,
    summarize_interval_metrics,
)
from src.modeling.train_xgboost import DIRECT_TRAIN_HORIZONS  # noqa: E402
from src.preprocessing.build_features import (  # noqa: E402
    DIRECT_FEATURES,
    HORIZON_BUCKETS,
    build_direct_matrix_from_arrays,
    load_feature_list,
    load_model_bundle,
    load_native_model,
    prepare_direct_feature_arrays,
    resolve_merged_dataset_path,
)

DEFAULT_DATA_PATH = resolve_merged_dataset_path(REPO_ROOT)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts"
DEFAULT_ACI_STATE_PATH = REPO_ROOT / "predictions" / "aci_state.json"

TRAIN_START_DATE = "2023-01-08 00:00:00"
TRAIN_LAST_ORIGIN = "2023-12-24 23:00:00"
TRAIN_END = "2023-12-31 23:00:00"
CAL_START_ORIGIN = "2024-01-01 00:00:00"
CAL_LAST_ORIGIN = "2024-12-24 00:00:00"
CAL_END = "2024-12-31 23:00:00"

PURGE_GAP_HOURS = 168
N_CV_FOLDS_TRAIN = 4
N_CV_FOLDS_CAL = 4

DEFAULT_MAX_DEPTH = 4
DEFAULT_MIN_CHILD_WEIGHT = 30
DEFAULT_LEARNING_RATE = 0.05
CV_N_ESTIMATORS_CAP = 220
MIN_N_ESTIMATORS = 40
SHRINK_CAP_SEQUENCE: tuple[int, ...] = (200, 180, 160, 140)
EMERGENCY_DEPTH = 3
EMERGENCY_CAP = 160

TARGET_ARTIFACT_BYTES = 14 * 1024 * 1024
EMERGENCY_TRIGGER_BYTES = int(14.5 * 1024 * 1024)
MAX_ARTIFACT_BYTES = 15 * 1024 * 1024

LAMBDA_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.25, 0.40)
GAMMA_GRID: tuple[float, ...] = (0.005, 0.01, 0.02, 0.03, 0.05)


def _resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        candidate = REPO_ROOT / p
        if candidate.exists():
            return candidate
    return p


def _resolve_output_dir(output_dir: Path | str) -> Path:
    p = Path(output_dir)
    if not p.is_absolute():
        return REPO_ROOT / p
    return p


def make_blocked_temporal_folds(
    origins: pd.DatetimeIndex,
    n_folds: int = 4,
    purge_hours: int = PURGE_GAP_HOURS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split sorted origin timestamps into contiguous CV folds with a target purge gap.

    Ensures zero target-window overlap in ``[t0 + 1h, t0 + purge_hours]`` between
    any training origin and any held-out validation origin in each fold.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if len(origins) < n_folds:
        raise ValueError(f"Not enough origins ({len(origins)}) for {n_folds} folds.")

    orig_dt = pd.DatetimeIndex(origins)
    if not orig_dt.is_monotonic_increasing:
        raise ValueError("origins must be sorted in ascending chronological order.")

    all_idx = np.arange(len(orig_dt), dtype=int)
    blocks = np.array_split(all_idx, n_folds)
    min_h = pd.Timedelta(hours=1)
    max_h = pd.Timedelta(hours=int(purge_hours))

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for val_idx in blocks:
        val_min_targ = orig_dt[val_idx[0]] + min_h
        val_max_targ = orig_dt[val_idx[-1]] + max_h

        tr_min_targ = orig_dt + min_h
        tr_max_targ = orig_dt + max_h
        keep_mask = (tr_max_targ < val_min_targ) | (tr_min_targ > val_max_targ)
        train_idx = all_idx[keep_mask]

        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError("Purge gap left an empty train or validation fold.")

        # Explicit causality/isolation sanity assertion
        if np.intersect1d(train_idx, val_idx).size > 0:
            raise AssertionError("Train and validation indices overlap.")

        folds.append((train_idx, val_idx.astype(int)))

    return folds


def _split_contiguous_runs(indices: np.ndarray) -> list[np.ndarray]:
    """Split a sorted 1D integer index array into contiguous runs."""
    arr = np.asarray(indices, dtype=int)
    if len(arr) == 0:
        return []
    breaks = np.where(np.diff(arr) != 1)[0] + 1
    return [seg for seg in np.split(arr, breaks) if len(seg) > 0]


def _make_quantile_estimator(
    n_estimators: int,
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    min_child_weight: int = DEFAULT_MIN_CHILD_WEIGHT,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    random_state: int = 42,
) -> XGBRegressor:
    """Construct compact multi-quantile XGBRegressor using native reg:quantileerror."""
    return XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=list(QUANTILE_LEVELS),
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        min_child_weight=int(min_child_weight),
        learning_rate=float(learning_rate),
        subsample=0.8,
        colsample_bytree=0.8,
        colsample_bylevel=0.8,
        reg_alpha=0.5,
        reg_lambda=5.0,
        tree_method="hist",
        random_state=int(random_state),
        n_jobs=-1,
    )


def _lookup_origin_positions(dt_index: pd.DatetimeIndex, origins: pd.DatetimeIndex) -> np.ndarray:
    """Resolve origin timestamps into aligned integer positions on dt_index."""
    pos = dt_index.get_indexer(origins)
    if (pos < 0).any():
        missing = origins[pos < 0][:5].tolist()
        raise ValueError(f"Origins missing from dataset grid: {missing}")
    if (pos < 168).any():
        raise ValueError("All training/calibration origins require >= 168h causal history.")
    return pos.astype(int)


def train_quantile_models(
    prep: Mapping[str, Any],
    *,
    province_mean_map: Mapping[str, float] = PROVINCE_MEAN_MAP,
    province_labels: Mapping[str, int] | Any = PROVINCE_LABELS,
    max_depth: int = DEFAULT_MAX_DEPTH,
    cv_cap: int = CV_N_ESTIMATORS_CAP,
    fixed_n_estimators_by_bucket: Mapping[str, int] | None = None,
    buckets_to_train: Sequence[str] | None = None,
    existing_models: Mapping[str, XGBRegressor] | None = None,
    existing_summary: Mapping[str, Any] | None = None,
) -> tuple[dict[str, XGBRegressor], dict[str, Any]]:
    """Train 5 Multi-Quantile XGBoost bucket models strictly on Train 2023.

    When ``fixed_n_estimators_by_bucket`` is None, selects ``best_n_estimators`` per bucket
    via 4-fold Blocked Temporal CV (7-day purge gap) inside 2023 across all seasons, then
    refits on 100% of Train 2023.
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

    target_set = set(buckets_to_train) if buckets_to_train is not None else {b for b, _, _ in HORIZON_BUCKETS}
    models: dict[str, XGBRegressor] = dict(existing_models or {})
    prev_buckets = dict((existing_summary or {}).get("buckets", {}))
    bucket_info: dict[str, Any] = dict(prev_buckets)

    t_all = time.time()
    for b_name, h_lo, h_hi in HORIZON_BUCKETS:
        if b_name not in target_set and b_name in models:
            continue

        t_b = time.time()
        h_tr = DIRECT_TRAIN_HORIZONS[b_name]
        h_va = np.arange(h_lo, h_hi + 1, dtype=int)

        cv_min_loss: float | None = None
        if fixed_n_estimators_by_bucket is not None:
            best_n = max(MIN_N_ESTIMATORS, int(fixed_n_estimators_by_bucket[b_name]))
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
                m_fold = _make_quantile_estimator(cv_cap, max_depth=max_depth)
                m_fold.fit(X_f_tr, y_f_tr, eval_set=[(X_f_va, y_f_va)], verbose=False)
                curve = np.asarray(m_fold.evals_result()["validation_0"]["quantile"], dtype=float)
                fold_curves.append(curve)
                del X_f_tr, y_f_tr, X_f_va, y_f_va, m_fold

            mean_curve = np.mean(np.stack(fold_curves, axis=0), axis=0)
            best_idx = int(np.argmin(mean_curve))
            best_n = max(MIN_N_ESTIMATORS, best_idx + 1)
            cv_min_loss = float(mean_curve[best_idx])

        # Refit final production bucket model on 100% of Train 2023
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
        final_model = _make_quantile_estimator(best_n, max_depth=max_depth)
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
            "cv_min_quantile_loss": cv_min_loss,
            "train_seconds": elapsed_b,
        }
        cv_msg = f"{cv_min_loss:.4f}" if cv_min_loss is not None else "fixed"
        print(
            f"  [Q:{b_name:7s}] h={h_lo:3d}..{h_hi:3d} | depth={max_depth} "
            f"n_est={best_n:3d} | CV pinball={cv_msg} | rows={n_rows_full:,} | {elapsed_b:.1f}s"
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


def precompute_bucket_arrays(
    prep: Mapping[str, Any],
    origins: pd.DatetimeIndex,
    quantile_models: Mapping[str, XGBRegressor],
    *,
    province_mean_map: Mapping[str, float] = PROVINCE_MEAN_MAP,
    province_labels: Mapping[str, int] | Any = PROVINCE_LABELS,
    buckets_to_compute: Sequence[str] | None = None,
    existing_arrays: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Precompute reshaped (n_prov, n_orig, n_h, ...) quantile predictions for a date grid."""
    dt_index: pd.DatetimeIndex = prep["dt_index"]
    orig_idx = pd.DatetimeIndex(origins)
    orig_pos = _lookup_origin_positions(dt_index, orig_idx)

    provs: list[str] = list(prep["provs"])
    n_prov = len(provs)
    n_orig = len(orig_idx)

    hs_72h = prep["arr"]["hotspot_roll_sum_72h"][:, orig_pos].astype(float)
    frp_72h = prep["arr"]["frp_roll_sum_72h"][:, orig_pos].astype(float)

    target_set = set(buckets_to_compute) if buckets_to_compute is not None else {b for b, _, _ in HORIZON_BUCKETS}
    out: dict[str, dict[str, Any]] = dict(existing_arrays or {})

    for b_name, h_lo, h_hi in HORIZON_BUCKETS:
        if b_name not in target_set and b_name in out:
            continue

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
        q_res = np.asarray(quantile_models[b_name].predict(X), dtype=float)
        if q_res.ndim != 2 or q_res.shape[1] != len(QUANTILE_LEVELS):
            raise ValueError(
                f"Quantile model {b_name} returned shape {q_res.shape}, expected (*, 5)."
            )
        q_rearranged = rearrange_quantiles(diurnal_base[:, None] + q_res)
        del X, q_res

        # build_direct_matrix_from_arrays flattens in exact (province, origin, horizon) order
        y_3d = y_true.reshape(n_prov, n_orig, n_h)
        q_4d = q_rearranged.reshape(n_prov, n_orig, n_h, len(QUANTILE_LEVELS))

        out[b_name] = {
            "provs": provs,
            "origins": orig_idx,
            "horizons": h_arr,
            "y_3d": y_3d,
            "q_4d": q_4d,
            "hs_72h": hs_72h,
            "frp_72h": frp_72h,
        }

    return out


def _build_lag_slices(horizons: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Precompute Boolean horizon masks maturing at daily lag d_lag in {1..7}."""
    h_arr = np.asarray(horizons, dtype=int)
    slices: list[tuple[int, np.ndarray]] = []
    for lag_d in range(1, 8):
        mask = (h_arr > 24 * (lag_d - 1)) & (h_arr <= 24 * lag_d)
        if mask.any():
            slices.append((lag_d, mask))
    return slices


def compute_causal_ewma_vol_trajectory(
    y_3d: np.ndarray,
    p50_3d: np.ndarray,
    horizons: np.ndarray,
    v_init: np.ndarray,
    *,
    eta: float = DEFAULT_ETA,
) -> np.ndarray:
    """Track causal per-province EWMA residual scale over consecutive daily origins.

    ``v_traj[p, d]`` uses strictly matured errors whose ``target_datetime <= origin[d]``.
    """
    n_prov, n_orig, _ = y_3d.shape
    v_ema = np.asarray(v_init, dtype=float).copy()
    v_traj = np.empty((n_prov, n_orig), dtype=float)
    lag_slices = _build_lag_slices(horizons)
    eta_val = float(eta)

    for d in range(n_orig):
        if d > 0:
            for p in range(n_prov):
                err_chunks = [
                    np.abs(y_3d[p, d - lag_d, mask] - p50_3d[p, d - lag_d, mask])
                    for lag_d, mask in lag_slices
                    if d - lag_d >= 0
                ]
                if err_chunks:
                    mae_batch = float(np.mean(np.concatenate(err_chunks)))
                    v_ema[p] = (1.0 - eta_val) * v_ema[p] + eta_val * mae_batch
        v_traj[:, d] = v_ema

    return v_traj


def simulate_causal_bucket_aci(
    y_3d: np.ndarray,
    q_4d: np.ndarray,
    hs_72h: np.ndarray,
    frp_72h: np.ndarray,
    horizons: np.ndarray,
    bucket_cal: Mapping[str, Any],
    *,
    s_hs_cal: float,
    s_frp_cal: float,
    v_cal_by_prov: np.ndarray,
    lambda_b: float,
    gamma_b: float,
    use_volatility: bool = True,
    alpha_target: float = DEFAULT_ALPHA_TARGET,
    alpha_min: float = DEFAULT_ALPHA_MIN,
    alpha_max: float = DEFAULT_ALPHA_MAX,
    eta: float = DEFAULT_ETA,
    origins: pd.DatetimeIndex | None = None,
) -> dict[str, np.ndarray]:
    """Run causal daily Delayed-Feedback ACI simulation over contiguous daily origins.

    Shared single source of truth for Phase 2 OOF CV tuning and Phase 3 M2/M3/M4 backtesting.
    """
    n_prov, n_orig, n_h, _ = q_4d.shape
    if y_3d.shape != (n_prov, n_orig, n_h):
        raise ValueError(f"Shape mismatch: y_3d={y_3d.shape}, q_4d={q_4d.shape}")

    half_alpha = float(alpha_target) / 2.0
    a_min = float(alpha_min)
    a_max = float(alpha_max)
    gam = float(gamma_b)
    eta_val = float(eta)
    lam = float(lambda_b)

    alpha_lo = np.full(n_prov, half_alpha, dtype=float)
    alpha_hi = np.full(n_prov, half_alpha, dtype=float)
    v_ema = np.asarray(v_cal_by_prov, dtype=float).copy()

    fire_2d = (
        compute_fire_intensity(hs_72h, frp_72h, s_hs_cal, s_frp_cal)
        if use_volatility
        else np.zeros((n_prov, n_orig), dtype=float)
    )
    lag_slices = _build_lag_slices(horizons)

    p50_out = np.empty((n_prov, n_orig, n_h), dtype=float)
    lo50_out = np.empty((n_prov, n_orig, n_h), dtype=float)
    hi50_out = np.empty((n_prov, n_orig, n_h), dtype=float)
    lo90_out = np.empty((n_prov, n_orig, n_h), dtype=float)
    hi90_out = np.empty((n_prov, n_orig, n_h), dtype=float)
    alpha_lo_used = np.empty((n_prov, n_orig), dtype=float)
    alpha_hi_used = np.empty((n_prov, n_orig), dtype=float)
    sigma_used = np.empty((n_prov, n_orig), dtype=float)

    for d in range(n_orig):
        # Step A: Causal Delayed-Feedback Maturity Update (strictly target_datetime <= origin[d])
        if d > 0:
            if origins is not None:
                t0 = origins[d]
                for lag_d, mask in lag_slices:
                    if d - lag_d >= 0:
                        max_h = int(horizons[mask].max())
                        if origins[d - lag_d] + pd.Timedelta(hours=max_h) > t0:
                            raise AssertionError("Causality violation: immature horizon consumed.")

            for p in range(n_prov):
                y_chunks: list[np.ndarray] = []
                p50_chunks: list[np.ndarray] = []
                lo90_chunks: list[np.ndarray] = []
                hi90_chunks: list[np.ndarray] = []
                for lag_d, mask in lag_slices:
                    d_prev = d - lag_d
                    if d_prev < 0:
                        continue
                    y_chunks.append(y_3d[p, d_prev, mask])
                    p50_chunks.append(p50_out[p, d_prev, mask])
                    lo90_chunks.append(lo90_out[p, d_prev, mask])
                    hi90_chunks.append(hi90_out[p, d_prev, mask])

                if y_chunks:
                    y_mat = np.concatenate(y_chunks)
                    p50_mat = np.concatenate(p50_chunks)
                    lo90_mat = np.concatenate(lo90_chunks)
                    hi90_mat = np.concatenate(hi90_chunks)

                    if gam > 0.0:
                        err_lo = float(np.mean(y_mat < lo90_mat))
                        err_hi = float(np.mean(y_mat > hi90_mat))
                        alpha_lo[p] = float(
                            np.clip(alpha_lo[p] + gam * (half_alpha - err_lo), a_min, a_max)
                        )
                        alpha_hi[p] = float(
                            np.clip(alpha_hi[p] + gam * (half_alpha - err_hi), a_min, a_max)
                        )

                    if use_volatility:
                        mae_batch = float(np.mean(np.abs(y_mat - p50_mat)))
                        v_ema[p] = (1.0 - eta_val) * v_ema[p] + eta_val * mae_batch

        # Step B: Issue conformal forecast bands at day d
        for p in range(n_prov):
            sig_p = (
                float(compute_local_sigma(v_ema[p], v_cal_by_prov[p], fire_2d[p, d], lam))
                if use_volatility
                else 1.0
            )
            bands = construct_conformal_bands(
                q_4d[p, d],
                bucket_cal,
                sigma=sig_p,
                alpha_lo=float(alpha_lo[p]),
                alpha_hi=float(alpha_hi[p]),
                alpha_target=alpha_target,
                alpha_min=a_min,
            )
            p50_out[p, d] = bands["pm25_p50"]
            lo50_out[p, d] = bands["ci50_lower"]
            hi50_out[p, d] = bands["ci50_upper"]
            lo90_out[p, d] = bands["ci90_lower"]
            hi90_out[p, d] = bands["ci90_upper"]
            alpha_lo_used[p, d] = alpha_lo[p]
            alpha_hi_used[p, d] = alpha_hi[p]
            sigma_used[p, d] = sig_p

    return {
        "pm25_p50": p50_out,
        "ci50_lower": lo50_out,
        "ci50_upper": hi50_out,
        "ci90_lower": lo90_out,
        "ci90_upper": hi90_out,
        "alpha_lo_used": alpha_lo_used,
        "alpha_hi_used": alpha_hi_used,
        "sigma_used": sigma_used,
    }


def _compute_segmented_causal_sigma(
    y_3d: np.ndarray,
    p50_3d: np.ndarray,
    hs_72h: np.ndarray,
    frp_72h: np.ndarray,
    horizons: np.ndarray,
    indices: np.ndarray,
    *,
    v_cal_by_prov: np.ndarray,
    s_hs_cal: float,
    s_frp_cal: float,
    lambda_b: float,
    eta: float = DEFAULT_ETA,
) -> np.ndarray:
    """Compute causal sigma on a subset of daily indices, resetting EWMA across purge gaps."""
    n_prov = y_3d.shape[0]
    n_h = len(horizons)
    pos_map = {int(orig_i): loc_i for loc_i, orig_i in enumerate(indices)}
    sigma_sub = np.empty((n_prov, len(indices), n_h), dtype=float)

    for seg in _split_contiguous_runs(indices):
        v_traj_seg = compute_causal_ewma_vol_trajectory(
            y_3d[:, seg, :],
            p50_3d[:, seg, :],
            horizons,
            v_cal_by_prov,
            eta=eta,
        )
        fire_seg = compute_fire_intensity(hs_72h[:, seg], frp_72h[:, seg], s_hs_cal, s_frp_cal)
        sig_seg = compute_local_sigma(
            v_traj_seg,
            v_cal_by_prov[:, None],
            fire_seg,
            lambda_b,
        )
        for seg_j, orig_i in enumerate(seg):
            sigma_sub[:, pos_map[int(orig_i)], :] = sig_seg[:, seg_j : seg_j + 1]

    return sigma_sub


def _fit_bucket_cal_on_fold(
    b_data: Mapping[str, Any],
    train_idx: np.ndarray,
    *,
    s_hs_fold: float,
    s_frp_fold: float,
    v_cal_fold: np.ndarray,
    lambda_b: float,
    use_volatility: bool,
) -> dict[str, Any]:
    y_tr = b_data["y_3d"][:, train_idx, :]
    q_tr = b_data["q_4d"][:, train_idx, :, :]
    if use_volatility:
        sig_tr = _compute_segmented_causal_sigma(
            b_data["y_3d"],
            b_data["q_4d"][:, :, :, 2],
            b_data["hs_72h"],
            b_data["frp_72h"],
            b_data["horizons"],
            train_idx,
            v_cal_by_prov=v_cal_fold,
            s_hs_cal=s_hs_fold,
            s_frp_cal=s_frp_fold,
            lambda_b=lambda_b,
        )
        sig_flat = sig_tr.reshape(-1)
    else:
        sig_flat = np.ones(y_tr.size, dtype=float)

    return fit_cqr_bucket_calibration(y_tr.reshape(-1), q_tr.reshape(-1, len(QUANTILE_LEVELS)), sig_flat)


def tune_and_fit_calibration(
    cal_arrays: Mapping[str, Mapping[str, Any]],
    *,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    gamma_grid: Sequence[float] = GAMMA_GRID,
    n_folds: int = N_CV_FOLDS_CAL,
    purge_hours: int = PURGE_GAP_HOURS,
    use_volatility: bool = True,
    alpha_target: float = DEFAULT_ALPHA_TARGET,
    alpha_min: float = DEFAULT_ALPHA_MIN,
    alpha_max: float = DEFAULT_ALPHA_MAX,
    eta: float = DEFAULT_ETA,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Tune (lambda_b, gamma_b) via 4-fold OOF Blocked CV inside Cal 2024, then fit full Cal 2024."""
    first_bucket = next(iter(cal_arrays.values()))
    cal_origins: pd.DatetimeIndex = first_bucket["origins"]
    provs: list[str] = list(first_bucket["provs"])

    folds = make_blocked_temporal_folds(cal_origins, n_folds=n_folds, purge_hours=purge_hours)
    lam_candidates = tuple(float(v) for v in lambda_grid) if use_volatility else (0.0,)
    gam_candidates = tuple(float(v) for v in gamma_grid)

    # Precompute strictly fold-local fire scales and baseline MAEs for every fold k
    fold_stats: list[dict[str, Any]] = []
    hs_all = first_bucket["hs_72h"]
    frp_all = first_bucket["frp_72h"]
    for train_idx, val_idx in folds:
        hs_tr_log = np.log1p(np.maximum(hs_all[:, train_idx], 0.0))
        frp_tr_log = np.log1p(np.maximum(frp_all[:, train_idx], 0.0))
        s_hs_fold = max(float(np.percentile(hs_tr_log, 90)), 1.0)
        s_frp_fold = max(float(np.percentile(frp_tr_log, 90)), 1.0)

        v_cal_fold: dict[str, np.ndarray] = {}
        for b_name, _, _ in HORIZON_BUCKETS:
            b_data = cal_arrays[b_name]
            p50_3d = b_data["q_4d"][:, :, :, 2]
            abs_err = np.abs(b_data["y_3d"][:, train_idx, :] - p50_3d[:, train_idx, :])
            v_cal_fold[b_name] = np.mean(abs_err, axis=(1, 2))

        fold_stats.append(
            {
                "train_idx": train_idx,
                "val_idx": val_idx,
                "s_hs_fold": s_hs_fold,
                "s_frp_fold": s_frp_fold,
                "v_cal_fold": v_cal_fold,
            }
        )

    best_lambda: dict[str, float] = {}
    best_gamma: dict[str, float] = {}
    oof_diagnostics: dict[str, Any] = {}

    for b_name, _, _ in HORIZON_BUCKETS:
        b_data = cal_arrays[b_name]
        y_3d = b_data["y_3d"]
        q_4d = b_data["q_4d"]
        horizons = b_data["horizons"]
        y_oof_all = np.concatenate([y_3d[:, fs["val_idx"], :].reshape(-1) for fs in fold_stats])

        best_key: tuple[float, float, float, float] | None = None
        best_pair: tuple[float, float] = (lam_candidates[0], gam_candidates[0])
        best_metrics: dict[str, Any] = {}
        all_candidates: list[dict[str, Any]] = []

        for lam in lam_candidates:
            fold_cals = [
                _fit_bucket_cal_on_fold(
                    b_data,
                    fs["train_idx"],
                    s_hs_fold=fs["s_hs_fold"],
                    s_frp_fold=fs["s_frp_fold"],
                    v_cal_fold=fs["v_cal_fold"][b_name],
                    lambda_b=lam,
                    use_volatility=use_volatility,
                )
                for fs in fold_stats
            ]

            for gam in gam_candidates:
                fold_bands = []
                for k_idx, fs in enumerate(fold_stats):
                    val_idx = fs["val_idx"]
                    sim = simulate_causal_bucket_aci(
                        y_3d[:, val_idx, :],
                        q_4d[:, val_idx, :, :],
                        hs_all[:, val_idx],
                        frp_all[:, val_idx],
                        horizons,
                        fold_cals[k_idx],
                        s_hs_cal=fs["s_hs_fold"],
                        s_frp_cal=fs["s_frp_fold"],
                        v_cal_by_prov=fs["v_cal_fold"][b_name],
                        lambda_b=lam,
                        gamma_b=gam,
                        use_volatility=use_volatility,
                        alpha_target=alpha_target,
                        alpha_min=alpha_min,
                        alpha_max=alpha_max,
                        eta=eta,
                        origins=cal_origins[val_idx],
                    )
                    fold_bands.append(sim)

                oof_bands = {
                    k: np.concatenate([fb[k].reshape(-1) for fb in fold_bands])
                    for k in ("pm25_p50", "ci50_lower", "ci50_upper", "ci90_lower", "ci90_upper")
                }
                metrics = summarize_interval_metrics(y_oof_all, oof_bands, alpha=alpha_target)
                obj = float(metrics["winkler_90"]) + 50.0 * abs(float(metrics["picp_90"]) - (1.0 - alpha_target))

                cand_record = {
                    "lambda": lam,
                    "gamma": gam,
                    "objective": round(obj, 5),
                    "winkler_90": round(float(metrics["winkler_90"]), 5),
                    "picp_90": round(float(metrics["picp_90"]), 5),
                    "mpiw_90": round(float(metrics["mpiw_90"]), 5),
                    "picp_50": round(float(metrics["picp_50"]), 5),
                }
                all_candidates.append(cand_record)

                sort_key = (obj, float(metrics["winkler_90"]), lam, gam)
                if best_key is None or sort_key < best_key:
                    best_key = sort_key
                    best_pair = (lam, gam)
                    best_metrics = cand_record

        best_lambda[b_name] = float(best_pair[0])
        best_gamma[b_name] = float(best_pair[1])
        oof_diagnostics[b_name] = {
            "selected": best_metrics,
            "n_candidates_evaluated": len(all_candidates),
        }
        print(
            f"  [Cal OOF:{b_name:7s}] lambda={best_pair[0]:.2f} gamma={best_pair[1]:.3f} | "
            f"PICP90={best_metrics['picp_90']:.3f} MPIW90={best_metrics['mpiw_90']:.2f} "
            f"Winkler90={best_metrics['winkler_90']:.2f}"
        )

    # Final full-Cal 2024 artifact fit AFTER (lambda_b, gamma_b) are locked
    s_hs_cal = max(float(np.percentile(np.log1p(np.maximum(hs_all, 0.0)), 90)), 1.0)
    s_frp_cal = max(float(np.percentile(np.log1p(np.maximum(frp_all, 0.0)), 90)), 1.0)

    v_cal_by_province_bucket: dict[str, dict[str, float]] = {p: {} for p in provs}
    buckets_cal: dict[str, dict[str, Any]] = {}

    for b_name, _, _ in HORIZON_BUCKETS:
        b_data = cal_arrays[b_name]
        y_3d = b_data["y_3d"]
        q_4d = b_data["q_4d"]
        horizons = b_data["horizons"]

        v_cal_vec = np.mean(np.abs(y_3d - q_4d[:, :, :, 2]), axis=(1, 2))
        for p_idx, p_name in enumerate(provs):
            v_cal_by_province_bucket[p_name][b_name] = round(float(v_cal_vec[p_idx]), 6)

        if use_volatility:
            v_traj_full = compute_causal_ewma_vol_trajectory(
                y_3d, q_4d[:, :, :, 2], horizons, v_cal_vec, eta=eta
            )
            fire_full = compute_fire_intensity(hs_all, frp_all, s_hs_cal, s_frp_cal)
            sig_2d = compute_local_sigma(v_traj_full, v_cal_vec[:, None], fire_full, best_lambda[b_name])
            sig_flat = np.broadcast_to(sig_2d[:, :, None], y_3d.shape).reshape(-1)
        else:
            sig_flat = np.ones(y_3d.size, dtype=float)

        buckets_cal[b_name] = fit_cqr_bucket_calibration(
            y_3d.reshape(-1),
            q_4d.reshape(-1, len(QUANTILE_LEVELS)),
            sig_flat,
            grid_size=1001,
        )

    calibration_payload: dict[str, Any] = {
        "schema_version": 1,
        "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_period": ["2023-01-01 00:00:00", TRAIN_END],
        "calibration_period": ["2024-01-01 00:00:00", CAL_END],
        "alpha_target": float(alpha_target),
        "quantiles": list(QUANTILE_LEVELS),
        "prob_grid_size": 1001,
        "volatility": {
            "eta": float(eta),
            "w_vol": float(DEFAULT_W_VOL),
            "eps_v": float(DEFAULT_EPS_V),
            "sigma_min": float(DEFAULT_SIGMA_MIN),
            "sigma_max": float(DEFAULT_SIGMA_MAX),
            "fire_clip_max": float(DEFAULT_FIRE_CLIP_MAX),
            "s_hs_cal": round(s_hs_cal, 6),
            "s_frp_cal": round(s_frp_cal, 6),
            "lambda_by_bucket": best_lambda,
            "v_cal_by_province_bucket": v_cal_by_province_bucket,
        },
        "aci": {
            "alpha_min": float(alpha_min),
            "alpha_max": float(alpha_max),
            "gamma_by_bucket": best_gamma,
        },
        "buckets": buckets_cal,
    }
    return calibration_payload, oof_diagnostics


def load_or_convert_point_models_to_ubj(
    artifacts_dir: Path,
    staging_models_dir: Path,
    X_parity_sample: np.ndarray,
    *,
    parity_tol: float = 1e-5,
) -> dict[str, dict[str, Any]]:
    """Stage all 5 point models as .ubj, converting legacy .json models with parity checks.

    Never mutates ``artifacts_dir``. Legacy .json files are deleted only after promotion.
    """
    src_models_dir = Path(artifacts_dir) / "models"
    dst_models_dir = Path(staging_models_dir)
    dst_models_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, dict[str, Any]] = {}
    for b_name, _, _ in HORIZON_BUCKETS:
        json_path = src_models_dir / f"xgb_{b_name}.json"
        ubj_path = src_models_dir / f"xgb_{b_name}.ubj"
        staged_ubj = dst_models_dir / f"xgb_{b_name}.ubj"

        if json_path.exists():
            m_json = load_native_model(json_path)
            m_json.save_model(str(staged_ubj))
            m_ubj = load_native_model(staged_ubj)
            pred_json = np.asarray(m_json.predict(X_parity_sample), dtype=float)
            pred_ubj = np.asarray(m_ubj.predict(X_parity_sample), dtype=float)
            max_diff = float(np.max(np.abs(pred_json - pred_ubj)))
            if max_diff >= parity_tol:
                raise AssertionError(
                    f"Point model parity check failed for {b_name}: max_diff={max_diff:.3e}"
                )
            report[b_name] = {
                "source": "json_converted",
                "max_abs_diff": max_diff,
                "ubj_bytes": int(staged_ubj.stat().st_size),
            }
        elif ubj_path.exists():
            shutil.copy2(ubj_path, staged_ubj)
            m_ubj = load_native_model(staged_ubj)
            if int(getattr(m_ubj, "n_features_in_", len(DIRECT_FEATURES))) != len(DIRECT_FEATURES):
                raise ValueError(
                    f"Existing .ubj point model {ubj_path} has unexpected n_features_in_={m_ubj.n_features_in_}"
                )
            report[b_name] = {
                "source": "ubj_existing",
                "max_abs_diff": 0.0,
                "ubj_bytes": int(staged_ubj.stat().st_size),
            }
        else:
            raise FileNotFoundError(
                f"Neither {json_path} nor {ubj_path} exists for point bucket {b_name!r}."
            )

    return report


def _write_manifest_exact_size(
    target_dir: Path,
    *,
    is_default_artifacts: bool,
    cal_filename: str = "conformal_calibration.json",
) -> dict[str, Any]:
    """Write v3 model_manifest.json with converged exact on-disk artifact_size_bytes."""
    prefix = "artifacts/" if is_default_artifacts else ""
    manifest_path = target_dir / "model_manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 3,
        "model_type": "direct_residual",
        "architecture": "direct_multi_horizon_residual_xgboost_cqr_aci",
        "feature_list_path": f"{prefix}feature_list.json",
        "horizon_buckets": [
            {"name": b_name, "min_h": int(lo), "max_h": int(hi)}
            for b_name, lo, hi in HORIZON_BUCKETS
        ],
        "models": {
            b_name: f"{prefix}models/xgb_{b_name}.ubj" for b_name, _, _ in HORIZON_BUCKETS
        },
        "quantiles": list(QUANTILE_LEVELS),
        "quantile_models": {
            b_name: f"{prefix}models/xgb_q_{b_name}.ubj" for b_name, _, _ in HORIZON_BUCKETS
        },
        "calibration_path": f"{prefix}{cal_filename}",
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_size_bytes": 0,
    }

    for _ in range(4):
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        total_bytes = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
        if manifest["artifact_size_bytes"] == total_bytes:
            break
        manifest["artifact_size_bytes"] = int(total_bytes)

    return manifest


def _stage_and_enforce_size_budget(
    prep: Mapping[str, Any],
    cal_origins: pd.DatetimeIndex,
    source_artifacts_dir: Path,
    staging_dir: Path,
    *,
    province_mean_map: Mapping[str, float],
    province_labels: Mapping[str, int] | Any,
    max_depth: int,
    cv_cap: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build complete 13-file staged bundle, enforcing <= 14 MiB target and <= 15 MiB hard gate."""
    staging_models_dir = staging_dir / "models"
    staging_models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage feature_list.json
    src_feat_path = source_artifacts_dir / "feature_list.json"
    feature_list = load_feature_list(src_feat_path) if src_feat_path.exists() else list(DIRECT_FEATURES)
    (staging_dir / "feature_list.json").write_text(
        json.dumps(list(feature_list), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 2. Prepare small deterministic sample for lossless .json -> .ubj parity verification
    sample_pos = _lookup_origin_positions(prep["dt_index"], cal_origins[:2])
    X_parity, _, _, _ = build_direct_matrix_from_arrays(
        prep,
        sample_pos,
        np.array([1, 2, 3, 4, 5, 6], dtype=int),
        province_mean_map=province_mean_map,
        province_labels=province_labels,
        feature_list=DIRECT_FEATURES,
        use_proxy_for_future_day=True,
        dtype=np.float32,
    )
    point_report = load_or_convert_point_models_to_ubj(
        source_artifacts_dir, staging_models_dir, X_parity
    )

    def _save_calibrate_and_measure(
        buckets_changed: Sequence[str] | None,
        prev_cal_arrays: Mapping[str, dict[str, Any]] | None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any], int]:
        to_save = HORIZON_BUCKETS if buckets_changed is None else [
            item for item in HORIZON_BUCKETS if item[0] in set(buckets_changed)
        ]
        for b_name, _, _ in to_save:
            q_models[b_name].save_model(str(staging_models_dir / f"xgb_q_{b_name}.ubj"))
        updated_arrays = precompute_bucket_arrays(
            prep,
            cal_origins,
            q_models,
            province_mean_map=province_mean_map,
            province_labels=province_labels,
            buckets_to_compute=buckets_changed,
            existing_arrays=prev_cal_arrays,
        )
        cal_payload, oof_diag = tune_and_fit_calibration(updated_arrays, use_volatility=True)
        (staging_dir / "conformal_calibration.json").write_text(
            json.dumps(cal_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        man = _write_manifest_exact_size(staging_dir, is_default_artifacts=False)
        return updated_arrays, cal_payload, oof_diag, man, int(man["artifact_size_bytes"])

    # 3. Initial Train 2023 quantile training
    print(f"\n[Stage 1] Training Multi-Quantile models on Train 2023 (4-fold Blocked CV, depth={max_depth}, cap={cv_cap})...")
    q_models, train_summary = train_quantile_models(
        prep,
        province_mean_map=province_mean_map,
        province_labels=province_labels,
        max_depth=max_depth,
        cv_cap=cv_cap,
    )
    print("\n[Stage 2] Precomputing Cal 2024 quantile predictions & running 4-fold OOF CV...")
    cal_arrays, calibration_payload, oof_diagnostics, manifest, total_bytes = _save_calibrate_and_measure(
        None, None
    )
    print(f"\n[Size Check] Initial staged size: {total_bytes:,} bytes ({total_bytes / 1048576:.2f} MiB)")

    # 4. Auto-shrink loop if total_bytes > TARGET_ARTIFACT_BYTES (14.0 MiB)
    if total_bytes > TARGET_ARTIFACT_BYTES:
        for cap in SHRINK_CAP_SEQUENCE:
            over_buckets = [
                b_name
                for b_name, _, _ in HORIZON_BUCKETS
                if int(train_summary["buckets"][b_name]["n_estimators"]) > cap
            ]
            if not over_buckets:
                continue
            print(f"[Auto-Shrink] Exceeded 14.0 MiB -> stepping buckets {over_buckets} down to cap={cap}...")
            fixed_map = {b: cap for b in over_buckets}
            q_models, train_summary = train_quantile_models(
                prep,
                province_mean_map=province_mean_map,
                province_labels=province_labels,
                max_depth=max_depth,
                cv_cap=cap,
                fixed_n_estimators_by_bucket=fixed_map,
                buckets_to_train=over_buckets,
                existing_models=q_models,
                existing_summary=train_summary,
            )
            cal_arrays, calibration_payload, oof_diagnostics, manifest, total_bytes = _save_calibrate_and_measure(
                over_buckets, cal_arrays
            )
            print(f"[Auto-Shrink] Cap={cap} staged size: {total_bytes:,} bytes ({total_bytes / 1048576:.2f} MiB)")
            if total_bytes <= TARGET_ARTIFACT_BYTES:
                break

    # 5. Emergency depth=3 fallback if still above 14.5 MiB (or 15.0 MiB)
    if total_bytes > EMERGENCY_TRIGGER_BYTES:
        print(
            f"[Emergency Fallback] Staged size {total_bytes / 1048576:.2f} MiB > 14.5 MiB -> "
            f"retraining with max_depth={EMERGENCY_DEPTH}, cap={EMERGENCY_CAP}..."
        )
        fixed_emerg = {
            b_name: min(int(train_summary["buckets"][b_name]["n_estimators"]), EMERGENCY_CAP)
            for b_name, _, _ in HORIZON_BUCKETS
        }
        q_models, train_summary = train_quantile_models(
            prep,
            province_mean_map=province_mean_map,
            province_labels=province_labels,
            max_depth=EMERGENCY_DEPTH,
            cv_cap=EMERGENCY_CAP,
            fixed_n_estimators_by_bucket=fixed_emerg,
        )
        cal_arrays, calibration_payload, oof_diagnostics, manifest, total_bytes = _save_calibrate_and_measure(
            None, None
        )
        print(f"[Emergency Fallback] Staged size: {total_bytes:,} bytes ({total_bytes / 1048576:.2f} MiB)")

    if total_bytes > MAX_ARTIFACT_BYTES:
        raise RuntimeError(
            f"Staged artifacts size {total_bytes:,} bytes exceeds hard gate {MAX_ARTIFACT_BYTES:,} bytes."
        )

    # 6. Staged load_model_bundle() smoke test BEFORE modifying real artifacts_dir
    staged_bundle = load_model_bundle(staging_dir)
    if staged_bundle["model_type"] != "direct_residual":
        raise AssertionError(f"Expected model_type='direct_residual', got {staged_bundle['model_type']!r}")
    if len(staged_bundle["models"]) != len(HORIZON_BUCKETS) or len(staged_bundle["quantile_models"]) != len(HORIZON_BUCKETS):
        raise AssertionError("Staged bundle missing one or more bucket models.")
    if staged_bundle["quantiles"] != list(QUANTILE_LEVELS) or staged_bundle["calibration"] is None:
        raise AssertionError("Staged bundle missing quantiles or calibration payload.")

    smoke_pred = np.asarray(staged_bundle["quantile_models"]["h1_6"].predict(X_parity[:5]), dtype=float)
    if smoke_pred.shape != (5, len(QUANTILE_LEVELS)) or not np.isfinite(smoke_pred).all():
        raise AssertionError(f"Staged quantile prediction smoke test failed: shape={smoke_pred.shape}")

    print("[Smoke Test] Staged load_model_bundle() & quantile predict verified cleanly.")
    return manifest, calibration_payload, train_summary, {"point_report": point_report, "oof": oof_diagnostics}


def _promote_staging_to_output(staging_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Promote validated staged artifacts into output_dir and remove legacy .json point models."""
    resolved_out = _resolve_output_dir(output_dir)
    out_models = resolved_out / "models"
    out_models.mkdir(parents=True, exist_ok=True)
    is_default = resolved_out.resolve() == DEFAULT_OUTPUT_DIR.resolve()

    # Copy validated non-manifest files first
    shutil.copy2(staging_dir / "feature_list.json", resolved_out / "feature_list.json")
    shutil.copy2(staging_dir / "conformal_calibration.json", resolved_out / "conformal_calibration.json")
    for b_name, _, _ in HORIZON_BUCKETS:
        for fname in (f"xgb_{b_name}.ubj", f"xgb_q_{b_name}.ubj"):
            src = staging_dir / "models" / fname
            tmp_dst = out_models / f"{fname}.tmp"
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, out_models / fname)

    # Delete legacy .json point models ONLY after all 10 .ubj files exist on disk
    for b_name, _, _ in HORIZON_BUCKETS:
        legacy_json = out_models / f"xgb_{b_name}.json"
        if legacy_json.exists():
            legacy_json.unlink()

    final_manifest = _write_manifest_exact_size(resolved_out, is_default_artifacts=is_default)
    if int(final_manifest["artifact_size_bytes"]) > MAX_ARTIFACT_BYTES:
        raise RuntimeError(
            f"Promoted artifacts size {final_manifest['artifact_size_bytes']:,} bytes exceeds 15 MiB gate."
        )

    # Final verification on promoted directory
    promoted_bundle = load_model_bundle(resolved_out)
    if promoted_bundle["model_type"] != "direct_residual" or len(promoted_bundle["quantile_models"]) != 5:
        raise AssertionError("Post-promotion bundle verification failed.")

    return final_manifest


def safe_init_aci_state(
    aci_path: Path | str,
    calibration: Mapping[str, Any],
    *,
    force_reset: bool = False,
    provinces: Sequence[str] = PROVINCES,
) -> bool:
    """Safely initialize predictions/aci_state.json without clobbering live n_updates > 0."""
    target = Path(aci_path)
    if target.exists() and target.stat().st_size > 0 and not force_reset:
        existing = json.loads(target.read_text(encoding="utf-8"))
        live_states = []
        for prov, b_map in existing.get("provinces", {}).items():
            if not isinstance(b_map, Mapping):
                continue
            for b_name, st in b_map.items():
                if isinstance(st, Mapping) and int(st.get("n_updates", 0)) > 0:
                    live_states.append(f"{prov}/{b_name}(n={st['n_updates']})")
        if live_states:
            raise RuntimeError(
                f"Refusing to overwrite {target} with {len(live_states)} live ACI states "
                f"(first: {live_states[0]}). Pass --force-reset-aci to overwrite intentionally."
            )

    aci = DelayedFeedbackACI.from_calibration(calibration, provinces=provinces)
    aci.save(target)
    return True


def run_phase2_pipeline(
    *,
    data_path: Path | str = DEFAULT_DATA_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    aci_state_path: Path | str = DEFAULT_ACI_STATE_PATH,
    promote: bool = False,
    init_aci_state: bool = False,
    force_reset_aci: bool = False,
    max_depth: int = DEFAULT_MAX_DEPTH,
    cv_cap: int = CV_N_ESTIMATORS_CAP,
) -> dict[str, Any]:
    """Execute Phase 2 multi-quantile training, OOF calibration, and optional promotion."""
    resolved_data = _resolve_repo_path(data_path)
    resolved_out = _resolve_output_dir(output_dir)

    print(f"[Load] Reading dataset strictly up to {CAL_END} from {resolved_data}...")
    df = pd.read_csv(resolved_data)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    # Structural zero-test-leakage boundary: exclude >= 2025-01-01 rows completely
    df = df[df["Datetime"] <= pd.Timestamp(CAL_END)].copy()
    df["date"] = df["Datetime"].dt.normalize()
    df = df.sort_values(["Province", "Datetime"]).reset_index(drop=True)

    prep = prepare_direct_feature_arrays(df, provinces=PROVINCES)
    cal_origins = pd.date_range(start=CAL_START_ORIGIN, end=CAL_LAST_ORIGIN, freq="D")

    with tempfile.TemporaryDirectory() as tmpdir:
        staging_dir = Path(tmpdir)
        staged_manifest, calibration_payload, train_summary, diagnostics = _stage_and_enforce_size_budget(
            prep,
            cal_origins,
            resolved_out,
            staging_dir,
            province_mean_map=PROVINCE_MEAN_MAP,
            province_labels=PROVINCE_LABELS,
            max_depth=max_depth,
            cv_cap=cv_cap,
        )

        final_manifest = staged_manifest
        if promote:
            print(f"\n[Promote] Swapping validated v3 bundle into {resolved_out}...")
            final_manifest = _promote_staging_to_output(staging_dir, resolved_out)
            sz = int(final_manifest["artifact_size_bytes"])
            print(f"[Promote] Complete! Total artifacts/: {sz:,} bytes ({sz / 1048576:.2f} MiB)")
        else:
            sz = int(staged_manifest["artifact_size_bytes"])
            print(
                f"\n[Dry-Run] Skipping promotion (pass --promote to write {resolved_out}). "
                f"Staged size={sz:,} bytes ({sz / 1048576:.2f} MiB)."
            )

    aci_initialized = False
    if init_aci_state:
        resolved_aci = _resolve_output_dir(aci_state_path)
        aci_initialized = safe_init_aci_state(
            resolved_aci, calibration_payload, force_reset=force_reset_aci
        )
        print(f"[ACI Init] Saved 40 initialized states to {resolved_aci}.")

    return {
        "manifest": final_manifest,
        "train_summary": train_summary,
        "diagnostics": diagnostics,
        "promoted": bool(promote),
        "aci_initialized": aci_initialized,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Phase 2 Multi-Quantile XGBoost bundle and OOF CQR calibration."
    )
    parser.add_argument("--data-path", type=str, default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--aci-state-path", type=str, default=str(DEFAULT_ACI_STATE_PATH))
    parser.add_argument("--promote", action="store_true", help="Promote staged .ubj bundle into output-dir.")
    parser.add_argument("--init-aci-state", action="store_true", help="Initialize predictions/aci_state.json.")
    parser.add_argument(
        "--force-reset-aci",
        action="store_true",
        help="Allow overwriting predictions/aci_state.json even when n_updates > 0.",
    )
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--cv-cap", type=int, default=CV_N_ESTIMATORS_CAP)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_phase2_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        aci_state_path=args.aci_state_path,
        promote=args.promote,
        init_aci_state=args.init_aci_state,
        force_reset_aci=args.force_reset_aci,
        max_depth=args.max_depth,
        cv_cap=args.cv_cap,
    )


if __name__ == "__main__":
    main()
