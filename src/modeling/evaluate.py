"""Evaluate PM2.5 forecasting models in 1-step and rolling-origin 2025 multi-horizon modes.

Supports all Phase 2 candidate architectures on ``data/processed/openmeteo_firms_merged.csv``:
  - ``recursive``: 1-step model rolled out autoregressively for 168h
  - ``residual_recursive``: 1-step residual model predicting PM2.5(t) - PM2.5(t - 24h) rolled out for 168h
  - ``direct_residual``: 5 horizon-bucket direct residual models predicting
    PM2.5(t0 + h) - diurnal_baseline(t0, h)
  - ``bundle`` (default): automatically loads ``artifacts/model_manifest.json``
    (or falls back to ``artifacts/xgb_pm25.json``) via ``load_model_bundle()``.

Saves structured results to ``data/processed/backtest_metrics.json`` and prints Markdown tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import (  # noqa: E402
    FIRE_LAGS,
    FIRE_ROLL_WINDOWS,
    LAG_HOURS,
    MODEL_HAZE_MONTHS,
    PROVINCE_LABELS,
    PROVINCE_MEAN_MAP,
    PROVINCES,
    WINDOWS,
)
from src.preprocessing.build_features import (  # noqa: E402
    DIRECT_FEATURES,
    HORIZON_BUCKETS,
    TARGET,
    build_direct_horizon_features,
    build_direct_matrix_from_arrays,
    build_features_batch,
    build_features_single_row,
    compute_diurnal_baseline,
    load_feature_list,
    load_model_bundle,
    load_native_model,
    prepare_direct_feature_arrays,
    resolve_merged_dataset_path,
)

TRAIN_END = "2024-06-30 23:00:00"
VAL_END = "2024-12-31 23:00:00"
TEST_START = "2025-01-01 00:00:00"
HORIZON_HOURS = 168

DEFAULT_DATA_PATH = resolve_merged_dataset_path(REPO_ROOT)
DEFAULT_OUTPUT_JSON = REPO_ROOT / "data" / "processed" / "backtest_metrics.json"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts"


def _resolve_path(path: Path | str) -> Path:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        candidate = REPO_ROOT / p
        if candidate.exists():
            return candidate
    return p


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    *,
    include_mape: bool = False,
    include_n: bool = False,
) -> dict[str, float | int]:
    """Compute clipped (>= 0) MAE, RMSE (via sqrt), R2, and optionally MAPE."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    out: dict[str, float | int] = {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "r2": float(r2_score(yt, yp)),
    }
    if include_mape:
        out["mape"] = float(np.mean(np.abs((yt - yp) / (yt + 1e-8))) * 100.0)
    if include_n:
        out["n_samples"] = int(len(yt))
    return out


def _summarize_2025_horizons(
    y_true_fut: np.ndarray,
    preds_model: np.ndarray,
    preds_persistence: np.ndarray,
    preds_diurnal: np.ndarray,
) -> dict[str, Any]:
    """Summarize Day 1, Day 3, and Day 7 metrics matching backtest_metrics.json schema."""
    horizon_specs = [
        ("day_1", "1-24", 0, 24, 24),
        ("day_3", "49-72", 48, 72, 72),
        ("day_7", "145-168", 144, 168, 168),
    ]
    model_preds = {
        "xgboost": preds_model,
        "persistence": preds_persistence,
        "diurnal_persistence": preds_diurnal,
    }

    results: dict[str, Any] = {}
    for key, win_label, start_idx, end_idx, exact_h in horizon_specs:
        yt_win = y_true_fut[:, start_idx:end_idx].reshape(-1)
        yt_exact = y_true_fut[:, exact_h - 1]
        day_block: dict[str, Any] = {
            "window_hours": win_label,
            "exact_horizon_h": exact_h,
            "n_samples": int(len(yt_win)),
            "n_exact_samples": int(len(yt_exact)),
        }
        for model_name, pred_arr in model_preds.items():
            yp_win = pred_arr[:, start_idx:end_idx].reshape(-1)
            yp_exact = pred_arr[:, exact_h - 1]
            day_block[model_name] = {
                "window": compute_regression_metrics(yt_win, yp_win),
                "exact_h": compute_regression_metrics(yt_exact, yp_exact),
            }
        results[key] = day_block
    return results


def evaluate_one_step(
    df: pd.DataFrame,
    model: Any,
    feature_list: list[str],
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
    *,
    is_residual: bool = False,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Run Mode (A): 1-step (teacher-forced) evaluation across splits and scopes."""
    df_train_raw = df[df["Datetime"] <= train_end].copy()
    df_val_raw = df[(df["Datetime"] > train_end) & (df["Datetime"] <= val_end)].copy()
    df_test_raw = df[df["Datetime"] > val_end].copy()

    df_train_feat = build_features_batch(
        df_train_raw,
        history_df=None,
        province_mean_map=PROVINCE_MEAN_MAP,
        province_labels=PROVINCE_LABELS,
    ).dropna(subset=feature_list)
    df_val_feat = build_features_batch(
        df_val_raw,
        history_df=df_train_raw,
        province_mean_map=PROVINCE_MEAN_MAP,
        province_labels=PROVINCE_LABELS,
    ).dropna(subset=feature_list)
    history_for_test = pd.concat([df_train_raw, df_val_raw], ignore_index=True)
    df_test_feat = build_features_batch(
        df_test_raw,
        history_df=history_for_test,
        province_mean_map=PROVINCE_MEAN_MAP,
        province_labels=PROVINCE_LABELS,
    ).dropna(subset=feature_list)

    splits = {
        "train": df_train_feat,
        "validation": df_val_feat,
        "test": df_test_feat,
    }

    all_8: dict[str, dict[str, float | int]] = {}
    chiang_mai: dict[str, dict[str, float | int]] = {}

    for split_name, feat_df in splits.items():
        raw_pred = model.predict(feat_df[feature_list])
        if is_residual:
            raw_pred = feat_df["pm25_lag_24h"].to_numpy(dtype=float) + raw_pred
        preds = np.clip(raw_pred, 0.0, None)
        all_8[split_name] = compute_regression_metrics(
            feat_df[TARGET], preds, include_mape=True, include_n=True
        )
        cm_mask = (feat_df["Province"] == "Chiang Mai").to_numpy()
        chiang_mai[split_name] = compute_regression_metrics(
            feat_df.loc[cm_mask, TARGET],
            preds[cm_mask],
            include_mape=True,
            include_n=True,
        )

    return {
        "all_8_provinces": all_8,
        "chiang_mai": chiang_mai,
    }


def evaluate_direct_one_step(
    df: pd.DataFrame,
    models: Mapping[str, Any],
    horizon_buckets: Sequence[tuple[str, int, int]] = HORIZON_BUCKETS,
    feature_list: Sequence[str] = DIRECT_FEATURES,
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
    *,
    prep: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Evaluate 1-step-ahead (horizon_h=1) accuracy for Direct Residual using its h=1 bucket model."""
    h1_bucket = next(name for name, lo, hi in horizon_buckets if lo <= 1 <= hi)
    h1_model = models[h1_bucket]

    prepared = prep if prep is not None else prepare_direct_feature_arrays(df)
    dt_index: pd.DatetimeIndex = prepared["dt_index"]
    provs: list[str] = list(prepared["provs"])
    cm_idx = provs.index("Chiang Mai")

    # For target step t0 + 1, target timestamp is dt_index[orig_pos + 1]
    t_end = pd.Timestamp(train_end)
    v_end = pd.Timestamp(val_end)
    valid_orig = np.arange(168, len(dt_index) - 1, dtype=int)
    targ_dts = dt_index[valid_orig + 1]

    split_masks = {
        "train": targ_dts <= t_end,
        "validation": (targ_dts > t_end) & (targ_dts <= v_end),
        "test": targ_dts > v_end,
    }

    all_8: dict[str, dict[str, float | int]] = {}
    chiang_mai: dict[str, dict[str, float | int]] = {}

    for split_name, mask in split_masks.items():
        orig_pos = valid_orig[mask]
        X_split, _, y_true, db = build_direct_matrix_from_arrays(
            prepared,
            orig_pos,
            np.array([1], dtype=int),
            feature_list=feature_list,
            use_proxy_for_future_day=True,
            dtype=np.float32,
        )
        preds = np.clip(db + h1_model.predict(X_split), 0.0, None)
        all_8[split_name] = compute_regression_metrics(
            y_true, preds, include_mape=True, include_n=True
        )
        n_o = len(orig_pos)
        cm_sl = slice(cm_idx * n_o, (cm_idx + 1) * n_o)
        chiang_mai[split_name] = compute_regression_metrics(
            y_true[cm_sl], preds[cm_sl], include_mape=True, include_n=True
        )

    return {
        "all_8_provinces": all_8,
        "chiang_mai": chiang_mai,
    }


def _verify_vectorized_parity(
    df: pd.DataFrame,
    model: Any,
    feature_list: list[str],
    origins: pd.DatetimeIndex,
    vec_features_sample: np.ndarray,
    vec_preds_sample: np.ndarray,
    sample_origin: pd.Timestamp,
    sample_province: str,
    *,
    is_residual: bool = False,
) -> dict[str, float | str]:
    """Verify vectorized 168-step rollout matches build_features_single_row()."""
    if sample_origin not in origins:
        raise ValueError(f"Sample origin {sample_origin} not found in origins.")

    t0_date = sample_origin.normalize()
    df_p = df[df["Province"] == sample_province].sort_values("Datetime").reset_index(drop=True)
    recent_mask = (df_p["date"] >= t0_date - pd.Timedelta(days=3)) & (df_p["date"] <= t0_date)
    proxy_vals = df_p.loc[recent_mask, ["hotspot_count", "frp_sum", "frp_mean"]].mean()

    df_sim = (
        df_p[
            (df_p["Datetime"] >= sample_origin - pd.Timedelta(hours=170))
            & (df_p["Datetime"] <= sample_origin + pd.Timedelta(hours=HORIZON_HOURS))
        ]
        .copy()
        .reset_index(drop=True)
    )
    future_day_mask = df_sim["date"] > t0_date
    for col in ["hotspot_count", "frp_sum", "frp_mean"]:
        df_sim.loc[future_day_mask, col] = float(proxy_vals[col])
    df_sim.loc[df_sim["Datetime"] > sample_origin, "PM25"] = np.nan

    origin_idx = int(df_sim.index[df_sim["Datetime"] == sample_origin][0])
    single_feats = np.empty((HORIZON_HOURS, len(feature_list)), dtype=float)
    single_preds = np.empty(HORIZON_HOURS, dtype=float)

    for h in range(1, HORIZON_HOURS + 1):
        idx = origin_idx + h
        x_row = build_features_single_row(df_sim, idx, feature_list)
        raw_pred = float(model.predict(x_row)[0])
        if is_residual:
            raw_pred = float(df_sim.at[idx - 24, "PM25"]) + raw_pred
        pred = max(0.0, raw_pred)
        df_sim.at[idx, "PM25"] = pred
        single_feats[h - 1, :] = x_row.to_numpy(dtype=float)[0]
        single_preds[h - 1] = pred

    max_feat_diff = float(np.max(np.abs(vec_features_sample - single_feats)))
    max_pred_diff = float(np.max(np.abs(vec_preds_sample - single_preds)))

    if not np.allclose(vec_features_sample, single_feats, rtol=1e-9, atol=1e-9):
        raise AssertionError(
            f"Vectorized feature parity check failed for {sample_province} @ {sample_origin}: "
            f"max_abs_diff={max_feat_diff:.3e}"
        )
    if not np.allclose(vec_preds_sample, single_preds, rtol=1e-5, atol=1e-5):
        raise AssertionError(
            f"Vectorized prediction parity check failed for {sample_province} @ {sample_origin}: "
            f"max_abs_diff={max_pred_diff:.3e}"
        )

    return {
        "sample_origin": str(sample_origin),
        "sample_province": sample_province,
        "steps_checked": HORIZON_HOURS,
        "max_feature_abs_diff": max_feat_diff,
        "max_prediction_abs_diff": max_pred_diff,
    }


def _verify_direct_vectorized_parity(
    df: pd.DataFrame,
    models: Mapping[str, Any],
    horizon_buckets: Sequence[tuple[str, int, int]],
    feature_list: Sequence[str],
    origins: pd.DatetimeIndex,
    vec_features_sample: np.ndarray,
    vec_preds_sample: np.ndarray,
    sample_origin: pd.Timestamp,
    sample_province: str,
) -> dict[str, float | str]:
    """Verify vectorized Direct evaluation matches build_direct_horizon_features()."""
    if sample_origin not in origins:
        raise ValueError(f"Sample origin {sample_origin} not found in origins.")

    t0_date = sample_origin.normalize()
    df_p = df[df["Province"] == sample_province].sort_values("Datetime").reset_index(drop=True)
    recent_mask = (df_p["date"] >= t0_date - pd.Timedelta(days=3)) & (df_p["date"] <= t0_date)
    proxy_vals = df_p.loc[recent_mask, ["hotspot_count", "frp_sum", "frp_mean"]].mean()

    df_sim = (
        df_p[
            (df_p["Datetime"] >= sample_origin - pd.Timedelta(hours=170))
            & (df_p["Datetime"] <= sample_origin + pd.Timedelta(hours=HORIZON_HOURS))
        ]
        .copy()
        .reset_index(drop=True)
    )
    future_day_mask = df_sim["date"] > t0_date
    for col in ["hotspot_count", "frp_sum", "frp_mean"]:
        df_sim.loc[future_day_mask, col] = float(proxy_vals[col])
    df_sim.loc[df_sim["Datetime"] > sample_origin, "PM25"] = np.nan

    origin_idx = int(df_sim.index[df_sim["Datetime"] == sample_origin][0])
    horizons = np.arange(1, HORIZON_HOURS + 1, dtype=int)
    X_single = build_direct_horizon_features(
        df_sim,
        origin_idx,
        horizons=horizons,
        feature_list=feature_list,
    )
    single_feats = X_single.to_numpy(dtype=float)

    diurnal_base = X_single["diurnal_baseline_pm25"].to_numpy(dtype=float)
    single_preds = np.empty(HORIZON_HOURS, dtype=float)
    for b_name, h_lo, h_hi in horizon_buckets:
        sl = slice(h_lo - 1, h_hi)
        res_pred = models[b_name].predict(X_single.iloc[sl])
        single_preds[sl] = np.clip(diurnal_base[sl] + res_pred, 0.0, None)

    max_feat_diff = float(np.max(np.abs(vec_features_sample - single_feats)))
    max_pred_diff = float(np.max(np.abs(vec_preds_sample - single_preds)))

    if not np.allclose(vec_features_sample, single_feats, rtol=1e-7, atol=1e-7):
        raise AssertionError(
            f"Direct feature parity check failed for {sample_province} @ {sample_origin}: "
            f"max_abs_diff={max_feat_diff:.3e}"
        )
    if not np.allclose(vec_preds_sample, single_preds, rtol=1e-5, atol=1e-5):
        raise AssertionError(
            f"Direct prediction parity check failed for {sample_province} @ {sample_origin}: "
            f"max_abs_diff={max_pred_diff:.3e}"
        )

    return {
        "sample_origin": str(sample_origin),
        "sample_province": sample_province,
        "steps_checked": HORIZON_HOURS,
        "max_feature_abs_diff": max_feat_diff,
        "max_prediction_abs_diff": max_pred_diff,
    }


def evaluate_recursive_2025(
    df: pd.DataFrame,
    model: Any,
    feature_list: list[str],
    test_start: str = TEST_START,
    horizon_hours: int = HORIZON_HOURS,
    *,
    is_residual: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Mode (B): rolling-origin recursive multi-horizon backtest for Test 2025."""
    provinces = sorted(PROVINCES)
    n_prov = len(provinces)

    dt_index = df[df["Province"] == provinces[0]]["Datetime"].reset_index(drop=True)
    for prov in provinces[1:]:
        prov_dts = df[df["Province"] == prov]["Datetime"].reset_index(drop=True)
        if not (prov_dts == dt_index).all():
            raise ValueError(f"Timestamp grid mismatch for province {prov}.")

    max_dt = pd.Timestamp(dt_index.max())
    last_origin = (max_dt - pd.Timedelta(hours=horizon_hours)).floor("D")
    origins = pd.date_range(start=test_start, end=last_origin, freq="D")
    n_orig = len(origins)
    n_traj = n_orig * n_prov

    dt_to_pos = pd.Series(np.arange(len(dt_index)), index=dt_index)
    orig_pos = dt_to_pos.loc[origins].to_numpy()

    cols_needed = [
        "PM25",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "wind_speed_10m",
        "wind_direction_10m",
        "hotspot_count",
        "frp_sum",
        "frp_mean",
    ]
    arr = {
        col: np.stack(
            [df[df["Province"] == p][col].to_numpy(dtype=float) for p in provinces],
            axis=0,
        )
        for col in cols_needed
    }

    daily = (
        df.groupby(["Province", "date"], as_index=False)[
            ["hotspot_count", "frp_sum", "frp_mean"]
        ]
        .mean()
        .sort_values(["Province", "date"])
    )
    for col in ["hotspot_count", "frp_sum", "frp_mean"]:
        daily[f"proxy_{col}"] = daily.groupby("Province")[col].transform(
            lambda s: s.rolling(4, min_periods=1).mean()
        )
    proxy_lookup = daily.set_index(["Province", "date"])[
        ["proxy_hotspot_count", "proxy_frp_sum", "proxy_frp_mean"]
    ]

    h_hist = 171
    offsets = np.arange(-170, horizon_hours + 1)
    pos_grid = orig_pos[:, None] + offsets[None, :]

    traj_prov_idx = np.repeat(np.arange(n_prov), n_orig)
    traj_orig_idx = np.tile(np.arange(n_orig), n_prov)
    traj_pos = pos_grid[traj_orig_idx, :]

    pm25_all = arr["PM25"][traj_prov_idx[:, None], traj_pos].copy()
    y_true_fut = pm25_all[:, h_hist:].copy()

    # Baseline 1: persistence y_hat(t0 + h) = y(t0)
    y_t0 = pm25_all[:, h_hist - 1]
    preds_persistence = np.repeat(y_t0[:, None], horizon_hours, axis=1)

    # Baseline 2: diurnal persistence via shared compute_diurnal_baseline
    preds_diurnal = compute_diurnal_baseline(
        pm25_all, h_hist - 1, np.arange(1, horizon_hours + 1)
    )

    # Recursive XGBoost buffers (actual PM2.5 <= t0, NaN for future)
    pm25_buf = pm25_all.copy()
    pm25_buf[:, h_hist:] = np.nan

    temp_buf = arr["temperature_2m"][traj_prov_idx[:, None], traj_pos]
    rh_buf = arr["relative_humidity_2m"][traj_prov_idx[:, None], traj_pos]
    precip_buf = arr["precipitation"][traj_prov_idx[:, None], traj_pos]
    press_buf = arr["surface_pressure"][traj_prov_idx[:, None], traj_pos]
    ws_buf = arr["wind_speed_10m"][traj_prov_idx[:, None], traj_pos]
    wd_buf = arr["wind_direction_10m"][traj_prov_idx[:, None], traj_pos]

    hs_buf = arr["hotspot_count"][traj_prov_idx[:, None], traj_pos].copy()
    frp_sum_buf = arr["frp_sum"][traj_prov_idx[:, None], traj_pos].copy()
    frp_mean_buf = arr["frp_mean"][traj_prov_idx[:, None], traj_pos].copy()

    orig_dates = origins.normalize()
    p_hs = np.empty(n_traj, dtype=float)
    p_fs = np.empty(n_traj, dtype=float)
    p_fm = np.empty(n_traj, dtype=float)
    for p_i, p_name in enumerate(provinces):
        sub = proxy_lookup.loc[p_name].loc[orig_dates]
        sl = slice(p_i * n_orig, (p_i + 1) * n_orig)
        p_hs[sl] = sub["proxy_hotspot_count"].to_numpy(dtype=float)
        p_fs[sl] = sub["proxy_frp_sum"].to_numpy(dtype=float)
        p_fm[sl] = sub["proxy_frp_mean"].to_numpy(dtype=float)

    hs_buf[:, h_hist + 23 :] = p_hs[:, None]
    frp_sum_buf[:, h_hist + 23 :] = p_fs[:, None]
    frp_mean_buf[:, h_hist + 23 :] = p_fm[:, None]

    feat_idx = {feat: i for i, feat in enumerate(feature_list)}
    x_step = np.empty((n_traj, len(feature_list)), dtype=float)
    prov_label_vec = np.array([PROVINCE_LABELS[provinces[pi]] for pi in traj_prov_idx], dtype=float)
    prov_enc_vec = np.array([PROVINCE_MEAN_MAP[provinces[pi]] for pi in traj_prov_idx], dtype=float)
    step_dts_per_orig = [
        pd.DatetimeIndex(origins + pd.Timedelta(hours=h)) for h in range(1, horizon_hours + 1)
    ]

    sample_prov = "Chiang Mai"
    sample_origin = pd.Timestamp("2025-03-15 00:00:00")
    if sample_origin not in origins:
        sample_origin = origins[len(origins) // 2]
    sample_traj_idx = provinces.index(sample_prov) * n_orig + int(np.where(origins == sample_origin)[0][0])
    sample_feats = np.empty((horizon_hours, len(feature_list)), dtype=float)

    preds_xgb = np.empty((n_traj, horizon_hours), dtype=float)

    for h_idx in range(horizon_hours):
        idx = h_hist + h_idx
        dt_o = step_dts_per_orig[h_idx]
        yr = np.tile(dt_o.year.to_numpy(dtype=float), n_prov)
        mo = np.tile(dt_o.month.to_numpy(dtype=float), n_prov)
        dy = np.tile(dt_o.day.to_numpy(dtype=float), n_prov)
        hr = np.tile(dt_o.hour.to_numpy(dtype=float), n_prov)
        haze = np.isin(mo, MODEL_HAZE_MONTHS).astype(float)

        t2m = temp_buf[:, idx]
        rh = rh_buf[:, idx]
        prec = precip_buf[:, idx]
        pres = press_buf[:, idx]
        ws = ws_buf[:, idx]
        wd = wd_buf[:, idx]
        hs = hs_buf[:, idx]
        fs = frp_sum_buf[:, idx]
        fm = frp_mean_buf[:, idx]

        hs_log = np.log1p(hs)
        fs_log = np.log1p(fs)
        fm_log = np.log1p(fm)

        x_step[:, feat_idx["temperature_2m"]] = t2m
        x_step[:, feat_idx["relative_humidity_2m"]] = rh
        x_step[:, feat_idx["precipitation_log"]] = np.log1p(prec)
        x_step[:, feat_idx["surface_pressure"]] = pres
        x_step[:, feat_idx["wind_speed_10m"]] = ws
        x_step[:, feat_idx["wind_dir_sin"]] = np.sin(np.radians(wd))
        x_step[:, feat_idx["wind_dir_cos"]] = np.cos(np.radians(wd))
        x_step[:, feat_idx["hotspot_log"]] = hs_log
        x_step[:, feat_idx["frp_sum_log"]] = fs_log
        x_step[:, feat_idx["frp_mean_log"]] = fm_log
        x_step[:, feat_idx["hour_sin"]] = np.sin(2.0 * np.pi * hr / 24.0)
        x_step[:, feat_idx["hour_cos"]] = np.cos(2.0 * np.pi * hr / 24.0)
        x_step[:, feat_idx["month_sin"]] = np.sin(2.0 * np.pi * mo / 12.0)
        x_step[:, feat_idx["month_cos"]] = np.cos(2.0 * np.pi * mo / 12.0)
        x_step[:, feat_idx["day_sin"]] = np.sin(2.0 * np.pi * dy / 365.0)
        x_step[:, feat_idx["day_cos"]] = np.cos(2.0 * np.pi * dy / 365.0)
        x_step[:, feat_idx["is_haze_season"]] = haze
        x_step[:, feat_idx["year"]] = yr
        x_step[:, feat_idx["province_label"]] = prov_label_vec
        x_step[:, feat_idx["province_target_enc"]] = prov_enc_vec
        x_step[:, feat_idx["temp_x_humidity"]] = t2m * rh / 100.0
        x_step[:, feat_idx["hotspot_x_haze"]] = hs_log * haze
        x_step[:, feat_idx["frp_x_haze"]] = fs_log * haze
        x_step[:, feat_idx["wind_x_hotspot"]] = ws * hs_log

        for lag in LAG_HOURS:
            x_step[:, feat_idx[f"pm25_lag_{lag}h"]] = pm25_buf[:, idx - lag]
        for lag in FIRE_LAGS:
            hs_l = hs_buf[:, idx - lag]
            x_step[:, feat_idx[f"hotspot_lag_{lag}h"]] = hs_l
            x_step[:, feat_idx[f"frp_sum_lag_{lag}h"]] = frp_sum_buf[:, idx - lag]
            x_step[:, feat_idx[f"hotspot_log_lag_{lag}h"]] = np.log1p(hs_l)

        for w in WINDOWS:
            sl_pm = pm25_buf[:, idx - w : idx]
            x_step[:, feat_idx[f"pm25_roll_mean_{w}h"]] = sl_pm.mean(axis=1)
            x_step[:, feat_idx[f"pm25_roll_std_{w}h"]] = sl_pm.std(axis=1, ddof=1)
            x_step[:, feat_idx[f"pm25_roll_max_{w}h"]] = sl_pm.max(axis=1)

        for w in FIRE_ROLL_WINDOWS:
            x_step[:, feat_idx[f"hotspot_roll_sum_{w}h"]] = hs_buf[:, idx - w : idx].sum(axis=1)
            x_step[:, feat_idx[f"frp_roll_sum_{w}h"]] = frp_sum_buf[:, idx - w : idx].sum(axis=1)

        x_step[:, feat_idx["pm25_delta_1h"]] = pm25_buf[:, idx - 1] - pm25_buf[:, idx - 2]
        x_step[:, feat_idx["pm25_delta_24h"]] = pm25_buf[:, idx - 1] - pm25_buf[:, idx - 25]
        x_step[:, feat_idx["humidity_delta_1h"]] = rh - rh_buf[:, idx - 1]
        x_step[:, feat_idx["humidity_delta_24h"]] = rh - rh_buf[:, idx - 24]

        sample_feats[h_idx, :] = x_step[sample_traj_idx, :]
        raw_hat = model.predict(x_step)
        if is_residual:
            raw_hat = pm25_buf[:, idx - 24] + raw_hat
        y_hat = np.clip(raw_hat, 0.0, None)
        pm25_buf[:, idx] = y_hat
        preds_xgb[:, h_idx] = y_hat

    parity_info = _verify_vectorized_parity(
        df=df,
        model=model,
        feature_list=feature_list,
        origins=origins,
        vec_features_sample=sample_feats,
        vec_preds_sample=preds_xgb[sample_traj_idx, :],
        sample_origin=sample_origin,
        sample_province=sample_prov,
        is_residual=is_residual,
    )

    recursive_results = _summarize_2025_horizons(
        y_true_fut, preds_xgb, preds_persistence, np.asarray(preds_diurnal, dtype=float)
    )
    backtest_meta = {
        "origin_start": str(origins[0]),
        "origin_end": str(origins[-1]),
        "n_origins": int(n_orig),
        "n_provinces": int(n_prov),
        "n_trajectories": int(n_traj),
        "horizon_hours": int(horizon_hours),
        "hotspot_proxy_rule": (
            "3-day trailing mean (date in [t0_date - 3d, t0_date]) applied to "
            "future days (date > t0_date), matching app/predict.py"
        ),
        "meteorology_source": "observed actual meteorology for t0 + 1h .. t0 + 168h",
        "vectorized_parity_check": parity_info,
    }
    return recursive_results, backtest_meta


def evaluate_direct_2025(
    df: pd.DataFrame,
    models: Mapping[str, Any],
    horizon_buckets: Sequence[tuple[str, int, int]] = HORIZON_BUCKETS,
    feature_list: Sequence[str] = DIRECT_FEATURES,
    test_start: str = TEST_START,
    horizon_hours: int = HORIZON_HOURS,
    *,
    prep: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run rolling-origin 2025 backtest for Direct Multi-Horizon Residual bucket models."""
    prepared = prep if prep is not None else prepare_direct_feature_arrays(df)
    provinces: list[str] = list(prepared["provs"])
    dt_index: pd.DatetimeIndex = prepared["dt_index"]
    n_prov = len(provinces)

    max_dt = pd.Timestamp(dt_index.max())
    last_origin = (max_dt - pd.Timedelta(hours=horizon_hours)).floor("D")
    origins = pd.date_range(start=test_start, end=last_origin, freq="D")
    n_orig = len(origins)
    n_traj = n_orig * n_prov

    dt_to_pos = pd.Series(np.arange(len(dt_index)), index=dt_index)
    orig_pos = dt_to_pos.loc[origins].to_numpy(dtype=int)

    pm25_arr = prepared["arr"]["PM25"]
    h_hist = 171
    offsets = np.arange(-170, horizon_hours + 1)
    pos_grid = orig_pos[:, None] + offsets[None, :]
    traj_prov_idx = np.repeat(np.arange(n_prov), n_orig)
    traj_orig_idx = np.tile(np.arange(n_orig), n_prov)
    traj_pos = pos_grid[traj_orig_idx, :]

    pm25_all = pm25_arr[traj_prov_idx[:, None], traj_pos]
    y_true_fut = pm25_all[:, h_hist:]
    y_t0 = pm25_all[:, h_hist - 1]
    preds_persistence = np.repeat(y_t0[:, None], horizon_hours, axis=1)
    preds_diurnal = compute_diurnal_baseline(
        pm25_all, h_hist - 1, np.arange(1, horizon_hours + 1)
    )

    sample_prov = "Chiang Mai"
    sample_origin = pd.Timestamp("2025-03-15 00:00:00")
    if sample_origin not in origins:
        sample_origin = origins[len(origins) // 2]
    sample_prov_idx = provinces.index(sample_prov)
    sample_orig_local = int(np.where(origins == sample_origin)[0][0])
    sample_traj_idx = sample_prov_idx * n_orig + sample_orig_local

    preds_direct = np.empty((n_traj, horizon_hours), dtype=float)
    sample_feats = np.empty((horizon_hours, len(feature_list)), dtype=float)

    for b_name, h_lo, h_hi in horizon_buckets:
        horizons_b = np.arange(h_lo, h_hi + 1, dtype=int)
        n_hb = len(horizons_b)
        X_b, _, _, db_b = build_direct_matrix_from_arrays(
            prepared,
            orig_pos,
            horizons_b,
            feature_list=feature_list,
            use_proxy_for_future_day=True,
            dtype=float,
        )
        res_hat = models[b_name].predict(X_b)
        y_hat = np.clip(db_b + res_hat, 0.0, None)
        preds_direct[:, h_lo - 1 : h_hi] = y_hat.reshape(n_traj, n_hb)

        # Extract sample trajectory features for strict parity check
        X_b_3d = X_b.reshape(n_traj, n_hb, len(feature_list))
        sample_feats[h_lo - 1 : h_hi, :] = X_b_3d[sample_traj_idx, :, :]

    parity_info = _verify_direct_vectorized_parity(
        df=df,
        models=models,
        horizon_buckets=horizon_buckets,
        feature_list=feature_list,
        origins=origins,
        vec_features_sample=sample_feats,
        vec_preds_sample=preds_direct[sample_traj_idx, :],
        sample_origin=sample_origin,
        sample_province=sample_prov,
    )

    direct_results = _summarize_2025_horizons(
        y_true_fut, preds_direct, preds_persistence, np.asarray(preds_diurnal, dtype=float)
    )
    backtest_meta = {
        "origin_start": str(origins[0]),
        "origin_end": str(origins[-1]),
        "n_origins": int(n_orig),
        "n_provinces": int(n_prov),
        "n_trajectories": int(n_traj),
        "horizon_hours": int(horizon_hours),
        "hotspot_proxy_rule": (
            "3-day trailing mean (date in [t0_date - 3d, t0_date]) applied to "
            "future days (date > t0_date), matching app/predict.py"
        ),
        "meteorology_source": "observed actual meteorology for t0 + 1h .. t0 + 168h",
        "vectorized_parity_check": parity_info,
    }
    return direct_results, backtest_meta


def print_markdown_report(metrics: dict[str, Any]) -> None:
    """Print Markdown tables summarizing 1-step and 2025 backtest metrics."""
    meta = metrics["metadata"]
    model_type = meta.get("model_type", "recursive")

    print(f"\n## Mode A: 1-Step Evaluation ({model_type})\n")
    print("| Scope | Split | Samples | MAE (µg/m³) | RMSE (µg/m³) | R² | MAPE (%) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for scope_key, scope_label in [
        ("all_8_provinces", "All 8 Provinces"),
        ("chiang_mai", "Chiang Mai Only"),
    ]:
        for split_key, split_label in [
            ("train", "Train"),
            ("validation", "Validation"),
            ("test", "Test 2025"),
        ]:
            m = metrics["one_step"][scope_key][split_key]
            print(
                f"| {scope_label} | {split_label} | {m['n_samples']:,} | "
                f"{m['mae']:.3f} | {m['rmse']:.3f} | {m['r2']:.4f} | {m['mape']:.2f}% |"
            )

    print(f"\n## Mode B: Rolling-Origin 2025 Backtest ({model_type})\n")
    bt_meta = meta["recursive_backtest"]
    parity = bt_meta["vectorized_parity_check"]
    print(
        f"- Origins: `{bt_meta['origin_start']}` to `{bt_meta['origin_end']}` "
        f"({bt_meta['n_origins']} daily 00:00 origins × {bt_meta['n_provinces']} provinces = "
        f"{bt_meta['n_trajectories']:,} trajectories)"
    )
    print(
        f"- Vectorized parity ({parity['sample_province']} @ "
        f"{parity['sample_origin']}, {parity['steps_checked']} steps): "
        f"`max_feature_abs_diff={parity['max_feature_abs_diff']:.3e}`, "
        f"`max_prediction_abs_diff={parity['max_prediction_abs_diff']:.3e}`\n"
    )

    model_display = {
        "direct_residual": "XGBoost (Direct Residual)",
        "residual_recursive": "XGBoost (Residual Recursive)",
        "recursive": "XGBoost (Recursive)",
    }.get(model_type, "XGBoost")

    print("| Horizon | Slice | n_samples | Model | MAE (µg/m³) | RMSE (µg/m³) | R² |")
    print("|---|---|---:|---|---:|---:|---:|")
    for day_key, day_label in [("day_1", "Day 1"), ("day_3", "Day 3"), ("day_7", "Day 7")]:
        d = metrics["recursive_2025"][day_key]
        for slice_key, slice_label, n_val in [
            ("window", f"{d['window_hours']}h window", d["n_samples"]),
            ("exact_h", f"h={d['exact_horizon_h']}h exact", d["n_exact_samples"]),
        ]:
            for model_key, model_label in [
                ("xgboost", model_display),
                ("persistence", "Persistence"),
                ("diurnal_persistence", "Diurnal Persistence"),
            ]:
                m = d[model_key][slice_key]
                print(
                    f"| {day_label} | {slice_label} | {n_val:,} | {model_label} | "
                    f"{m['mae']:.3f} | {m['rmse']:.3f} | {m['r2']:.4f} |"
                )


def run_evaluation(
    model_path: Path | None = None,
    feature_path: Path | None = None,
    artifacts_dir: Path | None = None,
    data_path: Path = DEFAULT_DATA_PATH,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    mode: str = "bundle",
) -> dict[str, Any]:
    """Load artifacts and dataset, run 1-step + 2025 backtest, and save JSON."""
    resolved_data = _resolve_path(data_path)
    resolved_out = Path(output_json)
    if not resolved_out.is_absolute():
        resolved_out = REPO_ROOT / resolved_out

    df = pd.read_csv(resolved_data)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["date"] = df["Datetime"].dt.normalize()
    df = df.sort_values(["Province", "Datetime"]).reset_index(drop=True)

    # Preserve existing phase2_benchmark block if re-evaluating without full benchmark
    existing_phase2: dict[str, Any] | None = None
    if resolved_out.exists():
        try:
            prev = json.loads(resolved_out.read_text(encoding="utf-8"))
            if isinstance(prev.get("phase2_benchmark"), dict):
                existing_phase2 = prev["phase2_benchmark"]
        except Exception:
            existing_phase2 = None

    if model_path is not None or mode in {"recursive", "residual_recursive"}:
        model = load_native_model(model_path)
        feature_list = load_feature_list(feature_path)
        is_res = mode == "residual_recursive"
        model_type = "residual_recursive" if is_res else "recursive"
        one_step_metrics = evaluate_one_step(df, model, feature_list, is_residual=is_res)
        recursive_metrics, recursive_meta = evaluate_recursive_2025(
            df, model, feature_list, is_residual=is_res
        )
        best_iter = getattr(model, "best_iteration", None)
        try:
            n_trees = int(model.get_booster().num_boosted_rounds())
        except Exception:
            n_trees = None
        meta_extra = {
            "model_type": model_type,
            "architecture": (
                "residual_recursive_1step_xgboost" if is_res else "recursive_1step_xgboost"
            ),
            "model_path": str(model_path) if model_path is not None else "artifacts/xgb_pm25.json",
            "feature_list_path": (
                str(feature_path) if feature_path is not None else "artifacts/feature_list.json"
            ),
            "n_features": int(len(feature_list)),
            "best_iteration": int(best_iter) if best_iter is not None else None,
            "num_boosted_rounds": n_trees,
        }
    else:
        bundle = load_model_bundle(artifacts_dir)
        model_type = bundle["model_type"]
        feature_list = bundle["feature_list"]
        models = bundle["models"]
        manifest = bundle["manifest"]
        if model_type == "direct_residual":
            prep = prepare_direct_feature_arrays(df)
            one_step_metrics = evaluate_direct_one_step(
                df,
                models,
                bundle["horizon_buckets"],
                feature_list,
                prep=prep,
            )
            recursive_metrics, recursive_meta = evaluate_direct_2025(
                df,
                models,
                bundle["horizon_buckets"],
                feature_list,
                prep=prep,
            )
            meta_extra = {
                "model_type": model_type,
                "architecture": manifest.get("architecture", "direct_multi_horizon_residual_xgboost"),
                "manifest_path": "artifacts/model_manifest.json",
                "feature_list_path": manifest.get("feature_list_path", "artifacts/feature_list.json"),
                "n_features": int(len(feature_list)),
                "horizon_buckets": manifest.get("horizon_buckets", []),
                "models": manifest.get("models", {}),
                "artifact_size_bytes": manifest.get("artifact_size_bytes"),
            }
        else:
            is_res = model_type == "residual_recursive"
            single_model = next(iter(models.values()))
            one_step_metrics = evaluate_one_step(
                df, single_model, feature_list, is_residual=is_res
            )
            recursive_metrics, recursive_meta = evaluate_recursive_2025(
                df, single_model, feature_list, is_residual=is_res
            )
            best_iter = getattr(single_model, "best_iteration", None)
            try:
                n_trees = int(single_model.get_booster().num_boosted_rounds())
            except Exception:
                n_trees = None
            meta_extra = {
                "model_type": model_type,
                "architecture": manifest.get(
                    "architecture",
                    "residual_recursive_1step_xgboost" if is_res else "recursive_1step_xgboost",
                ),
                "manifest_path": "artifacts/model_manifest.json",
                "feature_list_path": manifest.get("feature_list_path", "artifacts/feature_list.json"),
                "n_features": int(len(feature_list)),
                "best_iteration": int(best_iter) if best_iter is not None else None,
                "num_boosted_rounds": n_trees,
                "artifact_size_bytes": manifest.get("artifact_size_bytes"),
            }

    results: dict[str, Any] = {
        "metadata": {
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            **meta_extra,
            "data_path": "data/processed/openmeteo_firms_merged.csv.gz",
            "train_end": TRAIN_END,
            "val_end": VAL_END,
            "provinces": sorted(PROVINCES),
            "recursive_backtest": recursive_meta,
        },
        "one_step": one_step_metrics,
        "recursive_2025": recursive_metrics,
    }
    if existing_phase2 is not None:
        results["phase2_benchmark"] = existing_phase2

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    with open(resolved_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print_markdown_report(results)
    print(f"\nSaved backtest metrics -> {resolved_out}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PM2.5 XGBoost models (1-step and 2025 multi-horizon backtest)."
    )
    parser.add_argument(
        "--mode",
        choices=["bundle", "recursive", "residual_recursive", "direct_residual"],
        default="bundle",
        help="Evaluation mode (defaults to 'bundle' via artifacts/model_manifest.json).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Artifacts directory containing model_manifest.json (defaults to artifacts/).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional override path to a single native XGBoost JSON model.",
    )
    parser.add_argument(
        "--feature-path",
        type=Path,
        default=None,
        help="Optional override path to feature_list.json.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to merged dataset CSV.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Path to output backtest_metrics.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_evaluation(
        model_path=args.model_path,
        feature_path=args.feature_path,
        artifacts_dir=args.artifacts_dir,
        data_path=args.data_path,
        output_json=args.output_json,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
