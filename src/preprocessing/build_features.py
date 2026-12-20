"""Shared model loader and feature engineering utilities for PM2.5 forecasting."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.config import (
        FIRE_LAGS,
        FIRE_ROLL_WINDOWS,
        LAG_HOURS,
        MODEL_HAZE_MONTHS,
        MODEL_PATH_REL,
        PROVINCE_LABELS,
        PROVINCE_MEAN_MAP,
        PROVINCES,
        WINDOWS,
    )
except ImportError:  # pragma: no cover - fallback when app/ is directly on sys.path
    from config import (
        FIRE_LAGS,
        FIRE_ROLL_WINDOWS,
        LAG_HOURS,
        MODEL_HAZE_MONTHS,
        MODEL_PATH_REL,
        PROVINCE_LABELS,
        PROVINCE_MEAN_MAP,
        PROVINCES,
        WINDOWS,
    )

TARGET = "PM25"

HORIZON_BUCKETS: list[tuple[str, int, int]] = [
    ("h1_6", 1, 6),
    ("h7_24", 7, 24),
    ("h25_48", 25, 48),
    ("h49_72", 49, 72),
    ("h73_168", 73, 168),
]

STATIC_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation_log",
    "surface_pressure",
    "wind_speed_10m",
    "wind_dir_sin",
    "wind_dir_cos",
    "hotspot_log",
    "frp_sum_log",
    "frp_mean_log",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "day_sin",
    "day_cos",
    "is_haze_season",
    "year",
    "province_label",
    "province_target_enc",
    "temp_x_humidity",
    "hotspot_x_haze",
    "frp_x_haze",
    "wind_x_hotspot",
]

LAG_FEATURES = (
    [f"pm25_lag_{h}h" for h in LAG_HOURS]
    + [f"hotspot_lag_{h}h" for h in FIRE_LAGS]
    + [f"frp_sum_lag_{h}h" for h in FIRE_LAGS]
    + [f"hotspot_log_lag_{h}h" for h in FIRE_LAGS]
)

ROLLING_FEATURES = (
    [f"pm25_roll_mean_{w}h" for w in WINDOWS]
    + [f"pm25_roll_std_{w}h" for w in WINDOWS]
    + [f"pm25_roll_max_{w}h" for w in WINDOWS]
    + [f"hotspot_roll_sum_{w}h" for w in FIRE_ROLL_WINDOWS]
    + [f"frp_roll_sum_{w}h" for w in FIRE_ROLL_WINDOWS]
)

DELTA_FEATURES = [
    "pm25_delta_1h",
    "pm25_delta_24h",
    "humidity_delta_1h",
    "humidity_delta_24h",
]

ALL_FEATURES = STATIC_FEATURES + LAG_FEATURES + ROLLING_FEATURES + DELTA_FEATURES

DIRECT_FEATURES = [
    # Observed origin PM2.5 state (strictly <= t0)
    "diurnal_baseline_pm25",
    "origin_pm25",
    "origin_pm25_minus_diurnal",
    "origin_pm25_roll_mean_6h",
    "origin_pm25_roll_mean_24h",
    "origin_pm25_roll_std_24h",
    "origin_pm25_roll_max_24h",
    "origin_pm25_roll_min_24h",
    "origin_pm25_roll_mean_72h",
    "origin_pm25_roll_mean_168h",
    "origin_pm25_roll_std_168h",
    "origin_pm25_delta_1h",
    "origin_pm25_delta_6h",
    "origin_pm25_delta_24h",
    "origin_pm25_minus_roll168h",
    "diurnal_minus_roll24h",
    "diurnal_minus_roll168h",
    "diurnal_minus_province_mean",
    # Horizon
    "horizon_h",
    "horizon_days",
    # Target-time meteorology (t0 + h)
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation_log",
    "surface_pressure",
    "wind_speed_10m",
    "wind_dir_sin",
    "wind_dir_cos",
    "temp_x_humidity",
    # Target-time 24h rolling weather forecast (ending at t0 + h)
    "precip_roll_sum_24h_log",
    "wind_roll_mean_24h",
    "temp_roll_mean_24h",
    "humidity_roll_mean_24h",
    # Meteorology deltas from origin t0
    "temp_delta_from_origin",
    "humidity_delta_from_origin",
    "pressure_delta_from_origin",
    "wind_speed_delta_from_origin",
    # Meteorology deltas from diurnal base time t_base
    "temp_delta_from_diurnal",
    "humidity_delta_from_diurnal",
    "pressure_delta_from_diurnal",
    "wind_speed_delta_from_diurnal",
    # Calendar & province (at t0 + h)
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "day_sin",
    "day_cos",
    "dayofyear_sin",
    "dayofyear_cos",
    "is_haze_season",
    "province_label",
    "province_target_enc",
    # Hotspot / FRP (target proxy + origin 72h rolling)
    "hotspot_log",
    "frp_sum_log",
    "frp_mean_log",
    "hotspot_x_haze",
    "frp_x_haze",
    "wind_x_hotspot",
    "origin_hotspot_roll_sum_72h",
    "origin_frp_roll_sum_72h",
]


def _resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        candidate = REPO_ROOT / p
        if candidate.exists():
            return candidate
    return p


def _resolve_bundle_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve a manifest-referenced artifact path against base_dir or REPO_ROOT."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    candidates: list[Path] = [base_dir / p]
    if p.parts and p.parts[0] == "artifacts":
        candidates.append(base_dir / Path(*p.parts[1:]))
    candidates.append(base_dir / p.name)
    candidates.append(REPO_ROOT / p)
    candidates.append(p)
    for cand in candidates:
        if cand.exists():
            return cand
    return base_dir / p


def load_native_model(model_path: Path | str | None = None) -> XGBRegressor:
    """Load a trained XGBoost regressor from native JSON or UBJ format."""
    if model_path is not None:
        path = _resolve_repo_path(model_path)
    else:
        path = REPO_ROOT / MODEL_PATH_REL
        if not path.exists():
            manifest_path = REPO_ROOT / "artifacts" / "model_manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                models_map = manifest.get("models", {})
                if manifest.get("model_type") in {"recursive", "residual_recursive"} and models_map:
                    first_rel = next(iter(models_map.values()))
                    path = _resolve_bundle_path(first_rel, manifest_path.parent)
    if not path.exists():
        raise FileNotFoundError(f"XGBoost model artifact not found: {path}")
    model = XGBRegressor()
    model.load_model(str(path))
    return model


def load_feature_list(feature_path: Path | str | None = None) -> list[str]:
    """Load ordered model feature names from JSON."""
    path = (
        _resolve_repo_path(feature_path)
        if feature_path is not None
        else REPO_ROOT / "artifacts" / "feature_list.json"
    )
    if not path.exists():
        raise FileNotFoundError(f"Feature list artifact not found: {path}")
    with open(path, encoding="utf-8") as f:
        return list(json.load(f))


def _normalize_horizon_buckets(raw_buckets: Any) -> list[tuple[str, int, int]]:
    """Normalize manifest horizon bucket specifications to [(name, min_h, max_h)]."""
    if not raw_buckets:
        return list(HORIZON_BUCKETS)
    out: list[tuple[str, int, int]] = []
    for item in raw_buckets:
        if isinstance(item, Mapping):
            out.append((str(item["name"]), int(item["min_h"]), int(item["max_h"])))
        else:
            name, lo, hi = item
            out.append((str(name), int(lo), int(hi)))
    return out


def load_model_bundle(
    artifacts_dir: Path | str | None = None,
    *,
    load_quantiles: bool = True,
) -> dict[str, Any]:
    """
    Load model bundle from ``artifacts/model_manifest.json`` (or fallback to single ``xgb_pm25.json``).

    Set ``load_quantiles=False`` when the caller (e.g., Streamlit dashboard) only needs
    point models, manifest metadata, and calibration JSON without deserializing the 5
    multi-quantile `.ubj` boosters.

    Returns ``{model_type, models, horizon_buckets, feature_list, manifest, quantiles,
    quantile_models, calibration}``.
    """
    base_dir = (
        _resolve_repo_path(artifacts_dir)
        if artifacts_dir is not None
        else REPO_ROOT / "artifacts"
    )
    manifest_path = base_dir / "model_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_type = str(manifest.get("model_type", "direct_residual"))
        feat_rel = manifest.get("feature_list_path", "feature_list.json")
        feat_path = _resolve_bundle_path(feat_rel, base_dir)
        feature_list = load_feature_list(feat_path)
        horizon_buckets = _normalize_horizon_buckets(manifest.get("horizon_buckets"))

        models: dict[str, XGBRegressor] = {}
        for key, raw_model_path in manifest.get("models", {}).items():
            resolved_model_path = _resolve_bundle_path(raw_model_path, base_dir)
            models[str(key)] = load_native_model(resolved_model_path)
        if not models:
            raise ValueError(f"Manifest {manifest_path} defines no models.")

        quantiles: list[float] = [float(q) for q in manifest.get("quantiles", [])]
        quantile_models: dict[str, XGBRegressor] = {}
        if load_quantiles:
            for key, raw_q_path in manifest.get("quantile_models", {}).items():
                resolved_q_path = _resolve_bundle_path(raw_q_path, base_dir)
                quantile_models[str(key)] = load_native_model(resolved_q_path)

        calibration: dict[str, Any] | None = None
        raw_cal_path = manifest.get("calibration_path")
        if raw_cal_path:
            resolved_cal_path = _resolve_bundle_path(raw_cal_path, base_dir)
            if resolved_cal_path.exists():
                calibration = json.loads(resolved_cal_path.read_text(encoding="utf-8"))

        return {
            "model_type": model_type,
            "models": models,
            "horizon_buckets": horizon_buckets,
            "feature_list": feature_list,
            "manifest": manifest,
            "quantiles": quantiles,
            "quantile_models": quantile_models,
            "calibration": calibration,
        }

    # Backward-compatible fallback to single xgb_pm25.json
    fallback_model_path = base_dir / "xgb_pm25.json"
    if not fallback_model_path.exists():
        fallback_model_path = REPO_ROOT / MODEL_PATH_REL
    model = load_native_model(fallback_model_path)

    fallback_feat_path = base_dir / "feature_list.json"
    if not fallback_feat_path.exists():
        fallback_feat_path = REPO_ROOT / "artifacts" / "feature_list.json"
    feature_list = load_feature_list(fallback_feat_path)

    manifest_fallback = {
        "model_type": "recursive",
        "architecture": "recursive_1step_xgboost",
        "feature_list_path": str(fallback_feat_path),
        "horizon_buckets": [],
        "models": {"default": str(fallback_model_path)},
    }
    return {
        "model_type": "recursive",
        "models": {"default": model},
        "horizon_buckets": list(HORIZON_BUCKETS),
        "feature_list": feature_list,
        "manifest": manifest_fallback,
        "quantiles": [],
        "quantile_models": {},
        "calibration": None,
    }


def get_horizon_bucket(
    horizon_h: int,
    horizon_buckets: Sequence[tuple[str, int, int]] = HORIZON_BUCKETS,
) -> str:
    """Return the bucket name containing horizon step ``horizon_h`` (1-indexed)."""
    h_int = int(horizon_h)
    for name, min_h, max_h in horizon_buckets:
        if min_h <= h_int <= max_h:
            return name
    raise ValueError(f"Horizon step {h_int} outside configured buckets: {horizon_buckets}")


def diurnal_offset_hours(horizon_h: int | Sequence[int] | np.ndarray) -> int | np.ndarray:
    """
    Return offset <= 0 relative to origin t0 for diurnal persistence at horizon h >= 1.

    Matches evaluate.py: ``-24 + ((h - 1) % 24) + 1 == -(24 - ((h - 1) % 24) - 1)``.
    """
    is_scalar = np.ndim(horizon_h) == 0
    h_arr = np.asarray(horizon_h, dtype=int)
    if np.any(h_arr < 1):
        raise ValueError("horizon_h must be >= 1.")
    offsets = -(24 - ((h_arr - 1) % 24) - 1)
    return int(offsets) if is_scalar else offsets


def compute_diurnal_baseline(
    pm25_history: np.ndarray | pd.Series,
    origin_idx: int,
    horizons: int | Sequence[int] | np.ndarray,
) -> float | np.ndarray:
    """
    Compute diurnal persistence baseline PM2.5(t0 - (24 - ((h - 1) % 24) - 1)).

    Supports 1D ``(T,)`` and 2D ``(N, T)`` observed PM2.5 arrays and scalar or 1D ``horizons``.
    Exact parity with ``evaluate.py``'s ``diurnal_persistence`` when the 24h origin cycle is finite;
    safely falls back to earlier 24h cycles or last finite origin observation if gaps exist.
    """
    arr = np.asarray(pm25_history, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError(f"pm25_history must be 1D or 2D, got shape {arr.shape}")
    if origin_idx < 0 or origin_idx >= arr.shape[-1]:
        raise IndexError(f"origin_idx={origin_idx} out of bounds for length {arr.shape[-1]}")

    scalar_h = np.ndim(horizons) == 0
    h_arr = np.atleast_1d(np.asarray(horizons, dtype=int))
    offsets = np.atleast_1d(diurnal_offset_hours(h_arr))
    target_indices = origin_idx + offsets

    # Fast exact path when all diurnal indices are in-bounds and finite
    in_bounds = bool(np.all((target_indices >= 0) & (target_indices <= origin_idx)))
    if arr.ndim == 1:
        if in_bounds:
            vals = arr[target_indices].astype(float, copy=True)
            if np.isfinite(vals).all():
                return float(vals[0]) if scalar_h else vals
        else:
            vals = np.full(len(h_arr), np.nan, dtype=float)
            valid_mask = (target_indices >= 0) & (target_indices <= origin_idx)
            vals[valid_mask] = arr[target_indices[valid_mask]]

        # Gap-safe fallback for live operational edge cases
        origin_slice = arr[: origin_idx + 1]
        finite_origin = origin_slice[np.isfinite(origin_slice)]
        fallback_val = float(finite_origin[-1]) if len(finite_origin) > 0 else 0.0
        for j, idx in enumerate(target_indices):
            if np.isfinite(vals[j]):
                continue
            cand = idx
            while cand >= 0:
                if cand <= origin_idx and np.isfinite(arr[cand]):
                    vals[j] = float(arr[cand])
                    break
                cand -= 24
            if not np.isfinite(vals[j]):
                vals[j] = fallback_val
        return float(vals[0]) if scalar_h else vals

    # 2D path: shape (N, T) -> (N, H)
    if in_bounds:
        vals = arr[:, target_indices].astype(float, copy=True)
        if np.isfinite(vals).all():
            return vals[:, 0] if scalar_h else vals
    else:
        vals = np.full((arr.shape[0], len(h_arr)), np.nan, dtype=float)
        valid_mask = (target_indices >= 0) & (target_indices <= origin_idx)
        vals[:, valid_mask] = arr[:, target_indices[valid_mask]]

    for n_i in range(arr.shape[0]):
        if np.isfinite(vals[n_i]).all():
            continue
        row_obs = arr[n_i, : origin_idx + 1]
        finite_obs = row_obs[np.isfinite(row_obs)]
        fallback_val = float(finite_obs[-1]) if len(finite_obs) > 0 else 0.0
        for j, idx in enumerate(target_indices):
            if np.isfinite(vals[n_i, j]):
                continue
            cand = int(idx)
            while cand >= 0:
                if cand <= origin_idx and np.isfinite(arr[n_i, cand]):
                    vals[n_i, j] = float(arr[n_i, cand])
                    break
                cand -= 24
            if not np.isfinite(vals[n_i, j]):
                vals[n_i, j] = fallback_val
    return vals[:, 0] if scalar_h else vals


def build_features_batch(
    target_df: pd.DataFrame,
    history_df: pd.DataFrame | None = None,
    province_mean_map: Mapping[str, float] = PROVINCE_MEAN_MAP,
    province_labels: Mapping[str, int] | Any = PROVINCE_LABELS,
) -> pd.DataFrame:
    """
    Build all 69 recursive-mode features (`ALL_FEATURES`) in batch per province.

    Prepends `history_df` for lags/rolling matching `notebooks/modeling.ipynb` Cell 1:
    - `is_haze_season`: month in `MODEL_HAZE_MONTHS` (`[3, 4]`)
    - `day_sin` / `day_cos`: day / 365
    - `pm25_roll_std_*`: pandas `rolling(..., min_periods=1).std()` (`ddof=1`)
    - `temp_x_humidity`: `temperature_2m * relative_humidity_2m / 100`
    """
    if target_df.empty:
        return target_df.copy()

    results: list[pd.DataFrame] = []

    for prov, grp in target_df.groupby("Province", sort=True):
        cur = grp.copy()
        cur["Datetime"] = pd.to_datetime(cur["Datetime"])
        cur = cur.sort_values("Datetime")

        if history_df is not None and not history_df.empty:
            hist = history_df[history_df["Province"] == prov].copy()
            if not hist.empty:
                hist["Datetime"] = pd.to_datetime(hist["Datetime"])
                hist = hist.sort_values("Datetime")
            combined = pd.concat([hist, cur], ignore_index=True)
            n_hist = len(hist)
        else:
            combined = cur.reset_index(drop=True)
            n_hist = 0

        # Time & wind cyclical features
        combined["year"] = combined["Datetime"].dt.year
        combined["month"] = combined["Datetime"].dt.month
        combined["day"] = combined["Datetime"].dt.day
        combined["hour"] = combined["Datetime"].dt.hour
        combined["dayofyear"] = combined["Datetime"].dt.dayofyear
        combined["is_haze_season"] = combined["month"].isin(MODEL_HAZE_MONTHS).astype(int)
        combined["hour_sin"] = np.sin(2 * np.pi * combined["hour"] / 24)
        combined["hour_cos"] = np.cos(2 * np.pi * combined["hour"] / 24)
        combined["month_sin"] = np.sin(2 * np.pi * combined["month"] / 12)
        combined["month_cos"] = np.cos(2 * np.pi * combined["month"] / 12)
        combined["day_sin"] = np.sin(2 * np.pi * combined["day"] / 365)
        combined["day_cos"] = np.cos(2 * np.pi * combined["day"] / 365)
        combined["wind_dir_sin"] = np.sin(np.radians(combined["wind_direction_10m"]))
        combined["wind_dir_cos"] = np.cos(np.radians(combined["wind_direction_10m"]))

        # Lag features
        for lag in LAG_HOURS:
            combined[f"pm25_lag_{lag}h"] = combined["PM25"].shift(lag)

        for lag in FIRE_LAGS:
            combined[f"hotspot_lag_{lag}h"] = combined["hotspot_count"].shift(lag)
            combined[f"frp_sum_lag_{lag}h"] = combined["frp_sum"].shift(lag)

        # Rolling PM2.5 features (shifted by 1 hour to avoid target leakage)
        pm25_shifted = combined["PM25"].shift(1)
        for w in WINDOWS:
            combined[f"pm25_roll_mean_{w}h"] = pm25_shifted.rolling(window=w, min_periods=1).mean()
            combined[f"pm25_roll_std_{w}h"] = pm25_shifted.rolling(window=w, min_periods=1).std()
            combined[f"pm25_roll_max_{w}h"] = pm25_shifted.rolling(window=w, min_periods=1).max()

        # Rolling fire features (shifted by 1 hour)
        hotspot_shifted = combined["hotspot_count"].shift(1)
        frp_shifted = combined["frp_sum"].shift(1)
        for w in FIRE_ROLL_WINDOWS:
            combined[f"hotspot_roll_sum_{w}h"] = hotspot_shifted.rolling(window=w, min_periods=1).sum()
            combined[f"frp_roll_sum_{w}h"] = frp_shifted.rolling(window=w, min_periods=1).sum()

        # Log transforms
        combined["hotspot_log"] = np.log1p(combined["hotspot_count"])
        combined["frp_sum_log"] = np.log1p(combined["frp_sum"])
        combined["frp_mean_log"] = np.log1p(combined["frp_mean"])
        combined["precipitation_log"] = np.log1p(combined["precipitation"])
        for lag in FIRE_LAGS:
            combined[f"hotspot_log_lag_{lag}h"] = np.log1p(combined[f"hotspot_lag_{lag}h"]).fillna(0)

        # Delta features
        combined["pm25_delta_1h"] = combined["PM25"].diff(1).shift(1)
        combined["pm25_delta_24h"] = combined["PM25"].diff(24).shift(1)
        combined["humidity_delta_1h"] = combined["relative_humidity_2m"].diff(1)
        combined["humidity_delta_24h"] = combined["relative_humidity_2m"].diff(24)

        # Interaction features
        combined["temp_x_humidity"] = (
            combined["temperature_2m"] * combined["relative_humidity_2m"] / 100.0
        )
        combined["hotspot_x_haze"] = combined["hotspot_log"] * combined["is_haze_season"]
        combined["frp_x_haze"] = combined["frp_sum_log"] * combined["is_haze_season"]
        combined["wind_x_hotspot"] = combined["wind_speed_10m"] * combined["hotspot_log"]

        # Province encoding
        if hasattr(province_labels, "transform"):
            prov_label = int(province_labels.transform([prov])[0])
        else:
            prov_label = int(province_labels.get(prov, -1))
        combined["province_label"] = prov_label
        combined["province_target_enc"] = float(province_mean_map.get(prov, 0.0))

        result = combined.iloc[n_hist:].copy()
        results.append(result)

    return pd.concat(results).sort_values(["Datetime", "Province"], kind="mergesort").reset_index(drop=True)


def build_features_single_row(
    df_prov: pd.DataFrame,
    current_idx: int,
    feature_list: list[str] | None = None,
) -> pd.DataFrame:
    """
    Build the 1-row feature DataFrame for recursive forecasting / SHAP parity.

    Numerically equivalent to build_features_batch:
    - ddof=1 for pm25_roll_std_* when > 1 valid observation in window, else 0.0
    - day_sin / day_cos using day / 365
    - is_haze_season using MODEL_HAZE_MONTHS ([3, 4])
    - temp_x_humidity = temperature_2m * relative_humidity_2m / 100
    """
    cols = feature_list if feature_list is not None else ALL_FEATURES

    start = max(0, current_idx - 170)
    window = df_prov.iloc[start : current_idx + 1]
    idx = len(window) - 1
    row = window.iloc[idx]
    dt = pd.Timestamp(row["Datetime"])

    features: dict[str, float] = {}

    base_cols = [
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
    for col in base_cols:
        if col in row:
            features[col] = float(row[col])

    # Time features
    features["year"] = float(dt.year)
    features["month"] = float(dt.month)
    features["day"] = float(dt.day)
    features["hour"] = float(dt.hour)
    features["dayofyear"] = float(dt.dayofyear)
    features["is_haze_season"] = 1.0 if dt.month in MODEL_HAZE_MONTHS else 0.0
    features["hour_sin"] = float(np.sin(2 * np.pi * dt.hour / 24))
    features["hour_cos"] = float(np.cos(2 * np.pi * dt.hour / 24))
    features["month_sin"] = float(np.sin(2 * np.pi * dt.month / 12))
    features["month_cos"] = float(np.cos(2 * np.pi * dt.month / 12))
    features["day_sin"] = float(np.sin(2 * np.pi * dt.day / 365))
    features["day_cos"] = float(np.cos(2 * np.pi * dt.day / 365))

    # Wind
    wd = float(row["wind_direction_10m"])
    features["wind_dir_sin"] = float(np.sin(np.radians(wd)))
    features["wind_dir_cos"] = float(np.cos(np.radians(wd)))

    # PM2.5 lags
    pm25_series = window["PM25"].to_numpy(dtype=float)
    for lag in LAG_HOURS:
        features[f"pm25_lag_{lag}h"] = float(pm25_series[idx - lag]) if idx >= lag else 0.0

    # Fire lags
    hotspot_series = window["hotspot_count"].to_numpy(dtype=float)
    frp_series = window["frp_sum"].to_numpy(dtype=float)
    for lag in FIRE_LAGS:
        if idx >= lag:
            h_lag = float(hotspot_series[idx - lag])
            f_lag = float(frp_series[idx - lag])
            features[f"hotspot_lag_{lag}h"] = h_lag
            features[f"frp_sum_lag_{lag}h"] = f_lag
            features[f"hotspot_log_lag_{lag}h"] = (
                float(np.log1p(h_lag)) if not np.isnan(h_lag) else 0.0
            )
        else:
            features[f"hotspot_lag_{lag}h"] = 0.0
            features[f"frp_sum_lag_{lag}h"] = 0.0
            features[f"hotspot_log_lag_{lag}h"] = 0.0

    # PM2.5 rolling features (previous w hours)
    for w in WINDOWS:
        slice_ = pm25_series[max(0, idx - w) : idx]
        valid = slice_[~np.isnan(slice_)]
        if len(valid) > 0:
            features[f"pm25_roll_mean_{w}h"] = float(valid.mean())
            features[f"pm25_roll_std_{w}h"] = (
                float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
            )
            features[f"pm25_roll_max_{w}h"] = float(valid.max())
        else:
            features[f"pm25_roll_mean_{w}h"] = 0.0
            features[f"pm25_roll_std_{w}h"] = 0.0
            features[f"pm25_roll_max_{w}h"] = 0.0

    # Fire rolling features (previous w hours)
    for w in FIRE_ROLL_WINDOWS:
        slice_h = hotspot_series[max(0, idx - w) : idx]
        slice_f = frp_series[max(0, idx - w) : idx]
        valid_h = slice_h[~np.isnan(slice_h)]
        valid_f = slice_f[~np.isnan(slice_f)]
        features[f"hotspot_roll_sum_{w}h"] = float(valid_h.sum()) if len(valid_h) > 0 else 0.0
        features[f"frp_roll_sum_{w}h"] = float(valid_f.sum()) if len(valid_f) > 0 else 0.0

    # Log transforms
    hotspot_val = float(row["hotspot_count"])
    frp_sum_val = float(row["frp_sum"])
    frp_mean_val = float(row["frp_mean"])
    precip_val = float(row["precipitation"])

    features["hotspot_log"] = float(np.log1p(hotspot_val))
    features["frp_sum_log"] = float(np.log1p(frp_sum_val))
    features["frp_mean_log"] = float(np.log1p(frp_mean_val))
    features["precipitation_log"] = float(np.log1p(precip_val))

    # Delta features
    rh_series = window["relative_humidity_2m"].to_numpy(dtype=float)
    features["pm25_delta_1h"] = (
        float(pm25_series[idx - 1] - pm25_series[idx - 2]) if idx >= 2 else 0.0
    )
    features["pm25_delta_24h"] = (
        float(pm25_series[idx - 1] - pm25_series[idx - 25]) if idx >= 25 else 0.0
    )
    features["humidity_delta_1h"] = (
        float(rh_series[idx] - rh_series[idx - 1]) if idx >= 1 else 0.0
    )
    features["humidity_delta_24h"] = (
        float(rh_series[idx] - rh_series[idx - 24]) if idx >= 24 else 0.0
    )

    # Interaction features
    features["temp_x_humidity"] = (
        float(row["temperature_2m"]) * float(row["relative_humidity_2m"]) / 100.0
    )
    features["hotspot_x_haze"] = features["hotspot_log"] * features["is_haze_season"]
    features["frp_x_haze"] = features["frp_sum_log"] * features["is_haze_season"]
    features["wind_x_hotspot"] = float(row["wind_speed_10m"]) * features["hotspot_log"]

    # Province encoding
    prov = row["Province"]
    features["province_label"] = float(PROVINCE_LABELS.get(prov, -1))
    features["province_target_enc"] = float(PROVINCE_MEAN_MAP.get(prov, 0.0))

    X = pd.DataFrame([features])
    return X[cols].fillna(0.0).astype(float)


def _encode_province(
    prov: str,
    province_mean_map: Mapping[str, float],
    province_labels: Mapping[str, int] | Any,
) -> tuple[float, float]:
    if hasattr(province_labels, "transform"):
        prov_label = float(province_labels.transform([prov])[0])
    else:
        prov_label = float(province_labels.get(prov, -1))
    prov_enc = float(province_mean_map.get(prov, 0.0))
    return prov_label, prov_enc


def _window_stats(series: np.ndarray, end_idx: int, window: int) -> tuple[float, float, float, float]:
    """Compute (mean, std_ddof1, max, min) over finite observations in [end_idx - window + 1 .. end_idx]."""
    start = max(0, end_idx - window + 1)
    sl = series[start : end_idx + 1]
    valid = sl[np.isfinite(sl)]
    if len(valid) == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean_v = float(valid.mean())
    std_v = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
    max_v = float(valid.max())
    min_v = float(valid.min())
    return mean_v, std_v, max_v, min_v


def build_direct_horizon_features(
    df_prov: pd.DataFrame,
    origin_idx: int,
    horizons: Sequence[int] | np.ndarray | None = None,
    feature_list: Sequence[str] | None = None,
    province_mean_map: Mapping[str, float] = PROVINCE_MEAN_MAP,
    province_labels: Mapping[str, int] | Any = PROVINCE_LABELS,
) -> pd.DataFrame:
    """
    Build strictly leak-free Direct Multi-Horizon Residual features for one province trajectory.

    ``PM25`` is sliced ONLY up to ``origin_idx`` (``<= t0``), making future target leakage
    impossible even when ``df_prov`` holds ground-truth future ``PM25`` during backtesting.
    Target-time meteorology and proxy/observed hotspots are read at ``t0 + h``.
    """
    cols = list(feature_list) if feature_list is not None else list(DIRECT_FEATURES)
    if df_prov.empty:
        return pd.DataFrame(columns=cols, dtype=float)
    if origin_idx < 0 or origin_idx >= len(df_prov):
        raise IndexError(f"origin_idx={origin_idx} out of bounds for df_prov length {len(df_prov)}")

    if horizons is None:
        h_arr = np.arange(1, len(df_prov) - origin_idx, dtype=int)
    else:
        h_arr = np.asarray(horizons, dtype=int)
    if len(h_arr) == 0:
        return pd.DataFrame(columns=cols, dtype=float)
    if np.any(h_arr < 1):
        raise ValueError("All horizons must be >= 1.")

    targ_idx = origin_idx + h_arr
    if int(targ_idx.max()) >= len(df_prov):
        raise IndexError(
            f"Target index {int(targ_idx.max())} exceeds df_prov length {len(df_prov)}"
        )

    # Strictly observed PM2.5 <= origin_idx
    pm25_obs = df_prov["PM25"].iloc[: origin_idx + 1].to_numpy(dtype=float)
    diurnal_base = np.asarray(
        compute_diurnal_baseline(pm25_obs, origin_idx, h_arr), dtype=float
    )

    finite_obs = pm25_obs[np.isfinite(pm25_obs)]
    origin_pm25 = (
        float(pm25_obs[origin_idx])
        if np.isfinite(pm25_obs[origin_idx])
        else (float(finite_obs[-1]) if len(finite_obs) > 0 else 0.0)
    )

    mean_6h, _, _, _ = _window_stats(pm25_obs, origin_idx, 6)
    mean_24h, std_24h, max_24h, min_24h = _window_stats(pm25_obs, origin_idx, 24)
    mean_72h, _, _, _ = _window_stats(pm25_obs, origin_idx, 72)
    mean_168h, std_168h, _, _ = _window_stats(pm25_obs, origin_idx, 168)

    def _pm25_delta(lag: int) -> float:
        if origin_idx >= lag and np.isfinite(pm25_obs[origin_idx]) and np.isfinite(pm25_obs[origin_idx - lag]):
            return float(pm25_obs[origin_idx] - pm25_obs[origin_idx - lag])
        return 0.0

    delta_1h = _pm25_delta(1)
    delta_6h = _pm25_delta(6)
    delta_24h = _pm25_delta(24)

    prov = str(df_prov["Province"].iloc[origin_idx])
    prov_lbl, prov_enc = _encode_province(prov, province_mean_map, province_labels)

    # Origin 72h rolling hotspot/FRP (inclusive of origin_idx)
    hs_all = df_prov["hotspot_count"].to_numpy(dtype=float)
    fs_all = df_prov["frp_sum"].to_numpy(dtype=float)
    fm_all = df_prov["frp_mean"].to_numpy(dtype=float)
    hs_win = hs_all[max(0, origin_idx - 71) : origin_idx + 1]
    fs_win = fs_all[max(0, origin_idx - 71) : origin_idx + 1]
    origin_hs_roll_72h = float(np.nansum(hs_win))
    origin_fs_roll_72h = float(np.nansum(fs_win))

    # Target-time meteorology & rolling 24h weather forecast
    temp_s = df_prov["temperature_2m"].astype(float)
    rh_s = df_prov["relative_humidity_2m"].astype(float)
    prec_s = df_prov["precipitation"].astype(float)
    pres_s = df_prov["surface_pressure"].astype(float)
    ws_s = df_prov["wind_speed_10m"].astype(float)
    wd_arr = df_prov["wind_direction_10m"].to_numpy(dtype=float)

    precip_roll_24h = prec_s.rolling(24, min_periods=1).sum().to_numpy(dtype=float)[targ_idx]
    wind_roll_24h = ws_s.rolling(24, min_periods=1).mean().to_numpy(dtype=float)[targ_idx]
    temp_roll_24h = temp_s.rolling(24, min_periods=1).mean().to_numpy(dtype=float)[targ_idx]
    rh_roll_24h = rh_s.rolling(24, min_periods=1).mean().to_numpy(dtype=float)[targ_idx]

    temp_arr = temp_s.to_numpy(dtype=float)
    rh_arr = rh_s.to_numpy(dtype=float)
    prec_arr = prec_s.to_numpy(dtype=float)
    pres_arr = pres_s.to_numpy(dtype=float)
    ws_arr = ws_s.to_numpy(dtype=float)

    t2m = temp_arr[targ_idx]
    rh = rh_arr[targ_idx]
    prec = prec_arr[targ_idx]
    pres = pres_arr[targ_idx]
    ws = ws_arr[targ_idx]
    wd = wd_arr[targ_idx]

    base_offsets = np.asarray(diurnal_offset_hours(h_arr), dtype=int)
    base_idx = np.clip(origin_idx + base_offsets, 0, origin_idx)

    dts = pd.DatetimeIndex(pd.to_datetime(df_prov["Datetime"].iloc[targ_idx]))
    hr = dts.hour.to_numpy(dtype=float)
    mo = dts.month.to_numpy(dtype=float)
    dy = dts.day.to_numpy(dtype=float)
    doy = dts.dayofyear.to_numpy(dtype=float)
    haze = np.isin(mo, MODEL_HAZE_MONTHS).astype(float)

    hs_t = hs_all[targ_idx]
    fs_t = fs_all[targ_idx]
    fm_t = fm_all[targ_idx]
    hs_log = np.log1p(np.maximum(hs_t, 0.0))
    fs_log = np.log1p(np.maximum(fs_t, 0.0))
    fm_log = np.log1p(np.maximum(fm_t, 0.0))

    h_flt = h_arr.astype(float)
    feat_dict: dict[str, np.ndarray | float] = {
        "diurnal_baseline_pm25": diurnal_base,
        "origin_pm25": origin_pm25,
        "origin_pm25_minus_diurnal": origin_pm25 - diurnal_base,
        "origin_pm25_roll_mean_6h": mean_6h,
        "origin_pm25_roll_mean_24h": mean_24h,
        "origin_pm25_roll_std_24h": std_24h,
        "origin_pm25_roll_max_24h": max_24h,
        "origin_pm25_roll_min_24h": min_24h,
        "origin_pm25_roll_mean_72h": mean_72h,
        "origin_pm25_roll_mean_168h": mean_168h,
        "origin_pm25_roll_std_168h": std_168h,
        "origin_pm25_delta_1h": delta_1h,
        "origin_pm25_delta_6h": delta_6h,
        "origin_pm25_delta_24h": delta_24h,
        "origin_pm25_minus_roll168h": origin_pm25 - mean_168h,
        "diurnal_minus_roll24h": diurnal_base - mean_24h,
        "diurnal_minus_roll168h": diurnal_base - mean_168h,
        "diurnal_minus_province_mean": diurnal_base - prov_enc,
        "horizon_h": h_flt,
        "horizon_days": h_flt / 24.0,
        "temperature_2m": t2m,
        "relative_humidity_2m": rh,
        "precipitation_log": np.log1p(np.maximum(prec, 0.0)),
        "surface_pressure": pres,
        "wind_speed_10m": ws,
        "wind_dir_sin": np.sin(np.radians(wd)),
        "wind_dir_cos": np.cos(np.radians(wd)),
        "temp_x_humidity": t2m * rh / 100.0,
        "precip_roll_sum_24h_log": np.log1p(np.maximum(precip_roll_24h, 0.0)),
        "wind_roll_mean_24h": wind_roll_24h,
        "temp_roll_mean_24h": temp_roll_24h,
        "humidity_roll_mean_24h": rh_roll_24h,
        "temp_delta_from_origin": t2m - temp_arr[origin_idx],
        "humidity_delta_from_origin": rh - rh_arr[origin_idx],
        "pressure_delta_from_origin": pres - pres_arr[origin_idx],
        "wind_speed_delta_from_origin": ws - ws_arr[origin_idx],
        "temp_delta_from_diurnal": t2m - temp_arr[base_idx],
        "humidity_delta_from_diurnal": rh - rh_arr[base_idx],
        "pressure_delta_from_diurnal": pres - pres_arr[base_idx],
        "wind_speed_delta_from_diurnal": ws - ws_arr[base_idx],
        "hour_sin": np.sin(2.0 * np.pi * hr / 24.0),
        "hour_cos": np.cos(2.0 * np.pi * hr / 24.0),
        "month_sin": np.sin(2.0 * np.pi * mo / 12.0),
        "month_cos": np.cos(2.0 * np.pi * mo / 12.0),
        "day_sin": np.sin(2.0 * np.pi * dy / 365.0),
        "day_cos": np.cos(2.0 * np.pi * dy / 365.0),
        "dayofyear_sin": np.sin(2.0 * np.pi * doy / 365.0),
        "dayofyear_cos": np.cos(2.0 * np.pi * doy / 365.0),
        "is_haze_season": haze,
        "province_label": prov_lbl,
        "province_target_enc": prov_enc,
        "hotspot_log": hs_log,
        "frp_sum_log": fs_log,
        "frp_mean_log": fm_log,
        "hotspot_x_haze": hs_log * haze,
        "frp_x_haze": fs_log * haze,
        "wind_x_hotspot": ws * hs_log,
        "origin_hotspot_roll_sum_72h": origin_hs_roll_72h,
        "origin_frp_roll_sum_72h": origin_fs_roll_72h,
    }

    out_df = pd.DataFrame(feat_dict)
    return out_df[cols].fillna(0.0).astype(float).reset_index(drop=True)


def prepare_direct_feature_arrays(
    df: pd.DataFrame,
    provinces: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Precompute per-province aligned numpy arrays for fast vectorized Direct training/evaluation.

    Ensures exact numerical equivalence with ``build_direct_horizon_features()``.
    """
    prov_list = sorted(provinces) if provinces is not None else sorted(PROVINCES)
    work = df.copy()
    work["Datetime"] = pd.to_datetime(work["Datetime"])
    if "date" not in work.columns:
        work["date"] = work["Datetime"].dt.normalize()
    work = work.sort_values(["Province", "Datetime"]).reset_index(drop=True)

    dt_index = pd.DatetimeIndex(work[work["Province"] == prov_list[0]]["Datetime"].reset_index(drop=True))
    for prov in prov_list[1:]:
        prov_dts = pd.DatetimeIndex(work[work["Province"] == prov]["Datetime"].reset_index(drop=True))
        if len(prov_dts) != len(dt_index) or not (prov_dts == dt_index).all():
            raise ValueError(f"Timestamp grid mismatch for province {prov}.")

    base_cols = [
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
    arr: dict[str, np.ndarray] = {
        c: np.stack([work[work["Province"] == p][c].to_numpy(dtype=float) for p in prov_list], axis=0)
        for c in base_cols
    }

    # Operational 3-day trailing hotspot proxy: date in [t0_date - 3d, t0_date] (4 calendar days)
    daily = (
        work.groupby(["Province", "date"], as_index=False)[["hotspot_count", "frp_sum", "frp_mean"]]
        .mean()
        .sort_values(["Province", "date"])
    )
    for c in ["hotspot_count", "frp_sum", "frp_mean"]:
        daily[f"proxy_{c}"] = daily.groupby("Province")[c].transform(
            lambda s: s.rolling(4, min_periods=1).mean()
        )
    merged_p = (
        work[["Province", "Datetime", "date"]]
        .merge(
            daily[["Province", "date", "proxy_hotspot_count", "proxy_frp_sum", "proxy_frp_mean"]],
            on=["Province", "date"],
            how="left",
        )
        .sort_values(["Province", "Datetime"])
    )
    for c in ["proxy_hotspot_count", "proxy_frp_sum", "proxy_frp_mean"]:
        arr[c] = np.stack([merged_p[merged_p["Province"] == p][c].to_numpy(dtype=float) for p in prov_list], axis=0)

    prov_groups = {p: work[work["Province"] == p].reset_index(drop=True) for p in prov_list}
    arr["precip_roll_sum_24h"] = np.stack(
        [prov_groups[p]["precipitation"].rolling(24, min_periods=1).sum().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["wind_roll_mean_24h"] = np.stack(
        [prov_groups[p]["wind_speed_10m"].rolling(24, min_periods=1).mean().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["temp_roll_mean_24h"] = np.stack(
        [prov_groups[p]["temperature_2m"].rolling(24, min_periods=1).mean().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["humidity_roll_mean_24h"] = np.stack(
        [prov_groups[p]["relative_humidity_2m"].rolling(24, min_periods=1).mean().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["hotspot_roll_sum_72h"] = np.stack(
        [prov_groups[p]["hotspot_count"].rolling(72, min_periods=1).sum().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["frp_roll_sum_72h"] = np.stack(
        [prov_groups[p]["frp_sum"].rolling(72, min_periods=1).sum().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )

    arr["pm25_roll_mean_6h"] = np.stack(
        [prov_groups[p]["PM25"].rolling(6, min_periods=1).mean().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["pm25_roll_mean_24h"] = np.stack(
        [prov_groups[p]["PM25"].rolling(24, min_periods=1).mean().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["pm25_roll_std_24h"] = np.stack(
        [prov_groups[p]["PM25"].rolling(24, min_periods=1).std().fillna(0.0).to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["pm25_roll_max_24h"] = np.stack(
        [prov_groups[p]["PM25"].rolling(24, min_periods=1).max().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["pm25_roll_min_24h"] = np.stack(
        [prov_groups[p]["PM25"].rolling(24, min_periods=1).min().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["pm25_roll_mean_72h"] = np.stack(
        [prov_groups[p]["PM25"].rolling(72, min_periods=1).mean().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["pm25_roll_mean_168h"] = np.stack(
        [prov_groups[p]["PM25"].rolling(168, min_periods=1).mean().to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )
    arr["pm25_roll_std_168h"] = np.stack(
        [prov_groups[p]["PM25"].rolling(168, min_periods=1).std().fillna(0.0).to_numpy(dtype=float) for p in prov_list],
        axis=0,
    )

    cal = {
        "hour": dt_index.hour.to_numpy(dtype=float),
        "month": dt_index.month.to_numpy(dtype=float),
        "day": dt_index.day.to_numpy(dtype=float),
        "dayofyear": dt_index.dayofyear.to_numpy(dtype=float),
        "date_ord": dt_index.normalize().asi8,
    }
    return {"provs": prov_list, "dt_index": dt_index, "arr": arr, "cal": cal}


def build_direct_matrix_from_arrays(
    prep: Mapping[str, Any],
    origin_positions: np.ndarray,
    horizons: Sequence[int] | np.ndarray,
    province_mean_map: Mapping[str, float] = PROVINCE_MEAN_MAP,
    province_labels: Mapping[str, int] | Any = PROVINCE_LABELS,
    feature_list: Sequence[str] | None = None,
    use_proxy_for_future_day: bool = True,
    dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build vectorized feature matrix ``X`` and target arrays ``(y_residual, y_true, diurnal_base)``.

    Flattens trajectories in order ``(province, origin, horizon)``.
    """
    cols = list(feature_list) if feature_list is not None else list(DIRECT_FEATURES)
    provs: list[str] = list(prep["provs"])
    arr: Mapping[str, np.ndarray] = prep["arr"]
    cal: Mapping[str, np.ndarray] = prep["cal"]
    n_prov = len(provs)

    orig_arr = np.asarray(origin_positions, dtype=int)
    h_arr = np.asarray(horizons, dtype=int)
    n_orig = len(orig_arr)
    n_h = len(h_arr)

    orig_grid = np.repeat(orig_arr[:, None], n_h, axis=1)
    h_grid = np.repeat(h_arr[None, :], n_orig, axis=0)
    targ_grid = orig_grid + h_grid
    diurnal_off = np.asarray(diurnal_offset_hours(h_grid), dtype=int)
    base_grid = orig_grid + diurnal_off

    p_idx = np.repeat(np.arange(n_prov), n_orig * n_h)
    o_pos = np.tile(orig_grid.reshape(-1), n_prov)
    t_pos = np.tile(targ_grid.reshape(-1), n_prov)
    b_pos = np.tile(base_grid.reshape(-1), n_prov)
    h_vec = np.tile(h_grid.reshape(-1), n_prov).astype(float)

    n_rows = len(p_idx)
    X = np.empty((n_rows, len(cols)), dtype=dtype)

    diurnal_base = arr["PM25"][p_idx, b_pos]
    origin_pm25 = arr["PM25"][p_idx, o_pos]
    y_true = arr["PM25"][p_idx, t_pos]
    y_res = y_true - diurnal_base

    roll24_mean = arr["pm25_roll_mean_24h"][p_idx, o_pos]
    roll168_mean = arr["pm25_roll_mean_168h"][p_idx, o_pos]

    prov_lbl_lut = np.empty(n_prov, dtype=float)
    prov_enc_lut = np.empty(n_prov, dtype=float)
    for pi, p_name in enumerate(provs):
        lbl_v, enc_v = _encode_province(p_name, province_mean_map, province_labels)
        prov_lbl_lut[pi] = lbl_v
        prov_enc_lut[pi] = enc_v
    prov_lbl = prov_lbl_lut[p_idx]
    prov_enc = prov_enc_lut[p_idx]

    hr = cal["hour"][t_pos]
    mo = cal["month"][t_pos]
    dy = cal["day"][t_pos]
    doy = cal["dayofyear"][t_pos]
    haze = np.isin(mo, MODEL_HAZE_MONTHS).astype(float)

    t2m = arr["temperature_2m"][p_idx, t_pos]
    rh = arr["relative_humidity_2m"][p_idx, t_pos]
    prec = arr["precipitation"][p_idx, t_pos]
    pres = arr["surface_pressure"][p_idx, t_pos]
    ws = arr["wind_speed_10m"][p_idx, t_pos]
    wd = arr["wind_direction_10m"][p_idx, t_pos]

    if use_proxy_for_future_day:
        fut_day = cal["date_ord"][t_pos] > cal["date_ord"][o_pos]
        hs = np.where(fut_day, arr["proxy_hotspot_count"][p_idx, o_pos], arr["hotspot_count"][p_idx, t_pos])
        fs = np.where(fut_day, arr["proxy_frp_sum"][p_idx, o_pos], arr["frp_sum"][p_idx, t_pos])
        fm = np.where(fut_day, arr["proxy_frp_mean"][p_idx, o_pos], arr["frp_mean"][p_idx, t_pos])
    else:
        hs = arr["hotspot_count"][p_idx, t_pos]
        fs = arr["frp_sum"][p_idx, t_pos]
        fm = arr["frp_mean"][p_idx, t_pos]

    hs_log = np.log1p(np.maximum(hs, 0.0))
    fs_log = np.log1p(np.maximum(fs, 0.0))
    fm_log = np.log1p(np.maximum(fm, 0.0))

    feat_map: dict[str, np.ndarray] = {
        "diurnal_baseline_pm25": diurnal_base,
        "origin_pm25": origin_pm25,
        "origin_pm25_minus_diurnal": origin_pm25 - diurnal_base,
        "origin_pm25_roll_mean_6h": arr["pm25_roll_mean_6h"][p_idx, o_pos],
        "origin_pm25_roll_mean_24h": roll24_mean,
        "origin_pm25_roll_std_24h": arr["pm25_roll_std_24h"][p_idx, o_pos],
        "origin_pm25_roll_max_24h": arr["pm25_roll_max_24h"][p_idx, o_pos],
        "origin_pm25_roll_min_24h": arr["pm25_roll_min_24h"][p_idx, o_pos],
        "origin_pm25_roll_mean_72h": arr["pm25_roll_mean_72h"][p_idx, o_pos],
        "origin_pm25_roll_mean_168h": roll168_mean,
        "origin_pm25_roll_std_168h": arr["pm25_roll_std_168h"][p_idx, o_pos],
        "origin_pm25_delta_1h": origin_pm25 - arr["PM25"][p_idx, o_pos - 1],
        "origin_pm25_delta_6h": origin_pm25 - arr["PM25"][p_idx, o_pos - 6],
        "origin_pm25_delta_24h": origin_pm25 - arr["PM25"][p_idx, o_pos - 24],
        "origin_pm25_minus_roll168h": origin_pm25 - roll168_mean,
        "diurnal_minus_roll24h": diurnal_base - roll24_mean,
        "diurnal_minus_roll168h": diurnal_base - roll168_mean,
        "diurnal_minus_province_mean": diurnal_base - prov_enc,
        "horizon_h": h_vec,
        "horizon_days": h_vec / 24.0,
        "temperature_2m": t2m,
        "relative_humidity_2m": rh,
        "precipitation_log": np.log1p(np.maximum(prec, 0.0)),
        "surface_pressure": pres,
        "wind_speed_10m": ws,
        "wind_dir_sin": np.sin(np.radians(wd)),
        "wind_dir_cos": np.cos(np.radians(wd)),
        "temp_x_humidity": t2m * rh / 100.0,
        "precip_roll_sum_24h_log": np.log1p(np.maximum(arr["precip_roll_sum_24h"][p_idx, t_pos], 0.0)),
        "wind_roll_mean_24h": arr["wind_roll_mean_24h"][p_idx, t_pos],
        "temp_roll_mean_24h": arr["temp_roll_mean_24h"][p_idx, t_pos],
        "humidity_roll_mean_24h": arr["humidity_roll_mean_24h"][p_idx, t_pos],
        "temp_delta_from_origin": t2m - arr["temperature_2m"][p_idx, o_pos],
        "humidity_delta_from_origin": rh - arr["relative_humidity_2m"][p_idx, o_pos],
        "pressure_delta_from_origin": pres - arr["surface_pressure"][p_idx, o_pos],
        "wind_speed_delta_from_origin": ws - arr["wind_speed_10m"][p_idx, o_pos],
        "temp_delta_from_diurnal": t2m - arr["temperature_2m"][p_idx, b_pos],
        "humidity_delta_from_diurnal": rh - arr["relative_humidity_2m"][p_idx, b_pos],
        "pressure_delta_from_diurnal": pres - arr["surface_pressure"][p_idx, b_pos],
        "wind_speed_delta_from_diurnal": ws - arr["wind_speed_10m"][p_idx, b_pos],
        "hour_sin": np.sin(2.0 * np.pi * hr / 24.0),
        "hour_cos": np.cos(2.0 * np.pi * hr / 24.0),
        "month_sin": np.sin(2.0 * np.pi * mo / 12.0),
        "month_cos": np.cos(2.0 * np.pi * mo / 12.0),
        "day_sin": np.sin(2.0 * np.pi * dy / 365.0),
        "day_cos": np.cos(2.0 * np.pi * dy / 365.0),
        "dayofyear_sin": np.sin(2.0 * np.pi * doy / 365.0),
        "dayofyear_cos": np.cos(2.0 * np.pi * doy / 365.0),
        "is_haze_season": haze,
        "province_label": prov_lbl,
        "province_target_enc": prov_enc,
        "hotspot_log": hs_log,
        "frp_sum_log": fs_log,
        "frp_mean_log": fm_log,
        "hotspot_x_haze": hs_log * haze,
        "frp_x_haze": fs_log * haze,
        "wind_x_hotspot": ws * hs_log,
        "origin_hotspot_roll_sum_72h": arr["hotspot_roll_sum_72h"][p_idx, o_pos],
        "origin_frp_roll_sum_72h": arr["frp_roll_sum_72h"][p_idx, o_pos],
    }

    for i, col in enumerate(cols):
        X[:, i] = np.nan_to_num(feat_map[col], nan=0.0).astype(dtype, copy=False)

    return X, y_res.astype(float), y_true.astype(float), diurnal_base.astype(float)


def resolve_merged_dataset_path(repo_root: Path | None = None) -> Path:
    """Resolve the merged training dataset path, preferring compressed ``.csv.gz`` over ``.csv``."""
    base = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    gz_path = base / "data" / "processed" / "openmeteo_firms_merged.csv.gz"
    if gz_path.exists():
        return gz_path
    return base / "data" / "processed" / "openmeteo_firms_merged.csv"

