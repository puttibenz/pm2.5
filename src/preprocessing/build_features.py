"""Shared model loader and feature engineering utilities for PM2.5 forecasting."""

from __future__ import annotations

import json
import sys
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
        WINDOWS,
    )

TARGET = "PM25"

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


def _resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        candidate = REPO_ROOT / p
        if candidate.exists():
            return candidate
    return p


def load_native_model(model_path: Path | str | None = None) -> XGBRegressor:
    """Load the trained XGBoost regressor from native JSON format."""
    path = (
        _resolve_repo_path(model_path)
        if model_path is not None
        else REPO_ROOT / MODEL_PATH_REL
    )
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


def build_features_batch(
    target_df: pd.DataFrame,
    history_df: pd.DataFrame | None = None,
    province_mean_map: Mapping[str, float] = PROVINCE_MEAN_MAP,
    province_labels: Mapping[str, int] | Any = PROVINCE_LABELS,
) -> pd.DataFrame:
    """
    Build all 69 model features in batch per province, prepending history_df for lags/rolling.

    Matches notebooks/modeling.ipynb Cell 1 feature definitions across all provinces:
    - is_haze_season: month in MODEL_HAZE_MONTHS ([3, 4])
    - day_sin / day_cos: day / 365
    - pm25_roll_std_*: pandas rolling(..., min_periods=1).std() (ddof=1)
    - temp_x_humidity: temperature_2m * relative_humidity_2m / 100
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
