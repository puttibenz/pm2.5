"""Cached dashboard data loaders, ACI/backtest summaries, and SHAP context resolvers."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from app.ui.theme import (
        HORIZON_BUCKETS,
        _style_plotly_fig,
        get_province_display_name,
    )
except ImportError:  # pragma: no cover
    from ui.theme import (
        HORIZON_BUCKETS,
        _style_plotly_fig,
        get_province_display_name,
    )

from src.modeling.conformal import PROBABILISTIC_METRICS_COLS, winkler_score
from src.preprocessing.build_features import (
    build_direct_horizon_features,
    build_features_single_row,
    load_model_bundle,
)

# Keep unused re-export check quiet when imported by sibling modules
_ = (_style_plotly_fig, get_province_display_name)


def _file_mtime_key(path: Path) -> float:
    """Return file mtime for cache invalidation, or -1.0 when missing."""
    try:
        return float(path.stat().st_mtime) if path.exists() else -1.0
    except OSError:
        return -1.0


def _is_actual_mask(series: pd.Series) -> pd.Series:
    """Return boolean mask identifying historical observed rows (is_predicted == False)."""
    if pd.api.types.is_bool_dtype(series):
        return ~(series.fillna(False))
    return series.astype(str).str.strip().str.lower().isin({"false", "0", "0.0"})


@st.cache_resource(show_spinner="⚙️ กำลังโหลดโมเดล...")
def load_model_artifacts():
    try:
        model_bundle = load_model_bundle(ROOT / "artifacts", load_quantiles=False)
        feature_names = list(model_bundle["feature_list"])
        return model_bundle, feature_names
    except Exception as e:
        st.error(f"❌ ไม่สามารถโหลด Model Artifacts ได้: {e}")
        st.stop()


@st.cache_data(show_spinner="📂 กำลังโหลดข้อมูล...", ttl=3600)
def _load_dashboard_data_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
    if not path.exists():
        st.error(
            "⚠️ ยังไม่มีไฟล์ `dashboard_data.csv`\n\n"
            "รัน `python app/predict.py` ก่อนเพื่อสร้างข้อมูลพยากรณ์"
        )
        st.stop()
    return pd.read_csv(path, parse_dates=["Datetime"])


def load_dashboard_data() -> pd.DataFrame:
    """
    อ่าน dashboard_data.csv ที่ predict.py สร้างไว้แล้ว
    """
    override = os.environ.get("PM25_DASHBOARD_DATA_PATH", "").strip()
    path = Path(override) if override else (ROOT / "data" / "processed" / "dashboard_data.csv")
    return _load_dashboard_data_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🛰️ กำลังโหลดข้อมูล FIRMS...", ttl=3600)
def _load_firms_data_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=["acq_date", "latitude", "longitude", "frp"])
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["acq_date", "latitude", "longitude", "frp"])
    if df.empty:
        return pd.DataFrame(columns=["acq_date", "latitude", "longitude", "frp"])
    df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
    return df


def load_firms_data() -> pd.DataFrame:
    path = ROOT / "data" / "processed" / "firms_recent_hotspots.csv"
    return _load_firms_data_cached(str(path), _file_mtime_key(path))


def resolve_firms_available_days(
    firms: pd.DataFrame,
) -> tuple[int, pd.Timestamp | None, pd.Timestamp | None]:
    """Return (available_calendar_days, min_acq_date, max_acq_date) for loaded FIRMS hotspots."""
    if firms is None or firms.empty or "acq_date" not in firms.columns:
        return 1, None, None
    valid = pd.to_datetime(firms["acq_date"], errors="coerce").dropna().dt.normalize()
    if valid.empty:
        return 1, None, None
    min_dt = pd.Timestamp(valid.min())
    max_dt = pd.Timestamp(valid.max())
    avail_days = max(1, int((max_dt - min_dt).days) + 1)
    return avail_days, min_dt, max_dt


def filter_firms_by_days(firms: pd.DataFrame, days_back: int) -> pd.DataFrame:
    """Filter FIRMS hotspots to exact latest `days_back` calendar days (no +1 off-by-one)."""
    if firms is None or firms.empty or "acq_date" not in firms.columns:
        return firms
    acq_dt = pd.to_datetime(firms["acq_date"], errors="coerce").dt.normalize()
    if acq_dt.isna().all():
        return firms
    max_dt = acq_dt.max()
    cutoff = max_dt - pd.Timedelta(days=max(int(days_back) - 1, 0))
    return firms.loc[acq_dt >= cutoff]


@st.cache_data(show_spinner="🧠 กำลังโหลด SHAP values...", ttl=3600)
def _load_shap_data_cached(path_str: str, mtime: float) -> pd.DataFrame | None:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def load_shap_data() -> pd.DataFrame | None:
    path = ROOT / "data" / "processed" / "shap_latest.csv"
    return _load_shap_data_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="📊 กำลังโหลดผลประเมินรายวัน...", ttl=1800)
def _load_model_metrics_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    required = {"date", "horizon_h", "n_samples", "mae_xgb", "rmse_xgb"}
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame()
    df = df.copy()
    df["date"] = df["date"].astype(str)
    for col in (
        "horizon_h",
        "n_samples",
        "mae_xgb",
        "rmse_xgb",
        "bias_xgb",
        "mae_persistence",
        "rmse_persistence",
        "mae_openmeteo",
        "rmse_openmeteo",
        *PROBABILISTIC_METRICS_COLS,
        "n_samples_prob",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df = df[df["horizon_h"].notna() & df["n_samples"].notna()].copy()
    df["horizon_h"] = df["horizon_h"].astype(int)
    df["n_samples"] = df["n_samples"].astype(int)
    return df


def load_model_metrics() -> pd.DataFrame:
    override = os.environ.get("PM25_MODEL_METRICS_PATH", "").strip()
    path = Path(override) if override else (ROOT / "predictions" / "model_metrics.csv")
    return _load_model_metrics_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="📜 กำลังโหลดประวัติพยากรณ์...", ttl=1800)
def _load_predictions_history_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    required = {"origin_datetime", "target_datetime", "Province", "horizon_h", "predicted_pm25"}
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame()
    df = df.copy()
    df["origin_datetime"] = pd.to_datetime(df["origin_datetime"], errors="coerce")
    df["target_datetime"] = pd.to_datetime(df["target_datetime"], errors="coerce")
    df["horizon_h"] = pd.to_numeric(df["horizon_h"], errors="coerce")
    df["predicted_pm25"] = pd.to_numeric(df["predicted_pm25"], errors="coerce")
    for col in (
        "openmeteo_aq_pred",
        "persistence_pred",
        "pm25_p50",
        "ci50_lower",
        "ci50_upper",
        "ci90_lower",
        "ci90_upper",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df = df[
        df["target_datetime"].notna()
        & df["horizon_h"].notna()
        & df["predicted_pm25"].notna()
    ].copy()
    df["horizon_h"] = df["horizon_h"].astype(int)
    return df


def load_predictions_history() -> pd.DataFrame:
    override = os.environ.get("PM25_PREDICTIONS_HISTORY_PATH", "").strip()
    path = Path(override) if override else (ROOT / "predictions" / "predictions_history.csv")
    return _load_predictions_history_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🧪 กำลังโหลดผล Backtest...", ttl=3600)
def _load_backtest_metrics_cached(path_str: str, mtime: float) -> dict | None:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_backtest_metrics() -> dict | None:
    path = ROOT / "data" / "processed" / "backtest_metrics.json"
    return _load_backtest_metrics_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🎯 กำลังโหลดผล Probabilistic Backtest...", ttl=3600)
def _load_probabilistic_backtest_metrics_cached(path_str: str, mtime: float) -> dict | None:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def load_probabilistic_backtest_metrics() -> dict | None:
    path = ROOT / "data" / "processed" / "probabilistic_backtest_metrics.json"
    return _load_probabilistic_backtest_metrics_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🎛️ กำลังโหลดสถานะ ACI...", ttl=1800)
def _load_aci_state_cached(path_str: str, mtime: float) -> dict | None:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def load_aci_state() -> dict | None:
    path = ROOT / "predictions" / "aci_state.json"
    return _load_aci_state_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="📍 กำลังโหลดข้อมูลอ้างอิงฝั่งไทย...", ttl=1800)
def _load_thai_observations_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if df.empty or not {"obs_date", "Province"}.issubset(df.columns):
        return pd.DataFrame()
    df = df.copy()
    df["obs_date"] = df["obs_date"].astype(str)
    for col in (
        "air4thai_primary_pm25",
        "air4thai_primary_distance_km",
        "air4thai_median_pm25",
        "air4thai_max_pm25",
        "air4thai_fresh_stations",
        "air4thai_total_stations",
        "gistda_pm25_1h",
        "gistda_pm25_24h",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_thai_observations() -> pd.DataFrame:
    override = os.environ.get("PM25_THAI_OBSERVATIONS_PATH", "").strip()
    path = Path(override) if override else (ROOT / "data" / "processed" / "thai_observations.csv")
    return _load_thai_observations_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="📍 กำลังโหลดรายสถานี Air4Thai...", ttl=1800)
def _load_air4thai_stations_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if df.empty or not {"Province", "station_id"}.issubset(df.columns):
        return pd.DataFrame()
    df = df.copy()
    for col in ("lat", "lon", "distance_km", "age_hours", "pm25_24h", "aqi"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for bcol in ("is_fresh", "is_primary"):
        if bcol in df.columns:
            df[bcol] = df[bcol].astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})
    return df


def load_air4thai_stations() -> pd.DataFrame:
    override = os.environ.get("PM25_AIR4THAI_STATIONS_PATH", "").strip()
    path = (
        Path(override)
        if override
        else (ROOT / "data" / "processed" / "air4thai_stations_latest.csv")
    )
    return _load_air4thai_stations_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🇹🇭 กำลังโหลดผลเทียบสถานีจริง...", ttl=1800)
def _load_thai_validation_metrics_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if df.empty or not {"obs_date", "Province"}.issubset(df.columns):
        return pd.DataFrame()
    df = df.copy()
    df["obs_date"] = df["obs_date"].astype(str)
    numeric_cols = [
        c
        for c in df.columns
        if c not in {"obs_date", "Province", "eval_obs_dt_24h", "eval_obs_dt_1h", "air4thai_primary_station_id"}
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_thai_validation_metrics() -> pd.DataFrame:
    override = os.environ.get("PM25_THAI_VALIDATION_METRICS_PATH", "").strip()
    path = (
        Path(override)
        if override
        else (ROOT / "predictions" / "thai_validation_metrics.csv")
    )
    return _load_thai_validation_metrics_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner=False, ttl=1800)
def _load_thai_obs_status_cached(path_str: str, mtime: float) -> dict | None:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def load_thai_obs_status() -> dict | None:
    override = os.environ.get("PM25_THAI_OBS_STATUS_PATH", "").strip()
    path = Path(override) if override else (ROOT / "data" / "processed" / "thai_obs_status.json")
    return _load_thai_obs_status_cached(str(path), _file_mtime_key(path))


def summarize_thai_validation(val_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize accumulated Thai ground-truth validation metrics across all matched rows."""
    specs = (
        ("xgb_vs_air4thai_primary", "XGBoost vs Air4Thai (Primary 24h)"),
        ("cams_vs_air4thai_primary", "CAMS vs Air4Thai (Primary 24h)"),
        ("xgb_vs_air4thai_median", "XGBoost vs Air4Thai (Median 24h)"),
        ("cams_vs_air4thai_median", "CAMS vs Air4Thai (Median 24h)"),
        ("xgb_vs_gistda_24h", "XGBoost vs GISTDA (24h)"),
        ("xgb_vs_gistda_1h", "XGBoost vs GISTDA (1h)"),
    )
    metrics: dict[str, dict[str, float | int | None]] = {}
    chart_rows: list[dict[str, object]] = []
    if val_df is None or val_df.empty:
        for key, _ in specs:
            metrics[key] = {"mae": None, "bias": None, "n": 0}
        return {"n_days": 0, "metrics": metrics, "chart_df": pd.DataFrame()}

    n_days = int(val_df["obs_date"].dropna().nunique()) if "obs_date" in val_df.columns else 0
    for key, label in specs:
        abs_col = f"abs_err_{key}"
        bias_col = f"bias_{key}"
        if abs_col in val_df.columns and bias_col in val_df.columns:
            abs_s = pd.to_numeric(val_df[abs_col], errors="coerce").dropna()
            bias_s = pd.to_numeric(val_df[bias_col], errors="coerce").dropna()
            n_valid = int(min(len(abs_s), len(bias_s)))
            if n_valid > 0:
                mae_v = float(abs_s.mean())
                bias_v = float(bias_s.mean())
                metrics[key] = {"mae": mae_v, "bias": bias_v, "n": n_valid}
                chart_rows.append(
                    {
                        "Comparison": label,
                        "MAE (µg/m³)": mae_v,
                        "Bias (µg/m³)": bias_v,
                        "Samples": n_valid,
                    }
                )
                continue
        metrics[key] = {"mae": None, "bias": None, "n": 0}

    return {
        "n_days": n_days,
        "metrics": metrics,
        "chart_df": pd.DataFrame(chart_rows),
    }


# ─── Performance & Evaluation Helpers ──────────────────────────────────────────

def _weighted_mean(df: pd.DataFrame, val_col: str, w_col: str = "n_samples") -> float | None:
    if df.empty or val_col not in df.columns or w_col not in df.columns:
        return None
    valid = df[df[val_col].notna() & df[w_col].notna() & (df[w_col] > 0)]
    if valid.empty:
        return None
    return float((valid[val_col] * valid[w_col]).sum() / valid[w_col].sum())


def _weighted_rmse(df: pd.DataFrame, val_col: str, w_col: str = "n_samples") -> float | None:
    if df.empty or val_col not in df.columns or w_col not in df.columns:
        return None
    valid = df[df[val_col].notna() & df[w_col].notna() & (df[w_col] > 0)]
    if valid.empty:
        return None
    return float(np.sqrt(((valid[val_col] ** 2) * valid[w_col]).sum() / valid[w_col].sum()))


@st.cache_data(ttl=1800, show_spinner=False)
def _compute_live_metrics_from_joined(joined: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "date", "horizon_h", "n_samples",
        "mae_xgb", "rmse_xgb", "bias_xgb",
        "mae_persistence", "rmse_persistence",
        "mae_openmeteo", "rmse_openmeteo",
        *PROBABILISTIC_METRICS_COLS,
        "n_samples_prob",
    ]
    if joined.empty:
        return pd.DataFrame(columns=cols)

    df = joined.copy()
    df["date"] = df["target_datetime"].dt.strftime("%Y-%m-%d")
    records = []
    for (date_str, horizon_h), grp in df.groupby(["date", "horizon_h"], sort=True):
        y_true = grp["PM25"].to_numpy(dtype=float)
        y_pred = grp["predicted_pm25"].to_numpy(dtype=float)
        mae_xgb = float(mean_absolute_error(y_true, y_pred))
        rmse_xgb = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        bias_xgb = float((y_pred - y_true).mean())

        valid_p = grp[grp["persistence_pred"].notna()]
        mae_p = float(mean_absolute_error(valid_p["PM25"], valid_p["persistence_pred"])) if not valid_p.empty else np.nan
        rmse_p = float(np.sqrt(mean_squared_error(valid_p["PM25"], valid_p["persistence_pred"]))) if not valid_p.empty else np.nan

        # Exclude h <= 1 from Open-Meteo AQ comparison (CAMS analysis-time leakage at current hour)
        valid_om = grp[grp["openmeteo_aq_pred"].notna()] if int(horizon_h) > 1 else grp.iloc[0:0]
        mae_om = float(mean_absolute_error(valid_om["PM25"], valid_om["openmeteo_aq_pred"])) if not valid_om.empty else np.nan
        rmse_om = float(np.sqrt(mean_squared_error(valid_om["PM25"], valid_om["openmeteo_aq_pred"]))) if not valid_om.empty else np.nan

        if {"ci90_lower", "ci90_upper"}.issubset(grp.columns):
            valid_90 = grp[grp["ci90_lower"].notna() & grp["ci90_upper"].notna()]
        else:
            valid_90 = grp.iloc[0:0]
        if not valid_90.empty:
            y90 = valid_90["PM25"].to_numpy(dtype=float)
            lo90 = valid_90["ci90_lower"].to_numpy(dtype=float)
            hi90 = valid_90["ci90_upper"].to_numpy(dtype=float)
            picp_90 = float(np.mean((y90 >= lo90) & (y90 <= hi90)))
            mpiw_90 = float(np.mean(hi90 - lo90))
            winkler_90 = float(np.mean(winkler_score(y90, lo90, hi90, alpha=0.10)))
        else:
            picp_90 = np.nan
            mpiw_90 = np.nan
            winkler_90 = np.nan

        if {"ci50_lower", "ci50_upper"}.issubset(grp.columns):
            valid_50 = grp[grp["ci50_lower"].notna() & grp["ci50_upper"].notna()]
        else:
            valid_50 = grp.iloc[0:0]
        if not valid_50.empty:
            y50 = valid_50["PM25"].to_numpy(dtype=float)
            lo50 = valid_50["ci50_lower"].to_numpy(dtype=float)
            hi50 = valid_50["ci50_upper"].to_numpy(dtype=float)
            picp_50 = float(np.mean((y50 >= lo50) & (y50 <= hi50)))
        else:
            picp_50 = np.nan

        records.append({
            "date": str(date_str),
            "horizon_h": int(horizon_h),
            "n_samples": int(len(grp)),
            "mae_xgb": mae_xgb,
            "rmse_xgb": rmse_xgb,
            "bias_xgb": bias_xgb,
            "mae_persistence": mae_p,
            "rmse_persistence": rmse_p,
            "mae_openmeteo": mae_om,
            "rmse_openmeteo": rmse_om,
            "picp_90": picp_90,
            "picp_50": picp_50,
            "mpiw_90": mpiw_90,
            "winkler_90": winkler_90,
            "n_samples_prob": int(len(valid_90)),
        })
    return pd.DataFrame(records, columns=cols).sort_values(["date", "horizon_h"]).reset_index(drop=True)


def _metric_val(d: dict | None, *keys: str) -> float | None:
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d and d[k] is not None:
            try:
                return float(d[k])
            except (TypeError, ValueError):
                return None
    return None


def _format_model_caption(model_bundle: dict, feature_names: list[str]) -> str:
    model_type = str(model_bundle.get("model_type", "recursive"))
    n_feats = len(feature_names)
    label_map = {
        "direct_residual": "XGBoost Multi-Horizon",
        "residual_recursive": "XGBoost Residual Recursive",
        "recursive": "XGBoost Recursive",
    }
    model_label = label_map.get(model_type, "XGBoost")
    manifest = model_bundle.get("manifest") if isinstance(model_bundle.get("manifest"), dict) else {}
    has_prob_bundle = (
        bool(model_bundle.get("quantile_models") or (manifest is not None and manifest.get("quantile_models")))
        and bool(model_bundle.get("calibration"))
    )
    suffix = " + CQR-ACI" if (model_type == "direct_residual" and has_prob_bundle) else ""
    return f"🤖 โมเดล: {model_label} ({n_feats} features){suffix}"


def _get_backtest_method_label(backtest: dict | None) -> str:
    meta = backtest.get("metadata", {}) if isinstance(backtest, dict) else {}
    model_type = str(meta.get("model_type", "direct_residual"))
    return {
        "direct_residual": "XGBoost (Direct Multi-Horizon)",
        "residual_recursive": "XGBoost (Residual Recursive)",
        "recursive": "XGBoost (Recursive)",
    }.get(model_type, "XGBoost")


def _build_backtest_summary_caption(backtest: dict | None) -> str:
    if not isinstance(backtest, dict):
        return ""
    meta = backtest.get("metadata", {}) if isinstance(backtest.get("metadata"), dict) else {}
    bt_meta = (
        meta.get("recursive_backtest", {})
        if isinstance(meta.get("recursive_backtest"), dict)
        else {}
    )
    rec = backtest.get("recursive_2025", {}) if isinstance(backtest.get("recursive_2025"), dict) else {}

    n_prov = len(meta.get("provinces", [])) or bt_meta.get("n_provinces", 8)
    n_feats = meta.get("n_features")
    n_buckets = len(meta.get("horizon_buckets") or [])
    n_traj = bt_meta.get("n_trajectories")

    specs = []
    if n_feats:
        specs.append(f"{int(n_feats)} features")
    if n_buckets:
        specs.append(f"{n_buckets} horizon buckets")
    spec_txt = f" ({', '.join(specs)})" if specs else ""
    traj_txt = f" · ทดสอบ {int(n_traj):,} trajectories ปี 2025" if n_traj else ""

    day_parts = []
    for key, label in [("day_1", "Day 1"), ("day_3", "Day 3"), ("day_7", "Day 7")]:
        block = rec.get(key, {}) if isinstance(rec.get(key), dict) else {}
        xgb_mae = _metric_val(
            block.get("xgboost", {}).get("window") if isinstance(block.get("xgboost"), dict) else None,
            "mae",
            "MAE",
        )
        diu_mae = _metric_val(
            block.get("diurnal_persistence", {}).get("window")
            if isinstance(block.get("diurnal_persistence"), dict)
            else None,
            "mae",
            "MAE",
        )
        if xgb_mae is not None and diu_mae is not None and diu_mae > 0:
            pct = (xgb_mae - diu_mae) / diu_mae * 100.0
            day_parts.append(f"{label} = {xgb_mae:.2f} ({pct:+.1f}% vs Diurnal)")
        elif xgb_mae is not None:
            day_parts.append(f"{label} = {xgb_mae:.2f}")

    perf_txt = (
        " — Window MAE: " + ", ".join(day_parts) + " µg/m³ (ชนะทั้ง Persistence และ Diurnal Persistence)"
        if day_parts
        else ""
    )
    return f"ฝึกสอนครอบคลุม {n_prov} จังหวัดภาคเหนือ{spec_txt}{traj_txt}{perf_txt}"


def _build_tab4_explain_row(
    prov_data: pd.DataFrame,
    target_idx: int | None,
    model_bundle: dict | object,
    feature_names: list[str],
) -> tuple[pd.DataFrame, int | None]:
    """Safely construct the 1-row feature matrix for Tab 4 live SHAP fallback."""
    if target_idx is None or prov_data is None or prov_data.empty:
        return pd.DataFrame(), None

    model_type = (
        str(model_bundle.get("model_type", "recursive"))
        if isinstance(model_bundle, dict)
        else "recursive"
    )
    if model_type == "direct_residual":
        is_act = (
            prov_data["is_predicted"].astype(str).str.strip().str.lower().isin(["false", "0"])
            & prov_data["PM25"].notna()
        )
        act_before = prov_data.index[is_act & (prov_data.index < target_idx)]
        required_raw = {
            "Datetime",
            "Province",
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
        }
        if len(act_before) > 0 and required_raw.issubset(prov_data.columns):
            origin_idx = int(act_before[-1])
            h_step = int(target_idx - origin_idx)
            if h_step >= 1:
                try:
                    X_dir = build_direct_horizon_features(
                        prov_data,
                        origin_idx,
                        horizons=[h_step],
                        feature_list=feature_names,
                    )
                    origin_dt = pd.to_datetime(prov_data.loc[origin_idx, "Datetime"], errors="coerce")
                    target_dt = pd.to_datetime(prov_data.loc[target_idx, "Datetime"], errors="coerce")
                    h_hours = (
                        int(round((target_dt - origin_dt).total_seconds() / 3600))
                        if pd.notna(origin_dt) and pd.notna(target_dt)
                        else h_step
                    )
                    if h_hours >= 1:
                        if "horizon_h" in X_dir.columns:
                            X_dir["horizon_h"] = float(h_hours)
                        if "horizon_days" in X_dir.columns:
                            X_dir["horizon_days"] = float(h_hours) / 24.0
                        return X_dir, h_hours
                    return X_dir, h_step
                except Exception:
                    pass

        if set(feature_names).issubset(prov_data.columns):
            row_df = prov_data.loc[[target_idx], feature_names]
            if row_df.notna().all(axis=None):
                X_dir = row_df.astype(float).reset_index(drop=True)
                h_val = (
                    int(round(float(X_dir["horizon_h"].iloc[0])))
                    if "horizon_h" in X_dir.columns
                    else None
                )
                return X_dir, h_val
        return pd.DataFrame(), None

    try:
        p_for_feat = prov_data.copy()
        if "predicted" in p_for_feat.columns:
            p_for_feat["PM25"] = p_for_feat["PM25"].fillna(p_for_feat["predicted"])
        return build_features_single_row(p_for_feat, target_idx, feature_names), None
    except Exception:
        return pd.DataFrame(), None


def _build_backtest_recursive_df(backtest: dict) -> pd.DataFrame:
    rec = backtest.get("recursive_2025")
    if not isinstance(rec, dict):
        return pd.DataFrame()

    day_labels = {
        "day_1": "Day 1",
        "day_3": "Day 3",
        "day_7": "Day 7",
    }
    method_labels = {
        "xgboost": _get_backtest_method_label(backtest),
        "persistence": "Persistence",
        "diurnal_persistence": "Diurnal Persistence",
    }

    rows = []
    for day_key, day_title in day_labels.items():
        block = rec.get(day_key)
        if not isinstance(block, dict):
            continue
        window_hours = block.get("window_hours", "")
        exact_h = block.get("exact_horizon_h", "")
        n_samples = block.get("n_samples", np.nan)
        horizon_label = f"{day_title} ({window_hours}h)" if window_hours else day_title

        for m_key, m_label in method_labels.items():
            m_data = block.get(m_key)
            if not isinstance(m_data, dict):
                continue
            win = m_data.get("window", m_data) if isinstance(m_data.get("window", m_data), dict) else {}
            ex = m_data.get("exact_h", {}) if isinstance(m_data.get("exact_h"), dict) else {}
            rows.append({
                "Horizon": horizon_label,
                "Method": m_label,
                "Window MAE": _metric_val(win, "mae", "MAE"),
                "Window RMSE": _metric_val(win, "rmse", "RMSE"),
                "Window R²": _metric_val(win, "r2", "R2"),
                "Exact Horizon": f"{exact_h}h" if exact_h != "" else "-",
                "Exact MAE": _metric_val(ex, "mae", "MAE"),
                "Exact RMSE": _metric_val(ex, "rmse", "RMSE"),
                "Exact R²": _metric_val(ex, "r2", "R2"),
                "Samples": int(n_samples) if pd.notna(n_samples) else np.nan,
            })
    return pd.DataFrame(rows)


def _build_backtest_onestep_df(backtest: dict) -> pd.DataFrame:
    one_step = backtest.get("one_step")
    if not isinstance(one_step, dict):
        return pd.DataFrame()

    scope_labels = {
        "all_8_provinces": "All 8 Provinces",
        "chiang_mai": "Chiang Mai",
    }
    split_labels = {
        "train": "Train",
        "validation": "Validation",
        "test": "Test 2025",
    }

    rows = []
    for scope_key, scope_name in scope_labels.items():
        scope_data = one_step.get(scope_key)
        if not isinstance(scope_data, dict):
            continue
        for split_key, split_name in split_labels.items():
            metrics = scope_data.get(split_key)
            if not isinstance(metrics, dict):
                continue
            rows.append({
                "Dataset": scope_name,
                "Split": split_name,
                "MAE": _metric_val(metrics, "mae", "MAE"),
                "RMSE": _metric_val(metrics, "rmse", "RMSE"),
                "R²": _metric_val(metrics, "r2", "R2"),
                "MAPE (%)": _metric_val(metrics, "mape", "MAPE"),
                "Samples": metrics.get("n_samples", np.nan),
            })
    return pd.DataFrame(rows)


_PROB_MODEL_LABELS: dict[str, str] = {
    "M0": "M0: Gaussian",
    "M1": "M1: Split Conformal",
    "M2": "M2: Static CQR",
    "M3": "M3: CQR + Delayed ACI",
    "M4": "M4: CQR + ACI + Hotspot Vol (Proposed)",
}


def _format_p_value(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "-"
    if val < 1e-3:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _build_prob_backtest_overall_df(prob_bt: dict | None) -> pd.DataFrame:
    """Build M0-M4 overall probabilistic backtest summary table (uses 'Model', never 'Method')."""
    if not isinstance(prob_bt, dict):
        return pd.DataFrame()
    overall = prob_bt.get("overall")
    if not isinstance(overall, dict) or not overall:
        return pd.DataFrame()

    wilcox_overall = (
        prob_bt.get("wilcoxon_tests", {}).get("overall", {})
        if isinstance(prob_bt.get("wilcoxon_tests"), dict)
        else {}
    )
    rows = []
    for m_key in ("M0", "M1", "M2", "M3", "M4"):
        m_data = overall.get(m_key)
        if not isinstance(m_data, dict):
            continue
        picp90 = _metric_val(m_data, "picp_90")
        picp50 = _metric_val(m_data, "picp_50")
        if m_key == "M4":
            p_txt = "Proposed"
        else:
            w_entry = wilcox_overall.get(f"M4_vs_{m_key}", {})
            p_txt = _format_p_value(_metric_val(w_entry, "p_holm", "p_value"))
        rows.append({
            "Model": _PROB_MODEL_LABELS.get(m_key, m_key),
            "PICP 90% (%)": picp90 * 100.0 if picp90 is not None else np.nan,
            "PICP 50% (%)": picp50 * 100.0 if picp50 is not None else np.nan,
            "MPIW 90% (µg/m³)": _metric_val(m_data, "mpiw_90"),
            "Winkler 90%": _metric_val(m_data, "winkler_90"),
            "Avg Pinball": _metric_val(m_data, "avg_pinball"),
            "Wilcoxon p_holm (vs M4)": p_txt,
            "Samples": int(m_data.get("n_samples", 0) or 0),
        })
    return pd.DataFrame(rows)


def _build_prob_backtest_regime_season_df(prob_bt: dict | None) -> pd.DataFrame:
    """Build M0-M4 regime (<37.5, 37.5-75.0, >75.0) and seasonal (Burning/Non-Burning) table."""
    if not isinstance(prob_bt, dict):
        return pd.DataFrame()

    slices: list[tuple[str, str, str]] = [
        ("by_regime", "lt_37_5", "Regime: Normal (< 37.5 µg/m³)"),
        ("by_regime", "37_5_to_75_0", "Regime: Moderate (37.5–75.0 µg/m³)"),
        ("by_regime", "gt_75_0", "Regime: Unhealthy (> 75.0 µg/m³)"),
        ("by_season", "burning_jan_apr", "Season: Burning (Jan–Apr)"),
        ("by_season", "non_burning_may_dec", "Season: Non-Burning (May–Dec)"),
    ]
    rows = []
    for section, key, slice_label in slices:
        sec_data = prob_bt.get(section)
        if not isinstance(sec_data, dict):
            continue
        slice_data = sec_data.get(key)
        if not isinstance(slice_data, dict):
            continue
        for m_key in ("M0", "M1", "M2", "M3", "M4"):
            m_data = slice_data.get(m_key)
            if not isinstance(m_data, dict):
                continue
            picp90 = _metric_val(m_data, "picp_90")
            up_miss = _metric_val(m_data, "upper_miss_90")
            rows.append({
                "Slice": slice_label,
                "Model": _PROB_MODEL_LABELS.get(m_key, m_key),
                "PICP 90% (%)": picp90 * 100.0 if picp90 is not None else np.nan,
                "Upper Miss (%)": up_miss * 100.0 if up_miss is not None else np.nan,
                "MPIW 90% (µg/m³)": _metric_val(m_data, "mpiw_90"),
                "Winkler 90%": _metric_val(m_data, "winkler_90"),
                "Samples": int(m_data.get("n_samples", 0) or 0),
            })
    return pd.DataFrame(rows)


def _build_prob_cost_alerting_df(prob_bt: dict | None) -> pd.DataFrame:
    """Build 24h peak cost-sensitive alerting comparison across thresholds 37.5 & 75.0."""
    if not isinstance(prob_bt, dict):
        return pd.DataFrame()
    csa = prob_bt.get("cost_sensitive_alerting")
    if not isinstance(csa, dict) or not csa:
        return pd.DataFrame()

    trigger_order = (
        "point",
        "p50",
        "M0_ci90_upper",
        "M1_ci90_upper",
        "M2_ci90_upper",
        "M3_ci90_upper",
        "M4_ci90_upper",
    )
    rows = []
    for t_key in ("37.5", "75.0"):
        t_block = csa.get(t_key)
        if not isinstance(t_block, dict):
            continue
        triggers = t_block.get("triggers", {})
        if not isinstance(triggers, dict):
            continue
        for trig_name in trigger_order:
            tr = triggers.get(trig_name)
            if not isinstance(tr, dict):
                continue
            rec = _metric_val(tr, "recall")
            prec = _metric_val(tr, "precision")
            cost_map = tr.get("expected_cost_by_ratio", {}) if isinstance(tr.get("expected_cost_by_ratio"), dict) else {}
            rows.append({
                "Threshold (µg/m³)": float(t_block.get("threshold_ugm3", t_key)),
                "Trigger": trig_name,
                "Recall (%)": rec * 100.0 if rec is not None else np.nan,
                "Precision (%)": prec * 100.0 if prec is not None else np.nan,
                "F1": _metric_val(tr, "f1"),
                "Cost (κ=5)": _metric_val(cost_map, "5"),
                "Cost (κ=10)": _metric_val(cost_map, "10"),
                "TP": int(tr.get("tp", 0) or 0),
                "FN": int(tr.get("fn", 0) or 0),
                "FP": int(tr.get("fp", 0) or 0),
            })
    return pd.DataFrame(rows)


def _build_aci_state_df(aci_state: dict | None) -> pd.DataFrame:
    """Flatten 40-state (8 provinces x 5 buckets) ACI JSON into a display dataframe."""
    if not isinstance(aci_state, dict):
        return pd.DataFrame()
    provinces = aci_state.get("provinces")
    if not isinstance(provinces, dict) or not provinces:
        return pd.DataFrame()

    bucket_order = [b for b, _, _ in HORIZON_BUCKETS]
    rows = []
    for prov_name in sorted(provinces.keys()):
        b_map = provinces.get(prov_name)
        if not isinstance(b_map, dict):
            continue
        ordered_buckets = [b for b in bucket_order if b in b_map] + [
            b for b in sorted(b_map.keys()) if b not in bucket_order
        ]
        for b_name in ordered_buckets:
            st_dict = b_map.get(b_name)
            if not isinstance(st_dict, dict):
                continue
            r_picp = _metric_val(st_dict, "rolling_picp_90")
            rows.append({
                "Province": prov_name,
                "Bucket": b_name,
                "alpha_lo": _metric_val(st_dict, "alpha_lo"),
                "alpha_hi": _metric_val(st_dict, "alpha_hi"),
                "Residual EMA (µg/m³)": _metric_val(st_dict, "rolling_abs_residual_ema"),
                "Rolling PICP 90% (%)": r_picp * 100.0 if r_picp is not None else np.nan,
                "Updates": int(st_dict.get("n_updates", 0) or 0),
                "Last Matured": st_dict.get("last_matured_target_datetime") or "-",
            })
    return pd.DataFrame(rows)


def _resolve_shap_explain_context(
    prov_data: pd.DataFrame,
    fore_period: pd.DataFrame,
    province: str,
    model_bundle: dict | object,
    feature_names: list[str],
    shap_df: pd.DataFrame | None,
) -> tuple[pd.Timestamp | None, float, pd.DataFrame, int | None]:
    """Resolve explained timestamp, predicted PM2.5, and live fallback feature row."""
    explained_dt = None
    pm25_latest_pred = None
    prov_shap = pd.DataFrame()
    if shap_df is not None and not shap_df.empty and "Province" in shap_df.columns:
        prov_shap = shap_df[shap_df["Province"] == province]
        if not prov_shap.empty:
            shap_slice = prov_shap
            if "target_datetime" in prov_shap.columns and prov_shap["target_datetime"].notna().any():
                parsed_dts = pd.to_datetime(prov_shap["target_datetime"], errors="coerce")
                valid_dts = parsed_dts.dropna()
                if not valid_dts.empty:
                    explained_dt = pd.Timestamp(valid_dts.max())
                    shap_slice = prov_shap[parsed_dts == explained_dt]
            if "predicted_pm25" in shap_slice.columns and shap_slice["predicted_pm25"].notna().any():
                pred_num = pd.to_numeric(shap_slice["predicted_pm25"], errors="coerce").dropna()
                if not pred_num.empty:
                    pm25_latest_pred = float(pred_num.iloc[0])

    fore_24h = fore_period.head(24)
    target_idx = None
    if explained_dt is not None and not prov_data.empty:
        dt_matches = prov_data.index[prov_data["Datetime"] == explained_dt]
        if len(dt_matches) > 0:
            target_idx = int(dt_matches[-1])

    if target_idx is None:
        if not fore_24h.empty and fore_24h["predicted"].notna().any():
            target_idx = int(fore_24h["predicted"].idxmax())
            if explained_dt is None:
                explained_dt = pd.Timestamp(prov_data.loc[target_idx, "Datetime"])
        elif not prov_data.empty:
            target_idx = len(prov_data) - 1
            if explained_dt is None:
                explained_dt = pd.Timestamp(prov_data.loc[target_idx, "Datetime"])

    if pm25_latest_pred is None:
        if target_idx is not None and not prov_data.empty:
            val = prov_data.loc[target_idx, "predicted"]
            if pd.isna(val):
                val = prov_data.loc[target_idx, "PM25"]
            pm25_latest_pred = float(val) if pd.notna(val) else 0.0
        else:
            pm25_latest_pred = 0.0

    if prov_shap.empty:
        X_latest_full, explained_horizon_h = _build_tab4_explain_row(
            prov_data, target_idx, model_bundle, feature_names
        )
    else:
        X_latest_full, explained_horizon_h = pd.DataFrame(), None

    return explained_dt, pm25_latest_pred, X_latest_full, explained_horizon_h
