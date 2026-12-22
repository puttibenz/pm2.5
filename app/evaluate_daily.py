# app/evaluate_daily.py
"""Daily multi-horizon forecast evaluation against observed PM2.5 actuals."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modeling.conformal import (  # noqa: E402
    DEFAULT_ETA,
    PROBABILISTIC_METRICS_COLS,
    DelayedFeedbackACI,
    winkler_score,
)

PREDICTIONS_DIR = ROOT / "predictions"
DEFAULT_HISTORY_PATH = PREDICTIONS_DIR / "predictions_history.csv"
DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "dashboard_data.csv"
DEFAULT_RAW_DATA_PATH = ROOT / "data" / "raw" / "openmeteo_all_provinces.csv"
DEFAULT_METRICS_PATH = PREDICTIONS_DIR / "model_metrics.csv"
DEFAULT_ACI_STATE_PATH = PREDICTIONS_DIR / "aci_state.json"
DEFAULT_CALIBRATION_PATH = ROOT / "artifacts" / "conformal_calibration.json"
DEFAULT_THAI_OBS_PATH = ROOT / "data" / "processed" / "thai_observations.csv"
DEFAULT_PRED_7D_PATH = PREDICTIONS_DIR / "predictions_7d.csv"
DEFAULT_THAI_VAL_METRICS_PATH = PREDICTIONS_DIR / "thai_validation_metrics.csv"
METRICS_PATH = DEFAULT_METRICS_PATH
TIMEZONE = "Asia/Bangkok"

THAI_VALIDATION_COLUMNS = [
    "obs_date",
    "Province",
    "eval_obs_dt_24h",
    "eval_obs_dt_1h",
    "air4thai_primary_station_id",
    "air4thai_primary_distance_km",
    "air4thai_fresh_stations",
    "air4thai_primary_pm25",
    "air4thai_median_pm25",
    "air4thai_max_pm25",
    "gistda_pm25_24h",
    "gistda_pm25_1h",
    "cams_24h_mean",
    "cams_24h_n_hours",
    "xgb_24h_mean",
    "p50_24h_mean",
    "ci90_lo_24h_mean",
    "ci90_hi_24h_mean",
    "xgb_24h_n_hours",
    "cams_1h",
    "xgb_1h",
    "p50_1h",
    "bias_xgb_vs_air4thai_primary",
    "abs_err_xgb_vs_air4thai_primary",
    "bias_cams_vs_air4thai_primary",
    "abs_err_cams_vs_air4thai_primary",
    "bias_xgb_vs_air4thai_median",
    "abs_err_xgb_vs_air4thai_median",
    "bias_cams_vs_air4thai_median",
    "abs_err_cams_vs_air4thai_median",
    "bias_xgb_vs_gistda_24h",
    "abs_err_xgb_vs_gistda_24h",
    "bias_xgb_vs_gistda_1h",
    "abs_err_xgb_vs_gistda_1h",
]

METRICS_COLUMNS = [
    "date",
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
]


def _read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write DataFrame to CSV via a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            df.to_csv(tmp, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _parse_naive_bangkok_datetime(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(TIMEZONE).dt.tz_localize(None)
    return dt


def _paths_equal(path_a: Path, path_b: Path) -> bool:
    return path_a.expanduser().resolve() == path_b.expanduser().resolve()


def _resolve_cutoff_now(now_th: pd.Timestamp | datetime | str | None = None) -> pd.Timestamp:
    if now_th is None:
        ts = pd.Timestamp(datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None))
    else:
        ts = pd.Timestamp(now_th)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(ZoneInfo(TIMEZONE)).tz_localize(None)
    return ts.floor("h")


def _load_dashboard_actuals(
    data_p: Path,
    cutoff_now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if not data_p.exists():
        print(f"No actual data found at {data_p}. Skipping evaluation.")
        return pd.DataFrame()
    raw = _read_csv_safe(data_p)
    if raw.empty:
        print(f"Actual data file is empty ({data_p}). Skipping evaluation.")
        return pd.DataFrame()
    required = {"Province", "Datetime", "PM25", "is_predicted"}
    if not required.issubset(raw.columns):
        missing = sorted(required - set(raw.columns))
        print(f"Actual data missing required columns {missing}. Skipping evaluation.")
        return pd.DataFrame()
    df = raw.copy()
    is_actual = df["is_predicted"].astype(str).str.strip().str.lower().isin(["false", "0", "0.0"])
    df["Datetime"] = _parse_naive_bangkok_datetime(df["Datetime"])
    df["PM25"] = pd.to_numeric(df["PM25"], errors="coerce")
    mask = is_actual & df["PM25"].notna() & df["Datetime"].notna()
    if cutoff_now is not None:
        mask = mask & (df["Datetime"] < cutoff_now)
    df = df[mask].copy()
    df = df.drop_duplicates(subset=["Province", "Datetime"], keep="last")
    return df[["Province", "Datetime", "PM25"]].reset_index(drop=True)


def _load_raw_actuals(raw_p: Path, cutoff_now: pd.Timestamp) -> pd.DataFrame:
    if not raw_p.exists():
        print(f"No raw actual data found at {raw_p}. Skipping raw actuals load.")
        return pd.DataFrame()
    raw = _read_csv_safe(raw_p)
    if raw.empty:
        print(f"Raw actual data file is empty ({raw_p}).")
        return pd.DataFrame()
    required = {"Province", "Datetime", "PM25"}
    if not required.issubset(raw.columns):
        missing = sorted(required - set(raw.columns))
        print(f"Raw actual data missing required columns {missing}.")
        return pd.DataFrame()
    df = raw.copy()
    df["Datetime"] = _parse_naive_bangkok_datetime(df["Datetime"])
    df["PM25"] = pd.to_numeric(df["PM25"], errors="coerce")
    df = df[df["PM25"].notna() & df["Datetime"].notna() & (df["Datetime"] < cutoff_now)].copy()
    df = df.drop_duplicates(subset=["Province", "Datetime"], keep="last")
    return df[["Province", "Datetime", "PM25"]].reset_index(drop=True)


def _load_actuals(
    data_p: Path,
    raw_data_path: Path | str | None,
    cutoff_now: pd.Timestamp,
) -> pd.DataFrame:
    """Load realized PM2.5 observations using Union + Raw Override (Decision P4-1)."""
    if raw_data_path is not None:
        return _load_raw_actuals(Path(raw_data_path), cutoff_now)

    if _paths_equal(data_p, DEFAULT_DATA_PATH) and DEFAULT_RAW_DATA_PATH.exists():
        dash_act = _load_dashboard_actuals(data_p, cutoff_now) if data_p.exists() else pd.DataFrame()
        raw_act = _load_raw_actuals(DEFAULT_RAW_DATA_PATH, cutoff_now)
        frames = [df for df in (dash_act, raw_act) if not df.empty]
        if not frames:
            return pd.DataFrame()
        combined = pd.concat(frames, ignore_index=True)
        return combined.drop_duplicates(subset=["Province", "Datetime"], keep="last").reset_index(
            drop=True
        )

    return _load_dashboard_actuals(data_p, cutoff_now)


def _load_calibration_dict(calibration_path: Path | str | None) -> dict[str, Any] | None:
    cal_p = Path(calibration_path) if calibration_path is not None else DEFAULT_CALIBRATION_PATH
    if not cal_p.exists():
        return None
    try:
        loaded = json.loads(cal_p.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except Exception as exc:
        print(f"WARN: Failed to read calibration file {cal_p}: {exc}")
        return None


def evaluate_predictions(
    history_path: Path | str = DEFAULT_HISTORY_PATH,
    data_path: Path | str = DEFAULT_DATA_PATH,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
    *,
    raw_data_path: Path | str | None = None,
    aci_state_path: Path | str | None = None,
    calibration_path: Path | str | None = None,
    now_th: pd.Timestamp | datetime | str | None = None,
) -> pd.DataFrame:
    """Evaluate predictions against observed actuals, upsert metrics, and update causal ACI."""
    hist_p = Path(history_path)
    data_p = Path(data_path)
    metrics_p = Path(metrics_path)
    cutoff_now = _resolve_cutoff_now(now_th)

    if not hist_p.exists():
        print(f"No prediction history found at {hist_p}. Skipping evaluation.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    hist = _read_csv_safe(hist_p)
    if hist.empty:
        print(f"Prediction history is empty ({hist_p}). Skipping evaluation.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    required_hist_cols = {"Province", "target_datetime", "horizon_h", "predicted_pm25"}
    if not required_hist_cols.issubset(hist.columns):
        missing = sorted(required_hist_cols - set(hist.columns))
        print(f"Prediction history missing required columns {missing}. Skipping evaluation.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    actual = _load_actuals(data_p, raw_data_path, cutoff_now)
    if actual.empty:
        print("No valid actual PM2.5 observations found yet. Skipping evaluation.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    hist = hist.copy()
    hist["target_datetime"] = _parse_naive_bangkok_datetime(hist["target_datetime"])
    hist["horizon_h"] = pd.to_numeric(hist["horizon_h"], errors="coerce")
    hist["predicted_pm25"] = pd.to_numeric(hist["predicted_pm25"], errors="coerce")
    for opt_col in (
        "openmeteo_aq_pred",
        "persistence_pred",
        "pm25_p50",
        "ci50_lower",
        "ci50_upper",
        "ci90_lower",
        "ci90_upper",
    ):
        if opt_col in hist.columns:
            hist[opt_col] = pd.to_numeric(hist[opt_col], errors="coerce")
        elif opt_col in ("openmeteo_aq_pred", "persistence_pred"):
            hist[opt_col] = np.nan

    hist = hist[
        hist["Province"].notna()
        & hist["target_datetime"].notna()
        & hist["horizon_h"].notna()
        & hist["predicted_pm25"].notna()
    ].copy()
    hist["horizon_h"] = hist["horizon_h"].astype(int)

    if hist.empty:
        print("No valid prediction history rows to evaluate. Skipping.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    merged = hist.merge(
        actual[["Province", "Datetime", "PM25"]],
        left_on=["Province", "target_datetime"],
        right_on=["Province", "Datetime"],
        how="inner",
    )

    if merged.empty:
        print("No matching prediction-actual pairs available yet. Skipping evaluation.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    merged["date"] = merged["target_datetime"].dt.strftime("%Y-%m-%d")

    records: list[dict] = []
    for (date_str, horizon_h), grp in merged.groupby(["date", "horizon_h"], sort=True):
        y_true = grp["PM25"].to_numpy(dtype=float)
        y_pred = grp["predicted_pm25"].to_numpy(dtype=float)

        mae_xgb = float(mean_absolute_error(y_true, y_pred))
        rmse_xgb = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        bias_xgb = float((y_pred - y_true).mean())

        valid_pers = grp[grp["persistence_pred"].notna()]
        if not valid_pers.empty:
            y_true_p = valid_pers["PM25"].to_numpy(dtype=float)
            y_pers = valid_pers["persistence_pred"].to_numpy(dtype=float)
            mae_persistence = float(mean_absolute_error(y_true_p, y_pers))
            rmse_persistence = float(np.sqrt(mean_squared_error(y_true_p, y_pers)))
        else:
            mae_persistence = np.nan
            rmse_persistence = np.nan

        # Exclude h <= 1 from Open-Meteo AQ comparison (CAMS analysis-time leakage at current hour)
        valid_om = grp[grp["openmeteo_aq_pred"].notna()] if int(horizon_h) > 1 else grp.iloc[0:0]
        if not valid_om.empty:
            y_true_om = valid_om["PM25"].to_numpy(dtype=float)
            y_om = valid_om["openmeteo_aq_pred"].to_numpy(dtype=float)
            mae_openmeteo = float(mean_absolute_error(y_true_om, y_om))
            rmse_openmeteo = float(np.sqrt(mean_squared_error(y_true_om, y_om)))
        else:
            mae_openmeteo = np.nan
            rmse_openmeteo = np.nan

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

        records.append(
            {
                "date": str(date_str),
                "horizon_h": int(horizon_h),
                "n_samples": int(len(grp)),
                "mae_xgb": mae_xgb,
                "rmse_xgb": rmse_xgb,
                "bias_xgb": bias_xgb,
                "mae_persistence": mae_persistence,
                "rmse_persistence": rmse_persistence,
                "mae_openmeteo": mae_openmeteo,
                "rmse_openmeteo": rmse_openmeteo,
                "picp_90": picp_90,
                "picp_50": picp_50,
                "mpiw_90": mpiw_90,
                "winkler_90": winkler_90,
                "n_samples_prob": int(len(valid_90)),
            }
        )

    new_metrics = (
        pd.DataFrame(records, columns=METRICS_COLUMNS)
        .sort_values(["date", "horizon_h"])
        .reset_index(drop=True)
    )

    metrics_p.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_csv_safe(metrics_p)
    if not existing.empty and {"date", "horizon_h"}.issubset(existing.columns):
        for col in METRICS_COLUMNS:
            if col not in existing.columns:
                existing[col] = np.nan
        existing["date"] = existing["date"].astype(str)
        existing["horizon_h"] = pd.to_numeric(existing["horizon_h"], errors="coerce")
        existing["n_samples"] = pd.to_numeric(existing["n_samples"], errors="coerce").fillna(0)
        existing["n_samples_prob"] = pd.to_numeric(existing["n_samples_prob"], errors="coerce")
        existing = existing[existing["horizon_h"].notna()].copy()
        existing["horizon_h"] = existing["horizon_h"].astype(int)
        existing["n_samples"] = existing["n_samples"].astype(int)
        existing_clean = existing[METRICS_COLUMNS].copy()
        existing_clean["_source_order"] = 0
        new_clean = new_metrics[METRICS_COLUMNS].copy()
        new_clean["_source_order"] = 1
        combined = pd.concat([existing_clean, new_clean], ignore_index=True)
        # Protect full-day rows: keep larger n_samples; tie-break to newest recomputation
        combined = (
            combined.sort_values(["date", "horizon_h", "n_samples", "_source_order"])
            .drop_duplicates(subset=["date", "horizon_h"], keep="last")
            .drop(columns=["_source_order"])
            .sort_values(["date", "horizon_h"])
            .reset_index(drop=True)
        )
    else:
        combined = (
            new_metrics.drop_duplicates(subset=["date", "horizon_h"], keep="last")
            .sort_values(["date", "horizon_h"])
            .reset_index(drop=True)
        )
    _atomic_write_csv(combined[METRICS_COLUMNS], metrics_p)

    # Causal Delayed-Feedback ACI update strictly for matured target_datetime <= cutoff_now
    target_aci_path: Path | None = (
        Path(aci_state_path)
        if aci_state_path is not None
        else (DEFAULT_ACI_STATE_PATH if _paths_equal(metrics_p, DEFAULT_METRICS_PATH) else None)
    )
    if (
        target_aci_path is not None
        and {"pm25_p50", "ci90_lower", "ci90_upper"}.issubset(merged.columns)
    ):
        cal_dict = _load_calibration_dict(calibration_path)
        eta = float((cal_dict or {}).get("volatility", {}).get("eta", DEFAULT_ETA))
        aci = DelayedFeedbackACI.load(target_aci_path, calibration=cal_dict)
        updates_applied = aci.update_from_matured_df(merged, now_dt=cutoff_now, eta=eta)
        if updates_applied > 0 or not target_aci_path.exists():
            aci.save(target_aci_path)
            print(f"   Updated ACI state -> {target_aci_path} ({updates_applied} batch update(s))")
        else:
            print(f"   ACI state unchanged -> {target_aci_path} (0 matured probabilistic updates)")

    eval_log_ts = datetime.now(ZoneInfo(TIMEZONE))
    print(f"\n📊 Model Performance Summary (evaluated at {eval_log_ts.strftime('%Y-%m-%d %H:%M %Z')}):")
    for _, row in new_metrics.iterrows():
        pers_txt = f" | Pers MAE={row['mae_persistence']:.2f}" if pd.notna(row["mae_persistence"]) else ""
        om_txt = f" | OpenMeteo MAE={row['mae_openmeteo']:.2f}" if pd.notna(row["mae_openmeteo"]) else ""
        cov_txt = f" | PICP90={row['picp_90']:.2f}" if pd.notna(row.get("picp_90")) else ""
        print(
            f"   {row['date']} [h={int(row['horizon_h']):>3}h, n={int(row['n_samples']):>3}]: "
            f"MAE={row['mae_xgb']:.2f}, RMSE={row['rmse_xgb']:.2f}, Bias={row['bias_xgb']:+.2f}"
            f"{pers_txt}{om_txt}{cov_txt}"
        )
    print(f"   Saved -> {metrics_p} ({len(combined)} total rows)")

    return new_metrics


def _compute_pair_err_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Populate signed bias (pred - obs) and absolute error columns consistently."""
    pairs = (
        ("xgb_24h_mean", "air4thai_primary_pm25", "xgb_vs_air4thai_primary"),
        ("cams_24h_mean", "air4thai_primary_pm25", "cams_vs_air4thai_primary"),
        ("xgb_24h_mean", "air4thai_median_pm25", "xgb_vs_air4thai_median"),
        ("cams_24h_mean", "air4thai_median_pm25", "cams_vs_air4thai_median"),
        ("xgb_24h_mean", "gistda_pm25_24h", "xgb_vs_gistda_24h"),
        ("xgb_1h", "gistda_pm25_1h", "xgb_vs_gistda_1h"),
    )
    out = df.copy()
    for pred_col, obs_col, suffix in pairs:
        p_s = pd.to_numeric(out[pred_col], errors="coerce")
        o_s = pd.to_numeric(out[obs_col], errors="coerce")
        diff = p_s - o_s
        out[f"bias_{suffix}"] = diff
        out[f"abs_err_{suffix}"] = diff.abs()
    return out


def _safe_opt_float(val: Any) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def evaluate_thai_validation(
    *,
    thai_obs_path: Path | str = DEFAULT_THAI_OBS_PATH,
    data_path: Path | str = DEFAULT_DATA_PATH,
    raw_data_path: Path | str | None = None,
    pred_7d_path: Path | str = DEFAULT_PRED_7D_PATH,
    output_path: Path | str = DEFAULT_THAI_VAL_METRICS_PATH,
    now_th: pd.Timestamp | datetime | str | None = None,
    min_24h_points: int = 18,
) -> pd.DataFrame:
    """Evaluate apples-to-apples 24h & 1h errors against Thai ground-truth observations.

    Runs strictly BEFORE ``predict.py`` overwrites ``predictions_7d.csv`` so yesterday's
    full hourly forecast provides an exact 24-hour window matching Air4Thai/GISTDA 24h
    averages without leaking post-hoc forecasts. Never touches ``model_metrics.csv`` or
    ``aci_state.json``.
    """
    obs_p = Path(thai_obs_path)
    out_p = Path(output_path)
    if not obs_p.exists() or obs_p.stat().st_size == 0:
        return pd.DataFrame(columns=THAI_VALIDATION_COLUMNS)

    obs_df = _read_csv_safe(obs_p)
    if obs_df.empty or not {"obs_date", "Province"}.issubset(obs_df.columns):
        return pd.DataFrame(columns=THAI_VALIDATION_COLUMNS)

    cutoff_now = _resolve_cutoff_now(now_th)
    actual_df = _load_actuals(Path(data_path), raw_data_path, cutoff_now)

    pred_p = Path(pred_7d_path)
    pred_df = _read_csv_safe(pred_p) if pred_p.exists() else pd.DataFrame()
    if not pred_df.empty and {"Province", "Datetime", "Predicted_PM25"}.issubset(pred_df.columns):
        pred_df = pred_df.copy()
        pred_df["Datetime"] = _parse_naive_bangkok_datetime(pred_df["Datetime"])
        for col in ("Predicted_PM25", "pm25_p50", "ci90_lower", "ci90_upper"):
            if col in pred_df.columns:
                pred_df[col] = pd.to_numeric(pred_df[col], errors="coerce")
            else:
                pred_df[col] = np.nan
        pred_df = pred_df[pred_df["Datetime"].notna() & pred_df["Predicted_PM25"].notna()].copy()
    else:
        pred_df = pd.DataFrame()

    actual_by_prov: dict[str, pd.DataFrame] = (
        {str(p): grp.sort_values("Datetime") for p, grp in actual_df.groupby("Province")}
        if not actual_df.empty
        else {}
    )
    pred_by_prov: dict[str, pd.DataFrame] = (
        {str(p): grp.sort_values("Datetime") for p, grp in pred_df.groupby("Province")}
        if not pred_df.empty
        else {}
    )

    records: list[dict[str, Any]] = []
    for _, row in obs_df.iterrows():
        obs_date = str(row.get("obs_date") or "").strip()
        prov = str(row.get("Province") or "").strip()
        if not obs_date or not prov:
            continue

        air_dt = pd.to_datetime(row.get("air4thai_primary_obs_dt"), errors="coerce")
        gis_dt = pd.to_datetime(row.get("gistda_obs_dt"), errors="coerce")
        t_end_24h = air_dt if pd.notna(air_dt) else gis_dt
        t_1h = gis_dt

        cams_24h_mean = float("nan")
        cams_24h_n = float("nan")
        xgb_24h_mean = float("nan")
        p50_24h_mean = float("nan")
        ci90_lo_24h_mean = float("nan")
        ci90_hi_24h_mean = float("nan")
        xgb_24h_n = float("nan")

        if pd.notna(t_end_24h):
            t_end_ts = pd.Timestamp(t_end_24h).floor("h")
            t_start_ts = t_end_ts - pd.Timedelta(hours=23)

            act_p = actual_by_prov.get(prov)
            if act_p is not None and not act_p.empty:
                win_act = act_p[(act_p["Datetime"] >= t_start_ts) & (act_p["Datetime"] <= t_end_ts)]
                if len(win_act) >= int(min_24h_points):
                    cams_24h_mean = float(win_act["PM25"].mean())
                    cams_24h_n = float(len(win_act))

            prd_p = pred_by_prov.get(prov)
            if prd_p is not None and not prd_p.empty:
                win_prd = prd_p[(prd_p["Datetime"] >= t_start_ts) & (prd_p["Datetime"] <= t_end_ts)]
                if len(win_prd) >= int(min_24h_points):
                    xgb_24h_mean = float(win_prd["Predicted_PM25"].mean())
                    xgb_24h_n = float(len(win_prd))
                    if win_prd["pm25_p50"].notna().sum() >= int(min_24h_points):
                        p50_24h_mean = float(win_prd["pm25_p50"].mean())
                    if win_prd["ci90_lower"].notna().sum() >= int(min_24h_points):
                        ci90_lo_24h_mean = float(win_prd["ci90_lower"].mean())
                    if win_prd["ci90_upper"].notna().sum() >= int(min_24h_points):
                        ci90_hi_24h_mean = float(win_prd["ci90_upper"].mean())

        cams_1h = float("nan")
        xgb_1h = float("nan")
        p50_1h = float("nan")
        if pd.notna(t_1h):
            t_1h_ts = pd.Timestamp(t_1h).floor("h")
            act_p = actual_by_prov.get(prov)
            if act_p is not None and not act_p.empty:
                m_act = act_p[act_p["Datetime"] == t_1h_ts]
                if not m_act.empty:
                    cams_1h = float(m_act["PM25"].iloc[-1])
            prd_p = pred_by_prov.get(prov)
            if prd_p is not None and not prd_p.empty:
                m_prd = prd_p[prd_p["Datetime"] == t_1h_ts]
                if not m_prd.empty:
                    xgb_1h = float(m_prd["Predicted_PM25"].iloc[-1])
                    if pd.notna(m_prd["pm25_p50"].iloc[-1]):
                        p50_1h = float(m_prd["pm25_p50"].iloc[-1])

        raw_stn_id = row.get("air4thai_primary_station_id")
        stn_id = str(raw_stn_id).strip() if pd.notna(raw_stn_id) and str(raw_stn_id).strip() else None

        records.append(
            {
                "obs_date": obs_date,
                "Province": prov,
                "eval_obs_dt_24h": (
                    pd.Timestamp(t_end_24h).strftime("%Y-%m-%d %H:%M:%S")
                    if pd.notna(t_end_24h)
                    else None
                ),
                "eval_obs_dt_1h": (
                    pd.Timestamp(t_1h).strftime("%Y-%m-%d %H:%M:%S") if pd.notna(t_1h) else None
                ),
                "air4thai_primary_station_id": stn_id,
                "air4thai_primary_distance_km": _safe_opt_float(
                    row.get("air4thai_primary_distance_km")
                ),
                "air4thai_fresh_stations": _safe_opt_float(row.get("air4thai_fresh_stations")),
                "air4thai_primary_pm25": _safe_opt_float(row.get("air4thai_primary_pm25")),
                "air4thai_median_pm25": _safe_opt_float(row.get("air4thai_median_pm25")),
                "air4thai_max_pm25": _safe_opt_float(row.get("air4thai_max_pm25")),
                "gistda_pm25_24h": _safe_opt_float(row.get("gistda_pm25_24h")),
                "gistda_pm25_1h": _safe_opt_float(row.get("gistda_pm25_1h")),
                "cams_24h_mean": cams_24h_mean,
                "cams_24h_n_hours": cams_24h_n,
                "xgb_24h_mean": xgb_24h_mean,
                "p50_24h_mean": p50_24h_mean,
                "ci90_lo_24h_mean": ci90_lo_24h_mean,
                "ci90_hi_24h_mean": ci90_hi_24h_mean,
                "xgb_24h_n_hours": xgb_24h_n,
                "cams_1h": cams_1h,
                "xgb_1h": xgb_1h,
                "p50_1h": p50_1h,
            }
        )

    if not records:
        return pd.DataFrame(columns=THAI_VALIDATION_COLUMNS)

    new_df = pd.DataFrame(records)
    for col in THAI_VALIDATION_COLUMNS:
        if col not in new_df.columns:
            new_df[col] = np.nan
    new_idx = (
        new_df[THAI_VALIDATION_COLUMNS]
        .drop_duplicates(subset=["obs_date", "Province"], keep="last")
        .set_index(["obs_date", "Province"])
    )

    existing = _read_csv_safe(out_p)
    if not existing.empty and {"obs_date", "Province"}.issubset(existing.columns):
        existing = existing.copy()
        for col in THAI_VALIDATION_COLUMNS:
            if col not in existing.columns:
                existing[col] = np.nan
        existing["obs_date"] = existing["obs_date"].astype(str)
        existing["Province"] = existing["Province"].astype(str)
        existing_idx = (
            existing[THAI_VALIDATION_COLUMNS]
            .drop_duplicates(subset=["obs_date", "Province"], keep="last")
            .set_index(["obs_date", "Province"])
        )
        # Non-destructive upsert: preserve previously matched xgb_*/cams_* values after window rolls forward
        combined = new_idx.combine_first(existing_idx).reset_index()
    else:
        combined = new_idx.reset_index()

    combined = _compute_pair_err_cols(combined)
    combined = (
        combined[THAI_VALIDATION_COLUMNS]
        .sort_values(["obs_date", "Province"])
        .reset_index(drop=True)
    )
    _atomic_write_csv(combined, out_p)

    n_xgb_air = int(combined["abs_err_xgb_vs_air4thai_primary"].notna().sum())
    n_cams_air = int(combined["abs_err_cams_vs_air4thai_primary"].notna().sum())
    print(
        f"   Saved Thai validation -> {out_p} ({len(combined)} rows; "
        f"matched XGBoost vs Air4Thai={n_xgb_air}, CAMS vs Air4Thai={n_cams_air})"
    )
    return combined


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate PM2.5 forecast predictions against actuals.")
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--raw-data-path", type=Path, default=None)
    parser.add_argument("--aci-state-path", type=Path, default=None)
    parser.add_argument("--calibration-path", type=Path, default=None)
    parser.add_argument("--thai-obs-path", type=Path, default=DEFAULT_THAI_OBS_PATH)
    parser.add_argument("--pred-7d-path", type=Path, default=DEFAULT_PRED_7D_PATH)
    parser.add_argument("--thai-val-metrics-path", type=Path, default=DEFAULT_THAI_VAL_METRICS_PATH)
    args = parser.parse_args(argv)

    start_ts = datetime.now(ZoneInfo(TIMEZONE))
    print(f"[{start_ts.strftime('%Y-%m-%d %H:%M %Z')}] Starting daily prediction evaluation...")
    evaluate_predictions(
        history_path=args.history_path,
        data_path=args.data_path,
        metrics_path=args.metrics_path,
        raw_data_path=args.raw_data_path,
        aci_state_path=args.aci_state_path,
        calibration_path=args.calibration_path,
    )
    if args.thai_obs_path.exists():
        evaluate_thai_validation(
            thai_obs_path=args.thai_obs_path,
            data_path=args.data_path,
            raw_data_path=args.raw_data_path,
            pred_7d_path=args.pred_7d_path,
            output_path=args.thai_val_metrics_path,
        )


if __name__ == "__main__":
    main()
