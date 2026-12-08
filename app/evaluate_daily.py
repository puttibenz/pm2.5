# app/evaluate_daily.py
"""Daily multi-horizon forecast evaluation against observed PM2.5 actuals."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = ROOT / "predictions"
DEFAULT_HISTORY_PATH = PREDICTIONS_DIR / "predictions_history.csv"
DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "dashboard_data.csv"
DEFAULT_METRICS_PATH = PREDICTIONS_DIR / "model_metrics.csv"
METRICS_PATH = DEFAULT_METRICS_PATH
TIMEZONE = "Asia/Bangkok"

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
]


def _read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _parse_naive_bangkok_datetime(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(TIMEZONE).dt.tz_localize(None)
    return dt


def evaluate_predictions(
    history_path: Path | str = DEFAULT_HISTORY_PATH,
    data_path: Path | str = DEFAULT_DATA_PATH,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
) -> pd.DataFrame:
    """
    Evaluate long-format predictions against observed actuals and upsert daily
    per-horizon metrics idempotently into `predictions/model_metrics.csv`.
    """
    hist_p = Path(history_path)
    data_p = Path(data_path)
    metrics_p = Path(metrics_path)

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

    if not data_p.exists():
        print(f"No actual data found at {data_p}. Skipping evaluation.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    actual = _read_csv_safe(data_p)
    if actual.empty:
        print(f"Actual data file is empty ({data_p}). Skipping evaluation.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    required_actual_cols = {"Province", "Datetime", "PM25", "is_predicted"}
    if not required_actual_cols.issubset(actual.columns):
        missing = sorted(required_actual_cols - set(actual.columns))
        print(f"Actual data missing required columns {missing}. Skipping evaluation.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    actual = actual.copy()
    is_actual = actual["is_predicted"].astype(str).str.strip().str.lower().isin(["false", "0"])
    actual["Datetime"] = _parse_naive_bangkok_datetime(actual["Datetime"])
    actual["PM25"] = pd.to_numeric(actual["PM25"], errors="coerce")
    actual = actual[is_actual & actual["PM25"].notna() & actual["Datetime"].notna()].copy()
    actual = actual.drop_duplicates(subset=["Province", "Datetime"], keep="last")

    if actual.empty:
        print("No valid actual PM2.5 observations found yet. Skipping evaluation.")
        return pd.DataFrame(columns=METRICS_COLUMNS)

    hist = hist.copy()
    hist["target_datetime"] = _parse_naive_bangkok_datetime(hist["target_datetime"])
    hist["horizon_h"] = pd.to_numeric(hist["horizon_h"], errors="coerce")
    hist["predicted_pm25"] = pd.to_numeric(hist["predicted_pm25"], errors="coerce")
    for baseline_col in ("openmeteo_aq_pred", "persistence_pred"):
        if baseline_col in hist.columns:
            hist[baseline_col] = pd.to_numeric(hist[baseline_col], errors="coerce")
        else:
            hist[baseline_col] = np.nan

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

        valid_om = grp[grp["openmeteo_aq_pred"].notna()]
        if not valid_om.empty:
            y_true_om = valid_om["PM25"].to_numpy(dtype=float)
            y_om = valid_om["openmeteo_aq_pred"].to_numpy(dtype=float)
            mae_openmeteo = float(mean_absolute_error(y_true_om, y_om))
            rmse_openmeteo = float(np.sqrt(mean_squared_error(y_true_om, y_om)))
        else:
            mae_openmeteo = np.nan
            rmse_openmeteo = np.nan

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
        existing = existing[existing["horizon_h"].notna()].copy()
        existing["horizon_h"] = existing["horizon_h"].astype(int)
        combined = pd.concat([existing[METRICS_COLUMNS], new_metrics], ignore_index=True)
    else:
        combined = new_metrics.copy()

    combined = (
        combined.drop_duplicates(subset=["date", "horizon_h"], keep="last")
        .sort_values(["date", "horizon_h"])
        .reset_index(drop=True)
    )
    combined[METRICS_COLUMNS].to_csv(metrics_p, index=False)

    now_th = datetime.now(ZoneInfo(TIMEZONE))
    print(f"\n📊 Model Performance Summary (evaluated at {now_th.strftime('%Y-%m-%d %H:%M %Z')}):")
    for _, row in new_metrics.iterrows():
        pers_txt = f" | Pers MAE={row['mae_persistence']:.2f}" if pd.notna(row["mae_persistence"]) else ""
        om_txt = f" | OpenMeteo MAE={row['mae_openmeteo']:.2f}" if pd.notna(row["mae_openmeteo"]) else ""
        print(
            f"   {row['date']} [h={int(row['horizon_h']):>3}h, n={int(row['n_samples']):>3}]: "
            f"MAE={row['mae_xgb']:.2f}, RMSE={row['rmse_xgb']:.2f}, Bias={row['bias_xgb']:+.2f}"
            f"{pers_txt}{om_txt}"
        )
    print(f"   Saved -> {metrics_p} ({len(combined)} total rows)")

    return new_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PM2.5 forecast predictions against actuals.")
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    args = parser.parse_args()

    now_th = datetime.now(ZoneInfo(TIMEZONE))
    print(f"[{now_th.strftime('%Y-%m-%d %H:%M %Z')}] Starting daily prediction evaluation...")
    evaluate_predictions(
        history_path=args.history_path,
        data_path=args.data_path,
        metrics_path=args.metrics_path,
    )


if __name__ == "__main__":
    main()
