"""Offline unit tests for app/evaluate_daily.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import evaluate_daily  # noqa: E402
from app.evaluate_daily import METRICS_COLUMNS, evaluate_predictions  # noqa: E402


def _write_history(path: Path, rows: list[dict]) -> None:
    cols = [
        "origin_datetime",
        "target_datetime",
        "Province",
        "horizon_h",
        "predicted_pm25",
        "openmeteo_aq_pred",
        "persistence_pred",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


def _write_actuals(path: Path, rows: list[dict]) -> None:
    cols = ["Datetime", "Province", "PM25", "is_predicted"]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


def test_multi_horizon_metrics_and_baseline_nan_handling(tmp_path: Path) -> None:
    hist_path = tmp_path / "predictions_history.csv"
    data_path = tmp_path / "dashboard_data.csv"
    metrics_path = tmp_path / "model_metrics.csv"

    _write_history(
        hist_path,
        [
            # Horizon 24h: partial openmeteo_aq_pred (1 valid, 1 NaN)
            {
                "origin_datetime": "2026-03-14 10:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 44.0,
                "openmeteo_aq_pred": 38.0,
                "persistence_pred": 30.0,
            },
            {
                "origin_datetime": "2026-03-14 10:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Rai",
                "horizon_h": 24,
                "predicted_pm25": 18.0,
                "openmeteo_aq_pred": np.nan,
                "persistence_pred": 26.0,
            },
            # Horizon 120h: all openmeteo_aq_pred missing, partial persistence missing
            {
                "origin_datetime": "2026-03-10 14:00:00",
                "target_datetime": "2026-03-15 14:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 120,
                "predicted_pm25": 46.0,
                "openmeteo_aq_pred": np.nan,
                "persistence_pred": 40.0,
            },
            {
                "origin_datetime": "2026-03-10 14:00:00",
                "target_datetime": "2026-03-15 14:00:00",
                "Province": "Chiang Rai",
                "horizon_h": 120,
                "predicted_pm25": 24.0,
                "openmeteo_aq_pred": np.nan,
                "persistence_pred": np.nan,
            },
            # Unmatched future horizon (should be ignored cleanly)
            {
                "origin_datetime": "2026-03-15 10:00:00",
                "target_datetime": "2026-03-22 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 168,
                "predicted_pm25": 35.0,
                "openmeteo_aq_pred": np.nan,
                "persistence_pred": 40.0,
            },
        ],
    )

    _write_actuals(
        data_path,
        [
            {
                "Datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "PM25": 40.0,
                "is_predicted": False,
            },
            {
                "Datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Rai",
                "PM25": 20.0,
                "is_predicted": False,
            },
            {
                "Datetime": "2026-03-15 14:00:00",
                "Province": "Chiang Mai",
                "PM25": 50.0,
                "is_predicted": False,
            },
            {
                "Datetime": "2026-03-15 14:00:00",
                "Province": "Chiang Rai",
                "PM25": 30.0,
                "is_predicted": False,
            },
            # Predicted row at 168h target must NOT be treated as actual
            {
                "Datetime": "2026-03-22 10:00:00",
                "Province": "Chiang Mai",
                "PM25": 99.0,
                "is_predicted": True,
            },
        ],
    )

    result = evaluate_predictions(
        history_path=hist_path,
        data_path=data_path,
        metrics_path=metrics_path,
    )

    assert list(result.columns) == METRICS_COLUMNS
    assert len(result) == 2
    assert list(result["horizon_h"]) == [24, 120]

    row_24 = result[result["horizon_h"] == 24].iloc[0]
    assert row_24["date"] == "2026-03-15"
    assert row_24["n_samples"] == 2
    assert row_24["mae_xgb"] == pytest.approx(3.0)
    assert row_24["rmse_xgb"] == pytest.approx(np.sqrt(10.0))
    assert row_24["bias_xgb"] == pytest.approx(1.0)
    assert row_24["mae_persistence"] == pytest.approx(8.0)
    assert row_24["rmse_persistence"] == pytest.approx(np.sqrt(68.0))
    # Only Chiang Mai had valid openmeteo_aq_pred (|38 - 40| = 2)
    assert row_24["mae_openmeteo"] == pytest.approx(2.0)
    assert row_24["rmse_openmeteo"] == pytest.approx(2.0)

    row_120 = result[result["horizon_h"] == 120].iloc[0]
    assert row_120["date"] == "2026-03-15"
    assert row_120["n_samples"] == 2
    assert row_120["mae_xgb"] == pytest.approx(5.0)
    assert row_120["rmse_xgb"] == pytest.approx(np.sqrt(26.0))
    assert row_120["bias_xgb"] == pytest.approx(-5.0)
    assert row_120["mae_persistence"] == pytest.approx(10.0)
    assert row_120["rmse_persistence"] == pytest.approx(10.0)
    assert pd.isna(row_120["mae_openmeteo"])
    assert pd.isna(row_120["rmse_openmeteo"])

    assert metrics_path.exists()
    saved = pd.read_csv(metrics_path)
    assert list(saved.columns) == METRICS_COLUMNS
    assert len(saved) == 2


def test_bangkok_timezone_date_grouping(tmp_path: Path) -> None:
    hist_path = tmp_path / "predictions_history.csv"
    data_path = tmp_path / "dashboard_data.csv"
    metrics_path = tmp_path / "model_metrics.csv"

    # 2026-03-14 20:00 UTC == 2026-03-15 03:00 Asia/Bangkok (+07:00)
    _write_history(
        hist_path,
        [
            {
                "origin_datetime": "2026-03-13T20:00:00+00:00",
                "target_datetime": "2026-03-14T20:00:00+00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 35.0,
                "openmeteo_aq_pred": 31.0,
                "persistence_pred": 28.0,
            }
        ],
    )
    _write_actuals(
        data_path,
        [
            {
                "Datetime": "2026-03-15 03:00:00",
                "Province": "Chiang Mai",
                "PM25": 30.0,
                "is_predicted": False,
            }
        ],
    )

    result = evaluate_predictions(
        history_path=hist_path,
        data_path=data_path,
        metrics_path=metrics_path,
    )
    assert len(result) == 1
    assert result.iloc[0]["date"] == "2026-03-15"
    assert result.iloc[0]["mae_xgb"] == pytest.approx(5.0)
    assert result.iloc[0]["bias_xgb"] == pytest.approx(5.0)


def test_graceful_skip_missing_empty_and_zero_overlap(tmp_path: Path) -> None:
    hist_path = tmp_path / "predictions_history.csv"
    data_path = tmp_path / "dashboard_data.csv"
    metrics_path = tmp_path / "model_metrics.csv"

    # 1. Missing both files
    res_missing = evaluate_predictions(hist_path, data_path, metrics_path)
    assert res_missing.empty
    assert list(res_missing.columns) == METRICS_COLUMNS
    assert not metrics_path.exists()

    # 2. Header-only history, valid actuals
    _write_history(hist_path, [])
    _write_actuals(
        data_path,
        [
            {
                "Datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "PM25": 25.0,
                "is_predicted": False,
            }
        ],
    )
    res_empty_hist = evaluate_predictions(hist_path, data_path, metrics_path)
    assert res_empty_hist.empty
    assert list(res_empty_hist.columns) == METRICS_COLUMNS

    # 3. Valid history, zero timestamp overlap with actuals
    _write_history(
        hist_path,
        [
            {
                "origin_datetime": "2026-03-15 10:00:00",
                "target_datetime": "2026-03-16 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 33.0,
                "openmeteo_aq_pred": 32.0,
                "persistence_pred": 25.0,
            }
        ],
    )
    res_no_overlap = evaluate_predictions(hist_path, data_path, metrics_path)
    assert res_no_overlap.empty
    assert list(res_no_overlap.columns) == METRICS_COLUMNS
    assert not metrics_path.exists()


def test_idempotent_upsert_to_model_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hist_path = tmp_path / "predictions_history.csv"
    data_path = tmp_path / "dashboard_data.csv"
    metrics_path = tmp_path / "model_metrics.csv"

    _write_actuals(
        data_path,
        [
            {
                "Datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "PM25": 40.0,
                "is_predicted": False,
            },
            {
                "Datetime": "2026-03-16 10:00:00",
                "Province": "Chiang Mai",
                "PM25": 50.0,
                "is_predicted": False,
            },
        ],
    )
    _write_history(
        hist_path,
        [
            {
                "origin_datetime": "2026-03-14 10:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 44.0,
                "openmeteo_aq_pred": 41.0,
                "persistence_pred": 36.0,
            }
        ],
    )

    evaluate_predictions(hist_path, data_path, metrics_path)
    first_df = pd.read_csv(metrics_path)
    assert len(first_df) == 1
    assert first_df.iloc[0]["mae_xgb"] == pytest.approx(4.0)

    # Second run with identical input must remain 1 row
    evaluate_predictions(hist_path, data_path, metrics_path)
    second_df = pd.read_csv(metrics_path)
    assert len(second_df) == 1

    # Third run via CLI updates existing (2026-03-15, 24h) and adds (2026-03-16, 24h)
    _write_history(
        hist_path,
        [
            {
                "origin_datetime": "2026-03-14 10:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 41.5,
                "openmeteo_aq_pred": 41.0,
                "persistence_pred": 36.0,
            },
            {
                "origin_datetime": "2026-03-15 10:00:00",
                "target_datetime": "2026-03-16 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 53.0,
                "openmeteo_aq_pred": np.nan,
                "persistence_pred": 40.0,
            },
        ],
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_daily.py",
            "--history-path",
            str(hist_path),
            "--data-path",
            str(data_path),
            "--metrics-path",
            str(metrics_path),
        ],
    )
    evaluate_daily.main()

    third_df = pd.read_csv(metrics_path)
    assert len(third_df) == 2
    assert list(third_df["date"]) == ["2026-03-15", "2026-03-16"]
    assert third_df.iloc[0]["mae_xgb"] == pytest.approx(1.5)
    assert third_df.iloc[1]["mae_xgb"] == pytest.approx(3.0)
