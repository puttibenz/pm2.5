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


def test_raw_actuals_strict_cutoff_and_union_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hist_path = tmp_path / "predictions_history.csv"
    dash_path = tmp_path / "dashboard_data.csv"
    raw_path = tmp_path / "openmeteo_all_provinces.csv"
    metrics_path = tmp_path / "model_metrics.csv"

    _write_history(
        hist_path,
        [
            # Old dashboard-only hour (08:00)
            {
                "origin_datetime": "2026-03-14 08:00:00",
                "target_datetime": "2026-03-15 08:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 30.0,
                "openmeteo_aq_pred": np.nan,
                "persistence_pred": 25.0,
            },
            # Overlapped hour (10:00) where raw overrides dashboard
            {
                "origin_datetime": "2026-03-14 10:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 40.0,
                "openmeteo_aq_pred": np.nan,
                "persistence_pred": 35.0,
            },
            # Future/cutoff row (>= 12:00) in raw must NEVER be treated as observed
            {
                "origin_datetime": "2026-03-14 12:00:00",
                "target_datetime": "2026-03-15 12:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 20.0,
                "openmeteo_aq_pred": np.nan,
                "persistence_pred": 20.0,
            },
        ],
    )

    _write_actuals(
        dash_path,
        [
            {"Datetime": "2026-03-15 08:00:00", "Province": "Chiang Mai", "PM25": 28.0, "is_predicted": False},
            {"Datetime": "2026-03-15 10:00:00", "Province": "Chiang Mai", "PM25": 50.0, "is_predicted": False},
        ],
    )
    pd.DataFrame(
        [
            {"Datetime": "2026-03-15 10:00:00", "Province": "Chiang Mai", "PM25": 42.0},
            {"Datetime": "2026-03-15 12:00:00", "Province": "Chiang Mai", "PM25": 999.0},
        ]
    ).to_csv(raw_path, index=False)

    cutoff = pd.Timestamp("2026-03-15 12:00:00")
    monkeypatch.setattr(evaluate_daily, "DEFAULT_DATA_PATH", dash_path)
    monkeypatch.setattr(evaluate_daily, "DEFAULT_RAW_DATA_PATH", raw_path)

    # 1. Union + Raw Override mode (data_path == DEFAULT_DATA_PATH, raw_data_path=None)
    res_union = evaluate_predictions(
        history_path=hist_path,
        data_path=dash_path,
        metrics_path=metrics_path,
        now_th=cutoff,
    )
    assert len(res_union) == 1
    # Only 08:00 (|30-28|=2) and overridden 10:00 (|40-42|=2) included; 12:00 (999) excluded
    assert res_union.iloc[0]["n_samples"] == 2
    assert res_union.iloc[0]["mae_xgb"] == pytest.approx(2.0)

    # 2. Explicit raw_data_path works even when dashboard_data.csv does NOT exist
    res_raw_only = evaluate_predictions(
        history_path=hist_path,
        data_path=tmp_path / "missing_dash.csv",
        metrics_path=tmp_path / "raw_metrics.csv",
        raw_data_path=raw_path,
        now_th=cutoff,
    )
    assert len(res_raw_only) == 1
    assert res_raw_only.iloc[0]["n_samples"] == 1
    assert res_raw_only.iloc[0]["mae_xgb"] == pytest.approx(2.0)


def test_probabilistic_metrics_and_legacy_10col_upsert(tmp_path: Path) -> None:
    hist_path = tmp_path / "predictions_history.csv"
    data_path = tmp_path / "dashboard_data.csv"
    metrics_path = tmp_path / "model_metrics.csv"

    legacy_cols = METRICS_COLUMNS[:10]
    pd.DataFrame(
        [
            {
                "date": "2026-03-14",
                "horizon_h": 24,
                "n_samples": 8,
                "mae_xgb": 4.2,
                "rmse_xgb": 5.1,
                "bias_xgb": -0.3,
                "mae_persistence": 6.0,
                "rmse_persistence": 7.5,
                "mae_openmeteo": 5.0,
                "rmse_openmeteo": 6.2,
            }
        ],
        columns=legacy_cols,
    ).to_csv(metrics_path, index=False)

    pd.DataFrame(
        [
            # Covered inside both 90% and 50%: y=30 in [25, 35] and [20, 40] -> width90=20, winkler=20
            {
                "origin_datetime": "2026-03-14 10:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 30.0,
                "openmeteo_aq_pred": 31.0,
                "persistence_pred": 29.0,
                "horizon_bucket": "h7_24",
                "pm25_p50": 30.0,
                "ci50_lower": 25.0,
                "ci50_upper": 35.0,
                "ci90_lower": 20.0,
                "ci90_upper": 40.0,
                "alpha_lo_used": 0.05,
                "alpha_hi_used": 0.05,
                "sigma_used": 1.0,
            },
            # Missed above 90% upper: y=50 > 40 -> width90=20, penalty=(2/0.1)*(50-40)=200 -> winkler=220
            {
                "origin_datetime": "2026-03-14 10:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Rai",
                "horizon_h": 24,
                "predicted_pm25": 30.0,
                "openmeteo_aq_pred": 31.0,
                "persistence_pred": 29.0,
                "horizon_bucket": "h7_24",
                "pm25_p50": 30.0,
                "ci50_lower": 25.0,
                "ci50_upper": 35.0,
                "ci90_lower": 20.0,
                "ci90_upper": 40.0,
                "alpha_lo_used": 0.05,
                "alpha_hi_used": 0.05,
                "sigma_used": 1.0,
            },
        ]
    ).to_csv(hist_path, index=False)

    _write_actuals(
        data_path,
        [
            {"Datetime": "2026-03-15 10:00:00", "Province": "Chiang Mai", "PM25": 30.0, "is_predicted": False},
            {"Datetime": "2026-03-15 10:00:00", "Province": "Chiang Rai", "PM25": 50.0, "is_predicted": False},
        ],
    )

    res = evaluate_predictions(
        history_path=hist_path,
        data_path=data_path,
        metrics_path=metrics_path,
        now_th="2026-03-15 12:00:00",
    )
    assert len(res) == 1
    assert res.iloc[0]["picp_90"] == pytest.approx(0.5)
    assert res.iloc[0]["picp_50"] == pytest.approx(0.5)
    assert res.iloc[0]["mpiw_90"] == pytest.approx(20.0)
    assert res.iloc[0]["winkler_90"] == pytest.approx(120.0)

    saved = pd.read_csv(metrics_path)
    assert list(saved.columns) == METRICS_COLUMNS
    assert len(saved) == 2
    old_row = saved[saved["date"] == "2026-03-14"].iloc[0]
    assert old_row["mae_xgb"] == pytest.approx(4.2)
    assert pd.isna(old_row["picp_90"])


def test_causal_aci_state_update_and_zero_update_no_rewrite(tmp_path: Path) -> None:
    import json

    from src.modeling.conformal import DelayedFeedbackACI

    hist_path = tmp_path / "predictions_history.csv"
    data_path = tmp_path / "dashboard_data.csv"
    metrics_path = tmp_path / "model_metrics.csv"
    aci_path = tmp_path / "aci_state.json"

    DelayedFeedbackACI.from_calibration(None).save(aci_path)
    cutoff = pd.Timestamp("2026-03-15 12:00:00")

    pd.DataFrame(
        [
            # Matured row (target_datetime <= cutoff, Chiang Mai h7_24): y=60 > ci90_upper=40 -> upper miss
            {
                "origin_datetime": "2026-03-14 10:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 30.0,
                "openmeteo_aq_pred": 31.0,
                "persistence_pred": 29.0,
                "horizon_bucket": "h7_24",
                "pm25_p50": 30.0,
                "ci50_lower": 25.0,
                "ci50_upper": 35.0,
                "ci90_lower": 20.0,
                "ci90_upper": 40.0,
                "alpha_lo_used": 0.05,
                "alpha_hi_used": 0.05,
                "sigma_used": 1.0,
            },
            # Future immature row (target_datetime > cutoff, Nan h49_72): must NOT update ACI
            {
                "origin_datetime": "2026-03-14 10:00:00",
                "target_datetime": "2026-03-16 10:00:00",
                "Province": "Nan",
                "horizon_h": 48,
                "predicted_pm25": 30.0,
                "openmeteo_aq_pred": 31.0,
                "persistence_pred": 29.0,
                "horizon_bucket": "h25_48",
                "pm25_p50": 30.0,
                "ci50_lower": 25.0,
                "ci50_upper": 35.0,
                "ci90_lower": 20.0,
                "ci90_upper": 40.0,
                "alpha_lo_used": 0.05,
                "alpha_hi_used": 0.05,
                "sigma_used": 1.0,
            },
        ]
    ).to_csv(hist_path, index=False)

    _write_actuals(
        data_path,
        [
            {"Datetime": "2026-03-15 10:00:00", "Province": "Chiang Mai", "PM25": 60.0, "is_predicted": False},
            {"Datetime": "2026-03-16 10:00:00", "Province": "Nan", "PM25": 80.0, "is_predicted": False},
        ],
    )

    evaluate_predictions(
        history_path=hist_path,
        data_path=data_path,
        metrics_path=metrics_path,
        aci_state_path=aci_path,
        now_th=cutoff,
    )
    after_first = json.loads(aci_path.read_text(encoding="utf-8"))
    cm_h24 = after_first["provinces"]["Chiang Mai"]["h7_24"]
    nan_h48 = after_first["provinces"]["Nan"]["h25_48"]
    assert cm_h24["n_updates"] == 1
    assert cm_h24["alpha_hi"] < 0.05  # tightened upward after upper miss
    assert nan_h48["n_updates"] == 0
    first_ts = after_first["updated_at_utc"]

    # Re-run identically -> updates_applied == 0 -> file must NOT be rewritten
    evaluate_predictions(
        history_path=hist_path,
        data_path=data_path,
        metrics_path=metrics_path,
        aci_state_path=aci_path,
        now_th=cutoff,
    )
    after_second = json.loads(aci_path.read_text(encoding="utf-8"))
    assert after_second["updated_at_utc"] == first_ts
    assert after_second["provinces"]["Chiang Mai"]["h7_24"]["n_updates"] == 1


def test_n_samples_prob_and_h1_openmeteo_mask_and_legacy_14col_upsert(tmp_path: Path) -> None:
    hist_path = tmp_path / "predictions_history.csv"
    data_path = tmp_path / "dashboard_data.csv"
    metrics_path = tmp_path / "model_metrics.csv"

    # Seed legacy 14-column CSV (missing n_samples_prob)
    legacy_14_cols = METRICS_COLUMNS[:14]
    pd.DataFrame(
        [
            {
                "date": "2026-03-14",
                "horizon_h": 24,
                "n_samples": 8,
                "mae_xgb": 4.0,
                "rmse_xgb": 5.0,
                "bias_xgb": 0.0,
                "mae_persistence": 6.0,
                "rmse_persistence": 7.0,
                "mae_openmeteo": 4.5,
                "rmse_openmeteo": 5.5,
                "picp_90": 0.88,
                "picp_50": 0.50,
                "mpiw_90": 20.0,
                "winkler_90": 30.0,
            }
        ],
        columns=legacy_14_cols,
    ).to_csv(metrics_path, index=False)

    # Mixed v2/v3 batch on 2026-03-15 h=24 (4 total rows, 2 with prob bands) + h=1 (Open-Meteo masked)
    pd.DataFrame(
        [
            # h=1 row with exact 0.0 Open-Meteo error (analysis-time leakage must be masked to NaN)
            {
                "origin_datetime": "2026-03-15 05:00:00",
                "target_datetime": "2026-03-15 06:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 1,
                "predicted_pm25": 32.0,
                "openmeteo_aq_pred": 30.0,
                "persistence_pred": 29.0,
                "horizon_bucket": "h1_6",
                "pm25_p50": 32.0,
                "ci50_lower": 28.0,
                "ci50_upper": 36.0,
                "ci90_lower": 22.0,
                "ci90_upper": 42.0,
            },
            # h=24: 2 legacy rows (NaN prob bands) + 2 v3 rows
            {
                "origin_datetime": "2026-03-14 05:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 31.0,
                "openmeteo_aq_pred": 34.0,
                "persistence_pred": 28.0,
                "horizon_bucket": "",
                "pm25_p50": np.nan,
                "ci50_lower": np.nan,
                "ci50_upper": np.nan,
                "ci90_lower": np.nan,
                "ci90_upper": np.nan,
            },
            {
                "origin_datetime": "2026-03-14 05:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Chiang Rai",
                "horizon_h": 24,
                "predicted_pm25": 29.0,
                "openmeteo_aq_pred": 30.0,
                "persistence_pred": 27.0,
                "horizon_bucket": "",
                "pm25_p50": np.nan,
                "ci50_lower": np.nan,
                "ci50_upper": np.nan,
                "ci90_lower": np.nan,
                "ci90_upper": np.nan,
            },
            {
                "origin_datetime": "2026-03-14 05:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Nan",
                "horizon_h": 24,
                "predicted_pm25": 40.0,
                "openmeteo_aq_pred": 42.0,
                "persistence_pred": 38.0,
                "horizon_bucket": "h7_24",
                "pm25_p50": 40.0,
                "ci50_lower": 35.0,
                "ci50_upper": 45.0,
                "ci90_lower": 30.0,
                "ci90_upper": 50.0,
            },
            {
                "origin_datetime": "2026-03-14 05:00:00",
                "target_datetime": "2026-03-15 10:00:00",
                "Province": "Lampang",
                "horizon_h": 24,
                "predicted_pm25": 35.0,
                "openmeteo_aq_pred": 37.0,
                "persistence_pred": 33.0,
                "horizon_bucket": "h7_24",
                "pm25_p50": 35.0,
                "ci50_lower": 30.0,
                "ci50_upper": 40.0,
                "ci90_lower": 25.0,
                "ci90_upper": 45.0,
            },
        ]
    ).to_csv(hist_path, index=False)

    _write_actuals(
        data_path,
        [
            {"Datetime": "2026-03-15 06:00:00", "Province": "Chiang Mai", "PM25": 30.0, "is_predicted": False},
            {"Datetime": "2026-03-15 10:00:00", "Province": "Chiang Mai", "PM25": 30.0, "is_predicted": False},
            {"Datetime": "2026-03-15 10:00:00", "Province": "Chiang Rai", "PM25": 28.0, "is_predicted": False},
            {"Datetime": "2026-03-15 10:00:00", "Province": "Nan", "PM25": 41.0, "is_predicted": False},
            {"Datetime": "2026-03-15 10:00:00", "Province": "Lampang", "PM25": 36.0, "is_predicted": False},
        ],
    )

    res = evaluate_predictions(
        history_path=hist_path,
        data_path=data_path,
        metrics_path=metrics_path,
        now_th="2026-03-15 12:00:00",
    )
    assert list(res.columns) == METRICS_COLUMNS

    row_h1 = res[res["horizon_h"] == 1].iloc[0]
    assert pd.isna(row_h1["mae_openmeteo"])
    assert pd.isna(row_h1["rmse_openmeteo"])
    assert row_h1["n_samples"] == 1
    assert row_h1["n_samples_prob"] == 1

    row_h24 = res[res["horizon_h"] == 24].iloc[0]
    assert row_h24["n_samples"] == 4
    assert row_h24["n_samples_prob"] == 2
    assert row_h24["mae_openmeteo"] == pytest.approx((4.0 + 2.0 + 1.0 + 1.0) / 4.0)

    saved = pd.read_csv(metrics_path)
    assert list(saved.columns) == METRICS_COLUMNS
    assert len(saved) == 3
    old_row = saved[saved["date"] == "2026-03-14"].iloc[0]
    assert pd.isna(old_row["n_samples_prob"])


def test_evaluate_thai_validation_apples_to_apples_and_non_destructive_upsert(
    tmp_path: Path,
) -> None:
    obs_path = tmp_path / "thai_observations.csv"
    data_path = tmp_path / "dashboard_data.csv"
    pred_7d_path = tmp_path / "predictions_7d.csv"
    out_path = tmp_path / "thai_validation_metrics.csv"

    # Build 24 hourly timestamps: 2026-12-21 18:00 .. 2026-12-22 17:00
    hours = pd.date_range("2026-12-21 18:00:00", periods=24, freq="h")
    actual_rows = [
        {"Datetime": ts.strftime("%Y-%m-%d %H:%M:%S"), "Province": "Chiang Mai", "PM25": 20.0, "is_predicted": False}
        for ts in hours
    ]
    _write_actuals(data_path, actual_rows)

    pred_rows = [
        {
            "Province": "Chiang Mai",
            "Datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "Predicted_PM25": 24.0,
            "pm25_p50": 23.0,
            "ci90_lower": 15.0,
            "ci90_upper": 32.0,
        }
        for ts in hours
    ]
    pd.DataFrame(pred_rows).to_csv(pred_7d_path, index=False)

    pd.DataFrame(
        [
            {
                "obs_date": "2026-12-22",
                "Province": "Chiang Mai",
                "fetched_at_ict": "2026-12-22 17:17:00",
                "air4thai_primary_pm25": 18.0,
                "air4thai_primary_station_id": "36t",
                "air4thai_primary_station_name": "รร.ยุพราชฯ",
                "air4thai_primary_distance_km": 0.6,
                "air4thai_primary_obs_dt": "2026-12-22 17:00:00",
                "air4thai_median_pm25": 21.0,
                "air4thai_max_pm25": 29.0,
                "air4thai_max_station_id": "o75",
                "air4thai_max_station_name": "รพ.แม่แจ่ม",
                "air4thai_fresh_stations": 6,
                "air4thai_total_stations": 6,
                "gistda_pm25_1h": 22.0,
                "gistda_pm25_24h": 19.0,
                "gistda_obs_dt": "2026-12-22 16:00:00",
            }
        ]
    ).to_csv(obs_path, index=False)

    # Run 1 BEFORE predict.py overwrites predictions_7d.csv (now_th=17:17 -> cutoff_now=17:00, 23 CAMS hrs >= 18)
    res1 = evaluate_daily.evaluate_thai_validation(
        thai_obs_path=obs_path,
        data_path=data_path,
        pred_7d_path=pred_7d_path,
        output_path=out_path,
        now_th="2026-12-22 17:17:00",
    )
    assert list(res1.columns) == evaluate_daily.THAI_VALIDATION_COLUMNS
    row1 = res1.iloc[0]
    assert row1["cams_24h_mean"] == pytest.approx(20.0)
    assert row1["cams_24h_n_hours"] == pytest.approx(23.0)
    assert row1["xgb_24h_mean"] == pytest.approx(24.0)
    assert row1["p50_24h_mean"] == pytest.approx(23.0)
    assert row1["xgb_24h_n_hours"] == pytest.approx(24.0)
    assert row1["bias_xgb_vs_air4thai_primary"] == pytest.approx(6.0)
    assert row1["abs_err_xgb_vs_air4thai_primary"] == pytest.approx(6.0)
    assert row1["bias_cams_vs_air4thai_primary"] == pytest.approx(2.0)
    assert row1["bias_xgb_vs_air4thai_median"] == pytest.approx(3.0)
    assert row1["bias_xgb_vs_gistda_24h"] == pytest.approx(5.0)
    assert row1["cams_1h"] == pytest.approx(20.0)
    assert row1["xgb_1h"] == pytest.approx(24.0)
    assert row1["bias_xgb_vs_gistda_1h"] == pytest.approx(2.0)

    # Run 2 AFTER predict.py rolls predictions_7d.csv forward (18:00 onward -> 0 overlap with 2026-12-22 window)
    future_hours = pd.date_range("2026-12-22 18:00:00", periods=24, freq="h")
    pd.DataFrame(
        [
            {
                "Province": "Chiang Mai",
                "Datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "Predicted_PM25": 99.0,
                "pm25_p50": 99.0,
                "ci90_lower": 80.0,
                "ci90_upper": 120.0,
            }
            for ts in future_hours
        ]
    ).to_csv(pred_7d_path, index=False)

    res2 = evaluate_daily.evaluate_thai_validation(
        thai_obs_path=obs_path,
        data_path=data_path,
        pred_7d_path=pred_7d_path,
        output_path=out_path,
        now_th="2026-12-22 18:05:00",
    )
    # Must preserve Run 1's valid xgb_24h_mean=24.0 (not clobber with NaN or leak 99.0)
    row2 = res2.iloc[0]
    assert row2["xgb_24h_mean"] == pytest.approx(24.0)
    assert row2["bias_xgb_vs_air4thai_primary"] == pytest.approx(6.0)

