"""Offline unit tests for src/modeling/validate_cams_air4thai.py."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.modeling.validate_cams_air4thai import (
    PRIMARY_STATIONS,
    compute_regression_metrics,
    compute_threshold_metrics,
    evaluate_cams_vs_air4thai,
    load_air4thai_daily_xlsx,
    run_bias_correction_ablation,
)


def _make_synthetic_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    cams_rows = []
    a4t_rows = []
    for prov, primary_sid in PRIMARY_STATIONS.items():
        for dt in dates:
            is_haze = dt.month in (1, 2, 3, 4)
            base = 28.0 if is_haze else 11.0
            cams = max(2.0, float(base + rng.normal(0.0, 5.0)))
            scale = 2.0 if dt.year in (2023, 2024) else 1.25
            hotspots = (25.0 if dt.year == 2023 else 18.0 if dt.year == 2024 else 8.0) if is_haze else 0.5
            a4t = max(1.0, float(scale * cams + rng.normal(0.0, 3.0)))
            cams_rows.append(
                {
                    "obs_date": dt,
                    "Province": prov,
                    "cams": cams,
                    "cams_n_hours": 24,
                    "temp": 26.0,
                    "rh": 70.0,
                    "precip": 0.0 if is_haze else 5.0,
                    "press": 980.0,
                    "wind": 4.5,
                    "hotspots": hotspots,
                    "frp_sum": hotspots * 4.0,
                    "hotspots_log": float(np.log1p(hotspots)),
                    "frp_log": float(np.log1p(hotspots * 4.0)),
                    "year": dt.year,
                    "month": dt.month,
                    "is_haze": 1.0 if is_haze else 0.0,
                }
            )
            a4t_rows.append(
                {
                    "obs_date": dt,
                    "station_id": primary_sid,
                    "Province": prov,
                    "air4thai_pm25": a4t,
                }
            )
    return pd.DataFrame(cams_rows), pd.DataFrame(a4t_rows)


def test_metrics_and_thresholds() -> None:
    y_true = np.array([10.0, 40.0, 80.0, 20.0])
    y_pred = np.array([8.0, 35.0, 85.0, 40.0])
    reg = compute_regression_metrics(y_true, y_pred)
    assert reg["n_days"] == 4
    assert pytest.approx(reg["bias"], rel=1e-6) == 4.5
    assert pytest.approx(reg["mae"], rel=1e-6) == 8.0

    tm = compute_threshold_metrics(y_true, y_pred, 37.5)
    assert tm["tp"] == 1
    assert tm["fn"] == 1
    assert tm["fp"] == 1
    assert tm["tn"] == 1
    assert pytest.approx(tm["recall"], rel=1e-6) == 0.5
    assert pytest.approx(tm["precision"], rel=1e-6) == 0.5


def test_evaluate_and_bias_ablation_pipeline() -> None:
    cams_df, a4t_df = _make_synthetic_panel()
    paired, summary, stations, thresholds, annual = evaluate_cams_vs_air4thai(
        cams_df,
        a4t_df,
        eval_years=(2023, 2024, 2025),
    )
    assert len(paired) == 8 * 1096
    assert set(summary["slice_type"]) == {"overall", "year", "season", "pcd_regime", "province"}
    assert len(stations) == 14
    assert list(thresholds["threshold"]) == [37.5, 75.0]
    assert list(annual["year"]) == [2023, 2024, 2025]

    ablation, learned = run_bias_correction_ablation(paired)
    assert set(learned) == {"2023-2024->2025", "2023->2024", "2024->2025"}
    # All 9 methods present for the primary split
    prim = ablation[ablation["split"] == "2023-2024->2025"]
    assert len(prim) == 9
    assert "0_Raw_CAMS" in set(prim["method"])
    assert "8_CAMS+Met+Fire_LogRidge" in set(prim["method"])
    # Verify learned global slope matches synthetic ~2.0 scaling on 2023-2024 (no 2025 leakage)
    assert 1.8 <= learned["2023-2024->2025"]["global_linear_slope"] <= 2.2
    # All metrics finite on synthetic panel
    assert np.isfinite(prim["mae"]).all()
    assert np.isfinite(prim["rmse"]).all()


def test_load_air4thai_daily_xlsx_handles_sheet_variants_and_sentinels(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")

    for year, sheet_name in ((2023, "PM2.5"), (2024, "Data"), (2025, "DATA")):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = sheet_name
        ws.append(["Date", "36T", "57T", "99Z"])
        ws.append([datetime.datetime(year, 1, 1), 42.5, "N/A", 99.0])
        ws.append([datetime.datetime(year, 1, 2), -1, 31.0, 10.0])
        ws.append(["หมายเหตุ : N/A ไม่มีข้อมูล", None, None, None])
        wb.save(tmp_path / f"air4thai_pm25_{year}.xlsx")

    df = load_air4thai_daily_xlsx(tmp_path, [2023, 2024, 2025])
    # 3 years * 2 valid northern entries (36T day 1, 57T day 2); excludes N/A, -1, 99Z, footer
    assert len(df) == 6
    assert set(df["station_id"]) == {"36T", "57T"}
    assert (df["air4thai_pm25"] >= 0).all()
