"""Offline unit tests for dataset path resolution, Phase 1 collection scripts, and evaluation helpers."""

from __future__ import annotations

import importlib
import sys
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_collection import fetch_nasa_firms, fetch_open_meteo, merge_raw_data  # noqa: E402
from src.modeling import evaluate  # noqa: E402
from src.preprocessing.build_features import resolve_merged_dataset_path  # noqa: E402


def test_resolve_merged_dataset_path_prefers_gz_and_falls_back(tmp_path: Path) -> None:
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    csv_path = processed / "openmeteo_firms_merged.csv"
    gz_path = processed / "openmeteo_firms_merged.csv.gz"

    # Neither exists -> fallback .csv path
    assert resolve_merged_dataset_path(tmp_path) == csv_path

    # Only .csv exists -> returns .csv
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    assert resolve_merged_dataset_path(tmp_path) == csv_path

    # Both exist -> prefers .csv.gz
    gz_path.write_bytes(b"placeholder")
    assert resolve_merged_dataset_path(tmp_path) == gz_path

    # Only .csv.gz exists -> returns .csv.gz
    csv_path.unlink()
    assert resolve_merged_dataset_path(tmp_path) == gz_path


def test_fetch_nasa_firms_date_chunks_and_fetch_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = list(fetch_nasa_firms.date_chunks(date(2025, 1, 1), date(2025, 1, 12), 5))
    assert chunks == [
        (date(2025, 1, 1), date(2025, 1, 5)),
        (date(2025, 1, 6), date(2025, 1, 10)),
        (date(2025, 1, 11), date(2025, 1, 12)),
    ]

    # Valid CSV response
    ok_resp = MagicMock()
    ok_resp.text = "latitude,longitude,acq_date,frp\n18.79,98.98,2025-01-01,12.5\n"
    ok_resp.raise_for_status.return_value = None
    monkeypatch.setattr(fetch_nasa_firms.requests, "get", lambda *a, **kw: ok_resp)
    df = fetch_nasa_firms.fetch_chunk(date(2025, 1, 1), date(2025, 1, 5))
    assert df is not None and len(df) == 1
    assert float(df["frp"].iloc[0]) == pytest.approx(12.5)

    # Empty / No data response
    empty_resp = MagicMock()
    empty_resp.text = "No data available"
    empty_resp.raise_for_status.return_value = None
    monkeypatch.setattr(fetch_nasa_firms.requests, "get", lambda *a, **kw: empty_resp)
    assert fetch_nasa_firms.fetch_chunk(date(2025, 1, 1), date(2025, 1, 5)) is None

    # HTTP error response returns None gracefully
    err_resp = MagicMock()
    err_resp.status_code = 500
    http_err = requests.exceptions.HTTPError("server error", response=err_resp)
    err_resp.raise_for_status.side_effect = http_err
    monkeypatch.setattr(fetch_nasa_firms.requests, "get", lambda *a, **kw: err_resp)
    assert fetch_nasa_firms.fetch_chunk(date(2025, 1, 1), date(2025, 1, 5)) is None


def test_fetch_nasa_firms_source_env_and_missing_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("FIRMS_SOURCE", raising=False)
    monkeypatch.setattr(fetch_nasa_firms, "load_dotenv", lambda: None)
    importlib.reload(fetch_nasa_firms)
    assert fetch_nasa_firms.SOURCE == "VIIRS_NOAA20_SP"

    monkeypatch.setenv("FIRMS_SOURCE", "VIIRS_NOAA21_SP")
    monkeypatch.setattr(fetch_nasa_firms, "load_dotenv", lambda: None)
    importlib.reload(fetch_nasa_firms)
    assert fetch_nasa_firms.SOURCE == "VIIRS_NOAA21_SP"

    monkeypatch.setattr(fetch_nasa_firms, "MAP_KEY", None)
    called = False

    def fail_get(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Should not call network when MAP_KEY is missing")

    monkeypatch.setattr(fetch_nasa_firms.requests, "get", fail_get)
    fetch_nasa_firms.main()
    captured = capsys.readouterr()
    assert "MAP_KEY" in captured.out
    assert not called

    # Restore default source cleanly
    monkeypatch.delenv("FIRMS_SOURCE", raising=False)
    monkeypatch.setattr(fetch_nasa_firms, "load_dotenv", lambda: None)
    importlib.reload(fetch_nasa_firms)


def test_fetch_openmeteo_pm25_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "hourly": {
            "time": ["2025-03-01T00:00", "2025-03-01T01:00"],
            "pm2_5": [24.5, 31.0],
        }
    }
    monkeypatch.setattr(fetch_open_meteo.requests, "get", lambda *a, **kw: mock_resp)
    df = fetch_open_meteo.fetch_openmeteo_pm25("Chiang Mai", 18.79, 98.98, "2025-03-01", "2025-03-01")
    assert df is not None
    assert list(df.columns) == ["Datetime", "PM25", "Province"]
    assert len(df) == 2
    assert df["Province"].iloc[0] == "Chiang Mai"
    assert float(df["PM25"].iloc[1]) == pytest.approx(31.0)

    def raise_timeout(*args, **kwargs):
        raise requests.exceptions.Timeout("timeout")

    monkeypatch.setattr(fetch_open_meteo.requests, "get", raise_timeout)
    assert fetch_open_meteo.fetch_openmeteo_pm25("Chiang Mai", 18.79, 98.98, "2025-03-01", "2025-03-01") is None


def test_merge_all_raw_data_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pd.DataFrame(
        {
            "Datetime": ["2025-03-01 00:00:00", "2025-03-01 01:00:00"],
            "Province": ["Chiang Mai", "Chiang Mai"],
            "PM25": [20.0, 25.0],
        }
    ).to_csv(tmp_path / "openmeteo_pm25_ChiangMai_2025.csv", index=False)

    pd.DataFrame(
        {
            "Datetime": ["2025-03-01 00:00:00", "2025-03-01 01:00:00"],
            "Province": ["Chiang Mai", "Chiang Mai"],
            "temperature_2m": [26.0, 25.0],
        }
    ).to_csv(tmp_path / "openmeteo_weather_ChiangMai_2025.csv", index=False)

    monkeypatch.setattr(merge_raw_data, "RAW_DATA_DIR", tmp_path)
    merge_raw_data.merge_all_raw_data()

    out_path = tmp_path / "openmeteo_all_provinces.csv"
    assert out_path.exists()
    merged = pd.read_csv(out_path)
    assert len(merged) == 2
    assert list(merged.columns) == ["Datetime", "Province", "PM25", "temperature_2m"]

    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()
    monkeypatch.setattr(merge_raw_data, "RAW_DATA_DIR", empty_dir)
    with pytest.raises(FileNotFoundError):
        merge_raw_data.merge_all_raw_data()


def test_evaluate_pure_helpers(tmp_path: Path) -> None:
    # _resolve_path
    existing = tmp_path / "file.csv"
    existing.write_text("x\n1\n", encoding="utf-8")
    assert evaluate._resolve_path(existing) == existing
    rel = evaluate._resolve_path("README.md")
    assert rel.exists()

    # compute_regression_metrics (verifies negative clipping too)
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, -5.0, 28.0])  # clipped to [12, 0, 28]
    m = evaluate.compute_regression_metrics(y_true, y_pred, include_mape=True, include_n=True)
    assert m["n_samples"] == 3
    assert m["mae"] == pytest.approx((2.0 + 20.0 + 2.0) / 3.0)
    assert m["rmse"] == pytest.approx(np.sqrt((4.0 + 400.0 + 4.0) / 3.0))
    assert np.isfinite(m["r2"]) and np.isfinite(m["mape"])

    # _summarize_2025_horizons
    n_origins = 4
    y_fut = np.full((n_origins, 168), 30.0)
    p_xgb = np.full((n_origins, 168), 32.0)
    p_pers = np.full((n_origins, 168), 35.0)
    p_diu = np.full((n_origins, 168), 34.0)
    summary = evaluate._summarize_2025_horizons(y_fut, p_xgb, p_pers, p_diu)
    assert set(summary.keys()) == {"day_1", "day_3", "day_7"}
    assert summary["day_1"]["window_hours"] == "1-24"
    assert summary["day_1"]["n_samples"] == n_origins * 24
    assert summary["day_1"]["n_exact_samples"] == n_origins
    assert summary["day_1"]["xgboost"]["window"]["mae"] == pytest.approx(2.0)
    assert summary["day_3"]["persistence"]["exact_h"]["mae"] == pytest.approx(5.0)
    assert summary["day_7"]["diurnal_persistence"]["window"]["mae"] == pytest.approx(4.0)
