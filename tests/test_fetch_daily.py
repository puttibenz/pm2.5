"""Offline unit tests for app/fetch_daily.py hardening (retry, redaction, 8d forecast, FIRMS guards, upsert)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import fetch_daily  # noqa: E402


def _mock_response(
    status_code: int = 200,
    *,
    text: str = "",
    json_data: dict | None = None,
    headers: dict[str, str] | None = None,
    url: str = "https://example.com/api",
) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.text = text
    resp.headers = headers or {}
    if json_data is not None:
        resp.json.return_value = json_data

    def _raise_for_status() -> None:
        if status_code >= 400:
            raise requests.exceptions.HTTPError(
                f"{status_code} Error for url: {url}", response=resp
            )

    resp.raise_for_status.side_effect = _raise_for_status
    return resp


def test_get_with_retry_handles_timeout_429_503_and_redacts_secret(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(fetch_daily.time, "sleep", lambda s: sleeps.append(float(s)))
    monkeypatch.setattr(fetch_daily, "FIRMS_API_KEY", "SUPER_SECRET_KEY_123")

    # 1. Timeout -> HTTP 429 (Retry-After: 3) -> HTTP 503 -> HTTP 200
    seq = iter(
        [
            requests.exceptions.Timeout("Timed out calling /SUPER_SECRET_KEY_123/area"),
            _mock_response(429, headers={"Retry-After": "3"}, url="https://firms/SUPER_SECRET_KEY_123"),
            _mock_response(503, url="https://firms/SUPER_SECRET_KEY_123"),
            _mock_response(200, text="ok"),
        ]
    )

    def fake_get(url: str, params=None, timeout=None):
        nxt = next(seq)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(fetch_daily.requests, "get", fake_get)
    resp = fetch_daily._get_with_retry(
        "https://firms.example/SUPER_SECRET_KEY_123/VIIRS",
        retries=5,
        backoff=2.0,
    )
    assert resp.status_code == 200
    # Attempt 1 timeout -> backoff 2s; Attempt 2 429 Retry-After -> 3s; Attempt 3 503 -> 2 * 2^2 = 8s
    assert sleeps == [2.0, 3.0, 8.0]
    out = capsys.readouterr().out
    assert "SUPER_SECRET_KEY_123" not in out
    assert "***" in out

    # 2. Exhausted HTTP 503 must raise HTTPError with secret redacted
    monkeypatch.setattr(
        fetch_daily.requests,
        "get",
        lambda url, params=None, timeout=None: _mock_response(
            503, url="https://firms.example/SUPER_SECRET_KEY_123/VIIRS"
        ),
    )
    with pytest.raises(requests.exceptions.HTTPError) as exc_info:
        fetch_daily._get_with_retry(
            "https://firms.example/SUPER_SECRET_KEY_123/VIIRS",
            retries=2,
            backoff=1.0,
        )
    assert "SUPER_SECRET_KEY_123" not in str(exc_info.value)
    assert "***" in str(exc_info.value)


def test_fetch_open_meteo_8_days_and_pm25_7_days(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict]] = []

    def fake_get_with_retry(url: str, params: dict | None = None, **kwargs):
        captured.append((url, dict(params or {})))
        if "air-quality" in url:
            return _mock_response(
                200,
                json_data={"hourly": {"time": ["2026-03-15T00:00", "2026-03-15T01:00"], "pm2_5": [21.0, 22.5]}},
            )
        return _mock_response(
            200,
            json_data={
                "hourly": {
                    "time": ["2026-03-15T00:00", "2026-03-15T01:00"],
                    "temperature_2m": [25.0, 26.0],
                    "relative_humidity_2m": [60.0, 58.0],
                    "precipitation": [0.0, 0.0],
                    "surface_pressure": [1011.0, 1010.5],
                    "wind_speed_10m": [4.0, 4.5],
                    "wind_direction_10m": [180.0, 190.0],
                }
            },
        )

    monkeypatch.setattr(fetch_daily, "_get_with_retry", fake_get_with_retry)

    df_met = fetch_daily.fetch_open_meteo("Chiang Mai", 18.7883, 98.9853)
    df_pm = fetch_daily.fetch_pm25_open_meteo("Chiang Mai", 18.7883, 98.9853)

    assert len(df_met) == 2 and (df_met["Province"] == "Chiang Mai").all()
    assert len(df_pm) == 2 and (df_pm["Province"] == "Chiang Mai").all()
    assert captured[0][1]["forecast_days"] == 8
    assert captured[0][1]["past_days"] == 10
    assert captured[1][1]["forecast_days"] == 7
    assert captured[1][1]["past_days"] == 10


def test_fetch_firms_missing_key_invalid_payload_and_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fetch_daily, "FIRMS_API_KEY", None)
    monkeypatch.delenv("MAP_KEY", raising=False)

    # 1. Missing/empty MAP_KEY
    with pytest.raises(ValueError, match="MAP_KEY"):
        fetch_daily.fetch_firms(days_back=3, api_key="")

    # 2. HTTP 200 error payload ("Invalid MAP_KEY ...") rejected with secret redacted
    monkeypatch.setattr(
        fetch_daily,
        "_get_with_retry",
        lambda url, **kwargs: _mock_response(200, text="Invalid MAP_KEY MY_SECRET_FIRMS_KEY"),
    )
    with pytest.raises(ValueError) as exc_info:
        fetch_daily.fetch_firms(days_back=3, api_key="MY_SECRET_FIRMS_KEY")
    assert "MY_SECRET_FIRMS_KEY" not in str(exc_info.value)
    assert "***" in str(exc_info.value)

    # 3. Valid CSV filters low confidence ("l") and non-vegetation type (!= 0)
    captured_urls: list[str] = []
    csv_body = (
        "latitude,longitude,acq_date,frp,confidence,type\n"
        "18.80,98.95,2026-03-14,15.5,n,0\n"
        "18.81,98.96,2026-03-14,20.0,l,0\n"
        "18.82,98.97,2026-03-14,18.0,h,2\n"
        "18.83,98.98,2026-03-15,32.0,h,0\n"
    )

    def _fake_valid_get(url: str, **kwargs):
        captured_urls.append(url)
        return _mock_response(200, text=csv_body)

    monkeypatch.setattr(fetch_daily, "_get_with_retry", _fake_valid_get)
    df_hs = fetch_daily.fetch_firms(days_back=3, api_key="VALID_TEST_KEY")
    assert len(df_hs) == 2
    assert set(df_hs["frp"].tolist()) == {15.5, 32.0}
    assert len(captured_urls) == 1
    assert "/VIIRS_NOAA20_NRT/" in captured_urls[0]
    assert "VIIRS_SNPP_NRT" not in captured_urls[0]


def test_append_to_master_composite_key_upsert(tmp_path: Path) -> None:
    # 1. FIRMS daily upsert: Day D hotspot_count=0 replaced by Day D+1 update (=12)
    firms_path = tmp_path / "firms_daily_by_province.csv"
    day_d_initial = pd.DataFrame(
        [
            {"date": "2026-03-14", "Province": "Chiang Mai", "hotspot_count": 5.0, "frp_sum": 40.0, "frp_mean": 8.0},
            {"date": "2026-03-15", "Province": "Chiang Mai", "hotspot_count": 0.0, "frp_sum": 0.0, "frp_mean": 0.0},
        ]
    )
    fetch_daily.append_to_master(day_d_initial, firms_path, date_col="date", key_cols=["date", "Province"])

    day_d1_update = pd.DataFrame(
        [
            {"date": "2026-03-15", "Province": "Chiang Mai", "hotspot_count": 12.0, "frp_sum": 180.0, "frp_mean": 15.0},
            {"date": "2026-03-16", "Province": "Chiang Mai", "hotspot_count": 3.0, "frp_sum": 27.0, "frp_mean": 9.0},
        ]
    )
    fetch_daily.append_to_master(day_d1_update, firms_path, date_col="date", key_cols=["date", "Province"])

    res_firms = pd.read_csv(firms_path, parse_dates=["date"])
    assert len(res_firms) == 3
    row_mar15 = res_firms[res_firms["date"] == pd.Timestamp("2026-03-15")].iloc[0]
    assert float(row_mar15["hotspot_count"]) == pytest.approx(12.0)
    assert float(row_mar15["frp_sum"]) == pytest.approx(180.0)
    row_mar14 = res_firms[res_firms["date"] == pd.Timestamp("2026-03-14")].iloc[0]
    assert float(row_mar14["hotspot_count"]) == pytest.approx(5.0)

    # 2. Open-Meteo hourly upsert: earlier forecast PM25 replaced by realized actual
    meteo_path = tmp_path / "openmeteo_all_provinces.csv"
    day1_rows = pd.DataFrame(
        [
            {"Datetime": "2026-03-15 06:00:00", "Province": "Nan", "PM25": 30.0},
            {"Datetime": "2026-03-15 07:00:00", "Province": "Nan", "PM25": 31.0},  # forecast
        ]
    )
    fetch_daily.append_to_master(day1_rows, meteo_path, date_col="Datetime", key_cols=["Datetime", "Province"])

    day2_rows = pd.DataFrame(
        [
            {"Datetime": "2026-03-15 07:00:00", "Province": "Nan", "PM25": 58.4},  # realized actual
            {"Datetime": "2026-03-15 08:00:00", "Province": "Nan", "PM25": 61.2},
        ]
    )
    fetch_daily.append_to_master(day2_rows, meteo_path, date_col="Datetime", key_cols=["Datetime", "Province"])

    res_meteo = pd.read_csv(meteo_path, parse_dates=["Datetime"])
    assert len(res_meteo) == 3
    row_07 = res_meteo[res_meteo["Datetime"] == pd.Timestamp("2026-03-15 07:00:00")].iloc[0]
    assert float(row_07["PM25"]) == pytest.approx(58.4)
    # Atomic write must not leave stray temp files
    assert list(tmp_path.glob("*.tmp")) == []


def test_fetch_all_meteo_raises_on_partial_failure_unless_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fetch_daily.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        fetch_daily,
        "NORTHERN_CITIES",
        {
            "Chiang Mai": {"lat": 18.7883, "lon": 98.9853},
            "Nan": {"lat": 18.7756, "lon": 100.7730},
        },
    )

    def fake_meteo(province: str, lat: float, lon: float) -> pd.DataFrame:
        if province == "Nan":
            raise requests.exceptions.ConnectionError("Simulated network error")
        return pd.DataFrame({"Datetime": [pd.Timestamp("2026-03-15 00:00:00")], "Province": [province], "temperature_2m": [28.0]})

    def fake_pm25(province: str, lat: float, lon: float) -> pd.DataFrame:
        return pd.DataFrame({"Datetime": [pd.Timestamp("2026-03-15 00:00:00")], "Province": [province], "PM25": [25.0]})

    monkeypatch.setattr(fetch_daily, "fetch_open_meteo", fake_meteo)
    monkeypatch.setattr(fetch_daily, "fetch_pm25_open_meteo", fake_pm25)

    with pytest.raises(RuntimeError, match="Nan"):
        fetch_daily.fetch_all_meteo(allow_partial=False, use_batch=False)

    partial_df = fetch_daily.fetch_all_meteo(allow_partial=True, use_batch=False)
    assert list(partial_df["Province"].unique()) == ["Chiang Mai"]


def test_fetch_firms_defaults_to_noaa20_and_honors_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_body = "latitude,longitude,acq_date,frp,confidence,type\n18.80,98.95,2026-12-20,12.0,n,0\n"
    seen_urls: list[str] = []

    def fake_get(url: str, **kwargs):
        seen_urls.append(url)
        return _mock_response(200, text=csv_body)

    monkeypatch.setattr(fetch_daily, "_get_with_retry", fake_get)

    # 1. Empty env var (as passed by unset GitHub Actions vars.FIRMS_SOURCE) -> VIIRS_NOAA20_NRT
    monkeypatch.setenv("FIRMS_SOURCE", "")
    fetch_daily.fetch_firms(days_back=5, api_key="TEST_KEY")
    assert "/VIIRS_NOAA20_NRT/" in seen_urls[-1]
    assert "VIIRS_SNPP_NRT" not in seen_urls[-1]

    # 2. Explicit env override -> VIIRS_NOAA21_NRT
    monkeypatch.setenv("FIRMS_SOURCE", "VIIRS_NOAA21_NRT")
    fetch_daily.fetch_firms(days_back=5, api_key="TEST_KEY")
    assert "/VIIRS_NOAA21_NRT/" in seen_urls[-1]


def test_fetch_firms_with_fallback_primary_failover_and_total_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample_df = pd.DataFrame(
        [{"acq_date": pd.Timestamp("2026-12-20"), "latitude": 18.8, "longitude": 99.0, "frp": 15.0, "confidence": "n", "type": 0}]
    )

    # 1. Primary succeeds -> status='ok', fallback never called
    calls: list[str] = []

    def fake_ok(days_back=5, api_key=None, *, source=None, **kwargs):
        calls.append(source)
        return sample_df.copy()

    monkeypatch.setattr(fetch_daily, "fetch_firms", fake_ok)
    df, status = fetch_daily.fetch_firms_with_fallback(days_back=5, api_key="KEY1")
    assert df is not None and len(df) == 1
    assert status["status"] == "ok"
    assert status["source"] == "VIIRS_NOAA20_NRT"
    assert status["fallback_used"] is False
    assert status["error"] is None
    assert calls == ["VIIRS_NOAA20_NRT"]

    # 2. Primary network error -> failover to VIIRS_NOAA21_NRT succeeds with ::warning::
    calls.clear()

    def fake_failover(days_back=5, api_key=None, *, source=None, **kwargs):
        calls.append(source)
        if source == "VIIRS_NOAA20_NRT":
            raise requests.exceptions.ConnectionError("NOAA20 unreachable")
        return sample_df.copy()

    monkeypatch.setattr(fetch_daily, "fetch_firms", fake_failover)
    df_fb, status_fb = fetch_daily.fetch_firms_with_fallback(days_back=5, api_key="KEY1")
    out_fb = capsys.readouterr().out
    assert df_fb is not None and len(df_fb) == 1
    assert status_fb["status"] == "fallback_ok"
    assert status_fb["source"] == "VIIRS_NOAA21_NRT"
    assert status_fb["fallback_used"] is True
    assert calls == ["VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"]
    assert "::warning" in out_fb

    # 3. Both satellites fail -> status='error', df=None, secret redacted, ::warning::
    calls.clear()

    def fake_both_fail(days_back=5, api_key=None, *, source=None, **kwargs):
        calls.append(source)
        raise requests.exceptions.Timeout(f"Timed out calling /SECRET_XYZ/{source}")

    monkeypatch.setattr(fetch_daily, "fetch_firms", fake_both_fail)
    df_err, status_err = fetch_daily.fetch_firms_with_fallback(days_back=5, api_key="SECRET_XYZ")
    out_err = capsys.readouterr().out
    assert df_err is None
    assert status_err["status"] == "error"
    assert status_err["source"] is None
    assert status_err["fallback_used"] is True
    assert status_err["rows"] == 0
    assert "SECRET_XYZ" not in (status_err["error"] or "")
    assert "***" in (status_err["error"] or "")
    assert calls == ["VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"]
    assert "::warning" in out_err

    # 4. Missing MAP_KEY -> immediate status='error' without calling fallback
    calls.clear()

    def fake_missing_key(days_back=5, api_key=None, *, source=None, **kwargs):
        calls.append(source)
        raise ValueError("MAP_KEY env var is missing or empty")

    monkeypatch.setattr(fetch_daily, "fetch_firms", fake_missing_key)
    df_key, status_key = fetch_daily.fetch_firms_with_fallback(days_back=5, api_key="")
    assert df_key is None
    assert status_key["status"] == "error"
    assert status_key["fallback_used"] is False
    assert calls == ["VIIRS_NOAA20_NRT"]


def test_requirements_pipeline_pins_match_requirements_txt() -> None:
    req_full_lines = [
        ln.strip()
        for ln in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    req_pipe_path = REPO_ROOT / "requirements-pipeline.txt"
    assert req_pipe_path.exists()
    req_pipe_lines = [
        ln.strip()
        for ln in req_pipe_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]

    full_map = {ln.split("==")[0].lower(): ln for ln in req_full_lines}
    pipe_map = {ln.split("==")[0].lower(): ln for ln in req_pipe_lines}

    assert "streamlit" not in pipe_map
    assert "plotly" not in pipe_map
    assert len(pipe_map) == 11
    for pkg, spec in pipe_map.items():
        assert pkg in full_map, f"{pkg} missing from requirements.txt"
        assert spec == full_map[pkg], f"Version mismatch for {pkg}: {spec} != {full_map[pkg]}"


def test_fetch_all_meteo_batch_success_and_single_city_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict]] = []

    def _weather_item(offset: float) -> dict:
        return {
            "hourly": {
                "time": ["2026-12-25T00:00", "2026-12-25T01:00"],
                "temperature_2m": [20.0 + offset, 21.0 + offset],
                "relative_humidity_2m": [70.0, 68.0],
                "precipitation": [0.0, 0.0],
                "surface_pressure": [1010.0, 1009.5],
                "wind_speed_10m": [3.0, 3.5],
                "wind_direction_10m": [180.0, 190.0],
            }
        }

    def _pm_item(base: float) -> dict:
        return {
            "hourly": {
                "time": ["2026-12-25T00:00", "2026-12-25T01:00"],
                "pm2_5": [base, base + 1.5],
            }
        }

    # 1. Two-province batch returns list payloads -> exactly 2 HTTP calls total
    monkeypatch.setattr(
        fetch_daily,
        "NORTHERN_CITIES",
        {
            "Chiang Mai": {"lat": 18.7883, "lon": 98.9853},
            "Nan": {"lat": 18.7756, "lon": 100.7730},
        },
    )

    def fake_get_two(url: str, params: dict | None = None, **kwargs):
        calls.append((url, dict(params or {})))
        if "air-quality" in url:
            return _mock_response(200, json_data=[_pm_item(24.0), _pm_item(33.0)])
        return _mock_response(200, json_data=[_weather_item(0.0), _weather_item(2.0)])

    monkeypatch.setattr(fetch_daily, "_get_with_retry", fake_get_two)
    df = fetch_daily.fetch_all_meteo(allow_partial=False, use_batch=True)
    assert len(calls) == 2
    assert calls[0][1]["forecast_days"] == 8
    assert calls[1][1]["forecast_days"] == 7
    assert list(df["Province"].unique()) == ["Chiang Mai", "Nan"]
    assert len(df) == 4
    nan_row0 = df[(df["Province"] == "Nan") & (df["Datetime"] == pd.Timestamp("2026-12-25 00:00:00"))].iloc[0]
    assert float(nan_row0["temperature_2m"]) == pytest.approx(22.0)
    assert float(nan_row0["PM25"]) == pytest.approx(33.0)

    # 2. Single-province batch returns dict (not list) -> normalized cleanly
    def fake_get_one(url: str, params: dict | None = None, **kwargs):
        if "air-quality" in url:
            return _mock_response(200, json_data=_pm_item(18.0))
        return _mock_response(200, json_data=_weather_item(1.0))

    monkeypatch.setattr(fetch_daily, "_get_with_retry", fake_get_one)
    single_city = {"Chiang Mai": {"lat": 18.7883, "lon": 98.9853}}
    w_one = fetch_daily.fetch_open_meteo_batch(single_city)
    a_one = fetch_daily.fetch_pm25_open_meteo_batch(single_city)
    assert list(w_one.keys()) == ["Chiang Mai"] and len(w_one["Chiang Mai"]) == 2
    assert list(a_one.keys()) == ["Chiang Mai"] and float(a_one["Chiang Mai"]["PM25"].iloc[0]) == pytest.approx(18.0)


def test_fetch_all_meteo_batch_fallback_is_decoupled_per_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fetch_daily.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        fetch_daily,
        "NORTHERN_CITIES",
        {
            "Chiang Mai": {"lat": 18.7883, "lon": 98.9853},
            "Nan": {"lat": 18.7756, "lon": 100.7730},
        },
    )

    events: list[str] = []

    def fake_weather_batch(cities):
        events.append("weather_batch")
        return {
            p: pd.DataFrame({"Datetime": [pd.Timestamp("2026-12-25 00:00:00")], "Province": [p], "temperature_2m": [25.0]})
            for p in cities
        }

    def fake_weather_single(province: str, lat: float, lon: float):
        events.append(f"weather_single:{province}")
        raise AssertionError("Weather should not fall back when weather batch succeeded")

    def fake_pm_batch(cities):
        events.append("pm_batch")
        raise requests.exceptions.ReadTimeout("Simulated AQ batch timeout")

    def fake_pm_single(province: str, lat: float, lon: float):
        events.append(f"pm_single:{province}")
        return pd.DataFrame({"Datetime": [pd.Timestamp("2026-12-25 00:00:00")], "Province": [province], "PM25": [30.0]})

    monkeypatch.setattr(fetch_daily, "fetch_open_meteo_batch", fake_weather_batch)
    monkeypatch.setattr(fetch_daily, "fetch_open_meteo", fake_weather_single)
    monkeypatch.setattr(fetch_daily, "fetch_pm25_open_meteo_batch", fake_pm_batch)
    monkeypatch.setattr(fetch_daily, "fetch_pm25_open_meteo", fake_pm_single)

    df = fetch_daily.fetch_all_meteo(allow_partial=False, use_batch=True)
    assert len(df) == 2
    assert set(df["Province"]) == {"Chiang Mai", "Nan"}
    assert events == ["weather_batch", "pm_batch", "pm_single:Chiang Mai", "pm_single:Nan"]


def test_fetch_all_meteo_cooldown_second_pass_recovers_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(fetch_daily.time, "sleep", lambda s: sleeps.append(float(s)))
    monkeypatch.setattr(
        fetch_daily,
        "NORTHERN_CITIES",
        {
            "Chiang Mai": {"lat": 18.7883, "lon": 98.9853},
            "Nan": {"lat": 18.7756, "lon": 100.7730},
        },
    )

    nan_attempts = {"weather": 0}

    def fake_weather(province: str, lat: float, lon: float) -> pd.DataFrame:
        if province == "Nan":
            nan_attempts["weather"] += 1
            if nan_attempts["weather"] == 1:
                raise requests.exceptions.ReadTimeout("Transient pass-1 timeout")
        return pd.DataFrame(
            {"Datetime": [pd.Timestamp("2026-12-25 00:00:00")], "Province": [province], "temperature_2m": [24.0]}
        )

    def fake_pm25(province: str, lat: float, lon: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"Datetime": [pd.Timestamp("2026-12-25 00:00:00")], "Province": [province], "PM25": [28.0]}
        )

    monkeypatch.setattr(fetch_daily, "fetch_open_meteo", fake_weather)
    monkeypatch.setattr(fetch_daily, "fetch_pm25_open_meteo", fake_pm25)

    df = fetch_daily.fetch_all_meteo(allow_partial=False, use_batch=False)
    assert nan_attempts["weather"] == 2
    assert set(df["Province"]) == {"Chiang Mai", "Nan"}
    assert fetch_daily.OPEN_METEO_RETRY_COOLDOWN in sleeps


def test_fetch_firms_nrt_missing_type_logs_info_not_warning(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_no_type = "latitude,longitude,acq_date,frp,confidence\n18.80,98.95,2026-12-25,14.0,n\n18.81,98.96,2026-12-25,10.0,l\n"
    monkeypatch.setattr(
        fetch_daily,
        "_get_with_retry",
        lambda url, **kwargs: _mock_response(200, text=csv_no_type),
    )

    df_nrt = fetch_daily.fetch_firms(days_back=5, api_key="KEY1", source="VIIRS_NOAA20_NRT")
    out_nrt = capsys.readouterr().out
    assert len(df_nrt) == 1
    assert "Info: 'type' column omitted by FIRMS NRT feed" in out_nrt
    assert "WARNING:" not in out_nrt

    df_sp = fetch_daily.fetch_firms(days_back=5, api_key="KEY1", source="VIIRS_NOAA20_SP")
    out_sp = capsys.readouterr().out
    assert len(df_sp) == 1
    assert "WARNING: 'type' column missing from FIRMS response" in out_sp
