"""Offline unit tests for app/thai_obs.py (Air4Thai strict TLS + AIA, Point-in-Polygon, GISTDA, soft-fail)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import thai_obs  # noqa: E402


def _mock_response(
    status_code: int = 200,
    *,
    json_data: dict | None = None,
    content: bytes = b"",
    headers: dict[str, str] | None = None,
) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.content = content
    resp.headers = headers or {}
    if json_data is not None:
        resp.json.return_value = json_data

    def _raise_for_status() -> None:
        if status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {status_code}", response=resp)

    resp.raise_for_status.side_effect = _raise_for_status
    return resp


def test_is_trusted_aia_url_allowlist() -> None:
    assert thai_obs._is_trusted_aia_url("http://yr1.i.lencr.org/") is True
    assert thai_obs._is_trusted_aia_url("http://yr.i.lencr.org/") is True
    assert thai_obs._is_trusted_aia_url("https://letsencrypt.org/certs/e5.pem") is True
    assert thai_obs._is_trusted_aia_url("http://cacerts.digicert.com/DigiCert.crt") is True
    # Reject untrusted hosts, SSRF targets, and non-http schemes
    assert thai_obs._is_trusted_aia_url("http://169.254.169.254/latest/meta-data/") is False
    assert thai_obs._is_trusted_aia_url("http://evil-lencr.org/cert.der") is False
    assert thai_obs._is_trusted_aia_url("file:///etc/passwd") is False
    assert thai_obs._is_trusted_aia_url("ftp://yr1.i.lencr.org/cert") is False


def test_air4thai_strict_tls_aia_fallback_never_disables_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_verify: list[object] = []
    bundle_paths: list[Path] = []

    def fake_fetch_aia(hostname: str, **kwargs) -> list[str]:
        assert hostname == "air4thai.pcd.go.th"
        return ["-----BEGIN CERTIFICATE-----\nMIIBFAKE\n-----END CERTIFICATE-----\n"]

    def fake_get(url: str, timeout: int = 20, verify: object = None):
        seen_verify.append(verify)
        if verify is None:
            raise requests.exceptions.SSLError("unable to get local issuer certificate")
        assert verify is not False
        assert isinstance(verify, str)
        p = Path(verify)
        bundle_paths.append(p)
        assert p.exists()
        text = p.read_text(encoding="utf-8")
        assert "MIIBFAKE" in text
        return _mock_response(200, json_data={"stations": []})

    monkeypatch.setattr(thai_obs, "_fetch_aia_intermediate_pems", fake_fetch_aia)
    monkeypatch.setattr(thai_obs.requests, "get", fake_get)

    payload, aia_used = thai_obs.fetch_air4thai_payload(retries=2)
    assert payload == {"stations": []}
    assert aia_used is True
    assert seen_verify[0] is None
    assert isinstance(seen_verify[1], str)
    # Temp CA bundle must be cleaned up after request finishes
    assert len(bundle_paths) == 1
    assert not bundle_paths[0].exists()


def test_parse_air4thai_point_in_polygon_excludes_phitsanulok_and_handles_stale_fallback() -> None:
    now_th = pd.Timestamp("2026-12-22 17:17:00")
    payload = {
        "stations": [
            # Chiang Mai: 2 fresh stations + 1 sentinel (-1) station
            {
                "stationID": "36t",
                "nameTH": "โรงเรียนยุพราชวิทยาลัย",
                "areaTH": "ต.ศรีภูมิ อ.เมือง, เชียงใหม่",
                "lat": "18.7910",
                "long": "98.9881",
                "AQILast": {
                    "date": "2026-12-22",
                    "time": "17:00",
                    "PM25": {"value": "15.8", "aqi": "28"},
                },
            },
            {
                "stationID": "o75",
                "nameTH": "รพ.แม่แจ่ม",
                "areaTH": "ต.ช่างเคิ่ง อ.แม่แจ่ม, เชียงใหม่",
                "lat": "18.4972",
                "long": "98.3666",
                "AQILast": {
                    "date": "2026-12-22",
                    "time": "17:00",
                    "PM25": {"value": "29.2", "aqi": "67"},
                },
            },
            {
                "stationID": "35t",
                "nameTH": "ศูนย์ราชการเชียงใหม่",
                "areaTH": "ต.ช้างเผือก อ.เมือง, เชียงใหม่",
                "lat": "18.8406",
                "long": "98.9697",
                "AQILast": {
                    "date": "2026-12-22",
                    "time": "17:00",
                    "PM25": {"value": "-1", "aqi": "-1"},
                },
            },
            # Mae Hong Son: nearest station 58t is STALE (>24h) -> must fall back to o64 Pai
            {
                "stationID": "58t",
                "nameTH": "สนง.ทสจ.แม่ฮ่องสอน",
                "areaTH": "ต.จองคำ อ.เมือง, แม่ฮ่องสอน",
                "lat": "19.3046",
                "long": "97.9710",
                "AQILast": {
                    "date": "2026-11-18",
                    "time": "10:00",
                    "PM25": {"value": "13.4", "aqi": "22"},
                },
            },
            {
                "stationID": "o64",
                "nameTH": "ท่าอากาศยานปาย",
                "areaTH": "ต.เวียงใต้ อ.ปาย, แม่ฮ่องสอน",
                "lat": "19.3702",
                "long": "98.4362",
                "AQILast": {
                    "date": "2026-12-22",
                    "time": "17:00",
                    "PM25": {"value": "28.7", "aqi": "65"},
                },
            },
            # Nan genuine station
            {
                "stationID": "67t",
                "nameTH": "สำนักงานเทศบาลเมืองน่าน",
                "areaTH": "ต.ในเวียง อ.เมือง, น่าน",
                "lat": "18.7888",
                "long": "100.7764",
                "AQILast": {
                    "date": "2026-12-22",
                    "time": "17:00",
                    "PM25": {"value": "30.2", "aqi": "71"},
                },
            },
            # Phitsanulok false positive ("สวนชมน่าน") — MUST be excluded by Point-in-Polygon
            {
                "stationID": "86t",
                "nameTH": "สวนชมน่านเฉลิมพระเกียรติ",
                "areaTH": "ต.ในเมือง อ.เมือง, พิษณุโลก",
                "lat": "16.8211",
                "long": "100.2659",
                "AQILast": {
                    "date": "2026-12-22",
                    "time": "17:00",
                    "PM25": {"value": "99.9", "aqi": "200"},
                },
            },
        ]
    }

    prov_df, stn_df = thai_obs.parse_air4thai_northern_stations(payload, now_th=now_th)
    assert len(prov_df) == 8
    # 86t Phitsanulok must NEVER appear in station snapshot
    assert "86t" not in set(stn_df["station_id"])
    assert set(stn_df["station_id"]) == {"36t", "o75", "35t", "58t", "o64", "67t"}

    cm = prov_df.loc[prov_df["Province"] == "Chiang Mai"].iloc[0]
    assert cm["air4thai_primary_station_id"] == "36t"
    assert cm["air4thai_primary_pm25"] == pytest.approx(15.8)
    assert cm["air4thai_median_pm25"] == pytest.approx((15.8 + 29.2) / 2.0)
    assert cm["air4thai_max_pm25"] == pytest.approx(29.2)
    assert cm["air4thai_max_station_id"] == "o75"
    assert cm["air4thai_fresh_stations"] == 2
    assert cm["air4thai_total_stations"] == 3

    mhs = prov_df.loc[prov_df["Province"] == "Mae Hong Son"].iloc[0]
    assert mhs["air4thai_primary_station_id"] == "o64"
    assert mhs["air4thai_primary_pm25"] == pytest.approx(28.7)
    assert mhs["air4thai_fresh_stations"] == 1
    assert mhs["air4thai_total_stations"] == 2
    stn_58t = stn_df.loc[stn_df["station_id"] == "58t"].iloc[0]
    assert bool(stn_58t["is_fresh"]) is False
    assert bool(stn_58t["is_primary"]) is False

    nan_row = prov_df.loc[prov_df["Province"] == "Nan"].iloc[0]
    assert nan_row["air4thai_primary_station_id"] == "67t"
    assert nan_row["air4thai_max_pm25"] == pytest.approx(30.2)


def test_parse_gistda_pv_idn_chiangrai_and_ict_z_timestamp() -> None:
    payload = {
        "status": 1,
        "datetimeEng": {"dateEng": "Tuesday 22 December 2026", "timeEng": "10:00"},
        "data": [
            {
                "pv_tn": "เชียงราย",
                "pv_en": "Chiangrai",  # missing space in upstream API
                "pv_idn": 57,
                "pm25": 20.2,
                "pm25Avg24hr": 12.1,
                "dt": "2026-12-22T10:00:00.000Z",  # ICT stamped with misleading Z
            },
            {
                "pv_tn": "กรุงเทพมหานคร",
                "pv_en": "Bangkok",
                "pv_idn": 10,
                "pm25": 45.0,
                "pm25Avg24hr": 40.0,
                "dt": "2026-12-22T10:00:00.000Z",
            },
        ],
    }

    df = thai_obs.parse_gistda_northern_provinces(payload)
    assert len(df) == 8
    cr = df.loc[df["Province"] == "Chiang Rai"].iloc[0]
    assert cr["gistda_pm25_1h"] == pytest.approx(20.2)
    assert cr["gistda_pm25_24h"] == pytest.approx(12.1)
    # Must preserve 10:00 ICT (never shifted +7h to 17:00)
    assert cr["gistda_obs_dt"] == "2026-12-22 10:00:00"
    assert "Bangkok" not in set(df["Province"])


def test_fetch_and_save_thai_observations_partial_soft_fail_and_non_clobber_upsert(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_th = pd.Timestamp("2026-12-22 17:17:00")
    air_payload = {
        "stations": [
            {
                "stationID": "36t",
                "nameTH": "รร.ยุพราชฯ",
                "areaTH": "อ.เมือง, เชียงใหม่",
                "lat": "18.7910",
                "long": "98.9881",
                "AQILast": {
                    "date": "2026-12-22",
                    "time": "17:00",
                    "PM25": {"value": "16.5", "aqi": "30"},
                },
            }
        ]
    }
    gistda_payload = {
        "data": [
            {
                "pv_idn": 50,
                "pv_en": "Chiang Mai",
                "pm25": 21.0,
                "pm25Avg24hr": 19.5,
                "dt": "2026-12-22T17:00:00.000Z",
            }
        ]
    }

    # Run 1: both succeed
    monkeypatch.setattr(thai_obs, "fetch_air4thai_payload", lambda **kw: (air_payload, True))
    monkeypatch.setattr(thai_obs, "fetch_gistda_payload", lambda **kw: gistda_payload)
    st1 = thai_obs.fetch_and_save_thai_observations(processed_dir=tmp_path, now_th=now_th)
    assert st1["status"] == "ok"
    assert st1["air4thai"]["aia_tls_fallback_used"] is True
    assert (tmp_path / thai_obs.THAI_OBS_STATUS_FILENAME).exists()
    assert (tmp_path / thai_obs.THAI_OBS_FILENAME).exists()
    assert (tmp_path / thai_obs.AIR4THAI_STATIONS_FILENAME).exists()

    # Run 2 (same day): Air4Thai fails, GISTDA succeeds with updated 24h value
    def _boom(**kw):
        raise requests.exceptions.Timeout("air4thai timed out")

    gistda_payload_v2 = {
        "data": [
            {
                "pv_idn": 50,
                "pv_en": "Chiang Mai",
                "pm25": 22.0,
                "pm25Avg24hr": 20.5,
                "dt": "2026-12-22T17:00:00.000Z",
            }
        ]
    }
    monkeypatch.setattr(thai_obs, "fetch_air4thai_payload", _boom)
    monkeypatch.setattr(thai_obs, "fetch_gistda_payload", lambda **kw: gistda_payload_v2)
    st2 = thai_obs.fetch_and_save_thai_observations(processed_dir=tmp_path, now_th=now_th)
    assert st2["status"] == "partial"
    assert st2["air4thai"]["status"] == "error"
    assert st2["gistda"]["status"] == "ok"

    saved_status = json.loads((tmp_path / thai_obs.THAI_OBS_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert saved_status["status"] == "partial"

    # Non-clobbering upsert must retain earlier Air4Thai reading while updating GISTDA
    obs = pd.read_csv(tmp_path / thai_obs.THAI_OBS_FILENAME)
    cm = obs.loc[(obs["obs_date"] == "2026-12-22") & (obs["Province"] == "Chiang Mai")].iloc[0]
    assert cm["air4thai_primary_pm25"] == pytest.approx(16.5)
    assert cm["air4thai_primary_station_id"] == "36t"
    assert cm["gistda_pm25_24h"] == pytest.approx(20.5)
