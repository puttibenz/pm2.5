"""Thai ground-truth & satellite PM2.5 cross-check ingestion (Air4Thai PCD + GISTDA).

Decoupled soft-fail observability module invoked by ``app/fetch_daily.py``.
- Air4Thai (PCD): physical ground monitoring stations (24-hour moving average PM2.5).
  Uses strict TLS verification with RFC 5280 AIA intermediate certificate resolution
  (anchored strictly to ``certifi`` root CAs; never disables certificate verification).
- GISTDA PM2.5: satellite-derived province-level PM2.5 (1-hour and 24-hour moving avg).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import ssl
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import certifi
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point

APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.config import GEOJSON_PATH_REL, PROVINCE_COORDS, PROVINCES, TIMEZONE
except ImportError:  # pragma: no cover
    from config import GEOJSON_PATH_REL, PROVINCE_COORDS, PROVINCES, TIMEZONE

BANGKOK_TZ = ZoneInfo(TIMEZONE)

AIR4THAI_URL = "https://air4thai.pcd.go.th/services/getNewAQI_JSON.php"
GISTDA_URL = "https://pm25.gistda.or.th/rest/getPm25byProvince"

DEFAULT_GEO_PATH = REPO_ROOT / GEOJSON_PATH_REL
DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
THAI_OBS_FILENAME = "thai_observations.csv"
AIR4THAI_STATIONS_FILENAME = "air4thai_stations_latest.csv"
THAI_OBS_STATUS_FILENAME = "thai_obs_status.json"

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER_SECONDS = 30.0
DEFAULT_MAX_STALE_HOURS = 24.0
MAX_FUTURE_TOLERANCE_HOURS = 2.0
MAX_AIA_HOPS = 3

# Allowlist of trusted public CA AIA intermediate distribution hosts (RFC 5280).
TRUSTED_AIA_HOST_SUFFIXES: tuple[str, ...] = (
    ".lencr.org",
    ".letsencrypt.org",
    ".digicert.com",
    ".sectigo.com",
    ".globalsign.com",
)

# Official Thai Ministry of Interior province codes (`pv_idn`) for the 8 northern provinces.
GISTDA_PV_IDN_MAP: dict[int, str] = {
    50: "Chiang Mai",
    51: "Lamphun",
    52: "Lampang",
    54: "Phrae",
    55: "Nan",
    56: "Phayao",
    57: "Chiang Rai",
    58: "Mae Hong Son",
}

# OID 1.3.6.1.5.5.7.48.2 (id-ad-caIssuers) DER-encoded prefix for fallback parsing.
_CA_ISSUERS_OID_DER = b"\x06\x08\x2b\x06\x01\x05\x05\x07\x30\x02"

THAI_OBS_COLUMNS: list[str] = [
    "obs_date",
    "Province",
    "fetched_at_ict",
    "air4thai_primary_pm25",
    "air4thai_primary_station_id",
    "air4thai_primary_station_name",
    "air4thai_primary_distance_km",
    "air4thai_primary_obs_dt",
    "air4thai_median_pm25",
    "air4thai_max_pm25",
    "air4thai_max_station_id",
    "air4thai_max_station_name",
    "air4thai_fresh_stations",
    "air4thai_total_stations",
    "gistda_pm25_1h",
    "gistda_pm25_24h",
    "gistda_obs_dt",
]

AIR4THAI_STATION_COLUMNS: list[str] = [
    "Province",
    "station_id",
    "name_th",
    "area_th",
    "lat",
    "lon",
    "distance_km",
    "obs_dt",
    "age_hours",
    "is_fresh",
    "is_primary",
    "pm25_24h",
    "aqi",
]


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


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    """Atomically write a JSON object via a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            json.dump(payload, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two WGS84 coordinates."""
    r_km = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_km * math.asin(min(1.0, math.sqrt(a)))


def _resolve_now_bangkok_naive(
    now_th: pd.Timestamp | datetime | str | None = None,
) -> pd.Timestamp:
    if now_th is None:
        return pd.Timestamp(datetime.now(BANGKOK_TZ).replace(tzinfo=None))
    ts = pd.Timestamp(now_th)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(BANGKOK_TZ).tz_localize(None)
    return ts


def _parse_retry_after(raw_value: str | None) -> float | None:
    if raw_value is None:
        return None
    try:
        secs = float(str(raw_value).strip())
        if secs >= 0.0:
            return min(secs, MAX_RETRY_AFTER_SECONDS)
    except (TypeError, ValueError):
        return None
    return None


def _parse_non_negative_float(raw: Any) -> float | None:
    """Parse finite non-negative float; reject Air4Thai sentinels (-1, -999, blank)."""
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val < 0.0:
        return None
    return val


def _is_trusted_aia_url(url: str) -> bool:
    """Validate that an AIA caIssuers URI uses http/https and a trusted public CA host."""
    try:
        parsed = urlparse(str(url).strip())
    except Exception:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    return any(
        host == suffix.lstrip(".") or host.endswith(suffix)
        for suffix in TRUSTED_AIA_HOST_SUFFIXES
    )


def _extract_ca_issuers_from_der(der_bytes: bytes) -> list[str]:
    """Extract RFC 5280 AIA caIssuers URIs from a DER-encoded X.509 certificate."""
    urls: list[str] = []
    decode_fn = getattr(getattr(ssl, "_ssl", None), "_test_decode_cert", None)
    if callable(decode_fn):
        tmp_path: str | None = None
        try:
            pem = ssl.DER_cert_to_PEM_cert(der_bytes)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", suffix=".pem", delete=False
            ) as tmp:
                tmp.write(pem)
                tmp_path = tmp.name
            info = decode_fn(tmp_path)
            if isinstance(info, dict):
                raw_issuers = info.get("caIssuers") or ()
                for item in raw_issuers:
                    if isinstance(item, str) and item.strip():
                        urls.append(item.strip())
        except Exception:
            urls = []
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    if urls:
        return urls

    # Fallback pure-DER scan for id-ad-caIssuers OID followed by IA5String tag [6] (0x86).
    idx = 0
    while True:
        pos = der_bytes.find(_CA_ISSUERS_OID_DER, idx)
        if pos < 0:
            break
        cursor = pos + len(_CA_ISSUERS_OID_DER)
        if cursor + 2 <= len(der_bytes) and der_bytes[cursor] == 0x86:
            length = der_bytes[cursor + 1]
            start = cursor + 2
            if length < 0x80 and start + length <= len(der_bytes):
                cand = der_bytes[start : start + length].decode("ascii", errors="ignore").strip()
                if cand:
                    urls.append(cand)
        idx = cursor
    return urls


def _fetch_server_leaf_cert_der(hostname: str, port: int = 443, timeout: float = 15.0) -> bytes:
    """Retrieve the server's presented leaf X.509 certificate DER (only to read AIA links).

    Security note: The returned certificate is NEVER trusted on its own; it is inspected
    solely to locate missing RFC 5280 AIA intermediate certificates. The actual HTTPS API
    request is then cryptographically verified against ``certifi`` Root CAs with full
    hostname checking.
    """
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with socket.create_connection((hostname, port), timeout=timeout) as sock:
        with ctx.wrap_socket(sock, server_hostname=hostname) as ssock:
            der = ssock.getpeercert(binary_form=True)
    if not der:
        raise ssl.SSLError(f"No peer certificate returned by {hostname}:{port}")
    return bytes(der)


def _pem_bytes_to_der(content: bytes) -> tuple[bytes, str]:
    """Normalize a downloaded CA certificate (DER or PEM) into (der_bytes, pem_str)."""
    if b"BEGIN CERTIFICATE" in content:
        pem_str = content.decode("ascii", errors="strict").strip() + "\n"
        der_bytes = ssl.PEM_cert_to_DER_cert(pem_str)
        return der_bytes, pem_str
    pem_str = ssl.DER_cert_to_PEM_cert(content)
    return content, pem_str


def _fetch_aia_intermediate_pems(
    hostname: str,
    *,
    port: int = 443,
    timeout: float = 15.0,
    max_hops: int = MAX_AIA_HOPS,
) -> list[str]:
    """Follow RFC 5280 AIA caIssuers links up to ``max_hops`` on allowlisted CA hosts."""
    current_der = _fetch_server_leaf_cert_der(hostname, port=port, timeout=timeout)
    intermediates: list[str] = []
    visited_urls: set[str] = set()

    for _ in range(max_hops):
        issuers = _extract_ca_issuers_from_der(current_der)
        next_url: str | None = None
        for cand in issuers:
            if cand not in visited_urls and _is_trusted_aia_url(cand):
                next_url = cand
                break
        if next_url is None:
            break
        visited_urls.add(next_url)
        resp = requests.get(next_url, timeout=timeout)
        resp.raise_for_status()
        next_der, next_pem = _pem_bytes_to_der(resp.content)
        intermediates.append(next_pem)
        current_der = next_der

    return intermediates


def _get_json_strict_tls(
    url: str,
    *,
    allow_aia_fallback: bool = False,
    timeout: int = 20,
    retries: int = 2,
    backoff: float = 2.0,
) -> tuple[dict[str, Any], bool]:
    """GET a JSON endpoint with bounded retry and strict TLS (+ optional RFC 5280 AIA).

    Returns ``(parsed_json, aia_used)``. Never calls ``requests.get(..., verify=False)``.
    """
    verify_bundle: str | None = None
    tmp_bundle_path: str | None = None
    aia_used = False

    try:
        for attempt in range(1, retries + 1):
            try:
                if verify_bundle is not None:
                    resp = requests.get(url, timeout=timeout, verify=verify_bundle)
                else:
                    resp = requests.get(url, timeout=timeout)
            except requests.exceptions.SSLError:
                if not allow_aia_fallback or aia_used:
                    raise
                parsed_url = urlparse(url)
                host = parsed_url.hostname or ""
                port = parsed_url.port or 443
                inter_pems = _fetch_aia_intermediate_pems(host, port=port, timeout=float(timeout))
                if not inter_pems:
                    raise
                certifi_pem = Path(certifi.where()).read_text(encoding="utf-8")
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", suffix=".pem", delete=False
                ) as tmp:
                    tmp.write(certifi_pem.rstrip() + "\n" + "\n".join(inter_pems) + "\n")
                    tmp_bundle_path = tmp.name
                verify_bundle = tmp_bundle_path
                aia_used = True
                # Immediately execute strictly verified request with assembled bundle
                resp = requests.get(url, timeout=timeout, verify=verify_bundle)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                if attempt == retries:
                    raise
                time.sleep(backoff * (2 ** (attempt - 1)))
                continue

            if resp.status_code in RETRYABLE_STATUS_CODES:
                if attempt == retries:
                    resp.raise_for_status()
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                wait = retry_after if retry_after is not None else backoff * (2 ** (attempt - 1))
                time.sleep(wait)
                continue

            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object from {url}, got {type(payload).__name__}")
            return payload, aia_used

        raise RuntimeError(f"Exhausted {retries} attempts for {url}")
    finally:
        if tmp_bundle_path and os.path.exists(tmp_bundle_path):
            try:
                os.unlink(tmp_bundle_path)
            except OSError:
                pass


def fetch_air4thai_payload(
    *,
    url: str = AIR4THAI_URL,
    timeout: int = 20,
    retries: int = 2,
    backoff: float = 2.0,
) -> tuple[dict[str, Any], bool]:
    """Fetch live Air4Thai station JSON using strict TLS with RFC 5280 AIA fallback."""
    return _get_json_strict_tls(
        url,
        allow_aia_fallback=True,
        timeout=timeout,
        retries=retries,
        backoff=backoff,
    )


def fetch_gistda_payload(
    *,
    url: str = GISTDA_URL,
    timeout: int = 20,
    retries: int = 2,
    backoff: float = 2.0,
) -> dict[str, Any]:
    """Fetch live GISTDA province-level PM2.5 JSON using standard strict TLS."""
    payload, _ = _get_json_strict_tls(
        url,
        allow_aia_fallback=False,
        timeout=timeout,
        retries=retries,
        backoff=backoff,
    )
    return payload


def parse_air4thai_northern_stations(
    payload: dict[str, Any],
    *,
    geo_path: Path = DEFAULT_GEO_PATH,
    now_th: pd.Timestamp | datetime | str | None = None,
    max_stale_hours: float = DEFAULT_MAX_STALE_HOURS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map Air4Thai stations to the 8 northern provinces via Point-in-Polygon and aggregate.

    Returns ``(province_summary_df, station_snapshot_df)``.
    - Uses ``northern_8_provinces.geojson`` spatial join so stations outside the 8 provinces
      (e.g. ``86t`` Phitsanulok containing "น่าน" in its park name) are never misclassified.
    - Filters out sentinel values (``-1``, ``-999``) and stations older than ``max_stale_hours``
      (e.g. stale ``58t`` Mae Hong Son automatically falls back to the next nearest fresh station).
    """
    ref_now = _resolve_now_bangkok_naive(now_th)
    stations_raw = payload.get("stations")
    if not isinstance(stations_raw, list):
        raise ValueError("Air4Thai payload missing 'stations' list")

    north = gpd.read_file(geo_path)
    if north.crs is None or north.crs.to_string() != "EPSG:4326":
        north = north.to_crs("EPSG:4326")

    parsed_rows: list[dict[str, Any]] = []
    for stn in stations_raw:
        if not isinstance(stn, dict):
            continue
        try:
            lat = float(str(stn.get("lat", "")).strip())
            lon = float(str(stn.get("long", "")).strip())
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(lat) and np.isfinite(lon)):
            continue

        raw_aqi = stn.get("AQILast")
        aqi_last: dict[str, Any] = raw_aqi if isinstance(raw_aqi, dict) else {}
        raw_pm25 = aqi_last.get("PM25")
        pm25_obj: dict[str, Any] = raw_pm25 if isinstance(raw_pm25, dict) else {}
        pm25_val = _parse_non_negative_float(pm25_obj.get("value"))
        aqi_val = _parse_non_negative_float(pm25_obj.get("aqi"))

        date_str = str(aqi_last.get("date") or "").strip()
        time_str = str(aqi_last.get("time") or "").strip()
        obs_dt = (
            pd.to_datetime(f"{date_str} {time_str}", errors="coerce")
            if date_str and time_str
            else pd.NaT
        )
        if pd.notna(obs_dt) and getattr(obs_dt, "tzinfo", None) is not None:
            obs_dt = obs_dt.tz_convert(BANGKOK_TZ).tz_localize(None)

        age_hours = (
            float((ref_now - obs_dt).total_seconds() / 3600.0) if pd.notna(obs_dt) else np.nan
        )
        is_fresh = bool(
            pm25_val is not None
            and np.isfinite(age_hours)
            and (-MAX_FUTURE_TOLERANCE_HOURS <= age_hours <= float(max_stale_hours))
        )

        parsed_rows.append(
            {
                "station_id": str(stn.get("stationID") or "").strip(),
                "name_th": str(stn.get("nameTH") or "").strip(),
                "area_th": str(stn.get("areaTH") or "").strip(),
                "lat": lat,
                "lon": lon,
                "obs_dt": obs_dt,
                "age_hours": round(age_hours, 2) if np.isfinite(age_hours) else np.nan,
                "is_fresh": is_fresh,
                "pm25_24h": pm25_val if pm25_val is not None else np.nan,
                "aqi": aqi_val if aqi_val is not None else np.nan,
            }
        )

    if parsed_rows:
        cand_df = pd.DataFrame(parsed_rows)
        geometry = [Point(xy) for xy in zip(cand_df["lon"], cand_df["lat"])]
        geo_df = gpd.GeoDataFrame(cand_df, geometry=geometry, crs="EPSG:4326")
        joined = gpd.sjoin(
            geo_df,
            north[["Province", "geometry"]],
            how="inner",
            predicate="within",
        )
        joined = joined[~joined.index.duplicated(keep="first")].copy()
        station_df = pd.DataFrame(joined.drop(columns=["geometry", "index_right"], errors="ignore"))
    else:
        station_df = pd.DataFrame(columns=AIR4THAI_STATION_COLUMNS)

    if not station_df.empty:
        station_df = station_df[station_df["Province"].isin(PROVINCES)].copy()
        station_df["distance_km"] = [
            round(
                _haversine_km(
                    PROVINCE_COORDS[str(prov)]["lat"],
                    PROVINCE_COORDS[str(prov)]["lon"],
                    float(lat),
                    float(lon),
                ),
                2,
            )
            for prov, lat, lon in zip(
                station_df["Province"], station_df["lat"], station_df["lon"]
            )
        ]
        station_df["is_primary"] = False
        station_df = station_df.sort_values(
            ["Province", "distance_km", "station_id"]
        ).reset_index(drop=True)
    else:
        station_df = pd.DataFrame(columns=AIR4THAI_STATION_COLUMNS)

    prov_records: list[dict[str, Any]] = []
    for prov in PROVINCES:
        grp = (
            station_df[station_df["Province"] == prov]
            if not station_df.empty
            else pd.DataFrame(columns=AIR4THAI_STATION_COLUMNS)
        )
        total_cnt = int(len(grp))
        fresh = grp[grp["is_fresh"] & grp["pm25_24h"].notna()].copy()
        fresh_cnt = int(len(fresh))

        if fresh_cnt > 0:
            fresh_sorted = fresh.sort_values(["distance_km", "station_id"])
            primary_idx = fresh_sorted.index[0]
            primary_row = fresh_sorted.iloc[0]
            station_df.loc[primary_idx, "is_primary"] = True

            max_row = fresh.sort_values(["pm25_24h", "distance_km"], ascending=[False, True]).iloc[0]
            primary_obs_str = (
                pd.Timestamp(primary_row["obs_dt"]).strftime("%Y-%m-%d %H:%M:%S")
                if pd.notna(primary_row["obs_dt"])
                else None
            )
            prov_records.append(
                {
                    "Province": prov,
                    "air4thai_primary_pm25": float(primary_row["pm25_24h"]),
                    "air4thai_primary_station_id": str(primary_row["station_id"]),
                    "air4thai_primary_station_name": str(primary_row["name_th"]),
                    "air4thai_primary_distance_km": float(primary_row["distance_km"]),
                    "air4thai_primary_obs_dt": primary_obs_str,
                    "air4thai_median_pm25": float(np.median(fresh["pm25_24h"].to_numpy(dtype=float))),
                    "air4thai_max_pm25": float(max_row["pm25_24h"]),
                    "air4thai_max_station_id": str(max_row["station_id"]),
                    "air4thai_max_station_name": str(max_row["name_th"]),
                    "air4thai_fresh_stations": fresh_cnt,
                    "air4thai_total_stations": total_cnt,
                }
            )
        else:
            prov_records.append(
                {
                    "Province": prov,
                    "air4thai_primary_pm25": np.nan,
                    "air4thai_primary_station_id": None,
                    "air4thai_primary_station_name": None,
                    "air4thai_primary_distance_km": np.nan,
                    "air4thai_primary_obs_dt": None,
                    "air4thai_median_pm25": np.nan,
                    "air4thai_max_pm25": np.nan,
                    "air4thai_max_station_id": None,
                    "air4thai_max_station_name": None,
                    "air4thai_fresh_stations": 0,
                    "air4thai_total_stations": total_cnt,
                }
            )

    if not station_df.empty:
        station_df["obs_dt"] = station_df["obs_dt"].apply(
            lambda x: pd.Timestamp(x).strftime("%Y-%m-%d %H:%M:%S") if pd.notna(x) else ""
        )
        station_df = station_df[AIR4THAI_STATION_COLUMNS]
    else:
        station_df = pd.DataFrame(columns=AIR4THAI_STATION_COLUMNS)

    return pd.DataFrame(prov_records), station_df


def _parse_gistda_ict_datetime(
    raw_dt: Any,
    datetime_eng: dict[str, Any] | None = None,
) -> pd.Timestamp:
    """Parse GISTDA's ICT wall-clock timestamp (stripping its misleading trailing 'Z')."""
    if raw_dt is not None:
        raw_str = str(raw_dt).strip()
        if raw_str:
            cleaned = raw_str
            if cleaned.endswith("Z"):
                cleaned = cleaned[:-1]
            elif cleaned.endswith("+00:00"):
                cleaned = cleaned[:-6]
            parsed = pd.to_datetime(cleaned, errors="coerce")
            if pd.notna(parsed):
                ts = pd.Timestamp(parsed)
                if ts.tzinfo is not None:
                    ts = ts.tz_convert(BANGKOK_TZ).tz_localize(None)
                return ts

    if isinstance(datetime_eng, dict):
        d_eng = str(datetime_eng.get("dateEng") or "").strip()
        t_eng = str(datetime_eng.get("timeEng") or "").strip()
        if d_eng and t_eng:
            parsed = pd.to_datetime(f"{d_eng} {t_eng}", errors="coerce")
            if pd.notna(parsed):
                return pd.Timestamp(parsed).tz_localize(None)

    return pd.NaT


def parse_gistda_northern_provinces(
    payload: dict[str, Any],
    *,
    now_th: pd.Timestamp | datetime | str | None = None,
) -> pd.DataFrame:
    """Extract the 8 northern provinces from GISTDA payload strictly via ``pv_idn``."""
    _ = now_th
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise ValueError("GISTDA payload missing 'data' list")

    dt_eng = payload.get("datetimeEng") if isinstance(payload.get("datetimeEng"), dict) else None
    by_prov: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_id = row.get("pv_idn")
        if raw_id is None:
            continue
        try:
            pv_idn = int(raw_id)
        except (TypeError, ValueError):
            continue
        prov = GISTDA_PV_IDN_MAP.get(pv_idn)
        if prov is None:
            continue

        pm1h = _parse_non_negative_float(row.get("pm25"))
        pm24h = _parse_non_negative_float(row.get("pm25Avg24hr"))
        obs_dt = _parse_gistda_ict_datetime(row.get("dt"), datetime_eng=dt_eng)
        by_prov[prov] = {
            "Province": prov,
            "gistda_pm25_1h": pm1h if pm1h is not None else np.nan,
            "gistda_pm25_24h": pm24h if pm24h is not None else np.nan,
            "gistda_obs_dt": (
                obs_dt.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(obs_dt) else None
            ),
        }

    records: list[dict[str, Any]] = []
    for prov in PROVINCES:
        if prov in by_prov:
            records.append(by_prov[prov])
        else:
            records.append(
                {
                    "Province": prov,
                    "gistda_pm25_1h": np.nan,
                    "gistda_pm25_24h": np.nan,
                    "gistda_obs_dt": None,
                }
            )
    return pd.DataFrame(records)


def build_thai_observations_daily(
    air4thai_prov_df: pd.DataFrame | None,
    gistda_prov_df: pd.DataFrame | None,
    *,
    now_th: pd.Timestamp | datetime | str | None = None,
) -> pd.DataFrame:
    """Combine Air4Thai and GISTDA province summaries into an 8-row daily DataFrame."""
    ref_now = _resolve_now_bangkok_naive(now_th)
    obs_date_str = ref_now.strftime("%Y-%m-%d")
    fetched_str = ref_now.strftime("%Y-%m-%d %H:%M:%S")

    base = pd.DataFrame({"Province": list(PROVINCES)})
    base["obs_date"] = obs_date_str
    base["fetched_at_ict"] = fetched_str

    if air4thai_prov_df is not None and not air4thai_prov_df.empty:
        base = base.merge(air4thai_prov_df, on="Province", how="left")
    if gistda_prov_df is not None and not gistda_prov_df.empty:
        base = base.merge(gistda_prov_df, on="Province", how="left")

    for col in THAI_OBS_COLUMNS:
        if col not in base.columns:
            base[col] = np.nan

    return base[THAI_OBS_COLUMNS].sort_values(["obs_date", "Province"]).reset_index(drop=True)


def _upsert_thai_observations(new_df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Non-destructive composite-key upsert on ``(obs_date, Province)``.

    New non-null values update existing cells, while null columns from a partial run
    never overwrite previously captured valid observations for the same date.
    """
    incoming = new_df.copy()
    for col in THAI_OBS_COLUMNS:
        if col not in incoming.columns:
            incoming[col] = np.nan
    incoming["obs_date"] = incoming["obs_date"].astype(str)
    incoming["Province"] = incoming["Province"].astype(str)
    incoming_idx = (
        incoming[THAI_OBS_COLUMNS]
        .drop_duplicates(subset=["obs_date", "Province"], keep="last")
        .set_index(["obs_date", "Province"])
    )

    if path.exists() and path.stat().st_size > 0:
        try:
            existing = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            existing = pd.DataFrame()
        if not existing.empty and {"obs_date", "Province"}.issubset(existing.columns):
            for col in THAI_OBS_COLUMNS:
                if col not in existing.columns:
                    existing[col] = np.nan
            existing["obs_date"] = existing["obs_date"].astype(str)
            existing["Province"] = existing["Province"].astype(str)
            existing_idx = (
                existing[THAI_OBS_COLUMNS]
                .drop_duplicates(subset=["obs_date", "Province"], keep="last")
                .set_index(["obs_date", "Province"])
            )
            combined_idx = incoming_idx.combine_first(existing_idx)
        else:
            combined_idx = incoming_idx
    else:
        combined_idx = incoming_idx

    combined = (
        combined_idx.reset_index()[THAI_OBS_COLUMNS]
        .sort_values(["obs_date", "Province"])
        .reset_index(drop=True)
    )
    _atomic_write_csv(combined, path)
    return combined


def fetch_and_save_thai_observations(
    *,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    geo_path: Path = DEFAULT_GEO_PATH,
    now_th: pd.Timestamp | datetime | str | None = None,
    max_stale_hours: float = DEFAULT_MAX_STALE_HOURS,
    timeout: int = 20,
    retries: int = 2,
    backoff: float = 2.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fetch Air4Thai + GISTDA independently (soft-fail) and persist CSV/JSON outputs."""
    ref_now = _resolve_now_bangkok_naive(now_th)

    air4thai_prov_df: pd.DataFrame | None = None
    station_df: pd.DataFrame | None = None
    air4thai_status: dict[str, Any]
    try:
        air_payload, aia_used = fetch_air4thai_payload(
            timeout=timeout, retries=retries, backoff=backoff
        )
        air4thai_prov_df, station_df = parse_air4thai_northern_stations(
            air_payload,
            geo_path=geo_path,
            now_th=ref_now,
            max_stale_hours=max_stale_hours,
        )
        fresh_total = int(station_df["is_fresh"].sum()) if not station_df.empty else 0
        provs_with_fresh = int((air4thai_prov_df["air4thai_fresh_stations"] > 0).sum())
        air4thai_status = {
            "status": "ok",
            "aia_tls_fallback_used": bool(aia_used),
            "stations_matched": int(len(station_df)),
            "stations_fresh": fresh_total,
            "provinces_with_fresh": provs_with_fresh,
            "error": None,
        }
        print(
            f"  Air4Thai: {len(station_df)} northern stations "
            f"({fresh_total} fresh, {provs_with_fresh}/8 provinces"
            f"{', AIA TLS' if aia_used else ''})"
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"::warning title=Air4Thai Unavailable::Air4Thai fetch failed: {err_msg}")
        air4thai_status = {
            "status": "error",
            "aia_tls_fallback_used": False,
            "stations_matched": 0,
            "stations_fresh": 0,
            "provinces_with_fresh": 0,
            "error": err_msg,
        }

    gistda_prov_df: pd.DataFrame | None = None
    gistda_status: dict[str, Any]
    try:
        gistda_payload = fetch_gistda_payload(timeout=timeout, retries=retries, backoff=backoff)
        gistda_prov_df = parse_gistda_northern_provinces(gistda_payload, now_th=ref_now)
        provs_valid = int(gistda_prov_df["gistda_pm25_24h"].notna().sum())
        gistda_status = {
            "status": "ok",
            "provinces_matched": provs_valid,
            "error": None,
        }
        print(f"  GISTDA PM2.5: {provs_valid}/8 northern provinces matched")
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"::warning title=GISTDA PM2.5 Unavailable::GISTDA fetch failed: {err_msg}")
        gistda_status = {
            "status": "error",
            "provinces_matched": 0,
            "error": err_msg,
        }

    air_ok = air4thai_status["status"] == "ok"
    gis_ok = gistda_status["status"] == "ok"
    overall_status = "ok" if (air_ok and gis_ok) else ("partial" if (air_ok or gis_ok) else "error")

    status_payload: dict[str, Any] = {
        "schema_version": 1,
        "status": overall_status,
        "obs_date": ref_now.strftime("%Y-%m-%d"),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_stale_hours": float(max_stale_hours),
        "air4thai": air4thai_status,
        "gistda": gistda_status,
    }

    daily_df: pd.DataFrame | None = None
    if air_ok or gis_ok:
        daily_df = build_thai_observations_daily(
            air4thai_prov_df,
            gistda_prov_df,
            now_th=ref_now,
        )

    if dry_run:
        print(f"  [dry-run] overall status={overall_status} (no files written)")
        if daily_df is not None:
            print(
                daily_df[
                    [
                        "obs_date",
                        "Province",
                        "air4thai_primary_station_id",
                        "air4thai_primary_pm25",
                        "air4thai_median_pm25",
                        "air4thai_max_pm25",
                        "air4thai_fresh_stations",
                        "gistda_pm25_1h",
                        "gistda_pm25_24h",
                        "gistda_obs_dt",
                    ]
                ].to_string(index=False)
            )
        return status_payload

    status_path = processed_dir / THAI_OBS_STATUS_FILENAME
    obs_path = processed_dir / THAI_OBS_FILENAME
    stations_path = processed_dir / AIR4THAI_STATIONS_FILENAME

    _atomic_write_json(status_payload, status_path)
    print(f"  Saved -> {status_path.name} (status={overall_status})")

    if daily_df is not None:
        combined = _upsert_thai_observations(daily_df, obs_path)
        print(f"  Saved -> {obs_path.name} ({len(combined)} rows total)")

    if air_ok and station_df is not None:
        _atomic_write_csv(station_df, stations_path)
        print(f"  Saved -> {stations_path.name} ({len(station_df)} stations)")

    return status_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch Thai ground-truth PM2.5 observations (Air4Thai + GISTDA)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and print summary without writing any CSV or JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory to write thai_observations.csv, air4thai_stations_latest.csv, and status JSON.",
    )
    parser.add_argument(
        "--max-stale-hours",
        type=float,
        default=DEFAULT_MAX_STALE_HOURS,
        help="Maximum Air4Thai observation age in hours before marking stale (default: 24).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    print(f"[{datetime.now(BANGKOK_TZ).strftime('%Y-%m-%d %H:%M')} ICT] Thai observations fetch...")
    status = fetch_and_save_thai_observations(
        processed_dir=args.output_dir,
        geo_path=DEFAULT_GEO_PATH,
        max_stale_hours=args.max_stale_hours,
        dry_run=args.dry_run,
    )
    return 0 if status["status"] in {"ok", "partial"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
