"""Daily Open-Meteo, NASA FIRMS VIIRS, and Thai ground-truth ingestion for 8 northern Thai provinces (scheduled 10:17 UTC / 17:17 ICT)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import geopandas as gpd
import pandas as pd
import requests
from dotenv import load_dotenv
from shapely.geometry import Point

load_dotenv()  # โหลดตัวแปรสภาพแวดล้อมจาก .env

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
FIRMS_REQUIRED_COLUMNS = {"acq_date", "latitude", "longitude", "frp", "confidence"}
FIRMS_RECENT_COLUMNS = ["acq_date", "latitude", "longitude", "frp", "confidence", "type"]
DEFAULT_FIRMS_SOURCE = "VIIRS_NOAA20_NRT"
FALLBACK_FIRMS_SOURCE = "VIIRS_NOAA21_NRT"
FIRMS_STATUS_FILENAME = "firms_status.json"
MAX_RETRY_AFTER_SECONDS = 30.0
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_WEATHER_HOURLY_VARS = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
)
OPEN_METEO_BATCH_TIMEOUT = 45
OPEN_METEO_BATCH_RETRIES = 3
OPEN_METEO_BATCH_BACKOFF = 3.0
OPEN_METEO_SINGLE_TIMEOUT = 60
OPEN_METEO_SINGLE_RETRIES = 4
OPEN_METEO_SINGLE_BACKOFF = 3.0
OPEN_METEO_PROVINCE_SLEEP = 0.5
OPEN_METEO_RETRY_COOLDOWN = 10.0


def _redact_secret(text: str, secret: str | None = None) -> str:
    """Redact API keys from log and exception messages."""
    redacted = str(text)
    candidates = [secret, FIRMS_API_KEY, os.getenv("MAP_KEY")]
    for cand in candidates:
        if cand and isinstance(cand, str) and cand.strip():
            redacted = redacted.replace(cand.strip(), "***")
    return redacted


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write a DataFrame to CSV via a sibling temp file + os.replace."""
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


def _atomic_write_json(payload: dict, path: Path) -> None:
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


def _parse_retry_after(raw_value: str | None) -> float | None:
    """Parse numeric Retry-After header seconds if valid and non-negative."""
    if raw_value is None:
        return None
    try:
        secs = float(str(raw_value).strip())
        if secs >= 0.0:
            return min(secs, MAX_RETRY_AFTER_SECONDS)
    except (TypeError, ValueError):
        return None
    return None


def _get_with_retry(
    url: str,
    params: dict | None = None,
    timeout: int = 30,
    retries: int = 3,
    backoff: float = 2.0,
) -> requests.Response:
    """GET request with exponential-backoff retry on timeout, connection error, HTTP 429 and 5xx."""
    safe_url = _redact_secret(url)
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code in RETRYABLE_STATUS_CODES:
                if attempt == retries:
                    try:
                        r.raise_for_status()
                    except requests.exceptions.HTTPError as exc:
                        raise requests.exceptions.HTTPError(
                            _redact_secret(str(exc)), response=r
                        ) from None
                retry_after = _parse_retry_after(r.headers.get("Retry-After"))
                wait = retry_after if retry_after is not None else backoff * (2 ** (attempt - 1))
                print(
                    f"    Attempt {attempt} returned HTTP {r.status_code} for {safe_url}, "
                    f"retrying in {wait:.1f}s..."
                )
                time.sleep(wait)
                continue
            try:
                r.raise_for_status()
            except requests.exceptions.HTTPError as exc:
                raise requests.exceptions.HTTPError(
                    _redact_secret(str(exc)), response=r
                ) from None
            return r
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            redacted_msg = _redact_secret(str(exc))
            if attempt == retries:
                raise type(exc)(redacted_msg) from None
            wait = backoff * (2 ** (attempt - 1))  # 5, 10, 20, 40 …
            print(f"    Attempt {attempt} failed ({redacted_msg}), retrying in {wait:.0f}s...")
            time.sleep(wait)

    raise RuntimeError(f"_get_with_retry exhausted {retries} attempts for {safe_url}")


# ── config ────────────────────────────────────────────────────
APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.config import PROVINCE_COORDS as NORTHERN_CITIES
    from app.config import PROVINCES as TARGET_PROVINCES
    from app.config import TIMEZONE
except ImportError:  # pragma: no cover
    from config import PROVINCE_COORDS as NORTHERN_CITIES
    from config import PROVINCES as TARGET_PROVINCES
    from config import TIMEZONE

FIRMS_API_KEY = os.getenv("MAP_KEY")

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

GEO_PATH = REPO_ROOT / "data" / "geo" / "northern_8_provinces.geojson"
BANGKOK_TZ = ZoneInfo(TIMEZONE)

# ══════════════════════════════════════════════════════════════
# 1. Open Meteo — ดึงข้อมูลอุตุนิยมวิทยา (8 วันล่วงหน้า) + PM2.5 (7 วันล่วงหน้า)
# ══════════════════════════════════════════════════════════════
def _normalize_open_meteo_batch_payload(
    payload: object, expected_count: int
) -> list[dict[str, Any]]:
    """Normalize Open-Meteo multi-location JSON (single dict for N=1, list[dict] for N>1)."""
    if expected_count == 1 and isinstance(payload, dict):
        items: list[object] = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError(
            f"Unexpected Open-Meteo batch payload type {type(payload).__name__} "
            f"for {expected_count} locations"
        )
    if len(items) != expected_count:
        raise ValueError(
            f"Open-Meteo batch returned {len(items)} locations, expected {expected_count}"
        )
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Open-Meteo batch item[{idx}] is not a JSON object")
        hourly = item.get("hourly")
        if not isinstance(hourly, dict):
            raise ValueError(f"Open-Meteo batch item[{idx}] missing 'hourly' object")
        normalized.append(item)
    return normalized


def _build_weather_df_from_hourly(hourly: dict[str, Any], province: str) -> pd.DataFrame:
    missing = [k for k in ("time", *OPEN_METEO_WEATHER_HOURLY_VARS) if k not in hourly]
    if missing:
        raise ValueError(f"Open-Meteo weather payload for {province} missing keys: {missing}")
    df = pd.DataFrame({k: hourly[k] for k in ("time", *OPEN_METEO_WEATHER_HOURLY_VARS)})
    df.rename(columns={"time": "Datetime"}, inplace=True)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["Province"] = province
    return df


def _build_pm25_df_from_hourly(hourly: dict[str, Any], province: str) -> pd.DataFrame:
    missing = [k for k in ("time", "pm2_5") if k not in hourly]
    if missing:
        raise ValueError(f"Open-Meteo air-quality payload for {province} missing keys: {missing}")
    df = pd.DataFrame({"Datetime": hourly["time"], "PM25": hourly["pm2_5"]})
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["Province"] = province
    return df


def fetch_open_meteo(
    province: str,
    lat: float,
    lon: float,
    *,
    timeout: int = OPEN_METEO_SINGLE_TIMEOUT,
    retries: int = OPEN_METEO_SINGLE_RETRIES,
    backoff: float = OPEN_METEO_SINGLE_BACKOFF,
) -> pd.DataFrame:
    """ดึงข้อมูลรายชั่วโมงย้อนหลัง 10 วัน + ล่วงหน้า 8 วัน (ครอบคลุม horizon_h = 168 ครบถ้วน)"""

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(OPEN_METEO_WEATHER_HOURLY_VARS),
        "past_days": 10,
        "forecast_days": 8,
        "timezone": "Asia/Bangkok",
    }

    r = _get_with_retry(
        OPEN_METEO_FORECAST_URL,
        params=params,
        timeout=timeout,
        retries=retries,
        backoff=backoff,
    )
    data = r.json()["hourly"]
    return _build_weather_df_from_hourly(data, province)


def fetch_pm25_open_meteo(
    province: str,
    lat: float,
    lon: float,
    *,
    timeout: int = OPEN_METEO_SINGLE_TIMEOUT,
    retries: int = OPEN_METEO_SINGLE_RETRIES,
    backoff: float = OPEN_METEO_SINGLE_BACKOFF,
) -> pd.DataFrame:
    """ดึง PM2.5 จาก air quality endpoint (ย้อนหลัง 10 วัน + ล่วงหน้า 7 วัน — คงที่ตามข้อจำกัด AQ API)"""

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm2_5",
        "past_days": 10,
        "forecast_days": 7,
        "timezone": "Asia/Bangkok",
    }

    r = _get_with_retry(
        OPEN_METEO_AQ_URL,
        params=params,
        timeout=timeout,
        retries=retries,
        backoff=backoff,
    )
    data = r.json()["hourly"]
    return _build_pm25_df_from_hourly(data, province)


def fetch_open_meteo_batch(
    cities: dict[str, dict[str, float]] | None = None,
    *,
    timeout: int = OPEN_METEO_BATCH_TIMEOUT,
    retries: int = OPEN_METEO_BATCH_RETRIES,
    backoff: float = OPEN_METEO_BATCH_BACKOFF,
) -> dict[str, pd.DataFrame]:
    """Fetch hourly weather (past 10d + forecast 8d) for all cities in a single batch HTTP call."""
    resolved = cities if cities is not None else NORTHERN_CITIES
    provinces = list(resolved.keys())
    if not provinces:
        return {}
    params = {
        "latitude": ",".join(str(resolved[p]["lat"]) for p in provinces),
        "longitude": ",".join(str(resolved[p]["lon"]) for p in provinces),
        "hourly": ",".join(OPEN_METEO_WEATHER_HOURLY_VARS),
        "past_days": 10,
        "forecast_days": 8,
        "timezone": "Asia/Bangkok",
    }
    r = _get_with_retry(
        OPEN_METEO_FORECAST_URL,
        params=params,
        timeout=timeout,
        retries=retries,
        backoff=backoff,
    )
    items = _normalize_open_meteo_batch_payload(r.json(), expected_count=len(provinces))
    return {
        prov: _build_weather_df_from_hourly(item["hourly"], prov)
        for prov, item in zip(provinces, items)
    }


def fetch_pm25_open_meteo_batch(
    cities: dict[str, dict[str, float]] | None = None,
    *,
    timeout: int = OPEN_METEO_BATCH_TIMEOUT,
    retries: int = OPEN_METEO_BATCH_RETRIES,
    backoff: float = OPEN_METEO_BATCH_BACKOFF,
) -> dict[str, pd.DataFrame]:
    """Fetch hourly PM2.5 (past 10d + forecast 7d) for all cities in a single batch HTTP call."""
    resolved = cities if cities is not None else NORTHERN_CITIES
    provinces = list(resolved.keys())
    if not provinces:
        return {}
    params = {
        "latitude": ",".join(str(resolved[p]["lat"]) for p in provinces),
        "longitude": ",".join(str(resolved[p]["lon"]) for p in provinces),
        "hourly": "pm2_5",
        "past_days": 10,
        "forecast_days": 7,
        "timezone": "Asia/Bangkok",
    }
    r = _get_with_retry(
        OPEN_METEO_AQ_URL,
        params=params,
        timeout=timeout,
        retries=retries,
        backoff=backoff,
    )
    items = _normalize_open_meteo_batch_payload(r.json(), expected_count=len(provinces))
    return {
        prov: _build_pm25_df_from_hourly(item["hourly"], prov)
        for prov, item in zip(provinces, items)
    }


def _fetch_endpoint_all_provinces(
    label: str,
    cities: dict[str, dict[str, float]],
    batch_fn: Callable[[dict[str, dict[str, float]]], dict[str, pd.DataFrame]],
    single_fn: Callable[..., pd.DataFrame],
    *,
    use_batch: bool = True,
) -> dict[str, pd.DataFrame]:
    """Fetch one Open-Meteo endpoint with batch-first, per-province fallback, and cooldown retry."""
    if use_batch:
        t_batch = time.monotonic()
        try:
            batch_result = batch_fn(cities)
            if set(batch_result.keys()) == set(cities.keys()):
                print(
                    f"  [batch] {label}: {len(batch_result)}/{len(cities)} provinces "
                    f"in {time.monotonic() - t_batch:.1f}s"
                )
                return batch_result
            missing = [p for p in cities if p not in batch_result]
            print(
                f"  [batch] {label}: incomplete ({len(batch_result)}/{len(cities)}, "
                f"missing={', '.join(missing)}); falling back to per-province"
            )
        except Exception as exc:
            print(
                f"  [batch] {label} failed ({_redact_secret(str(exc))}); "
                "falling back to per-province"
            )

    results: dict[str, pd.DataFrame] = {}
    failed_pass1: list[str] = []
    provinces = list(cities.keys())
    for idx, province in enumerate(provinces):
        coords = cities[province]
        print(f"  Fetching {label}: {province}...")
        try:
            results[province] = single_fn(province, **coords)
        except Exception as exc:
            print(f"  ERROR {label} {province} (pass 1): {_redact_secret(str(exc))}")
            failed_pass1.append(province)
        if idx < len(provinces) - 1:
            time.sleep(OPEN_METEO_PROVINCE_SLEEP)

    if failed_pass1:
        print(
            f"  [retry pass 2] {label}: waiting {OPEN_METEO_RETRY_COOLDOWN:.0f}s "
            f"before retrying {', '.join(failed_pass1)}..."
        )
        time.sleep(OPEN_METEO_RETRY_COOLDOWN)
        for idx, province in enumerate(failed_pass1):
            coords = cities[province]
            print(f"  Retrying {label}: {province}...")
            try:
                results[province] = single_fn(province, **coords)
                print(f"  [recovered] {label}: {province}")
            except Exception as exc:
                print(f"  ERROR {label} {province} (pass 2): {_redact_secret(str(exc))}")
            if idx < len(failed_pass1) - 1:
                time.sleep(OPEN_METEO_PROVINCE_SLEEP)

    return results


def fetch_all_meteo(allow_partial: bool = False, *, use_batch: bool = True) -> pd.DataFrame:
    """รวบรวมข้อมูลทุกจังหวัด (Batch-first แยก endpoint + fallback รายจังหวัด + cooldown retry pass 2)"""
    t0 = time.monotonic()
    weather_by_prov = _fetch_endpoint_all_provinces(
        "weather",
        NORTHERN_CITIES,
        fetch_open_meteo_batch,
        fetch_open_meteo,
        use_batch=use_batch,
    )
    pm25_by_prov = _fetch_endpoint_all_provinces(
        "air-quality",
        NORTHERN_CITIES,
        fetch_pm25_open_meteo_batch,
        fetch_pm25_open_meteo,
        use_batch=use_batch,
    )

    meteo_frames = []
    failed = []
    for province in NORTHERN_CITIES:
        meteo = weather_by_prov.get(province)
        pm25 = pm25_by_prov.get(province)
        if meteo is None or pm25 is None:
            failed.append(province)
            continue
        combined = meteo.merge(
            pm25[["Datetime", "PM25", "Province"]],
            on=["Datetime", "Province"],
            how="left",
        )
        meteo_frames.append(combined)

    print(f"  Open-Meteo completed in {time.monotonic() - t0:.1f}s")

    if not meteo_frames:
        raise RuntimeError(
            f"fetch_all_meteo: ทุกจังหวัดล้มเหลว ({', '.join(failed)}). "
            "ตรวจสอบ network / API endpoint แล้วลองใหม่"
        )
    if failed:
        msg = f"fetch_all_meteo: ข้อมูลไม่ครบ — ขาดจังหวัด: {', '.join(failed)}"
        if not allow_partial:
            raise RuntimeError(msg)
        print(f"  WARNING: {msg}")

    return pd.concat(meteo_frames, ignore_index=True)


# ══════════════════════════════════════════════════════════════
# 2. NASA FIRMS — ดึง Fire Hotspot วันล่าสุด
# ══════════════════════════════════════════════════════════════
def fetch_firms(
    days_back: int = 3,
    api_key: str | None = None,
    *,
    source: str | None = None,
    timeout: int = 30,
    retries: int = 2,
    backoff: float = 2.0,
) -> pd.DataFrame:
    """
    ดึง VIIRS hotspot ย้อนหลัง N วัน (ค่าเริ่มต้น VIIRS_NOAA20_NRT หลัง Suomi NPP ยุติ 2 พ.ย. 2026)
    bounding box ครอบภูมิภาค GMS: 13-26N, 92-106E
    """
    resolved_key = api_key if api_key is not None else FIRMS_API_KEY
    key = resolved_key.strip() if isinstance(resolved_key, str) else ""
    if not key:
        raise ValueError("MAP_KEY env var is missing or empty")

    resolved_source = (
        (source if source is not None else os.getenv("FIRMS_SOURCE", "")).strip()
        or DEFAULT_FIRMS_SOURCE
    )

    # FIRMS API: CSV format, ระบุ source, bbox และจำนวนวัน
    url = (
        f"https://firms.modaps.eosdis.nasa.gov/api/area/csv"
        f"/{key}/{resolved_source}"
        f"/92.0,13.0,106.0,26.0"  # GMS bbox: west,south,east,north
        f"/{days_back}"           # ย้อนหลังกี่วัน
    )

    r = _get_with_retry(url, timeout=timeout, retries=retries, backoff=backoff)
    body = (r.text or "").strip()
    if not body:
        raise ValueError("FIRMS returned an empty response body")

    first_line = body.splitlines()[0].strip()
    lower_first = first_line.lower()
    if (
        "," not in first_line
        or "invalid map_key" in lower_first
        or lower_first.startswith("invalid")
        or lower_first.startswith("error")
        or "<html" in lower_first
        or "exceeded" in lower_first
    ):
        raise ValueError(
            f"FIRMS API returned error payload: {_redact_secret(first_line[:200], key)}"
        )

    df = pd.read_csv(StringIO(body))
    missing_cols = FIRMS_REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"FIRMS response missing required columns: {sorted(missing_cols)}"
        )

    df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
    df = df.dropna(subset=["acq_date"]).copy()

    # clean เหมือนขั้นตอนก่อนหน้า
    mask = df["confidence"] != "l"
    if "type" in df.columns:
        mask = mask & (df["type"] == 0)
    elif resolved_source.upper().endswith("_NRT"):
        print(
            f"  Info: 'type' column omitted by FIRMS NRT feed ({resolved_source}); "
            "confidence filter applied"
        )
    else:
        print("  WARNING: 'type' column missing from FIRMS response, skipping type filter")
    df = df[mask].copy()

    print(f"  FIRMS ({resolved_source}): {len(df)} hotspots (last {days_back} days)")
    return df


def _is_non_retryable_key_error(exc: Exception) -> bool:
    """Return True when the error indicates a missing/invalid MAP_KEY (no point trying fallback)."""
    return "map_key" in str(exc).lower()


def fetch_firms_with_fallback(
    days_back: int = 5,
    api_key: str | None = None,
    *,
    primary_source: str | None = None,
    fallback_source: str | None = FALLBACK_FIRMS_SOURCE,
    timeout: int = 30,
    retries: int = 2,
    backoff: float = 2.0,
) -> tuple[pd.DataFrame | None, dict]:
    """Fetch FIRMS hotspots from primary source with automatic single-satellite failover."""
    primary = (
        (primary_source if primary_source is not None else os.getenv("FIRMS_SOURCE", "")).strip()
        or DEFAULT_FIRMS_SOURCE
    )
    fallback = (fallback_source or "").strip()

    try:
        df = fetch_firms(
            days_back=days_back,
            api_key=api_key,
            source=primary,
            timeout=timeout,
            retries=retries,
            backoff=backoff,
        )
        return df, {
            "schema_version": 1,
            "status": "ok",
            "source": primary,
            "primary_source": primary,
            "fallback_used": False,
            "rows": int(len(df)),
            "error": None,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as primary_exc:
        primary_err = _redact_secret(str(primary_exc), api_key)
        if _is_non_retryable_key_error(primary_exc) or not fallback or fallback == primary:
            print(f"::warning title=NASA FIRMS Unavailable::FIRMS fetch failed on {primary}: {primary_err}")
            return None, {
                "schema_version": 1,
                "status": "error",
                "source": None,
                "primary_source": primary,
                "fallback_used": False,
                "rows": 0,
                "error": f"{primary}: {primary_err}",
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }

        print(
            f"::warning title=NASA FIRMS Failover::Primary {primary} failed ({primary_err}); "
            f"trying fallback {fallback}"
        )
        try:
            df = fetch_firms(
                days_back=days_back,
                api_key=api_key,
                source=fallback,
                timeout=timeout,
                retries=retries,
                backoff=backoff,
            )
            return df, {
                "schema_version": 1,
                "status": "fallback_ok",
                "source": fallback,
                "primary_source": primary,
                "fallback_used": True,
                "rows": int(len(df)),
                "error": f"primary {primary} failed: {primary_err}",
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as fb_exc:
            fb_err = _redact_secret(str(fb_exc), api_key)
            print(
                f"::warning title=NASA FIRMS Unavailable::Both {primary} and {fallback} failed: {fb_err}"
            )
            return None, {
                "schema_version": 1,
                "status": "error",
                "source": None,
                "primary_source": primary,
                "fallback_used": True,
                "rows": 0,
                "error": f"{primary}: {primary_err} | {fallback}: {fb_err}",
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }


def _drop_incomplete_today_zeros(
    hotspot_daily: pd.DataFrame,
    ref_now: pd.Timestamp,
) -> pd.DataFrame:
    """Drop an all-zero today row before 15:00 ICT (prior to VIIRS afternoon overpass)."""
    if hotspot_daily.empty or ref_now.hour >= 15:
        return hotspot_daily
    today_date = ref_now.normalize()
    today_mask = hotspot_daily["date"] == today_date
    if today_mask.any():
        today_counts = pd.to_numeric(
            hotspot_daily.loc[today_mask, "hotspot_count"], errors="coerce"
        ).fillna(0.0)
        if (today_counts <= 0.0).all():
            print(
                f"  Skipping incomplete all-zero FIRMS row for {today_date.date()} "
                f"before 15:00 ICT (ref_now={ref_now.strftime('%H:%M')})"
            )
            return hotspot_daily.loc[~today_mask].reset_index(drop=True)
    return hotspot_daily


def _resolve_ref_now_th(now_th: pd.Timestamp | datetime | None) -> pd.Timestamp:
    if now_th is None:
        return pd.Timestamp.now(tz=TIMEZONE).tz_localize(None)
    ts = pd.Timestamp(now_th)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(TIMEZONE).tz_localize(None)
    return ts


def aggregate_firms_daily(
    df: pd.DataFrame,
    *,
    now_th: pd.Timestamp | datetime | None = None,
    drop_incomplete_today_zeros: bool = False,
) -> pd.DataFrame:
    """
    Spatial join lat/lon → จังหวัด แล้ว aggregate เป็น daily × Province
    คืนค่า DataFrame ที่มีคอลัมน์: date, Province, hotspot_count, frp_sum, frp_mean
    """
    empty_cols = ["date", "Province", "hotspot_count", "frp_sum", "frp_mean"]
    ref_now = _resolve_ref_now_th(now_th)
    if drop_incomplete_today_zeros and ref_now.hour < 15 and df.empty:
        print(
            f"  Skipping incomplete all-zero FIRMS row for {ref_now.date()} "
            f"before 15:00 ICT (empty raw FIRMS)"
        )
        return pd.DataFrame(columns=empty_cols)

    # โหลด GeoJSON ภาคเหนือ 8 จังหวัด (filtered & EPSG:4326)
    north = gpd.read_file(GEO_PATH)
    if north.crs is None or north.crs.to_string() != "EPSG:4326":
        north = north.to_crs("EPSG:4326")

    # กำหนดช่วงวันที่จาก df หรือ fallback เป็นวันปัจจุบันใน Asia/Bangkok เพื่อป้องกัน NaT ใน date_range
    if not df.empty and "acq_date" in df.columns:
        acq_dates = pd.to_datetime(df["acq_date"], errors="coerce").dropna().dt.normalize()
    else:
        acq_dates = pd.Series(dtype="datetime64[ns]")

    if not acq_dates.empty:
        all_dates = pd.date_range(
            start=acq_dates.min(),
            end=acq_dates.max(),
            freq="D",
        )
    else:
        all_dates = pd.DatetimeIndex([ref_now.normalize()])

    full_grid = pd.MultiIndex.from_product(
        [all_dates, TARGET_PROVINCES],
        names=["date", "Province"],
    ).to_frame(index=False)

    if df.empty:
        print("  Points outside all provinces: 0 (0.0%)")
        print("  Points matched to province: 0")
        hotspot_daily = full_grid.copy()
        hotspot_daily[["hotspot_count", "frp_sum", "frp_mean"]] = 0.0
        if drop_incomplete_today_zeros:
            hotspot_daily = _drop_incomplete_today_zeros(hotspot_daily, ref_now)
        print(f"  FIRMS daily shape: {hotspot_daily.shape}")
        return hotspot_daily

    valid_df = df.dropna(subset=["latitude", "longitude"]).copy()
    if valid_df.empty:
        print(f"  Points outside all provinces: {len(df):,} (100.0%)")
        print("  Points matched to province: 0")
        hotspot_daily = full_grid.copy()
        hotspot_daily[["hotspot_count", "frp_sum", "frp_mean"]] = 0.0
        if drop_incomplete_today_zeros:
            hotspot_daily = _drop_incomplete_today_zeros(hotspot_daily, ref_now)
        print(f"  FIRMS daily shape: {hotspot_daily.shape}")
        return hotspot_daily

    # แปลง FIRMS เป็น GeoDataFrame
    geometry = [Point(xy) for xy in zip(valid_df["longitude"], valid_df["latitude"])]
    firms_geo = gpd.GeoDataFrame(valid_df, geometry=geometry, crs="EPSG:4326")

    # Point-in-polygon join
    joined = gpd.sjoin(
        firms_geo,
        north[["Province", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined[~joined.index.duplicated(keep="first")]

    outside = int(joined["Province"].isna().sum())
    pct_outside = (outside / len(joined) * 100) if len(joined) > 0 else 0.0
    print(f"  Points outside all provinces: {outside:,} ({pct_outside:.1f}%)")

    joined = joined.dropna(subset=["Province"]).copy()
    print(f"  Points matched to province: {len(joined):,}")

    if joined.empty:
        hotspot_daily = full_grid.copy()
        hotspot_daily[["hotspot_count", "frp_sum", "frp_mean"]] = 0.0
        if drop_incomplete_today_zeros:
            hotspot_daily = _drop_incomplete_today_zeros(hotspot_daily, ref_now)
        print(f"  FIRMS daily shape: {hotspot_daily.shape}")
        return hotspot_daily

    # Aggregate รายวัน × จังหวัด
    joined["acq_date"] = pd.to_datetime(joined["acq_date"], errors="coerce").dt.normalize()
    joined = joined.dropna(subset=["acq_date"])
    if joined.empty:
        hotspot_daily = full_grid.copy()
        hotspot_daily[["hotspot_count", "frp_sum", "frp_mean"]] = 0.0
        if drop_incomplete_today_zeros:
            hotspot_daily = _drop_incomplete_today_zeros(hotspot_daily, ref_now)
        print(f"  FIRMS daily shape: {hotspot_daily.shape}")
        return hotspot_daily

    hotspot_daily = (
        joined
        .groupby(["acq_date", "Province"])
        .agg(
            hotspot_count=("frp", "count"),
            frp_sum=("frp", "sum"),
            frp_mean=("frp", "mean"),
        )
        .reset_index()
        .rename(columns={"acq_date": "date"})
    )

    hotspot_daily = full_grid.merge(hotspot_daily, on=["date", "Province"], how="left")
    hotspot_daily[["hotspot_count", "frp_sum", "frp_mean"]] = (
        hotspot_daily[["hotspot_count", "frp_sum", "frp_mean"]].fillna(0.0)
    )
    if drop_incomplete_today_zeros:
        hotspot_daily = _drop_incomplete_today_zeros(hotspot_daily, ref_now)

    print(f"  FIRMS daily shape: {hotspot_daily.shape}")
    return hotspot_daily


# ══════════════════════════════════════════════════════════════
# 3. Composite-key Upsert to master CSV (atomic write)
# ══════════════════════════════════════════════════════════════
def append_to_master(
    new_df: pd.DataFrame,
    path: Path,
    date_col: str,
    key_cols: list[str] | None = None,
) -> None:
    """
    Upsert incoming rows into master CSV using composite keys (keep="last").
    - Ensures Day D FIRMS rows updated on Day D+1 replace early 0-hotspot rows.
    - Ensures realized Open-Meteo actuals overwrite older forecast rows on re-runs.
    """
    if new_df is None or new_df.empty:
        print(f"  {path.name}: ไม่มีข้อมูลใหม่ ข้ามไป")
        return

    dedup_cols = list(key_cols) if key_cols is not None else [date_col, "Province"]
    incoming = new_df.copy()
    incoming[date_col] = pd.to_datetime(incoming[date_col], errors="coerce")
    if getattr(incoming[date_col].dt, "tz", None) is not None:
        incoming[date_col] = incoming[date_col].dt.tz_convert(BANGKOK_TZ).dt.tz_localize(None)
    incoming = incoming.dropna(subset=[date_col]).copy()
    if incoming.empty:
        print(f"  {path.name}: ไม่มีแถวที่เวลาถูกต้อง ข้ามไป")
        return

    if path.exists() and path.stat().st_size > 0:
        master = pd.read_csv(path, parse_dates=[date_col])
        master[date_col] = pd.to_datetime(master[date_col], errors="coerce")
        if getattr(master[date_col].dt, "tz", None) is not None:
            master[date_col] = master[date_col].dt.tz_convert(BANGKOK_TZ).dt.tz_localize(None)
        combined = pd.concat([master, incoming], ignore_index=True)
        combined = combined.drop_duplicates(subset=dedup_cols, keep="last")
    else:
        combined = incoming.drop_duplicates(subset=dedup_cols, keep="last")

    sort_cols = [c for c in dedup_cols if c in combined.columns]
    if sort_cols:
        combined = combined.sort_values(sort_cols).reset_index(drop=True)
    else:
        combined = combined.reset_index(drop=True)

    _atomic_write_csv(combined, path)
    print(f"  Saved -> {path.name} ({len(combined)} rows total)")


# ══════════════════════════════════════════════════════════════
# 4. Main
# ══════════════════════════════════════════════════════════════
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch daily Open-Meteo and NASA FIRMS data.")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow partial province ingestion instead of failing if one province errors.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    t_start = time.monotonic()
    print(f"[{datetime.now(BANGKOK_TZ).strftime('%Y-%m-%d %H:%M')} ICT] Starting daily fetch...")

    # Open Meteo
    print("\nOpen Meteo + PM2.5:")
    t_meteo = time.monotonic()
    meteo_df = fetch_all_meteo(allow_partial=args.allow_partial)
    append_to_master(
        meteo_df,
        RAW_DATA_DIR / "openmeteo_all_provinces.csv",
        date_col="Datetime",
        key_cols=["Datetime", "Province"],
    )
    print(f"  Meteo section total: {time.monotonic() - t_meteo:.1f}s")

    # FIRMS — ดึง 5 วัน (max ที่ FIRMS API รองรับ: 1-5) พร้อม failover ไป NOAA-21
    print("\nNASA FIRMS:")
    t_firms = time.monotonic()
    hotspot_path = PROCESSED_DATA_DIR / "firms_recent_hotspots.csv"
    firms_status_path = PROCESSED_DATA_DIR / FIRMS_STATUS_FILENAME
    firms_raw, firms_status = fetch_firms_with_fallback(days_back=5)
    _atomic_write_json(firms_status, firms_status_path)
    print(f"  Saved -> {firms_status_path.name} (status={firms_status['status']})")

    if firms_raw is not None:
        # บันทึก raw hotspots สำหรับแผนที่ใน Streamlit (overwrite ทุกวันแบบ atomic)
        _atomic_write_csv(firms_raw, hotspot_path)
        print(f"  Saved -> firms_recent_hotspots.csv  ({len(firms_raw):,} rows)")

        # aggregate สำหรับ predict.py ใช้ต่อ
        firms_df = aggregate_firms_daily(
            firms_raw,
            now_th=datetime.now(BANGKOK_TZ),
            drop_incomplete_today_zeros=True,
        )
        if not firms_df.empty:
            append_to_master(
                firms_df,
                PROCESSED_DATA_DIR / "firms_daily_by_province.csv",
                date_col="date",
                key_cols=["date", "Province"],
            )
        else:
            print("  Skipping firms_daily_by_province.csv update (no complete daily rows).")
    else:
        print(f"  WARNING: FIRMS fetch ล้มเหลว ({firms_status['error']})")
        print("  ข้ามขั้นตอน FIRMS — เขียนไฟล์ hotspot ว่างแทนเพื่อไม่ให้ข้อมูลเก่าค้าง")
        empty_hotspots = pd.DataFrame(columns=FIRMS_RECENT_COLUMNS)
        _atomic_write_csv(empty_hotspots, hotspot_path)
    print(f"  FIRMS section total: {time.monotonic() - t_firms:.1f}s")

    # Thai Ground-Truth Cross-Check (Air4Thai PCD + GISTDA PM2.5 — non-blocking soft-fail)
    print("\nThai Ground-Truth Cross-Check (Air4Thai + GISTDA):")
    t_thai = time.monotonic()
    try:
        try:
            from app.thai_obs import fetch_and_save_thai_observations
        except ImportError:  # pragma: no cover
            from thai_obs import fetch_and_save_thai_observations

        fetch_and_save_thai_observations(
            processed_dir=PROCESSED_DATA_DIR,
            geo_path=GEO_PATH,
            now_th=datetime.now(BANGKOK_TZ),
        )
    except Exception as exc:
        print(
            f"::warning title=Thai Ground-Truth Cross-Check Error::"
            f"Unexpected error during Thai observations fetch: {type(exc).__name__}: {exc}"
        )
    print(f"  Thai cross-check total: {time.monotonic() - t_thai:.1f}s")

    print(f"\nDone in {time.monotonic() - t_start:.1f}s.")
