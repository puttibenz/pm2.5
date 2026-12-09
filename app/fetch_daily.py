"""Daily Open-Meteo and NASA FIRMS VIIRS ingestion for all 8 northern Thai provinces (scheduled 23:23 UTC / 06:23 ICT)."""

import os
import sys
import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
import time
import geopandas as gpd
from shapely.geometry import Point

load_dotenv()  # โหลดตัวแปรสภาพแวดล้อมจาก .env


def _get_with_retry(
    url: str,
    params: dict = None,
    timeout: int = 120,
    retries: int = 5,
    backoff: float = 5.0,
) -> requests.Response:
    """GET request with retry on timeout / connection errors (exponential backoff)."""
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt == retries:
                raise
            wait = backoff * (2 ** (attempt - 1))  # 5, 10, 20, 40 …
            print(f"    Attempt {attempt} failed ({exc}), retrying in {wait:.0f}s...")
            time.sleep(wait)

# ── config ────────────────────────────────────────────────────
APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.config import (
        PROVINCE_COORDS as NORTHERN_CITIES,
        PROVINCES as TARGET_PROVINCES,
        TIMEZONE,
    )
except ImportError:  # pragma: no cover
    from config import (
        PROVINCE_COORDS as NORTHERN_CITIES,
        PROVINCES as TARGET_PROVINCES,
        TIMEZONE,
    )

FIRMS_API_KEY = os.getenv("MAP_KEY")

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

GEO_PATH = REPO_ROOT / "data" / "geo" / "northern_8_provinces.geojson"
BANGKOK_TZ = ZoneInfo(TIMEZONE)

TODAY = datetime.now(BANGKOK_TZ).date()
YESTERDAY = TODAY - timedelta(days=1)

# ══════════════════════════════════════════════════════════════
# 1. Open Meteo — ดึงข้อมูลอุตุนิยมวิทยา + PM2.5 ย้อนหลัง 3 วัน
# ══════════════════════════════════════════════════════════════
def fetch_open_meteo(province: str, lat: float, lon: float) -> pd.DataFrame:
    """ดึงข้อมูลรายชั่วโมงย้อนหลัง 10 วัน + ล่วงหน้า 7 วัน (forecast)"""

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "surface_pressure",
            "wind_speed_10m",
            "wind_direction_10m",
        ]),
        "past_days": 10,
        "forecast_days": 7,
        "timezone": "Asia/Bangkok",
    }

    r = _get_with_retry(url, params=params)
    data = r.json()["hourly"]

    df = pd.DataFrame(data)
    df.rename(columns={"time": "Datetime"}, inplace=True)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["Province"] = province
    return df


def fetch_pm25_open_meteo(province: str, lat: float, lon: float) -> pd.DataFrame:
    """ดึง PM2.5 จาก air quality endpoint (ย้อนหลัง 10 วัน + ล่วงหน้า 7 วัน)"""

    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm2_5",
        "past_days": 10,
        "forecast_days": 7,
        "timezone": "Asia/Bangkok",
    }

    r = _get_with_retry(url, params=params)
    data = r.json()["hourly"]

    df = pd.DataFrame({"Datetime": data["time"], "PM25": data["pm2_5"]})
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["Province"] = province
    return df


def fetch_all_meteo() -> pd.DataFrame:
    """รวบรวมข้อมูลทุกจังหวัด"""
    meteo_frames = []
    failed = []

    for province, coords in NORTHERN_CITIES.items():
        print(f"  Fetching meteo: {province}...")
        try:
            meteo = fetch_open_meteo(province, **coords)
            pm25 = fetch_pm25_open_meteo(province, **coords)
            combined = meteo.merge(pm25[["Datetime", "PM25", "Province"]],
                                   on=["Datetime", "Province"], how="left")
            meteo_frames.append(combined)
            time.sleep(0.5)  # rate limit
        except Exception as e:
            print(f"  ERROR {province}: {e}")
            failed.append(province)

    if not meteo_frames:
        raise RuntimeError(
            f"fetch_all_meteo: ทุกจังหวัดล้มเหลว ({', '.join(failed)}). "
            "ตรวจสอบ network / API endpoint แล้วลองใหม่"
        )
    if failed:
        print(f"  WARNING: ข้อมูลไม่ครบ — ขาดจังหวัด: {', '.join(failed)}")

    return pd.concat(meteo_frames, ignore_index=True)


# ══════════════════════════════════════════════════════════════
# 2. NASA FIRMS — ดึง Fire Hotspot วันล่าสุด
# ══════════════════════════════════════════════════════════════
def fetch_firms(days_back: int = 3) -> pd.DataFrame:
    """
    ดึง VIIRS hotspot ย้อนหลัง N วัน
    bounding box ครอบภาคเหนือไทย: 17-21N, 97-102E
    """
    # FIRMS API: CSV format, ระบุ bbox และจำนวนวัน
    url = (
        f"https://firms.modaps.eosdis.nasa.gov/api/area/csv"
        f"/{FIRMS_API_KEY}/VIIRS_SNPP_NRT"
        f"/92.0,13.0,106.0,26.0"  # GMS bbox: west,south,east,north
        f"/{days_back}"           # ย้อนหลังกี่วัน
    )

    r = _get_with_retry(url, timeout=60)

    from io import StringIO
    df = pd.read_csv(StringIO(r.text))
    df["acq_date"] = pd.to_datetime(df["acq_date"])

    # clean เหมือนขั้นตอนก่อนหน้า
    mask = df["confidence"] != "l"
    if "type" in df.columns:
        mask = mask & (df["type"] == 0)
    else:
        print("  WARNING: 'type' column missing from FIRMS response, skipping type filter")
    df = df[mask].copy()

    print(f"  FIRMS: {len(df)} hotspots (last {days_back} days)")
    return df


def aggregate_firms_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Spatial join lat/lon → จังหวัด แล้ว aggregate เป็น daily × Province
    คืนค่า DataFrame ที่มีคอลัมน์: date, Province, hotspot_count, frp_sum, frp_mean
    """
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
        all_dates = pd.DatetimeIndex(
            [pd.Timestamp.now(tz=TIMEZONE).tz_localize(None).normalize()]
        )

    full_grid = pd.MultiIndex.from_product(
        [all_dates, TARGET_PROVINCES],
        names=["date", "Province"],
    ).to_frame(index=False)

    if df.empty:
        print("  Points outside all provinces: 0 (0.0%)")
        print("  Points matched to province: 0")
        hotspot_daily = full_grid.copy()
        hotspot_daily[["hotspot_count", "frp_sum", "frp_mean"]] = 0.0
        print(f"  FIRMS daily shape: {hotspot_daily.shape}")
        return hotspot_daily

    valid_df = df.dropna(subset=["latitude", "longitude"]).copy()
    if valid_df.empty:
        print(f"  Points outside all provinces: {len(df):,} (100.0%)")
        print("  Points matched to province: 0")
        hotspot_daily = full_grid.copy()
        hotspot_daily[["hotspot_count", "frp_sum", "frp_mean"]] = 0.0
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
        print(f"  FIRMS daily shape: {hotspot_daily.shape}")
        return hotspot_daily

    # Aggregate รายวัน × จังหวัด
    joined["acq_date"] = pd.to_datetime(joined["acq_date"], errors="coerce").dt.normalize()
    joined = joined.dropna(subset=["acq_date"])
    if joined.empty:
        hotspot_daily = full_grid.copy()
        hotspot_daily[["hotspot_count", "frp_sum", "frp_mean"]] = 0.0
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

    print(f"  FIRMS daily shape: {hotspot_daily.shape}")
    return hotspot_daily


# ══════════════════════════════════════════════════════════════
# 3. Append to master CSV (ไม่ overwrite ข้อมูลเก่า)
# ══════════════════════════════════════════════════════════════
def append_to_master(new_df: pd.DataFrame, path: Path, date_col: str):
    """
    ต่อท้ายข้อมูลใหม่เข้าไฟล์ master
    ถ้ามีวันนั้นอยู่แล้ว → ข้าม (idempotent)
    """
    if path.exists():
        master = pd.read_csv(path, parse_dates=[date_col])
        existing_dates = set(master[date_col].dt.date)
        new_dates = set(pd.to_datetime(new_df[date_col]).dt.date)
        truly_new = new_df[
            pd.to_datetime(new_df[date_col]).dt.date.apply(
                lambda d: d not in existing_dates
            )
        ]
        if truly_new.empty:
            print(f"  {path.name}: ไม่มีข้อมูลใหม่ ข้ามไป")
            return
        combined = pd.concat([master, truly_new], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(path, index=False)
    print(f"  Saved -> {path.name} ({len(combined)} rows total)")


# ══════════════════════════════════════════════════════════════
# 4. Main
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"[{datetime.now(BANGKOK_TZ).strftime('%Y-%m-%d %H:%M')} ICT] Starting daily fetch...")

    # Open Meteo
    print("\nOpen Meteo + PM2.5:")
    meteo_df = fetch_all_meteo()
    append_to_master(
        meteo_df,
        RAW_DATA_DIR / "openmeteo_all_provinces.csv",
        date_col="Datetime"
    )

    # FIRMS — ดึง 5 วัน (max ที่ FIRMS API รองรับ: 1-5) เพื่อให้แผนที่ใน dashboard มีข้อมูล
    print("\nNASA FIRMS:")
    try:
        firms_raw = fetch_firms(days_back=5)

        # บันทึก raw hotspots สำหรับแผนที่ใน Streamlit (overwrite ทุกวัน)
        hotspot_path = PROCESSED_DATA_DIR / "firms_recent_hotspots.csv"
        firms_raw.to_csv(hotspot_path, index=False)
        print(f"  Saved -> firms_recent_hotspots.csv  ({len(firms_raw):,} rows)")

        # aggregate สำหรับ predict.py ใช้ต่อ
        firms_df = aggregate_firms_daily(firms_raw)
        append_to_master(
            firms_df,
            PROCESSED_DATA_DIR / "firms_daily_by_province.csv",
            date_col="date"
        )
    except Exception as e:
        print(f"  WARNING: FIRMS fetch ล้มเหลว ({e})")
        print("  ข้ามขั้นตอน FIRMS — predict.py จะใช้ hotspot=0 แทน")
        # สร้าง empty file เพื่อให้ dashboard ไม่ crash
        hotspot_path = PROCESSED_DATA_DIR / "firms_recent_hotspots.csv"
        if not hotspot_path.exists():
            pd.DataFrame(columns=["acq_date", "latitude", "longitude", "frp",
                                   "confidence", "type"]).to_csv(hotspot_path, index=False)
            print("  Created empty firms_recent_hotspots.csv")

    print("\nDone.")
