"""Thai PCD (2023) 5-tier PM2.5 severity & hourly-equivalent Thai AQI mapper."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, TypedDict

HOURLY_AQI_DISCLAIMER_TH = (
    "หมายเหตุ: ค่า Thai AQI ที่แสดงเป็นดัชนีย่อยเทียบเท่ารายชั่วโมงจากค่า PM2.5 พยากรณ์ "
    "(ไม่ใช่ค่าเฉลี่ยย้อนหลัง 24 ชม. ของสถานีตรวจวัด)"
)


class ThaiAQIClassification(TypedDict):
    """Structured Thai PCD 2023 PM2.5 & Thai AQI sub-index classification."""

    pm25_ugm3: float | None
    thai_aqi: int | None
    level_th: str
    level_en: str
    color_name: str
    hex_color: str
    emoji: str
    advice_th: str


# Official Thailand PCD (2023) 5-tier PM2.5 breakpoints (µg/m³) & continuous AQI knots:
# (c_low_knot, c_high_knot, i_low_knot, i_high_knot, min_int_aqi,
#  level_th, level_en, color_name, hex_color, emoji, advice_th)
THAI_PCD_TIERS: tuple[
    tuple[float, float, float, float, int, str, str, str, str, str, str], ...
] = (
    (
        0.0,
        15.0,
        0.0,
        25.0,
        0,
        "ดีมาก",
        "Very Good",
        "blue",
        "#00B0F0",
        "🔵",
        "อากาศดีมาก เหมาะกับทุกกิจกรรมกลางแจ้ง",
    ),
    (
        15.0,
        25.0,
        25.0,
        50.0,
        26,
        "ดี",
        "Good",
        "green",
        "#92D050",
        "🟢",
        "อากาศดี ทำกิจกรรมกลางแจ้งได้ตามปกติ",
    ),
    (
        25.0,
        37.5,
        50.0,
        100.0,
        51,
        "ปานกลาง",
        "Moderate",
        "yellow",
        "#FFFF00",
        "🟡",
        "ทำกิจกรรมได้ปกติ กลุ่มเสี่ยงควรสังเกตอาการ",
    ),
    (
        37.5,
        75.0,
        100.0,
        200.0,
        101,
        "เริ่มมีผลกระทบต่อสุขภาพ",
        "Unhealthy for Sensitive Groups",
        "orange",
        "#FF9900",
        "🟠",
        "ลดกิจกรรมกลางแจ้งหนัก และสวมหน้ากากป้องกันฝุ่น",
    ),
    (
        75.0,
        float("inf"),
        200.0,
        float("inf"),
        201,
        "มีผลกระทบต่อสุขภาพ",
        "Unhealthy",
        "red",
        "#FF0000",
        "🔴",
        "งดกิจกรรมกลางแจ้ง สวมหน้ากาก N95 และอยู่ในห้องปิด",
    ),
)


def _missing_result() -> ThaiAQIClassification:
    """Return a safe fallback classification for missing or non-finite PM2.5 inputs."""
    return ThaiAQIClassification(
        pm25_ugm3=None,
        thai_aqi=None,
        level_th="ไม่มีข้อมูล",
        level_en="No Data",
        color_name="gray",
        hex_color="#94A3B8",
        emoji="⚪",
        advice_th="ไม่มีข้อมูลค่าฝุ่นในขณะนี้",
    )


def _round_half_up(value: float) -> int:
    """Round a non-negative float using standard half-up integer rounding."""
    return int(math.floor(value + 0.5))


def classify_pm25(pm25_ugm3: float | int | None) -> ThaiAQIClassification:
    """Classify any PM2.5 concentration (µg/m³) under the Thai PCD 2023 5-tier standard."""
    if pm25_ugm3 is None or isinstance(pm25_ugm3, bool):
        return _missing_result()
    try:
        raw = float(pm25_ugm3)
    except (TypeError, ValueError):
        return _missing_result()
    if not math.isfinite(raw):
        return _missing_result()

    val = 0.0 if raw <= 0.0 else raw
    for (
        c_lo,
        c_hi,
        i_lo,
        i_hi,
        min_aqi,
        level_th,
        level_en,
        color_name,
        hex_color,
        emoji,
        advice_th,
    ) in THAI_PCD_TIERS:
        if val <= c_hi:
            if math.isinf(c_hi):
                ip = 200.0 + ((val - 75.0) * 100.0) / 75.0
            else:
                ip = ((i_hi - i_lo) * (val - c_lo)) / (c_hi - c_lo) + i_lo
            aqi = max(min_aqi, _round_half_up(ip))
            return ThaiAQIClassification(
                pm25_ugm3=val,
                thai_aqi=aqi,
                level_th=level_th,
                level_en=level_en,
                color_name=color_name,
                hex_color=hex_color,
                emoji=emoji,
                advice_th=advice_th,
            )
    return _missing_result()


def format_thai_aqi_short(classification: Mapping[str, Any]) -> str:
    """Format a compact hourly-equivalent Thai AQI label from a classification dict."""
    aqi = classification.get("thai_aqi")
    if aqi is None:
        return "Thai AQI -"
    return f"Thai AQI {aqi}"
