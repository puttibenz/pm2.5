"""Reusable UI components for PM2.5 Early Warning Dashboard."""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shapely
import streamlit as st
from shapely.geometry import Polygon, shape

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.aqi import (
        HOURLY_AQI_DISCLAIMER_TH,
        THAI_PCD_TIERS,
        classify_pm25,
        format_thai_aqi_short,
    )
    from app.config import (
        GEOJSON_PATH_REL,
        PROVINCE_COORDS,
        TIMEZONE,
        get_province_display_name,
    )
except ImportError:
    from aqi import (
        HOURLY_AQI_DISCLAIMER_TH,
        THAI_PCD_TIERS,
        classify_pm25,
        format_thai_aqi_short,
    )
    from config import (
        GEOJSON_PATH_REL,
        PROVINCE_COORDS,
        TIMEZONE,
        get_province_display_name,
    )

from src.preprocessing.build_features import (
    HORIZON_BUCKETS,
    get_horizon_bucket,
)

try:
    from app.notify import classify_risk_tier, format_prob_display
except ImportError:  # pragma: no cover
    from notify import classify_risk_tier, format_prob_display


def risk_tier_badge(
    tier_code: str,
    simple_mode: bool = False,
    dark_mode: bool = False,
) -> tuple[str, str]:
    """Return human-readable Thai/English risk badge label and WCAG AA accent color."""
    if dark_mode:
        c_red, c_orange, c_amber, c_green = "#f87171", "#fb923c", "#fbbf24", "#34d399"
    else:
        c_red, c_orange, c_amber, c_green = "#b91c1c", "#c2410c", "#b45309", "#047857"

    if simple_mode:
        badges = {
            "CONFIRMED_RED": ("🔴 เตือนภัยฝุ่นสูงมาก", c_red),
            "WATCH_RED": ("⚠️ เฝ้าระวังฝุ่นพุ่งสูง", c_red),
            "CONFIRMED_ORANGE": ("🟠 เริ่มมีผลต่อสุขภาพ", c_orange),
            "WATCH_ORANGE": ("⚠️ เฝ้าระวังฝุ่นเกินเกณฑ์", c_amber),
            "NORMAL": ("✅ อากาศอยู่ในเกณฑ์ปกติ", c_green),
        }
        return badges.get(str(tier_code), ("✅ อากาศอยู่ในเกณฑ์ปกติ", c_green))

    badges = {
        "CONFIRMED_RED": ("🔴 Confirmed Red", c_red),
        "WATCH_RED": ("⚠️🔴 Watch Red", c_red),
        "CONFIRMED_ORANGE": ("🟠 Confirmed Orange", c_orange),
        "WATCH_ORANGE": ("⚠️🟠 Watch Orange", c_amber),
        "NORMAL": ("✅ ปกติ", c_green),
    }
    return badges.get(str(tier_code), ("✅ ปกติ", c_green))


def clean_html(html_str: str) -> str:
    """Strip indentation and blank lines so CommonMark never terminates raw HTML blocks."""
    return "\n".join(stripped for line in html_str.splitlines() if (stripped := line.strip()))


# ─── Constants ────────────────────────────────────────────────────────────────
# Official Thailand PCD (2023) PM2.5 standards (µg/m³)
LEVELS = [
    (c_hi, level_th, hex_color, emoji, advice_th)
    for _, c_hi, _, _, _, level_th, _, _, hex_color, emoji, advice_th in THAI_PCD_TIERS
]

_PCD_STYLE_MAP: dict[str, dict[str, str]] = {
    "#00B0F0": {
        "bg": "#00B0F0",
        "fg": "#0f172a",
        "border": "#0284c7",
        "text_light": "#0369a1",
        "text_dark": "#38bdf8",
        "tint_light": "rgba(0, 176, 240, 0.12)",
        "tint_dark": "rgba(0, 176, 240, 0.16)",
    },
    "#92D050": {
        "bg": "#92D050",
        "fg": "#0f172a",
        "border": "#65a30d",
        "text_light": "#3f6212",
        "text_dark": "#a3e635",
        "tint_light": "rgba(146, 208, 80, 0.18)",
        "tint_dark": "rgba(146, 208, 80, 0.16)",
    },
    "#FFFF00": {
        "bg": "#FFFF00",
        "fg": "#0f172a",
        "border": "#ca8a04",
        "text_light": "#a16207",
        "text_dark": "#fde047",
        "tint_light": "rgba(250, 204, 21, 0.20)",
        "tint_dark": "rgba(255, 255, 0, 0.14)",
    },
    "#FF9900": {
        "bg": "#FF9900",
        "fg": "#0f172a",
        "border": "#d97706",
        "text_light": "#c2410c",
        "text_dark": "#fb923c",
        "tint_light": "rgba(255, 153, 0, 0.14)",
        "tint_dark": "rgba(255, 153, 0, 0.16)",
    },
    "#FF0000": {
        "bg": "#FF0000",
        "fg": "#ffffff",
        "border": "#dc2626",
        "text_light": "#dc2626",
        "text_dark": "#f87171",
        "tint_light": "rgba(255, 0, 0, 0.10)",
        "tint_dark": "rgba(255, 0, 0, 0.16)",
    },
    "#94A3B8": {
        "bg": "#94A3B8",
        "fg": "#0f172a",
        "border": "#64748b",
        "text_light": "#475569",
        "text_dark": "#cbd5e1",
        "tint_light": "rgba(148, 163, 184, 0.14)",
        "tint_dark": "rgba(148, 163, 184, 0.16)",
    },
}

FEATURE_DISPLAY_NAMES = {
    # ── Direct Multi-Horizon (59 DIRECT_FEATURES) ────────────────────────────
    # Observed origin PM2.5 state & baselines
    "diurnal_baseline_pm25":        "ฐานรายวัน (Diurnal 24h)",
    "origin_pm25":                  "PM2.5 ณ เวลาเริ่มต้น (t₀)",
    "origin_pm25_minus_diurnal":    "PM2.5 เริ่มต้น − ฐาน Diurnal",
    "origin_pm25_roll_mean_6h":     "PM2.5 เฉลี่ย 6h ณ t₀",
    "origin_pm25_roll_mean_24h":    "PM2.5 เฉลี่ย 24h ณ t₀",
    "origin_pm25_roll_std_24h":     "ความผันผวน PM2.5 24h ณ t₀",
    "origin_pm25_roll_max_24h":     "PM2.5 สูงสุด 24h ณ t₀",
    "origin_pm25_roll_min_24h":     "PM2.5 ต่ำสุด 24h ณ t₀",
    "origin_pm25_roll_mean_72h":    "PM2.5 เฉลี่ย 72h ณ t₀",
    "origin_pm25_roll_mean_168h":   "PM2.5 เฉลี่ย 7 วัน ณ t₀",
    "origin_pm25_roll_std_168h":    "ความผันผวน PM2.5 7 วัน ณ t₀",
    "origin_pm25_delta_1h":         "เปลี่ยนแปลง PM2.5 1h ณ t₀",
    "origin_pm25_delta_6h":         "เปลี่ยนแปลง PM2.5 6h ณ t₀",
    "origin_pm25_delta_24h":        "เปลี่ยนแปลง PM2.5 24h ณ t₀",
    "origin_pm25_minus_roll168h":   "PM2.5 เริ่มต้น − เฉลี่ย 7 วัน",
    "diurnal_minus_roll24h":        "ฐาน Diurnal − เฉลี่ย 24h",
    "diurnal_minus_roll168h":       "ฐาน Diurnal − เฉลี่ย 7 วัน",
    "diurnal_minus_province_mean":  "ฐาน Diurnal − ค่าเฉลี่ยจังหวัด",
    # Horizon
    "horizon_h":                    "ระยะพยากรณ์ (ชั่วโมง)",
    "horizon_days":                 "ระยะพยากรณ์ (วัน)",
    # Target-time meteorology & 24h rolling weather
    "temperature_2m":               "อุณหภูมิ (°C)",
    "relative_humidity_2m":         "ความชื้น (%)",
    "precipitation_log":            "ฝน (log)",
    "surface_pressure":             "ความกดอากาศ",
    "wind_speed_10m":               "ความเร็วลม",
    "wind_dir_sin":                 "ทิศทางลม (sin)",
    "wind_dir_cos":                 "ทิศทางลม (cos)",
    "temp_x_humidity":              "อุณหภูมิ × ความชื้น",
    "precip_roll_sum_24h_log":      "ฝนสะสม 24h (log)",
    "wind_roll_mean_24h":           "ความเร็วลมเฉลี่ย 24h",
    "temp_roll_mean_24h":           "อุณหภูมิเฉลี่ย 24h",
    "humidity_roll_mean_24h":       "ความชื้นเฉลี่ย 24h",
    # Meteorology deltas from origin & diurnal base
    "temp_delta_from_origin":       "อุณหภูมิเปลี่ยนจาก t₀",
    "humidity_delta_from_origin":   "ความชื้นเปลี่ยนจาก t₀",
    "pressure_delta_from_origin":   "ความกดอากาศเปลี่ยนจาก t₀",
    "wind_speed_delta_from_origin": "ความเร็วลมเปลี่ยนจาก t₀",
    "temp_delta_from_diurnal":      "อุณหภูมิเปลี่ยนจากรอบ 24h",
    "humidity_delta_from_diurnal":  "ความชื้นเปลี่ยนจากรอบ 24h",
    "pressure_delta_from_diurnal":  "ความกดอากาศเปลี่ยนจากรอบ 24h",
    "wind_speed_delta_from_diurnal": "ความเร็วลมเปลี่ยนจากรอบ 24h",
    # Calendar & province
    "hour_sin":                     "ชั่วโมงของวัน (sin)",
    "hour_cos":                     "ชั่วโมงของวัน (cos)",
    "month_sin":                    "เดือน (sin)",
    "month_cos":                    "เดือน (cos)",
    "day_sin":                      "วันที่ (sin)",
    "day_cos":                      "วันที่ (cos)",
    "dayofyear_sin":                "วันของปี (sin)",
    "dayofyear_cos":                "วันของปี (cos)",
    "is_haze_season":               "ฤดูหมอกควัน",
    "province_label":               "รหัสจังหวัด",
    "province_target_enc":          "ค่าฝุ่นเฉลี่ยประจำจังหวัด",
    # Fire / Hotspot
    "hotspot_log":                  "จุดความร้อน (log)",
    "frp_sum_log":                  "ความรุนแรงไฟรวม (FRP log)",
    "frp_mean_log":                 "ความรุนแรงไฟเฉลี่ย",
    "hotspot_x_haze":               "จุดร้อน × ฤดูหมอก",
    "frp_x_haze":                   "FRP × ฤดูหมอก",
    "wind_x_hotspot":               "ลม × จุดร้อน",
    "origin_hotspot_roll_sum_72h":  "จุดความร้อนสะสม 72h ณ t₀",
    "origin_frp_roll_sum_72h":      "FRP สะสม 72h ณ t₀",
    # ── Legacy Phase 1 Features (kept for backward compatibility) ────────────
    "year":                         "ปี",
    "pm25_lag_1h":                  "PM2.5 เมื่อ 1h ก่อน",
    "pm25_lag_2h":                  "PM2.5 เมื่อ 2h ก่อน",
    "pm25_lag_3h":                  "PM2.5 เมื่อ 3h ก่อน",
    "pm25_lag_6h":                  "PM2.5 เมื่อ 6h ก่อน",
    "pm25_lag_12h":                 "PM2.5 เมื่อ 12h ก่อน",
    "pm25_lag_24h":                 "PM2.5 เมื่อ 24h ก่อน",
    "pm25_lag_48h":                 "PM2.5 เมื่อ 48h ก่อน",
    "pm25_lag_72h":                 "PM2.5 เมื่อ 72h ก่อน",
    "hotspot_lag_24h":              "จุดความร้อน 24h ก่อน",
    "hotspot_lag_48h":              "จุดความร้อน 48h ก่อน",
    "hotspot_lag_72h":              "จุดความร้อน 72h ก่อน",
    "frp_sum_lag_24h":              "FRP รวม 24h ก่อน",
    "frp_sum_lag_48h":              "FRP รวม 48h ก่อน",
    "frp_sum_lag_72h":              "FRP รวม 72h ก่อน",
    "hotspot_log_lag_24h":          "จุดความร้อน 24h ก่อน (log)",
    "hotspot_log_lag_48h":          "จุดความร้อน 48h ก่อน (log)",
    "hotspot_log_lag_72h":          "จุดความร้อน 72h ก่อน (log)",
    "pm25_roll_mean_3h":            "PM2.5 เฉลี่ย 3h",
    "pm25_roll_mean_6h":            "PM2.5 เฉลี่ย 6h",
    "pm25_roll_mean_12h":           "PM2.5 เฉลี่ย 12h",
    "pm25_roll_mean_24h":           "PM2.5 เฉลี่ย 24h",
    "pm25_roll_mean_48h":           "PM2.5 เฉลี่ย 48h",
    "pm25_roll_mean_168h":          "PM2.5 เฉลี่ย 7 วัน",
    "pm25_roll_std_3h":             "ความผันผวน PM2.5 3h",
    "pm25_roll_std_6h":             "ความผันผวน PM2.5 6h",
    "pm25_roll_std_12h":            "ความผันผวน PM2.5 12h",
    "pm25_roll_std_24h":            "ความผันผวน PM2.5 24h",
    "pm25_roll_std_48h":            "ความผันผวน PM2.5 48h",
    "pm25_roll_std_168h":           "ความผันผวน PM2.5 7 วัน",
    "pm25_roll_max_3h":             "PM2.5 สูงสุด 3h",
    "pm25_roll_max_6h":             "PM2.5 สูงสุด 6h",
    "pm25_roll_max_12h":            "PM2.5 สูงสุด 12h",
    "pm25_roll_max_24h":            "PM2.5 สูงสุด 24h",
    "pm25_roll_max_48h":            "PM2.5 สูงสุด 48h",
    "pm25_roll_max_168h":           "PM2.5 สูงสุด 7 วัน",
    "hotspot_roll_sum_24h":         "จุดความร้อนสะสม 24h",
    "hotspot_roll_sum_48h":         "จุดความร้อนสะสม 48h",
    "hotspot_roll_sum_168h":        "จุดความร้อนสะสม 7 วัน",
    "frp_roll_sum_24h":             "FRP สะสม 24h",
    "frp_roll_sum_48h":             "FRP สะสม 48h",
    "frp_roll_sum_168h":            "FRP สะสม 7 วัน",
    "pm25_delta_1h":                "การเปลี่ยนแปลง PM2.5 1h",
    "pm25_delta_24h":               "การเปลี่ยนแปลง PM2.5 24h",
    "humidity_delta_1h":            "การเปลี่ยนแปลงความชื้น 1h",
    "humidity_delta_24h":           "การเปลี่ยนแปลงความชื้น 24h",
}

# ─── Utility ──────────────────────────────────────────────────────────────────

def pcd_badge_style(hex_color: str, dark_mode: bool = False) -> dict[str, str]:
    """Return high-contrast pill and text accent tokens for an official Thai PCD color."""
    key = str(hex_color or "").strip().upper()
    entry = _PCD_STYLE_MAP.get(key, _PCD_STYLE_MAP["#94A3B8"])
    return {
        "bg": entry["bg"],
        "fg": entry["fg"],
        "border": entry["border"],
        "text_accent": entry["text_dark"] if dark_mode else entry["text_light"],
        "tint_bg": entry["tint_dark"] if dark_mode else entry["tint_light"],
    }


def render_pcd_pill_html(
    info: dict,
    dark_mode: bool = False,
    include_aqi: bool = True,
    font_size_px: int = 11,
) -> str:
    """Render an inline high-contrast Thai PCD color badge with optional Thai AQI sub-index."""
    sty = pcd_badge_style(info.get("hex_color") or info.get("color", "#94A3B8"), dark_mode=dark_mode)
    label_th = info.get("level_th") or info.get("label", "ไม่มีข้อมูล")
    emoji = info.get("emoji", "⚪")
    aqi_suffix = f" · {format_thai_aqi_short(info)}" if include_aqi else ""
    return (
        f"<span style=\"background: {sty['bg']}; color: {sty['fg']}; border: 1px solid {sty['border']}; "
        f"font-size: {font_size_px}px; font-weight: 800; padding: 3px 10px; border-radius: 9999px; "
        f"display: inline-block; font-family: 'Prompt', sans-serif; white-space: nowrap;\">"
        f"{emoji} {label_th}{aqi_suffix}</span>"
    )


def append_thai_aqi_columns(df: pd.DataFrame, value_col: str, level_col: str) -> pd.DataFrame:
    """Populate Thai PCD level, hourly-equivalent Thai AQI, and short health advice columns."""
    out = df.copy()
    levels: list[str] = []
    aqis: list[int | None] = []
    advices: list[str] = []
    for raw in out[value_col]:
        if pd.isna(raw):
            levels.append("-")
            aqis.append(None)
            advices.append("-")
            continue
        info = classify_pm25(float(raw))
        levels.append(f"{info['emoji']} {info['level_th']}")
        aqis.append(info["thai_aqi"])
        advices.append(info["advice_th"])
    out[level_col] = levels
    out["Thai AQI (เทียบเท่ารายชั่วโมง)"] = pd.array(aqis, dtype="Int64")
    out["คำแนะนำสุขภาพ"] = advices
    return out


def build_calendar_day_card_html(
    date_label: str,
    pm25_val: float,
    pal: dict,
    dark_mode: bool = False,
    *,
    value_prefix: str = "",
    upper_val: float | None = None,
    upper_label: str = "อาจถึง",
    risk_badge_html: str = "",
    top_border_color: str | None = None,
    min_width_px: int | None = None,
) -> str:
    """Build a theme-aware 7-day forecast card with Thai PCD badge, hourly Thai AQI, and optional CQR-ACI badge."""
    info = classify_pm25(pm25_val)
    sty = pcd_badge_style(info["hex_color"], dark_mode=dark_mode)
    border_top = top_border_color or info["hex_color"]
    min_w_part = f" min-width: {min_width_px}px;" if min_width_px is not None else ""
    if upper_val is not None and pd.notna(upper_val) and (
        upper_label != "อาจถึง" or float(upper_val) > float(pm25_val) + 1.0
    ):
        upper_note = (
            f"<div style=\"font-size: 11px; color: {pal['text_muted']}; margin-bottom: 6px;\">"
            f"{upper_label} {float(upper_val):.0f}"
            f"</div>"
        )
    elif value_prefix:
        upper_note = "<div style=\"font-size: 11px; margin-bottom: 6px;\">&nbsp;</div>"
    else:
        upper_note = ""

    return clean_html(f"""
        <div class="cal-item" style="background: {pal['bg_card']}; border: 1px solid {pal['border_card']}; border-top: 4px solid {border_top}; text-align: center; padding: 14px 10px; border-radius: 16px; box-shadow: {pal['shadow_card']};{min_w_part} font-family: 'Prompt', sans-serif;">
          <div style="font-size: 26px; margin-bottom: 6px; line-height: 1;">{info['emoji']}</div>
          <div style="font-size: 12px; font-weight: 700; color: {pal['text_muted']};">{date_label}</div>
          <div style="font-weight: 800; color: {pal['text_primary']}; font-size: 21px; margin: 5px 0 2px; font-family: 'Plus Jakarta Sans', sans-serif;">{value_prefix}{float(pm25_val):.0f} <span style="font-size: 11px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif;">µg/m³</span></div>
          {upper_note}
          <div style="font-size: 11px; font-weight: 700; color: {sty['text_accent']}; margin-bottom: 6px; font-family: 'Plus Jakarta Sans', 'Prompt', sans-serif;">
            {format_thai_aqi_short(info)}
          </div>
          <div>
            {render_pcd_pill_html(info, dark_mode=dark_mode, include_aqi=False, font_size_px=10)}
          </div>
          {risk_badge_html}
        </div>
    """)


def pm25_level_info(value: float, dark_mode: bool = False) -> dict:
    """Return Thai PCD 2023 severity & AQI metadata dict (NaN-safe, with legacy keys preserved)."""
    info = classify_pm25(value)
    sty = pcd_badge_style(info["hex_color"], dark_mode=dark_mode)
    return {
        **info,
        "label": info["level_th"],
        "color": info["hex_color"],
        "text_color": sty["text_accent"],
        "advice": info["advice_th"],
    }


def pm25_level_indicator(pm25_value):
    """Backward-compatible wrapper."""
    info = pm25_level_info(pm25_value)
    return info["label"], info["emoji"]
_THAI_MONTHS_SHORT = {
    1: "ม.ค.",
    2: "ก.พ.",
    3: "มี.ค.",
    4: "เม.ย.",
    5: "พ.ค.",
    6: "มิ.ย.",
    7: "ก.ค.",
    8: "ส.ค.",
    9: "ก.ย.",
    10: "ต.ค.",
    11: "พ.ย.",
    12: "ธ.ค.",
}
_THAI_WEEKDAYS_SHORT = ("จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา.")


def format_thai_short_date(dt_val, include_weekday: bool = False) -> str:
    """Format a date/datetime as concise Thai short date (e.g., 'จ. 14 ธ.ค.')."""
    ts = pd.Timestamp(dt_val)
    if pd.isna(ts):
        return "-"
    month_txt = _THAI_MONTHS_SHORT.get(int(ts.month), str(ts.month))
    base = f"{ts.day} {month_txt}"
    if include_weekday:
        return f"{_THAI_WEEKDAYS_SHORT[ts.weekday()]} {base}"
    return base


def format_thai_datetime(dt_val) -> str:
    """Format a timestamp cleanly in Thai short date + 24h time."""
    ts = pd.Timestamp(dt_val)
    if pd.isna(ts):
        return "-"
    return f"{format_thai_short_date(ts)} {ts.strftime('%H:%M')} น."


_WIND_COMPASS_BINS: tuple[tuple[str, str], ...] = (
    ("ทิศเหนือ", "⬇️"),
    ("ทิศตะวันออกเฉียงเหนือ", "↙️"),
    ("ทิศตะวันออก", "⬅️"),
    ("ทิศตะวันออกเฉียงใต้", "↖️"),
    ("ทิศใต้", "⬆️"),
    ("ทิศตะวันตกเฉียงใต้", "↗️"),
    ("ทิศตะวันตก", "➡️"),
    ("ทิศตะวันตกเฉียงเหนือ", "↘️"),
)


def wind_deg_to_thai(deg: float | None) -> tuple[str, str]:
    """Convert meteorological wind direction (degrees from North) into Thai compass name & flow arrow."""
    if deg is None:
        return "ไม่ทราบ", "🌬️"
    try:
        val = float(deg)
    except (TypeError, ValueError):
        return "ไม่ทราบ", "🌬️"
    if not np.isfinite(val):
        return "ไม่ทราบ", "🌬️"
    idx = int(((val % 360.0) + 22.5) // 45.0) % 8
    return _WIND_COMPASS_BINS[idx]


def get_daily_action_cards(pm25_val: float, dark_mode: bool = False) -> list[dict]:
    """Return 4 everyday citizen health action cards aligned to Thai PCD 2023 thresholds."""
    _ = dark_mode
    try:
        val = float(pm25_val)
    except (TypeError, ValueError):
        val = 0.0
    if not np.isfinite(val):
        val = 0.0

    color = classify_pm25(val)["hex_color"]
    if val <= 15.0:
        return [
            {"icon": "😷", "title": "หน้ากากป้องกัน", "badge": "ไม่ต้องสวม", "summary": "อากาศสะอาด หายใจได้สะดวกโดยไม่ต้องสวมหน้ากาก", "color": color},
            {"icon": "🏃", "title": "กิจกรรมกลางแจ้ง", "badge": "ทำได้เต็มที่", "summary": "ออกกำลังกายและทำกิจกรรมกลางแจ้งได้ตามปกติ", "color": color},
            {"icon": "👶", "title": "กลุ่มเสี่ยง (เด็ก/ผู้สูงอายุ)", "badge": "ปลอดภัย", "summary": "เด็ก ผู้สูงอายุ และผู้มีโรคประจำตัวออกนอกบ้านได้ปกติ", "color": color},
            {"icon": "🏠", "title": "การจัดการในบ้าน", "badge": "เปิดรับลม", "summary": "เปิดประตูหน้าต่างรับลมและระบายอากาศได้เต็มที่", "color": color},
        ]
    if val <= 25.0:
        return [
            {"icon": "😷", "title": "หน้ากากป้องกัน", "badge": "พกเผื่อไว้", "summary": "ไม่ต้องสวมตลอดเวลา กลุ่มเสี่ยงพกติดตัวเผื่อจุดที่ฝุ่นหนา", "color": color},
            {"icon": "🏃", "title": "กิจกรรมกลางแจ้ง", "badge": "ทำได้ปกติ", "summary": "ออกกำลังกายกลางแจ้งได้ตามปกติ", "color": color},
            {"icon": "👶", "title": "กลุ่มเสี่ยง (เด็ก/ผู้สูงอายุ)", "badge": "ปกติ", "summary": "ทำกิจกรรมนอกบ้านได้ตามปกติ คอยสังเกตอาการเป็นระยะ", "color": color},
            {"icon": "🏠", "title": "การจัดการในบ้าน", "badge": "ระบายอากาศ", "summary": "เปิดหน้าต่างระบายอากาศได้ตามปกติ", "color": color},
        ]
    if val <= 37.5:
        return [
            {"icon": "😷", "title": "หน้ากากป้องกัน", "badge": "แนะนำกลุ่มเสี่ยง", "summary": "กลุ่มเสี่ยงควรสวมหน้ากากอนามัยหรือ N95 เมื่ออยู่นอกบ้านนาน", "color": color},
            {"icon": "🏃", "title": "กิจกรรมกลางแจ้ง", "badge": "ลดหนักเกินไป", "summary": "คนทั่วไปทำได้ปกติ แต่ควรลดการออกกำลังกายหนักต่อเนื่อง", "color": color},
            {"icon": "👶", "title": "กลุ่มเสี่ยง (เด็ก/ผู้สูงอายุ)", "badge": "เฝ้าระวัง", "summary": "เด็ก ผู้สูงอายุ และผู้ป่วยทางเดินหายใจควรพกยาประจำตัว", "color": color},
            {"icon": "🏠", "title": "การจัดการในบ้าน", "badge": "ปิดช่วงเช้า-ค่ำ", "summary": "ปิดหน้าต่างช่วงที่ฝุ่นสะสมสูงตอนเช้าตรู่และหัวค่ำ", "color": color},
        ]
    if val <= 75.0:
        return [
            {"icon": "😷", "title": "หน้ากากป้องกัน", "badge": "สวม N95", "summary": "สวมหน้ากาก N95 หรือหน้ากากกันฝุ่น PM2.5 ทุกครั้งที่ออกนอกบ้าน", "color": color},
            {"icon": "🏃", "title": "กิจกรรมกลางแจ้ง", "badge": "ลดเวลา", "summary": "ลดระยะเวลาและงดออกกำลังกายหนักกลางแจ้ง", "color": color},
            {"icon": "👶", "title": "กลุ่มเสี่ยง (เด็ก/ผู้สูงอายุ)", "badge": "อยู่ในอาคาร", "summary": "เด็กเล็ก ผู้สูงอายุ และผู้ป่วยควรหลีกเลี่ยงการออกนอกบ้าน", "color": color},
            {"icon": "🏠", "title": "การจัดการในบ้าน", "badge": "ปิดหน้าต่าง", "summary": "ปิดประตูหน้าต่างและเปิดเครื่องฟอกอากาศช่วยลดฝุ่น", "color": color},
        ]
    return [
        {"icon": "😷", "title": "หน้ากากป้องกัน", "badge": "ต้องสวม N95", "summary": "สวมหน้ากาก N95 ให้กระชับใบหน้าตลอดเวลาเมื่ออยู่นอกอาคาร", "color": color},
        {"icon": "🏃", "title": "กิจกรรมกลางแจ้ง", "badge": "งดกลางแจ้ง", "summary": "งดออกกำลังกายและกิจกรรมกลางแจ้งทุกประเภท", "color": color},
        {"icon": "👶", "title": "กลุ่มเสี่ยง (เด็ก/ผู้สูงอายุ)", "badge": "งดออกนอกบ้าน", "summary": "อยู่ในห้องปิดสนิท หากไอ แน่นหน้าอก หรือหายใจลำบากให้พบแพทย์", "color": color},
        {"icon": "🏠", "title": "การจัดการในบ้าน", "badge": "ห้องปลอดฝุ่น", "summary": "ปิดประตูหน้าต่างให้สนิทและเปิดเครื่องฟอกอากาศต่อเนื่อง", "color": color},
    ]


def _haversine_km(lat: pd.Series | np.ndarray, lon: pd.Series | np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Compute vectorized Haversine distance (km) from a reference coordinate."""
    lat_arr = pd.to_numeric(lat, errors="coerce").to_numpy(dtype=float)
    lon_arr = pd.to_numeric(lon, errors="coerce").to_numpy(dtype=float)
    dlat = np.radians(lat_arr - cx)
    dlon = np.radians(lon_arr - cy)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(np.radians(cx)) * np.cos(np.radians(lat_arr)) * np.sin(dlon / 2.0) ** 2
    )
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def summarize_nearby_hotspots(
    firms_df: pd.DataFrame | None,
    province: str,
    radius_km: float = 100.0,
) -> dict:
    """Summarize total hotspots, nearby hotspots within radius_km, and nearest hotspot distance."""
    if firms_df is None or firms_df.empty or province not in PROVINCE_COORDS:
        return {"total_count": 0, "nearby_count": 0, "nearest_km": None, "radius_km": float(radius_km)}

    coords = PROVINCE_COORDS[province]
    dists = _haversine_km(firms_df["latitude"], firms_df["longitude"], coords["lat"], coords["lon"])
    valid_dists = dists[np.isfinite(dists)]
    if len(valid_dists) == 0:
        return {"total_count": 0, "nearby_count": 0, "nearest_km": None, "radius_km": float(radius_km)}

    return {
        "total_count": int(len(valid_dists)),
        "nearby_count": int(np.sum(valid_dists <= float(radius_km))),
        "nearest_km": float(np.min(valid_dists)),
        "radius_km": float(radius_km),
    }


def get_theme_palette(dark_mode: bool = False) -> dict:
    """Return consistent color tokens for Light and Dark dashboard modes."""
    if dark_mode:
        return {
            "bg_app": "#0b1120",
            "bg_header": "rgba(11, 17, 32, 0.88)",
            "bg_sidebar": "rgba(17, 24, 39, 0.92)",
            "bg_card": "rgba(17, 24, 39, 0.90)",
            "bg_card_solid": "#111827",
            "bg_control": "#1e293b",
            "bg_hover": "rgba(96, 165, 250, 0.12)",
            "border_card": "rgba(51, 65, 85, 0.85)",
            "border_subtle": "rgba(51, 65, 85, 0.65)",
            "shadow_card": "0 8px 24px -4px rgba(0, 0, 0, 0.45), 0 2px 8px -2px rgba(0, 0, 0, 0.30)",
            "shadow_hover": "0 16px 36px -6px rgba(59, 130, 246, 0.28), 0 4px 12px -2px rgba(0, 0, 0, 0.40)",
            "text_primary": "#f1f5f9",
            "text_secondary": "#e2e8f0",
            "text_body": "#cbd5e1",
            "text_muted": "#a8b8d0",
            "accent": "#60a5fa",
            "accent_soft": "rgba(96, 165, 250, 0.16)",
            "hero_gradient": "linear-gradient(135deg, #1d4ed8 0%, #1e3a8a 55%, #0f172a 100%)",
            "grid_color": "rgba(148, 163, 184, 0.14)",
            "zero_line": "#64748b",
            "mapbox_style": "carto-darkmatter",
            "hotspot_ring": "rgba(251, 191, 36, 0.45)",
            "band_fill": "rgba(96, 165, 250, 0.12)",
            "fore_fill": "rgba(255, 112, 67, 0.12)",
            "fan90_fill": "rgba(255, 138, 101, 0.14)",
            "fan50_fill": "rgba(255, 138, 101, 0.30)",
            "p50_line": "#ff8a65",
            "zone_warn": "rgba(255, 145, 0, 0.07)",
            "zone_danger": "rgba(255, 23, 68, 0.08)",
            "actual_line": "#60a5fa",
            "forecast_line": "#ff8a65",
            "shap_pos": "#f87171",
            "shap_neg": "#4ade80",
            "shap_banner_bg": "rgba(59, 130, 246, 0.14)",
            "shap_banner_border": "#60a5fa",
            "shap_banner_text": "#bfdbfe",
            "gain_scale": ["#1d4ed8", "#60a5fa"],
            "hover_bg": "#0f172a",
            "scrollbar_track": "rgba(15, 23, 42, 0.7)",
            "scrollbar_thumb": "rgba(100, 116, 139, 0.55)",
        }
    return {
        "bg_app": "#f8fafc",
        "bg_header": "rgba(248, 250, 252, 0.88)",
        "bg_sidebar": "rgba(255, 255, 255, 0.85)",
        "bg_card": "rgba(255, 255, 255, 0.88)",
        "bg_card_solid": "#ffffff",
        "bg_control": "#ffffff",
        "bg_hover": "rgba(15, 98, 254, 0.04)",
        "border_card": "rgba(226, 232, 240, 0.85)",
        "border_subtle": "rgba(226, 232, 240, 0.80)",
        "shadow_card": "0 4px 20px -2px rgba(148, 163, 184, 0.06), 0 2px 8px -1px rgba(148, 163, 184, 0.03)",
        "shadow_hover": "0 16px 36px -6px rgba(15, 98, 254, 0.12), 0 4px 12px -2px rgba(15, 98, 254, 0.05)",
        "text_primary": "#1e293b",
        "text_secondary": "#334155",
        "text_body": "#475569",
        "text_muted": "#64748b",
        "accent": "#0f62fe",
        "accent_soft": "rgba(15, 98, 254, 0.08)",
        "hero_gradient": "linear-gradient(135deg, #0f62fe 0%, #1d4ed8 50%, #1e40af 100%)",
        "grid_color": "#f1f5f9",
        "zero_line": "#94a3b8",
        "mapbox_style": "carto-positron",
        "hotspot_ring": "rgba(255, 160, 0, 0.30)",
        "band_fill": "rgba(15, 98, 254, 0.05)",
        "fore_fill": "rgba(255, 112, 67, 0.05)",
        "fan90_fill": "rgba(255, 112, 67, 0.14)",
        "fan50_fill": "rgba(255, 112, 67, 0.28)",
        "p50_line": "#ff7043",
        "zone_warn": "rgba(255, 145, 0, 0.03)",
        "zone_danger": "rgba(255, 23, 68, 0.03)",
        "actual_line": "#0f62fe",
        "forecast_line": "#ff7043",
        "shap_pos": "#ef5350",
        "shap_neg": "#66bb6a",
        "shap_banner_bg": "#e3f2fd",
        "shap_banner_border": "#42a5f5",
        "shap_banner_text": "#1565c0",
        "gain_scale": ["#93c5fd", "#0f62fe"],
        "hover_bg": "#ffffff",
        "scrollbar_track": "rgba(241, 245, 249, 0.5)",
        "scrollbar_thumb": "rgba(148, 163, 184, 0.4)",
    }


# ─── Section 1: 7-Day Forecast ──────────────────────────────────────────────

def plot_7day_forecast(
    prov_data: pd.DataFrame,
    province: str,
    now: pd.Timestamp = None,
    dark_mode: bool = False,
    simple_mode: bool = False,
) -> go.Figure:
    """
    7-Day Forecast Chart:
      - Calibrated 50% / 90% linear CQR-ACI fan bands centered on pm25_p50 (with legacy ±15% fallback)
      - Clean annotations and 'Now' indicator (Asia/Bangkok time)
      - Danger threshold zones and grid
      - Theme-aware colors for light & dark mode (plus citizen-friendly Thai copy when simple_mode=True)
    """
    pal = get_theme_palette(dark_mode)
    if now is None:
        now = pd.Timestamp.now(tz=TIMEZONE).tz_localize(None).floor("h")

    d = prov_data.sort_values("Datetime").tail(14 * 24).copy()
    if "is_predicted" in d.columns:
        if pd.api.types.is_bool_dtype(d["is_predicted"]):
            is_pred_mask = d["is_predicted"].fillna(False)
        else:
            is_pred_mask = d["is_predicted"].astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})
    elif "PM25" in d.columns:
        is_pred_mask = pd.to_numeric(d["PM25"], errors="coerce").isna()
    else:
        is_pred_mask = pd.Series(True, index=d.index)

    hist = d[~is_pred_mask].copy()
    fore_only = d[is_pred_mask].copy()

    prob_cols = ["pm25_p50", "ci50_lower", "ci50_upper", "ci90_lower", "ci90_upper"]
    has_prob = False
    if not fore_only.empty and set(prob_cols).issubset(fore_only.columns):
        for col in prob_cols:
            fore_only[col] = pd.to_numeric(fore_only[col], errors="coerce")
        valid_prob_mask = fore_only[prob_cols].notna().all(axis=1)
        if valid_prob_mask.any():
            has_prob = True
            fore_only = fore_only[valid_prob_mask].copy()

    fore = fore_only.copy()
    if not hist.empty and not fore.empty:
        if has_prob:
            hist_valid = hist[pd.to_numeric(hist["PM25"], errors="coerce").notna()]
            if not hist_valid.empty:
                anchor = hist_valid.iloc[[-1]].copy()
                anchor_val = float(pd.to_numeric(anchor["PM25"], errors="coerce").iloc[0])
                for col in prob_cols:
                    anchor[col] = anchor_val
                if "predicted" in anchor.columns:
                    anchor["predicted"] = anchor_val
                fore = pd.concat([anchor, fore], ignore_index=True)
        else:
            fore = pd.concat([hist.iloc[[-1]], fore], ignore_index=True)

    # Compute NaN-safe y_max from the plotted 14-day slice d (not full prov_data) so danger zone & ceiling adapt cleanly
    actual_vals = pd.to_numeric(d["PM25"], errors="coerce").dropna() if "PM25" in d.columns else pd.Series(dtype=float)
    actual_max = float(actual_vals.max()) if not actual_vals.empty else 0.0
    if has_prob and not fore_only.empty:
        fore_max = float(fore_only["ci90_upper"].max()) * 1.08
    elif not fore.empty and "predicted" in fore.columns:
        pred_vals = pd.to_numeric(fore["predicted"], errors="coerce").dropna()
        fore_max = float(pred_vals.max()) * 1.1 if not pred_vals.empty else 0.0
    else:
        fore_max = 0.0
    y_max = max(150.0, actual_max * 1.1, fore_max)
    danger_y1 = max(500.0, y_max * 1.1)

    fig = go.Figure()

    # 1. Subtle Background Zones for Danger Levels
    fig.add_hrect(y0=37.5, y1=75, fillcolor=pal["zone_warn"], line_width=0, layer="below")
    fig.add_hrect(y0=75, y1=danger_y1, fillcolor=pal["zone_danger"], line_width=0, layer="below")

    actual_trace_name = "ค่าฝุ่นที่ผ่านมา" if simple_mode else "อดีต (Actual)"

    if has_prob and not fore.empty:
        # 2. 90% Outer Fan Band (CQR-ACI) — linear segments prevent spline overshoot
        fig.add_trace(go.Scatter(
            x=pd.concat([fore["Datetime"], fore["Datetime"].iloc[::-1]]),
            y=pd.concat([fore["ci90_upper"], fore["ci90_lower"].iloc[::-1]]),
            fill="toself",
            fillcolor=pal["fan90_fill"],
            line=dict(color="rgba(255,255,255,0)", shape="linear"),
            hoverinfo="skip",
            showlegend=True,
            name="เผื่อกรณีฝุ่นพุ่งสูง" if simple_mode else "ช่วงความเชื่อมั่น 90% (CQR-ACI)",
        ))

        # 3. 50% Inner Fan Band
        fig.add_trace(go.Scatter(
            x=pd.concat([fore["Datetime"], fore["Datetime"].iloc[::-1]]),
            y=pd.concat([fore["ci50_upper"], fore["ci50_lower"].iloc[::-1]]),
            fill="toself",
            fillcolor=pal["fan50_fill"],
            line=dict(color="rgba(255,255,255,0)", shape="linear"),
            hoverinfo="skip",
            showlegend=True,
            name="ช่วงที่มีโอกาสเกิดมาก" if simple_mode else "ช่วงความเชื่อมั่น 50%",
        ))

        # 4. Historical Actual (Linear segments prevent negative spline overshoot)
        fig.add_trace(go.Scatter(
            x=hist["Datetime"], y=hist["PM25"],
            name=actual_trace_name,
            line=dict(color=pal["actual_line"], width=3, shape="linear"),
            mode="lines",
            hovertemplate=(
                "<b>%{x|%d %b %H:%M}</b><br>ค่าฝุ่นที่วัดได้: %{y:.1f} µg/m³<extra></extra>"
                if simple_mode
                else "<b>%{x|%d %b %H:%M}</b><br>PM2.5 จริง: %{y:.1f} µg/m³<extra></extra>"
            ),
        ))

        # 5. Median Forecast Line (pm25_p50) with unified band hover
        pred_series = (
            pd.to_numeric(fore["predicted"], errors="coerce").fillna(fore["pm25_p50"])
            if "predicted" in fore.columns
            else fore["pm25_p50"]
        )
        customdata = np.column_stack([
            fore["ci50_lower"].to_numpy(dtype=float),
            fore["ci50_upper"].to_numpy(dtype=float),
            fore["ci90_lower"].to_numpy(dtype=float),
            fore["ci90_upper"].to_numpy(dtype=float),
            pred_series.to_numpy(dtype=float),
        ])
        if simple_mode:
            fore_name = "ค่าที่คาดการณ์"
            fore_hover = (
                "<b>%{x|%d %b %H:%M}</b><br>"
                "คาดว่า: <b>%{y:.0f} µg/m³</b><br>"
                "ช่วงที่เป็นไปได้: %{customdata[0]:.0f}–%{customdata[1]:.0f} µg/m³<br>"
                "กรณีสูงสุดที่ต้องระวัง: ถึง %{customdata[3]:.0f} µg/m³"
                "<extra></extra>"
            )
        else:
            fore_name = "พยากรณ์กลาง (Median P50)"
            fore_hover = (
                "<b>%{x|%d %b %H:%M}</b><br>"
                "พยากรณ์กลาง P50: %{y:.1f} µg/m³<br>"
                "ช่วง 50%: %{customdata[0]:.1f}–%{customdata[1]:.1f} µg/m³<br>"
                "ช่วง 90%: %{customdata[2]:.1f}–%{customdata[3]:.1f} µg/m³<br>"
                "พยากรณ์จุด (Point): %{customdata[4]:.1f} µg/m³"
                "<extra></extra>"
            )
        fig.add_trace(go.Scatter(
            x=fore["Datetime"], y=fore["pm25_p50"],
            name=fore_name,
            line=dict(color=pal["p50_line"], width=3.5, shape="linear"),
            mode="lines",
            customdata=customdata,
            hovertemplate=fore_hover,
        ))

        # 6. Peak Annotation strictly on forecast rows (never past anchor)
        peak_idx = fore_only["pm25_p50"].idxmax()
        peak_row = fore_only.loc[peak_idx]
        peak_text = (
            f"คาดว่าสูงสุด ~{float(peak_row['pm25_p50']):.0f} (อาจถึง {float(peak_row['ci90_upper']):.0f})"
            if simple_mode
            else f"สูงสุด P50: {float(peak_row['pm25_p50']):.0f} (90% ถึง {float(peak_row['ci90_upper']):.0f})"
        )
        fig.add_annotation(
            x=peak_row["Datetime"],
            y=float(peak_row["pm25_p50"]),
            text=peak_text,
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor=pal["accent"],
            ax=0,
            ay=-40,
            font=dict(color=pal["accent"], size=12, family="Prompt, sans-serif"),
            bgcolor=pal["accent_soft"],
            bordercolor=pal["accent"],
            borderwidth=1,
            borderpad=4,
            opacity=0.95,
        )
    else:
        # 2. Historical Actual (Linear segments prevent negative spline overshoot)
        fig.add_trace(go.Scatter(
            x=hist["Datetime"], y=hist["PM25"],
            name=actual_trace_name,
            line=dict(color=pal["actual_line"], width=3, shape="linear"),
            mode="lines",
            hovertemplate=(
                "<b>%{x|%d %b %H:%M}</b><br>ค่าฝุ่นที่วัดได้: %{y:.1f} µg/m³<extra></extra>"
                if simple_mode
                else "<b>%{x|%d %b %H:%M}</b><br>PM2.5 จริง: %{y:.1f} µg/m³<extra></extra>"
            )
        ))

        if not fore.empty and "predicted" in fore.columns:
            fore_pred_num = pd.to_numeric(fore["predicted"], errors="coerce")
            # 3. Legacy Confidence Band
            upper = fore_pred_num * 1.15
            lower = np.maximum(0.0, fore_pred_num * 0.85)
            fig.add_trace(go.Scatter(
                x=pd.concat([fore["Datetime"], fore["Datetime"].iloc[::-1]]),
                y=pd.concat([upper, lower.iloc[::-1]]),
                fill="toself",
                fillcolor=pal["band_fill"],
                line=dict(color="rgba(255,255,255,0)", shape="linear"),
                hoverinfo="skip",
                showlegend=True,
                name="ช่วงเผื่อความคลาดเคลื่อน" if simple_mode else "ช่วงความไม่แน่นอน"
            ))

            # 4. Forecast Line
            fig.add_trace(go.Scatter(
                x=fore["Datetime"], y=fore_pred_num,
                name="ค่าที่คาดการณ์" if simple_mode else "พยากรณ์ (Forecast)",
                line=dict(color=pal["forecast_line"], width=3.5, shape="linear"),
                fill="tozeroy",
                fillcolor=pal["fore_fill"],
                mode="lines",
                hovertemplate=(
                    "<b>%{x|%d %b %H:%M}</b><br>คาดว่า: %{y:.0f} µg/m³<br><extra></extra>"
                    if simple_mode
                    else "<b>%{x|%d %b %H:%M}</b><br>พยากรณ์: %{y:.1f} µg/m³<br><extra></extra>"
                )
            ))

            # 5. Highlight Peak Point on forecast slice (guarded against all-NaN)
            fore_only_num = (
                pd.to_numeric(fore_only["predicted"], errors="coerce")
                if not fore_only.empty and "predicted" in fore_only.columns
                else pd.Series(dtype=float)
            )
            if not fore_only_num.dropna().empty:
                peak_idx = fore_only_num.idxmax()
                peak_row = fore_only.loc[peak_idx]
                peak_val = float(fore_only_num.loc[peak_idx])
            elif not fore_pred_num.dropna().empty:
                peak_idx = fore_pred_num.idxmax()
                peak_row = fore.loc[peak_idx]
                peak_val = float(fore_pred_num.loc[peak_idx])
            else:
                peak_row = None
                peak_val = None

            if peak_row is not None and peak_val is not None and np.isfinite(peak_val):
                fig.add_annotation(
                    x=peak_row["Datetime"],
                    y=peak_val,
                    text=(
                        f"คาดว่าสูงสุด ~{peak_val:.0f} µg/m³"
                        if simple_mode
                        else f"สูงสุด {peak_val:.0f} µg/m³"
                    ),
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=2,
                    arrowcolor=pal["accent"],
                    ax=0,
                    ay=-40,
                    font=dict(color=pal["accent"], size=12, family="Prompt, sans-serif"),
                    bgcolor=pal["accent_soft"],
                    bordercolor=pal["accent"],
                    borderwidth=1,
                    borderpad=4,
                    opacity=0.95
                )

    # 6. 'Now' Vertical Line (Clean Slate Gray)
    fig.add_shape(
        type="line",
        x0=now, x1=now, y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color=pal["text_muted"], width=2, dash="dash"),
    )
    fig.add_annotation(
        x=now, y=1,
        xref="x", yref="paper",
        text=" ตอนนี้" if simple_mode else " ปัจจุบัน",
        showarrow=False,
        xanchor="left", yanchor="top",
        font=dict(color=pal["text_muted"], size=11, family="Prompt, sans-serif")
    )

    # 7. Threshold Lines (WCAG AA contrast in Light Mode, bright in Dark Mode)
    warn_color = "#fbbf24" if dark_mode else "#b45309"
    danger_color = "#f87171" if dark_mode else "#b91c1c"
    warn_label = "เริ่มมีผลต่อสุขภาพ (37.5)" if simple_mode else "เริ่มมีผลกระทบ (37.5)"
    danger_label = "มีผลต่อสุขภาพ (75)" if simple_mode else "อันตราย (75)"
    fig.add_hline(y=37.5, line_dash="dot", line_color=warn_color, line_width=1.5)
    fig.add_annotation(x=0.01, y=37.5, xref="paper", yref="y", text=warn_label, showarrow=False, font=dict(color=warn_color, size=10, family="Prompt, sans-serif"), yanchor="bottom")

    fig.add_hline(y=75, line_dash="dot", line_color=danger_color, line_width=1.5)
    fig.add_annotation(x=0.01, y=75, xref="paper", yref="y", text=danger_label, showarrow=False, font=dict(color=danger_color, size=10, family="Prompt, sans-serif"), yanchor="bottom")

    # 8. Clean Layout
    chart_prov = f"จ.{get_province_display_name(province)}" if simple_mode else province

    fig.update_layout(
        title=dict(
            text=f"แนวโน้มฝุ่น PM2.5 ล่วงหน้า 7 วัน — <b>{chart_prov}</b>",
            y=0.97,
            yanchor="top",
            font=dict(size=15 if simple_mode else 16, family="Prompt, 'Plus Jakarta Sans', sans-serif", color=pal["text_primary"])
        ),
        xaxis=dict(
            title="",
            showgrid=True,
            gridcolor=pal["grid_color"],
            gridwidth=1,
            griddash="solid",
            showline=False,
            zeroline=False,
            tickfont=dict(family="'Plus Jakarta Sans', 'Prompt', sans-serif", color=pal["text_muted"], size=11)
        ),
        yaxis=dict(
            title=dict(
                text="ปริมาณฝุ่น PM2.5 (µg/m³)",
                font=dict(family="Prompt, sans-serif", color=pal["text_muted"], size=12)
            ),
            showgrid=True,
            gridcolor=pal["grid_color"],
            gridwidth=1,
            showline=False,
            zeroline=False,
            tickfont=dict(family="'Plus Jakarta Sans', sans-serif", color=pal["text_muted"], size=11),
            range=[0, y_max]
        ),
        height=460,
        margin=dict(l=40, r=20, t=95, b=20),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            bordercolor=pal["border_card"],
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, family="Prompt, sans-serif", color=pal["text_body"])
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"])
    )

    return fig


# ─── Section 2: Alert System ──────────────────────────────────────────────────

def _render_institutional_action_cards(
    pm25_max: float,
    pal: dict,
    *,
    ci90_upper_max: float | None = None,
    dark_mode: bool = False,
) -> None:
    """Render 3 institutional alert guidance cards aligned to Air4Thai two-tier (37.5 / 75.0) risk."""
    p50_val = float(pm25_max) if pm25_max is not None and np.isfinite(float(pm25_max)) else 0.0
    u90_val = (
        float(ci90_upper_max)
        if ci90_upper_max is not None and np.isfinite(float(ci90_upper_max))
        else p50_val
    )
    tier_code, _ = classify_risk_tier(p50_val, u90_val)
    is_red = tier_code == "CONFIRMED_RED"
    is_watch_red = tier_code == "WATCH_RED"
    is_orange = tier_code == "CONFIRMED_ORANGE"
    is_watch_orange = tier_code == "WATCH_ORANGE"

    c_red = "#f87171" if dark_mode else "#b91c1c"
    c_orange = "#fb923c" if dark_mode else "#c2410c"
    c_amber = "#fbbf24" if dark_mode else "#b45309"
    c_green = "#34d399" if dark_mode else "#047857"

    if is_red:
        status_label, border_active = "⚠️ แจ้งเตือนระดับสูง", c_red
    elif is_watch_red:
        status_label, border_active = "⚠️ เฝ้าระวังระดับสูง (Watch)", c_red
    elif is_orange:
        status_label, border_active = "🟠 แจ้งเตือนระดับส้ม (≥37.5)", c_orange
    elif is_watch_orange:
        status_label, border_active = "⚠️ เฝ้าระวังเกินเกณฑ์ (Watch)", c_amber
    else:
        status_label, border_active = "✅ ปกติและปลอดภัย", c_green

    is_any_alert = tier_code != "NORMAL"

    groups = [
        {
            "title": "🏥 โรงพยาบาล & คลินิก",
            "alert": is_any_alert,
            "alert_actions": [
                "เตรียมรับผู้ป่วยโรคระบบทางเดินหายใจเพิ่ม",
                "เพิ่มสต็อกยาพ่น / หน้ากาก N95",
                "แจ้งแผนกฉุกเฉินเตรียมพร้อม" if (is_red or is_watch_red) else "จัดเตรียมห้องปลอดฝุ่นและคลินิกมลพิษ",
            ],
            "normal_actions": [
                "ให้บริการผู้ป่วยและคลินิกระบบทางเดินหายใจตามปกติ",
                "คงคลังหน้ากาก N95 และยาพ่นให้อยู่ในเกณฑ์พร้อมใช้",
                "ติดตามพยากรณ์ฝุ่นล่วงหน้า 24–72 ชม. เป็นประจำ",
            ],
        },
        {
            "title": "🏫 โรงเรียน & มหาวิทยาลัย",
            "alert": is_any_alert,
            "alert_actions": [
                "ยกเลิก / เลื่อนกิจกรรมกีฬากลางแจ้ง",
                "แจ้งผู้ปกครองและนักเรียน",
                "ตรวจสอบระบบกรองอากาศ HEPA",
            ],
            "normal_actions": [
                "จัดกิจกรรมการเรียนและกีฬากลางแจ้งได้ตามปกติ",
                "เปิดระบายอากาศในห้องเรียนอย่างสม่ำเสมอ",
                "สังเกตอาการนักเรียนกลุ่มโรคภูมิแพ้หรือหอบหืดเป็นระยะ",
            ],
        },
        {
            "title": "👴 กลุ่มเสี่ยง (เด็ก / สูงอายุ / ผู้ป่วย)",
            "alert": is_any_alert,
            "alert_actions": [
                "อยู่ในอาคาร ปิดหน้าต่างและประตู",
                "สวมหน้ากาก N95 หากออกนอกบ้าน",
                "หลีกเลี่ยงออกกำลังกายกลางแจ้ง",
            ],
            "normal_actions": [
                "ทำกิจกรรมประจำวันนอกบ้านได้ตามปกติ",
                "พกยาประจำตัวและสังเกตอาการเมื่ออากาศเปลี่ยนแปลง",
                "เช็คค่าฝุ่นล่วงหน้าก่อนเดินทางหรือออกกำลังกาย",
            ],
        },
    ]

    cols = st.columns(3)
    for col, g in zip(cols, groups):
        is_alert = bool(g["alert"])
        border = border_active if is_alert else c_green
        status = status_label if is_alert else "✅ ปกติและปลอดภัย"
        actions = g["alert_actions"] if is_alert else g["normal_actions"]
        li = "".join(
            f"<li style='margin: 8px 0; color: {pal['text_body']}; font-size: 13px; line-height: 1.5; list-style-type: none; display: flex; align-items: flex-start; gap: 8px; font-weight: 500;'>"
            f"<span style='color: {border}; font-size: 10px; margin-top: 1px;'>◆</span><span>{a}</span></li>"
            for a in actions
        )
        with col:
            st.markdown(
                clean_html(f"""
                <div class="premium-card" style="background: {pal['bg_card_solid']}; border-top: 4px solid {border}; min-height: 200px; display: flex; flex-direction: column; justify-content: flex-start;">
                  <div style="margin-bottom: 12px;">
                    <span style="background: {border}18; color: {border}; font-size: 10px; font-weight: 800;
                                 padding: 4px 12px; border-radius: 9999px; display: inline-block; letter-spacing: 0.5px; white-space: nowrap;">{status}</span>
                  </div>
                  <b style="font-size: 15px; color: {pal['text_primary']}; font-family: 'Prompt', sans-serif; font-weight: 700; margin-bottom: 6px; display: block;">{g["title"]}</b>
                  <ul style="padding: 0; margin: 6px 0 0; font-family: 'Prompt', sans-serif;">
                    {li}
                  </ul>
                </div>
                """),
                unsafe_allow_html=True,
            )


def render_simple_air_summary(
    province: str,
    pm25_now: float,
    diff_24h: float,
    p50_max_24h: float | None,
    ci90_upper_max_24h: float | None,
    temp_now: float,
    rh_now: float,
    wind_deg: float,
    updated_dt: pd.Timestamp | None = None,
    dark_mode: bool = False,
) -> None:
    """Render citizen-friendly Air Quality Verdict Card + 4 daily-life action cards."""
    pal = get_theme_palette(dark_mode)
    prov_th = get_province_display_name(province)

    has_fore = p50_max_24h is not None and np.isfinite(float(p50_max_24h))
    fore_peak = float(p50_max_24h) if has_fore else float(pm25_now)
    worst_pm25 = max(float(pm25_now), fore_peak)

    info_now = pm25_level_info(float(pm25_now), dark_mode=dark_mode)
    info_fore = pm25_level_info(fore_peak, dark_mode=dark_mode)
    info_worst = pm25_level_info(worst_pm25, dark_mode=dark_mode)
    sty_now = pcd_badge_style(info_now["hex_color"], dark_mode=dark_mode)
    sty_fore = pcd_badge_style(info_fore["hex_color"], dark_mode=dark_mode)
    sty_worst = pcd_badge_style(info_worst["hex_color"], dark_mode=dark_mode)

    if abs(diff_24h) < 0.5:
        diff_color = pal["text_muted"]
        diff_txt = "➡️ ใกล้เคียงเมื่อวาน"
    elif diff_24h > 0:
        diff_color = "#f87171" if dark_mode else "#b91c1c"
        diff_txt = f"📈 สูงขึ้น {diff_24h:.1f} จากเมื่อวาน"
    else:
        diff_color = "#34d399" if dark_mode else "#047857"
        diff_txt = f"📉 ลดลง {abs(diff_24h):.1f} จากเมื่อวาน"

    watch_callout_html = ""
    has_upper = ci90_upper_max_24h is not None and np.isfinite(float(ci90_upper_max_24h))
    if has_fore:
        peak_html = (
            f"คาดว่าสูงสุด 24 ชม. ข้างหน้า "
            f"<b style=\"color: {sty_fore['text_accent']}; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 16px;\">~{fore_peak:.0f}</b> µg/m³"
            f" · <span style=\"color: {sty_fore['text_accent']}; font-weight: 700;\">{format_thai_aqi_short(info_fore)}</span>"
        )
        if has_upper and float(ci90_upper_max_24h) > fore_peak + 1.0:
            u90_val = float(ci90_upper_max_24h)
            info_u90 = pm25_level_info(u90_val, dark_mode=dark_mode)
            sty_u90 = pcd_badge_style(info_u90["hex_color"], dark_mode=dark_mode)
            peak_html += (
                f" <span style=\"background: {sty_u90['bg']}; color: {sty_u90['fg']}; "
                f"border: 1px solid {sty_u90['border']}; font-size: 11.5px; font-weight: 800; "
                f"padding: 2px 9px; border-radius: 9999px; margin-left: 6px; "
                f"display: inline-block; white-space: nowrap;\">"
                f"อาจพุ่งได้ถึง {u90_val:.0f} ({format_thai_aqi_short(info_u90)})</span>"
            )
        if has_upper and float(ci90_upper_max_24h) >= 37.5 and worst_pm25 < 37.5:
            tier_code, _ = classify_risk_tier(fore_peak, float(ci90_upper_max_24h))
            w_label, w_color = risk_tier_badge(tier_code, simple_mode=True, dark_mode=dark_mode)
            watch_callout_html = (
                f"<div style=\"margin-top: 8px; font-size: 13px; color: {w_color}; "
                f"background: {w_color}14; border: 1px solid {w_color}38; "
                f"padding: 7px 12px; border-radius: 10px; font-weight: 700; display: inline-block;\">"
                f"{w_label}: ค่าฝุ่นมีโอกาสพุ่งเกิน 37.5 µg/m³ ใน 24 ชม. ข้างหน้า กลุ่มเสี่ยงควรพกหน้ากาก N95 เผื่อไว้"
                f"</div>"
            )
    else:
        peak_html = "กำลังประมวลผลค่าคาดการณ์ล่วงหน้า 24 ชม."

    wind_label, wind_arrow = wind_deg_to_thai(wind_deg)
    updated_txt = f" · อัปเดต {format_thai_datetime(updated_dt)}" if updated_dt is not None else ""
    weather_strip = f"🌡️ {temp_now:.1f}°C &nbsp;·&nbsp; 💧 ความชื้น {rh_now:.0f}% &nbsp;·&nbsp; {wind_arrow} ลมจาก{wind_label}"

    st.markdown(
        clean_html(f"""
        <div class="simple-verdict-card" style="background: {pal['bg_card']};
                    border: 1px solid {pal['border_card']};
                    border-left: 7px solid {info_now['hex_color']};
                    box-shadow: {pal['shadow_card']};
                    padding: 24px 28px;
                    border-radius: 18px;
                    margin-bottom: 18px;
                    font-family: 'Prompt', sans-serif;">
          <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 18px;">
            <div style="flex: 1 1 320px;">
              <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']};">ค่าฝุ่น PM2.5 ตอนนี้ · จ.{prov_th}{updated_txt}</span>
                {render_pcd_pill_html(info_now, dark_mode=dark_mode, include_aqi=True, font_size_px=12)}
              </div>
              <div style="display: flex; flex-wrap: wrap; align-items: baseline; gap: 14px; margin: 6px 0 10px;">
                <div>
                  <span style="font-size: 46px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; line-height: 1;">{pm25_now:.1f}</span>
                  <span style="font-size: 14px; font-weight: 600; color: {pal['text_muted']}; margin-left: 4px;">µg/m³</span>
                </div>
                <span style="font-size: 13px; font-weight: 700; color: {diff_color};">{diff_txt}</span>
              </div>
              <div style="font-size: 14px; color: {pal['text_body']}; font-weight: 500; margin-bottom: 8px;">
                {peak_html}
              </div>
              <div style="font-size: 14px; color: {pal['text_primary']}; font-weight: 600; background: {sty_worst['tint_bg']};
                          border: 1px solid {sty_worst['border']}; padding: 9px 14px; border-radius: 10px; display: inline-block;">
                💡 <b>คำแนะนำวันนี้:</b> {info_worst['advice_th']}
              </div>
              {watch_callout_html}
            </div>
            <div style="text-align: center; min-width: 120px;">
              <div style="font-size: 54px; background: {sty_now['tint_bg']}; width: 92px; height: 92px; margin: 0 auto 8px;
                          display: flex; align-items: center; justify-content: center; border-radius: 50%; border: 2px solid {sty_now['border']};">
                {info_now['emoji']}
              </div>
              <div style="font-size: 12px; color: {sty_now['text_accent']}; font-weight: 800;">{format_thai_aqi_short(info_now)}</div>
              <div style="font-size: 11px; color: {pal['text_muted']}; font-weight: 600;">เกณฑ์ คพ. (Thai PCD)</div>
            </div>
          </div>
          <div style="margin-top: 14px; padding-top: 12px; border-top: 1px solid {pal['border_subtle']};
                      font-size: 13px; color: {pal['text_muted']}; font-weight: 500;">
            {weather_strip}
          </div>
          <div style="margin-top: 6px; font-size: 11.5px; color: {pal['text_muted']};">
            {HOURLY_AQI_DISCLAIMER_TH}
          </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    action_cards = get_daily_action_cards(worst_pm25, dark_mode=dark_mode)
    cols = st.columns(4)
    for col, card in zip(cols, action_cards):
        c_col = card["color"]
        badge_sty = pcd_badge_style(c_col, dark_mode=dark_mode)
        with col:
            st.markdown(
                clean_html(f"""
                <div class="action-mini-card" style="background: {pal['bg_card']};
                            border: 1px solid {pal['border_card']};
                            border-top: 4px solid {c_col};
                            border-radius: 14px;
                            padding: 16px;
                            min-height: 150px;
                            box-shadow: {pal['shadow_card']};
                            font-family: 'Prompt', sans-serif;">
                  <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 8px;">
                    <span style="font-size: 22px; line-height: 1;">{card['icon']}</span>
                    <span style="background: {badge_sty['bg']}; color: {badge_sty['fg']}; border: 1px solid {badge_sty['border']}; font-size: 11px; font-weight: 800;
                                 padding: 3px 10px; border-radius: 9999px; white-space: nowrap;">{card['badge']}</span>
                  </div>
                  <div style="font-size: 14px; font-weight: 700; color: {pal['text_primary']}; margin-bottom: 6px;">{card['title']}</div>
                  <div style="font-size: 12.5px; color: {pal['text_body']}; line-height: 1.5; font-weight: 500;">{card['summary']}</div>
                </div>
                """),
                unsafe_allow_html=True,
            )

    with st.expander("🏥 คำแนะนำสำหรับโรงพยาบาลและโรงเรียน", expanded=False):
        _render_institutional_action_cards(
            worst_pm25,
            pal,
            ci90_upper_max=ci90_upper_max_24h if has_upper else None,
            dark_mode=dark_mode,
        )


def render_alert_section(
    pm25_max: float,
    province: str = "",
    pm25_trend: float = 0.0,
    dark_mode: bool = False,
    *,
    p50_max: float | None = None,
    ci90_upper_max: float | None = None,
    prob_gt_37_5_max: float | None = None,
    prob_gt_75_0_max: float | None = None,
):
    """Overall alert banner (Thai PCD 2023 + CQR-ACI Two-Tier Risk + display-only exceedance probs) + 3 institutional cards."""
    pal = get_theme_palette(dark_mode)
    has_prob = (
        p50_max is not None
        and ci90_upper_max is not None
        and np.isfinite(float(p50_max))
        and np.isfinite(float(ci90_upper_max))
    )
    headline_val = float(p50_max) if has_prob else float(pm25_max)
    info = pm25_level_info(headline_val, dark_mode=dark_mode)
    sty = pcd_badge_style(info["hex_color"], dark_mode=dark_mode)
    trend_icon = "📈" if pm25_trend > 2 else "📉" if pm25_trend < -2 else "➡️"
    trend_txt = (
        f"{trend_icon} แนวโน้ม "
        f"{'สูงขึ้น' if pm25_trend > 0 else 'ต่ำลง'} "
        f"{abs(pm25_trend):.1f} µg/m³ เทียบกับสัปดาห์ก่อน"
    )

    tier_badge_html = ""
    prob_chips_html = ""
    border_color = info["hex_color"]
    peak_detail_html = (
        f"ความเสี่ยงสูงสุดในอีก 7 วันข้างหน้า: "
        f"<b style=\"color: {sty['text_accent']}; font-size: 16px; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; background: {sty['tint_bg']}; padding: 2px 8px; border-radius: 6px; border: 1px solid {sty['border']};\">{headline_val:.1f} µg/m³</b>"
    )

    if has_prob:
        p50_v = float(p50_max)
        u90_v = float(ci90_upper_max)
        tier_code, _ = classify_risk_tier(p50_v, u90_v)
        t_lbl, t_col = risk_tier_badge(tier_code, simple_mode=False, dark_mode=dark_mode)
        if tier_code != "NORMAL":
            border_color = t_col
        tier_badge_html = (
            f"<span style=\"background: {t_col}18; color: {t_col}; border: 1px solid {t_col}40; "
            f"font-size: 12px; font-weight: 800; padding: 3px 12px; border-radius: 9999px; white-space: nowrap;\">"
            f"CQR-ACI: {t_lbl}</span>"
        )
        peak_detail_html = (
            f"สูงสุด 7 วัน — ค่ากลาง P50: "
            f"<b style=\"color: {sty['text_accent']}; font-size: 16px; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; background: {sty['tint_bg']}; padding: 2px 8px; border-radius: 6px; border: 1px solid {sty['border']};\">{p50_v:.1f}</b> µg/m³ "
            f"· ขอบบน 90% (CI90): "
            f"<b style=\"color: {border_color}; font-size: 15px; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800;\">{u90_v:.1f} µg/m³</b>"
        )
        p37_txt = format_prob_display(prob_gt_37_5_max)
        p75_txt = format_prob_display(prob_gt_75_0_max)
        prob_parts = []
        if p37_txt:
            prob_parts.append(f"P(PM2.5 &gt; 37.5): <b>{p37_txt}</b>")
        if p75_txt:
            prob_parts.append(f"P(PM2.5 &gt; 75.0): <b>{p75_txt}</b>")
        if prob_parts:
            prob_chips_html = (
                f"<div style=\"margin-top: 8px; font-size: 12.5px; color: {pal['text_secondary']}; display: flex; flex-wrap: wrap; align-items: center; gap: 10px;\">"
                f"<span style=\"background: {pal['accent_soft']}; color: {pal['accent']}; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 11px;\">ข้อมูลประกอบ (Display-only)</span>"
                f"<span>{' &nbsp;|&nbsp; '.join(prob_parts)}</span>"
                f"</div>"
            )

    st.markdown(
        clean_html(f"""
        <div style="background: {pal['bg_card']};
                    border: 1px solid {pal['border_card']};
                    border-left: 6px solid {border_color};
                    box-shadow: {pal['shadow_card']};
                    padding: 24px 28px;
                    border-radius: 16px;
                    margin-bottom: 28px;
                    display: flex;
                    flex-wrap: wrap;
                    gap: 16px;
                    justify-content: space-between;
                    align-items: center;
                    backdrop-filter: blur(10px);
                    font-family: 'Prompt', sans-serif;">
          <div style="flex: 1 1 320px;">
            <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 10px;">
              <h2 style="margin: 0; color: {sty['text_accent']}; font-family: 'Prompt', sans-serif; font-size: 20px; font-weight: 800; display: flex; align-items: center; gap: 8px;">
                 {info['emoji']} {info['level_th']}
              </h2>
              {render_pcd_pill_html(info, dark_mode=dark_mode, include_aqi=True, font_size_px=12)}
              {tier_badge_html}
            </div>
            <p style="margin: 10px 0 0; color: {pal['text_body']}; font-size: 14px; font-weight: 500; line-height: 1.6;">
              {peak_detail_html}
              &nbsp;|&nbsp; <span style="font-weight: 600; color: {pal['text_secondary']}; font-size: 13px;">{trend_txt}</span>
            </p>
            {prob_chips_html}
            <div style="margin: 12px 0 0; color: {pal['text_muted']}; font-size: 13px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px;">
              <span style="background: {sty['bg']}; border: 1px solid {sty['border']}; padding: 3px 10px; border-radius: 6px; font-weight: 800; color: {sty['fg']}; font-size: 11px; text-transform: uppercase;">คำแนะนำ</span>
              <span style="color: {pal['text_body']}; font-weight: 500;">{info['advice_th']}</span>
            </div>
            <div style="margin-top: 8px; font-size: 11.5px; color: {pal['text_muted']};">
              {HOURLY_AQI_DISCLAIMER_TH}
            </div>
          </div>
          <div style="font-size: 52px; background: {sty['tint_bg']}; width: 84px; height: 84px; display: flex; align-items: center; justify-content: center; border-radius: 50%; border: 2px solid {sty['border']};">
            {info['emoji']}
          </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    _render_institutional_action_cards(
        headline_val,
        pal,
        ci90_upper_max=float(ci90_upper_max) if has_prob else None,
        dark_mode=dark_mode,
    )


# ─── Section 3: Hotspot Priority Map ─────────────────────────────────────────

# Multi-vertex polygon covering non-Northern Thailand (Central/NE/East/West/South)
# merged with exact northern_8_provinces.geojson so Shan State (Myanmar) and Bokeo/Luang Prabang (Laos)
# are accurately classified as Cross-border while non-Northern Thai provinces remain Thailand.
_THAILAND_REST_COORDS: tuple[tuple[float, float], ...] = (
    (98.00, 17.25), (98.55, 17.35), (99.20, 17.65), (99.95, 17.90),
    (100.80, 18.05), (101.15, 17.80), (101.65, 18.18), (102.18, 18.05),
    (102.65, 17.89), (103.10, 18.05), (103.65, 18.38), (104.10, 18.25),
    (104.55, 17.80), (104.80, 17.10), (104.72, 16.55), (105.05, 16.20),
    (105.55, 15.55), (105.62, 14.50), (105.05, 14.32), (104.25, 14.35),
    (103.30, 14.38), (102.78, 14.12), (102.50, 13.45), (102.60, 12.85),
    (102.92, 11.65), (102.30, 12.10), (101.40, 12.60), (100.90, 12.65),
    (100.85, 13.45), (100.05, 13.40), (99.95, 12.50), (99.90, 11.50),
    (99.25, 10.25), (99.85, 9.10), (100.40, 7.55), (101.20, 6.85),
    (102.08, 6.22), (101.85, 5.75), (101.08, 5.62), (100.65, 6.40),
    (100.12, 6.50), (99.65, 7.30), (98.85, 8.00), (98.25, 8.55),
    (98.40, 9.85), (99.05, 10.90), (99.25, 12.40), (98.95, 13.95),
    (98.25, 15.10), (98.75, 15.95), (98.54, 16.71), (97.70, 17.40),
    (98.00, 17.25),
)


@functools.lru_cache(maxsize=1)
def _load_thailand_polygon():
    """Return cached Shapely geometry uniting exact northern_8_provinces.geojson + Thailand outline."""
    geoms = [Polygon(_THAILAND_REST_COORDS)]
    geojson_path = REPO_ROOT / GEOJSON_PATH_REL
    if geojson_path.exists():
        try:
            payload = json.loads(geojson_path.read_text(encoding="utf-8"))
            for feat in payload.get("features", []):
                geom_dict = feat.get("geometry")
                if geom_dict:
                    geoms.append(shape(geom_dict))
        except Exception:
            pass
    return shapely.union_all(geoms)


def _classify_country_series(
    lat_series: pd.Series,
    lon_series: pd.Series,
    *,
    simple_mode: bool = False,
) -> pd.Series:
    """Vectorized polygon classification: Thailand vs Cross-border (Myanmar/Laos/Cambodia)."""
    lats = pd.to_numeric(lat_series, errors="coerce").to_numpy(dtype=float)
    lons = pd.to_numeric(lon_series, errors="coerce").to_numpy(dtype=float)
    th_geom = _load_thailand_polygon()
    in_th = shapely.contains_xy(th_geom, lons, lats)
    th_lbl = "ในประเทศไทย" if simple_mode else "Thailand"
    cb_lbl = "ประเทศเพื่อนบ้าน" if simple_mode else "Cross-border"
    return pd.Series(np.where(in_th, th_lbl, cb_lbl), index=lat_series.index)


def plot_hotspot_priority_map(
    firms_df: pd.DataFrame,
    province: str,
    wind_deg: float = 0.0,
    top_n: int = 20,
    dark_mode: bool = False,
    simple_mode: bool = False,
) -> go.Figure:
    """
    Hotspot map with priority score:
        priority = frp × (0.5 + wind_alignment) / (distance_km + 10)

    High priority = intense fire + close to province + upwind position.
    Top-N hotspots are highlighted with yellow rings.
    """
    pal = get_theme_palette(dark_mode)
    coords = PROVINCE_COORDS.get(province) or PROVINCE_COORDS["Chiang Mai"]
    cx, cy = float(coords["lat"]), float(coords["lon"])
    prov_label = f"จ.{get_province_display_name(province)}" if simple_mode else province

    def _build_empty_map() -> go.Figure:
        fig_empty = go.Figure()
        # Use mode="markers" (circle layer) so MapLibre does not fetch missing maki/CARTO glyph assets
        fig_empty.add_trace(go.Scattermap(
            lat=[cx], lon=[cy],
            mode="markers",
            marker=dict(size=22, color="#ffffff", opacity=0.9),
            hoverinfo="skip",
            showlegend=False,
        ))
        fig_empty.add_trace(go.Scattermap(
            lat=[cx], lon=[cy],
            mode="markers",
            marker=dict(size=14, color=pal["accent"]),
            hovertext=[f"📍 {prov_label}"],
            hovertemplate="<b>%{hovertext}</b><extra></extra>",
            name=f"📍 {prov_label}",
        ))
        empty_title = (
            f"🗺️ แผนที่ไฟป่า & จุดความร้อน — {prov_label} (ไม่พบจุดความร้อนในช่วงเวลานี้)"
            if simple_mode
            else f"🗺️ แผนที่จุดความร้อน & ลำดับความสำคัญ — {province} (ไม่พบจุดความร้อน)"
        )
        fig_empty.update_layout(
            title=dict(
                text=empty_title,
                font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
            ),
            map=dict(
                style=pal["mapbox_style"],
                center={"lat": cx, "lon": cy},
                zoom=6,
            ),
            height=540,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
            legend=dict(orientation="h", y=-0.06, font=dict(family="Prompt, sans-serif", color=pal["text_body"])),
        )
        return fig_empty

    if firms_df is None or firms_df.empty:
        return _build_empty_map()

    df = firms_df.copy()
    if not {"latitude", "longitude"}.issubset(df.columns):
        return _build_empty_map()

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"]).copy()
    if df.empty:
        return _build_empty_map()

    if "frp" in df.columns:
        df["frp"] = pd.to_numeric(df["frp"], errors="coerce").fillna(0.0)
    else:
        df["frp"] = 0.0

    # Polygon-based Cross-border Hotspot identification (northern_8_provinces.geojson + Thailand outline)
    df["country"] = _classify_country_series(
        df["latitude"], df["longitude"], simple_mode=simple_mode
    )

    # Haversine distance to province centroid
    df["distance_km"] = _haversine_km(df["latitude"], df["longitude"], cx, cy)

    # Wind alignment with cos(lat) meridian scaling: hotspots upwind of province score higher
    dlon_scaled = (df["longitude"] - cy) * np.cos(np.radians(cx))
    bearing = np.degrees(np.arctan2(dlon_scaled, df["latitude"] - cx)) % 360.0
    angle_diff = np.abs(((bearing - float(wind_deg) + 180.0) % 360.0) - 180.0)
    wind_factor = (1.0 + np.cos(np.radians(angle_diff))) / 2.0  # 0=downwind → 1=upwind

    df["priority_score"] = (df["frp"].clip(lower=0.0) * (0.5 + wind_factor)) / (df["distance_km"] + 10.0)
    marker_sizes = df["frp"].clip(lower=1.0, upper=400.0).to_numpy(dtype=float)

    map_labels = (
        {"priority_score": "ระดับผลกระทบ", "frp": "ความรุนแรงไฟ", "distance_km": "ระยะห่าง (กม.)", "country": "พื้นที่"}
        if simple_mode
        else {"priority_score": "คะแนนความสำคัญ", "frp": "FRP (MW)", "distance_km": "ระยะ (กม.)", "country": "ประเทศ"}
    )
    map_title = (
        f"🗺️ แผนที่ไฟป่า & จุดความร้อนใกล้ {prov_label}"
        if simple_mode
        else f"🗺️ แผนที่จุดความร้อน & ลำดับความสำคัญ — {province}"
    )

    fig = px.scatter_map(
        df,
        lat="latitude", lon="longitude",
        color="priority_score",
        size=marker_sizes,
        color_continuous_scale="YlOrRd",
        size_max=18,
        zoom=6,
        center={"lat": cx, "lon": cy},
        map_style=pal["mapbox_style"],
        hover_data={
            "latitude": False, "longitude": False,
            "priority_score": ":.2f" if simple_mode else ":.3f",
            "frp": ":.1f",
            "distance_km": ":.0f",
            "country": True,
        },
        labels=map_labels,
        title=map_title,
    )

    # Yellow rings around Top-N priority hotspots
    top = df.nlargest(top_n, "priority_score")
    fig.add_trace(go.Scattermap(
        lat=top["latitude"], lon=top["longitude"],
        mode="markers",
        marker=dict(size=22, color=pal["hotspot_ring"]),
        name=(
            f"🎯 จุดเผาที่ต้องเฝ้าระวังใกล้พื้นที่ ({top_n} จุดสำคัญ)"
            if simple_mode
            else f"🎯 Top {top_n} เป้าหมายดับไฟ"
        ),
        hoverinfo="skip",
    ))

    # Province centroid marker (circle layer avoids MapLibre symbol icon/glyph 404s)
    fig.add_trace(go.Scattermap(
        lat=[cx], lon=[cy],
        mode="markers",
        marker=dict(size=22, color="#ffffff", opacity=0.9),
        hoverinfo="skip",
        showlegend=False,
    ))
    fig.add_trace(go.Scattermap(
        lat=[cx], lon=[cy],
        mode="markers",
        marker=dict(size=14, color=pal["accent"]),
        hovertext=[f"📍 {prov_label}"],
        hovertemplate="<b>%{hovertext}</b><extra></extra>",
        name=f"📍 {prov_label}",
    ))

    fig.update_layout(
        height=540,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        title=dict(font=dict(color=pal["text_primary"], family="Prompt, sans-serif")),
        legend=dict(orientation="h", y=-0.06, font=dict(family="Prompt, sans-serif", color=pal["text_body"])),
        coloraxis_colorbar=dict(
            title=dict(
                text="ระดับผลกระทบ" if simple_mode else "Priority",
                font=dict(family="Prompt, sans-serif", color=pal["text_primary"])
            ),
            tickfont=dict(color=pal["text_muted"]),
            thickness=12
        ),
    )
    return fig


# ─── Section 4: SHAP Explainability ──────────────────────────────────────────

def _resolve_shap_target(
    model,
    X_single: pd.DataFrame,
    horizon_h: int | None = None,
) -> tuple[object | None, float, list[str] | None]:
    """Resolve a single XGBRegressor and residual baseline offset from a model or bundle dict."""
    if model is None:
        return None, 0.0, None
    if not isinstance(model, dict):
        return model, 0.0, None

    model_type = str(model.get("model_type", "recursive"))
    models_map = model.get("models") or {}
    if not isinstance(models_map, dict) or not models_map:
        return None, 0.0, None

    target_model = None
    if model_type == "direct_residual" or len(models_map) > 1:
        h_val = horizon_h
        if h_val is None and "horizon_h" in X_single.columns:
            raw_h = pd.to_numeric(X_single["horizon_h"].iloc[-1], errors="coerce")
            if pd.notna(raw_h) and np.isfinite(raw_h):
                h_val = int(round(float(raw_h)))
        if h_val is not None and int(h_val) >= 1:
            buckets = model.get("horizon_buckets") or HORIZON_BUCKETS
            try:
                bucket_name = get_horizon_bucket(int(h_val), buckets)
                target_model = models_map.get(bucket_name)
            except (ValueError, KeyError):
                target_model = None
    if target_model is None:
        target_model = next((m for m in models_map.values() if m is not None), None)
    if target_model is None:
        return None, 0.0, None

    base_offset = 0.0
    if model_type == "direct_residual" and "diurnal_baseline_pm25" in X_single.columns:
        raw_db = pd.to_numeric(X_single["diurnal_baseline_pm25"].iloc[-1], errors="coerce")
        if pd.notna(raw_db) and np.isfinite(raw_db):
            base_offset = float(raw_db)
    elif model_type == "residual_recursive" and "pm25_lag_24h" in X_single.columns:
        raw_lag = pd.to_numeric(X_single["pm25_lag_24h"].iloc[-1], errors="coerce")
        if pd.notna(raw_lag) and np.isfinite(raw_lag):
            base_offset = float(raw_lag)

    feat_order = model.get("feature_list")
    return target_model, base_offset, (list(feat_order) if feat_order else None)


def _compute_shap(model, X_row: pd.DataFrame, horizon_h: int | None = None):
    """Compute SHAP values for a single row from a model or Phase 2 bundle. Returns (shap_values, base_val) or (None, None)."""
    try:
        import shap
    except ImportError:
        return None, None
    if model is None or X_row is None or X_row.empty:
        return None, None

    X_single = X_row.iloc[[-1]].copy() if len(X_row) > 1 else X_row.copy()
    target_model, base_offset, feat_order = _resolve_shap_target(
        model, X_single, horizon_h=horizon_h
    )
    if target_model is None:
        return None, None

    if feat_order and set(feat_order).issubset(X_single.columns):
        X_single = X_single[feat_order]

    expected_n = getattr(target_model, "n_features_in_", None)
    if expected_n is not None and X_single.shape[1] != int(expected_n):
        return None, None

    try:
        explainer = shap.TreeExplainer(target_model)
        shap_values = explainer.shap_values(X_single)
        expected_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        sv = np.asarray(shap_values, dtype=float).reshape(-1)
        base_val = float(base_offset + expected_val)
    except Exception:
        return None, None
    return sv, base_val


def _select_precomputed_shap_rows(
    precomputed_shap: pd.DataFrame | None,
    province: str | None,
    target_datetime: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, str]:
    """Filter precomputed SHAP DataFrame for a province and single target_datetime."""
    if (
        precomputed_shap is None
        or precomputed_shap.empty
        or province is None
        or "Province" not in precomputed_shap.columns
    ):
        return pd.DataFrame(), ""

    prov_shap = precomputed_shap[precomputed_shap["Province"] == province].copy()
    if prov_shap.empty:
        return pd.DataFrame(), ""

    explained_dt_str = ""
    if "target_datetime" in prov_shap.columns and prov_shap["target_datetime"].notna().any():
        prov_shap["_target_dt"] = pd.to_datetime(prov_shap["target_datetime"], errors="coerce")
        valid_dt = prov_shap["_target_dt"].dropna()
        if not valid_dt.empty:
            chosen_dt = None
            if target_datetime is not None:
                parsed_target = pd.to_datetime(target_datetime, errors="coerce")
                if pd.notna(parsed_target) and (prov_shap["_target_dt"] == parsed_target).any():
                    chosen_dt = parsed_target
            if chosen_dt is None:
                chosen_dt = valid_dt.max()
            prov_shap = prov_shap[prov_shap["_target_dt"] == chosen_dt].copy()
            explained_dt_str = f"{pd.Timestamp(chosen_dt).strftime('%d %b %Y %H:%M')} ICT"

    return prov_shap, explained_dt_str


def plot_shap_waterfall(
    model,
    X_latest: pd.DataFrame,
    feature_names: list,
    precomputed_shap: pd.DataFrame = None,
    province: str = None,
    target_datetime: str | pd.Timestamp | None = None,
    dark_mode: bool = False,
    horizon_h: int | None = None,
) -> go.Figure | None:
    """
    SHAP waterfall bar chart for the explained forecast row.
    Red bars = features pushing PM2.5 higher.
    Green bars = features pushing PM2.5 lower.
    """
    pal = get_theme_palette(dark_mode)
    sv = None
    base_val = 0.0
    final_pred = 0.0
    feat_df = pd.DataFrame()
    explained_dt_str = ""

    # 1. Try to use precomputed data
    prov_shap, explained_dt_str = _select_precomputed_shap_rows(
        precomputed_shap, province, target_datetime=target_datetime
    )
    if not prov_shap.empty:
        base_vals = (
            pd.to_numeric(prov_shap["base_value"], errors="coerce").dropna()
            if "base_value" in prov_shap.columns
            else pd.Series(dtype=float)
        )
        pred_vals = (
            pd.to_numeric(prov_shap["predicted_pm25"], errors="coerce").dropna()
            if "predicted_pm25" in prov_shap.columns
            else pd.Series(dtype=float)
        )
        feat_df = prov_shap.rename(
            columns={"feature_name": "feature", "shap_value": "shap", "feature_value": "value"}
        ).copy()
        feat_df["shap"] = pd.to_numeric(feat_df["shap"], errors="coerce").fillna(0.0)
        feat_df["value"] = pd.to_numeric(feat_df["value"], errors="coerce").fillna(0.0)
        base_val = float(base_vals.iloc[0]) if not base_vals.empty else 0.0
        final_pred = float(pred_vals.iloc[0]) if not pred_vals.empty else (base_val + float(feat_df["shap"].sum()))
        feat_df = feat_df.assign(abs_shap=lambda d: d["shap"].abs()).nlargest(15, "abs_shap")
        sv = feat_df["shap"].values

    # 2. Fallback to live computation (supports single XGBRegressor or bundle dict)
    if sv is None:
        if model is None or X_latest is None or X_latest.empty:
            return None
        X_single = X_latest.iloc[[-1]]
        sv, base_val = _compute_shap(model, X_single, horizon_h=horizon_h)
        if sv is None:
            return None

        bundle_feats = model.get("feature_list") if isinstance(model, dict) else None
        if bundle_feats and len(bundle_feats) == len(sv):
            use_cols = list(bundle_feats)
        elif feature_names and len(feature_names) == len(sv):
            use_cols = list(feature_names)
        elif len(X_single.columns) == len(sv):
            use_cols = list(X_single.columns)
        else:
            return None

        vals_row = (
            X_single[use_cols].iloc[0].to_numpy(dtype=float)
            if set(use_cols).issubset(X_single.columns)
            else X_single.iloc[0].to_numpy(dtype=float)[: len(sv)]
        )
        final_pred = max(0.0, base_val + float(sv.sum()))
        feat_df = (
            pd.DataFrame({
                "feature": use_cols,
                "shap": sv,
                "value": vals_row,
            })
            .assign(abs_shap=lambda d: d["shap"].abs())
            .nlargest(15, "abs_shap")
        )
        if target_datetime is not None:
            parsed_target = pd.to_datetime(target_datetime, errors="coerce")
            if pd.notna(parsed_target):
                explained_dt_str = f"{pd.Timestamp(parsed_target).strftime('%d %b %Y %H:%M')} ICT"

    colors = [pal["shap_pos"] if v > 0 else pal["shap_neg"] for v in feat_df["shap"]]
    labels = [
        FEATURE_DISPLAY_NAMES.get(r["feature"], r["feature"])
        + f" ({r['value']:.1f})"
        for _, r in feat_df.iterrows()
    ]

    fig = go.Figure(go.Bar(
        x=feat_df["shap"], y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.2f}" for v in feat_df["shap"]],
        textposition="outside",
        cliponaxis=False,
        textfont=dict(color=pal["text_secondary"]),
        hovertemplate="%{y}<br>SHAP: %{x:+.2f} µg/m³<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=pal["zero_line"], line_width=1.5)

    subtitle = f"Base = {base_val:.1f} | แดง = เพิ่มฝุ่น | เขียว = ลดฝุ่น"
    if explained_dt_str:
        subtitle = f"เวลาพยากรณ์: {explained_dt_str} | {subtitle}"

    shap_vals = pd.to_numeric(feat_df["shap"], errors="coerce").fillna(0.0)
    min_shap = float(shap_vals.min()) if len(shap_vals) else 0.0
    max_shap = float(shap_vals.max()) if len(shap_vals) else 0.0
    max_abs = max(abs(min_shap), abs(max_shap), 0.5)
    pad_right = max(max_abs * 0.25, 0.7) if max_shap > 0 else max_abs * 0.05
    x_max = max(0.0, max_shap) + pad_right
    if min_shap < 0:
        right_extent = x_max - min_shap
        pad_left = max(0.45 * right_extent, max_abs * 0.35, 1.2)
        x_min = min_shap - pad_left
    else:
        x_min = 0.0
    x_range = [x_min, x_max]

    fig.update_layout(
        title=dict(
            text=(
                f"SHAP Waterfall — โมเดลพยากรณ์ <b>{final_pred:.1f} µg/m³</b>"
                f"<br><sup>{subtitle}</sup>"
            ),
            font=dict(size=14, family="Prompt, sans-serif", color=pal["text_primary"]),
        ),
        xaxis=dict(
            title=dict(
                text="SHAP Value (µg/m³)",
                font=dict(family="Prompt, sans-serif", color=pal["text_muted"], size=12)
            ),
            range=x_range,
            gridcolor=pal["grid_color"],
            tickfont=dict(family="Inter, sans-serif", color=pal["text_muted"])
        ),
        yaxis=dict(
            autorange="reversed",
            automargin=True,
            tickfont=dict(family="Prompt, sans-serif", color=pal["text_primary"], size=11)
        ),
        height=480,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"]),
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            bordercolor=pal["border_card"],
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        ),
        margin=dict(l=170, r=45),
    )
    return fig


def _extract_model_gain(model_obj, feature_names: list[str]) -> np.ndarray | None:
    """Extract normalized Gain importance vector aligned to ``feature_names`` for one XGBRegressor."""
    n_feats = len(feature_names)
    if model_obj is None or n_feats == 0:
        return None

    try:
        booster = model_obj.get_booster()
        scores = booster.get_score(importance_type="gain")
        if scores:
            vec = np.zeros(n_feats, dtype=float)
            for idx, feat_name in enumerate(feature_names):
                if feat_name in scores:
                    vec[idx] = float(scores[feat_name])
                elif f"f{idx}" in scores:
                    vec[idx] = float(scores[f"f{idx}"])
            total = float(vec.sum())
            if total > 0.0:
                return vec / total
    except Exception:
        pass

    if hasattr(model_obj, "feature_importances_"):
        fi = np.asarray(model_obj.feature_importances_, dtype=float).reshape(-1)
        if len(fi) == n_feats:
            fi = np.nan_to_num(fi, nan=0.0)
            total = float(fi.sum())
            return (fi / total) if total > 0.0 else fi
    return None


def plot_feature_importance(
    model_or_bundle,
    feature_names: list,
    dark_mode: bool = False,
) -> go.Figure:
    """Global feature importance bar chart (XGBoost normalized Gain across single or multi-bucket models)."""
    pal = get_theme_palette(dark_mode)

    feats = list(feature_names) if feature_names else []
    if not feats and isinstance(model_or_bundle, dict):
        feats = list(model_or_bundle.get("feature_list") or [])

    is_multi = False
    if isinstance(model_or_bundle, dict):
        models_map = model_or_bundle.get("models") or {}
        active_models = [m for m in models_map.values() if m is not None]
        is_multi = len(active_models) > 1
        bucket_vecs = [
            vec
            for vec in (_extract_model_gain(m, feats) for m in active_models)
            if vec is not None
        ]
        if bucket_vecs:
            imp_vals = np.mean(bucket_vecs, axis=0)
            total = float(imp_vals.sum())
            if total > 0.0:
                imp_vals = imp_vals / total
        else:
            imp_vals = np.zeros(len(feats), dtype=float)
    else:
        vec = _extract_model_gain(model_or_bundle, feats)
        imp_vals = vec if vec is not None else np.zeros(len(feats), dtype=float)

    imp = (
        pd.DataFrame({"feature": feats, "importance": imp_vals})
        .assign(display=lambda d: d["feature"].map(
            lambda x: FEATURE_DISPLAY_NAMES.get(x, x)))
        .sort_values("importance", ascending=True)
        .tail(20)
    )
    chart_title = (
        "📊 Global Feature Importance — Top 20<br><sup>XGBoost Multi-Horizon (Mean Gain)</sup>"
        if is_multi
        else "📊 Global Feature Importance — Top 20<br><sup>XGBoost (Gain)</sup>"
    )
    fig = px.bar(
        imp, x="importance", y="display", orientation="h",
        color="importance", color_continuous_scale=pal["gain_scale"],
        labels={"importance": "Importance (Gain)", "display": "Feature"},
        title=chart_title,
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"], family="Prompt, sans-serif"), height=520,
        title=dict(
            font=dict(size=14, color=pal["text_primary"], family="Prompt, sans-serif")
        ),
        xaxis=dict(
            gridcolor=pal["grid_color"],
            tickfont=dict(family="Inter, sans-serif", color=pal["text_muted"]),
            title_font=dict(color=pal["text_muted"]),
        ),
        yaxis=dict(
            tickfont=dict(family="Prompt, sans-serif", color=pal["text_primary"], size=11),
            title_font=dict(color=pal["text_muted"]),
        ),
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            bordercolor=pal["border_card"],
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        ),
        showlegend=False, coloraxis_showscale=False,
    )
    return fig


FEATURE_CAUSE_GROUPS: dict[str, tuple[str, str]] = {
    "accumulated_pm25": ("🌫️", "ฝุ่นสะสมเดิมและแนวโน้มล่าสุด"),
    "fire_hotspots": ("🔥", "ไฟป่าและจุดความร้อน"),
    "wind_ventilation": ("🌬️", "ลมและการระบายอากาศ"),
    "weather_rain": ("🌧️", "ฝน ความชื้น และอุณหภูมิ"),
    "season_time": ("📅", "ช่วงเวลาและฤดูกาล"),
}


def _classify_feature_cause_group(feature_name: str) -> str:
    """Map any technical model feature name into one of 5 citizen-friendly cause groups."""
    name = str(feature_name or "").lower()
    if any(tok in name for tok in ("hotspot", "frp")):
        return "fire_hotspots"
    if any(tok in name for tok in ("wind", "pressure")):
        return "wind_ventilation"
    if any(tok in name for tok in ("temp", "humidity", "precip")):
        return "weather_rain"
    if any(tok in name for tok in ("pm25", "diurnal", "province")):
        return "accumulated_pm25"
    return "season_time"


def _extract_shap_contributions(
    model,
    X_latest: pd.DataFrame,
    feature_names: list,
    pm25_pred: float | None,
    precomputed_shap: pd.DataFrame | None = None,
    province: str | None = None,
    target_datetime: str | pd.Timestamp | None = None,
    horizon_h: int | None = None,
) -> tuple[pd.DataFrame | None, float]:
    """Shared precomputed/live SHAP extractor returning (DataFrame[feature, shap], display_pred)."""
    feat_df = None
    display_pred = pm25_pred

    # 1. Try precomputed
    prov_shap, _ = _select_precomputed_shap_rows(
        precomputed_shap, province, target_datetime=target_datetime
    )
    if not prov_shap.empty:
        feat_df = prov_shap.rename(columns={"feature_name": "feature", "shap_value": "shap"}).copy()
        feat_df["shap"] = pd.to_numeric(feat_df["shap"], errors="coerce").fillna(0.0)
        if display_pred is None and "predicted_pm25" in prov_shap.columns:
            valid_pred = pd.to_numeric(prov_shap["predicted_pm25"], errors="coerce").dropna()
            if not valid_pred.empty:
                display_pred = float(valid_pred.iloc[0])

    # 2. Fallback live
    if feat_df is None:
        if model is None or X_latest is None or X_latest.empty:
            return None, 0.0
        X_single = X_latest.iloc[[-1]]
        sv, base_val = _compute_shap(model, X_single, horizon_h=horizon_h)
        if sv is None:
            return None, 0.0
        bundle_feats = model.get("feature_list") if isinstance(model, dict) else None
        if bundle_feats and len(bundle_feats) == len(sv):
            use_cols = list(bundle_feats)
        elif feature_names and len(feature_names) == len(sv):
            use_cols = list(feature_names)
        elif len(X_single.columns) == len(sv):
            use_cols = list(X_single.columns)
        else:
            return None, 0.0
        feat_df = pd.DataFrame({"feature": use_cols, "shap": sv})
        if display_pred is None:
            display_pred = max(0.0, base_val + float(sv.sum()))

    if display_pred is None:
        display_pred = 0.0
    return feat_df, float(display_pred)


def get_shap_summary_html(
    model,
    X_latest: pd.DataFrame,
    feature_names: list,
    pm25_pred: float,
    precomputed_shap: pd.DataFrame = None,
    province: str = None,
    target_datetime: str | pd.Timestamp | None = None,
    horizon_h: int | None = None,
) -> str:
    """
    Return an HTML sentence explaining the top driving factors.
    e.g. "โมเดลคาดว่าฝุ่นจะสูง 82.3 µg/m³ เพราะ: จุดความร้อน 42%, ค่าฝุ่นเมื่อวาน 31%"
    """
    feat_df, display_pred = _extract_shap_contributions(
        model,
        X_latest,
        feature_names,
        pm25_pred,
        precomputed_shap=precomputed_shap,
        province=province,
        target_datetime=target_datetime,
        horizon_h=horizon_h,
    )
    if feat_df is None or feat_df.empty:
        return ""

    total_abs = np.abs(feat_df["shap"]).sum() + 1e-9

    # Top positive contributors (things making PM2.5 go UP)
    pos = feat_df[feat_df["shap"] > 0].nlargest(3, "shap")
    parts = []
    for _, row in pos.iterrows():
        pct = abs(row["shap"]) / total_abs * 100
        name = FEATURE_DISPLAY_NAMES.get(row["feature"], row["feature"])
        parts.append(f"<b>{name}</b> {pct:.0f}%")

    if parts:
        return (
            f"💬 โมเดลคาดว่าฝุ่นจะ <b style='color:#ff7043'>{display_pred:.1f} µg/m³</b> "
            f"เพราะ: " + " &nbsp;·&nbsp; ".join(parts)
        )

    neg = feat_df[feat_df["shap"] < 0].nsmallest(3, "shap")
    neg_parts = []
    for _, row in neg.iterrows():
        pct = abs(row["shap"]) / total_abs * 100
        name = FEATURE_DISPLAY_NAMES.get(row["feature"], row["feature"])
        neg_parts.append(f"<b>{name}</b> {pct:.0f}%")

    if not neg_parts:
        return ""
    return (
        f"💬 โมเดลคาดว่าฝุ่นจะอยู่ที่ <b style='color:#10b981'>{display_pred:.1f} µg/m³</b> "
        f"โดยปัจจัยลดฝุ่นหลักคือ: " + " &nbsp;·&nbsp; ".join(neg_parts)
    )


def get_plain_shap_factors_html(
    model,
    X_latest: pd.DataFrame,
    feature_names: list,
    pm25_pred: float | None,
    precomputed_shap: pd.DataFrame = None,
    province: str = None,
    target_datetime: str | pd.Timestamp | None = None,
    horizon_h: int | None = None,
) -> str:
    """
    Summarize model SHAP contributions into 1-line citizen-friendly Thai causes
    without ML jargon ('SHAP', 'Base', or raw feature names).
    """
    feat_df, _ = _extract_shap_contributions(
        model,
        X_latest,
        feature_names,
        pm25_pred,
        precomputed_shap=precomputed_shap,
        province=province,
        target_datetime=target_datetime,
        horizon_h=horizon_h,
    )
    if feat_df is None or feat_df.empty:
        return ""

    grouped = (
        feat_df.assign(group=lambda d: d["feature"].map(_classify_feature_cause_group))
        .groupby("group", as_index=False)["shap"]
        .sum()
    )
    total_abs = float(grouped["shap"].abs().sum())
    if total_abs <= 1e-9:
        return (
            "🔍 <b>ปัจจัยหลักของวันนี้:</b> "
            "สภาพอากาศและปริมาณฝุ่นค่อนข้างทรงตัวใกล้เคียงค่าปกติของพื้นที่"
        )

    pos_groups = grouped[grouped["shap"] > 0].sort_values("shap", ascending=False)
    neg_groups = grouped[grouped["shap"] < 0].sort_values("shap", ascending=True)

    def _fmt_group(g_key: str) -> str:
        icon, label = FEATURE_CAUSE_GROUPS[g_key]
        return f"<b>{icon} {label}</b>"

    pos_significant = [
        _fmt_group(r.group)
        for r in pos_groups.itertuples(index=False)
        if abs(float(r.shap)) / total_abs >= 0.08 or abs(float(r.shap)) >= 0.25
    ][:2]
    neg_significant = [
        _fmt_group(r.group)
        for r in neg_groups.itertuples(index=False)
        if abs(float(r.shap)) / total_abs >= 0.08 or abs(float(r.shap)) >= 0.25
    ][:2]

    if not pos_significant and not pos_groups.empty:
        pos_significant = [_fmt_group(str(pos_groups.iloc[0]["group"]))]
    if not neg_significant and not neg_groups.empty:
        neg_significant = [_fmt_group(str(neg_groups.iloc[0]["group"]))]

    pos_sum = float(pos_groups["shap"].sum()) if not pos_groups.empty else 0.0
    neg_sum = float(neg_groups["shap"].sum()) if not neg_groups.empty else 0.0
    net_shap = pos_sum + neg_sum

    if pos_significant and net_shap > 0.25:
        pos_txt = " และ ".join(pos_significant)
        help_txt = f" (มี {neg_significant[0]} ช่วยลดฝุ่นบางส่วน)" if neg_significant else ""
        return f"🔍 <b>ปัจจัยหลักของวันนี้:</b> ฝุ่นมีแนวโน้มสูงขึ้นจาก {pos_txt}{help_txt}"

    if neg_significant and net_shap < -0.25:
        neg_txt = " และ ".join(neg_significant)
        push_txt = f" (แม้มี {pos_significant[0]} ดันฝุ่นขึ้นบางส่วน)" if pos_significant else ""
        return f"🔍 <b>ปัจจัยหลักของวันนี้:</b> ฝุ่นมีแนวโน้มลดลงหรือทรงตัวดีจาก {neg_txt}{push_txt}"

    if neg_significant:
        neg_txt = " และ ".join(neg_significant)
        return f"🔍 <b>ปัจจัยหลักของวันนี้:</b> สภาพอากาศและปริมาณฝุ่นค่อนข้างทรงตัว (มี {neg_txt} ช่วยประคองค่าฝุ่น)"

    return (
        "🔍 <b>ปัจจัยหลักของวันนี้:</b> "
        "สภาพอากาศและปริมาณฝุ่นค่อนข้างทรงตัวใกล้เคียงค่าปกติของพื้นที่"
    )


def _select_province_callback(
    province: str,
    target_tab_key: str | None = None,
    target_tab_label: str | None = None,
) -> None:
    """Update province selection state and switch to detail tab inside widget callback."""
    st.session_state["selected_province"] = province
    st.session_state["province_selector"] = province
    st.session_state["province_selector_main"] = province
    if target_tab_key and target_tab_label:
        st.session_state[target_tab_key] = target_tab_label


def render_province_overview(
    all_data: pd.DataFrame,
    now: pd.Timestamp,
    dark_mode: bool = False,
    simple_mode: bool = False,
    target_tab_key: str | None = None,
    target_tab_label: str | None = None,
):
    """
    Render 8-province ranking cards based on max predicted PM2.5 in next 24h.
    """
    pal = get_theme_palette(dark_mode)

    # 1. Prepare data
    if "is_predicted" in all_data.columns:
        if pd.api.types.is_bool_dtype(all_data["is_predicted"]):
            is_pred_all = all_data["is_predicted"].fillna(False)
        else:
            is_pred_all = all_data["is_predicted"].astype(str).str.strip().str.lower().eq("true")
        pred_rows = all_data[is_pred_all]
        actual_rows = all_data[(~is_pred_all) & all_data["PM25"].notna()]
    else:
        pred_rows = all_data
        actual_rows = all_data[all_data["PM25"].notna()]

    forecast_24h = pred_rows[
        (pred_rows["Datetime"] > now)
        & (pred_rows["Datetime"] <= now + pd.Timedelta(hours=24))
    ]
    if forecast_24h.empty and not pred_rows.empty:
        forecast_24h = (
            pred_rows.sort_values("Datetime")
            .groupby("Province", as_index=False)
            .head(24)
        )

    current_vals = (
        actual_rows.sort_values("Datetime")
        .groupby("Province")["PM25"]
        .last()
        .to_dict()
    )

    has_prob = (
        not forecast_24h.empty
        and {"pm25_p50", "ci90_upper"}.issubset(forecast_24h.columns)
        and forecast_24h[["pm25_p50", "ci90_upper"]]
        .apply(pd.to_numeric, errors="coerce")
        .notna()
        .all(axis=1)
        .any()
    )

    if has_prob:
        prob_24h = forecast_24h.copy()
        prob_24h["pm25_p50"] = pd.to_numeric(prob_24h["pm25_p50"], errors="coerce")
        prob_24h["ci90_upper"] = pd.to_numeric(prob_24h["ci90_upper"], errors="coerce")
        prob_24h = prob_24h.dropna(subset=["pm25_p50", "ci90_upper"])
        ranking = prob_24h.groupby("Province", as_index=False).agg(
            p50_max=("pm25_p50", "max"),
            ci90_upper_max=("ci90_upper", "max"),
        )
        tiers = [
            classify_risk_tier(r.p50_max, r.ci90_upper_max)
            for r in ranking.itertuples(index=False)
        ]
        ranking["tier"] = [t[0] for t in tiers]
        ranking["priority_rank"] = [t[1] for t in tiers]
        ranking = ranking.sort_values(
            ["priority_rank", "p50_max", "ci90_upper_max"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
    else:
        ranking = (
            forecast_24h.groupby("Province")["predicted"]
            .max()
            .reset_index()
            .sort_values("predicted", ascending=False)
        )

    # 2. Render Grid
    st.subheader(
        "🗺️ เปรียบเทียบสถานการณ์ฝุ่น 8 จังหวัดภาคเหนือ (24 ชม. ข้างหน้า)"
        if simple_mode
        else "📊 สรุปสถานการณ์ 8 จังหวัดภาคเหนือ (พยากรณ์ 24h)"
    )

    if ranking.empty:
        st.info("ยังไม่มีข้อมูลพยากรณ์สำหรับแสดงสรุป 8 จังหวัด")
        return

    cols = st.columns(4)
    for i, (_, row) in enumerate(ranking.iterrows()):
        prov = row["Province"]
        prov_display = get_province_display_name(prov) if simple_mode else prov
        curr_val = float(current_vals.get(prov, 0.0) or 0.0)

        if has_prob:
            p50_max = float(row["p50_max"])
            u90_max = float(row["ci90_upper_max"])
            tier = str(row["tier"])
            prio = int(row["priority_rank"])
            info = pm25_level_info(p50_max, dark_mode=dark_mode)
            sty = pcd_badge_style(info["hex_color"], dark_mode=dark_mode)
            badge_label, badge_color = risk_tier_badge(
                tier, simple_mode=simple_mode, dark_mode=dark_mode
            )
            border_color = badge_color if prio >= 1 else info["hex_color"]
            if simple_mode:
                val_block = (
                    f"<div style=\"font-size: 13px; color: {pal['text_body']}; font-weight: 600; margin-bottom: 4px; font-family: 'Prompt', sans-serif;\">"
                    f"คาดว่าสูงสุด 24 ชม.: <span style=\"font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; color: {sty['text_accent']}; font-size: 16px;\">{p50_max:.0f}</span> µg/m³"
                    f"</div>"
                    f"<div style=\"font-size: 11px; color: {pal['text_muted']}; margin-bottom: 8px; font-family: 'Prompt', sans-serif;\">"
                    f"(อาจพุ่งถึง <b style=\"font-family: 'Plus Jakarta Sans', sans-serif; color: {pal['text_secondary']};\">{u90_max:.0f}</b> µg/m³)"
                    f"</div>"
                )
            else:
                val_block = (
                    f"<div style=\"font-size: 13px; color: {pal['text_body']}; font-weight: 600; margin-bottom: 4px; font-family: 'Prompt', sans-serif;\">"
                    f"P50 สูงสุด: <span style=\"font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; color: {sty['text_accent']}; font-size: 15px;\">{p50_max:.1f}</span> µg/m³"
                    f"</div>"
                    f"<div style=\"font-size: 11px; color: {pal['text_muted']}; margin-bottom: 8px; font-family: 'Prompt', sans-serif;\">"
                    f"90% สูงสุด: <b style=\"font-family: 'Plus Jakarta Sans', sans-serif; color: {pal['text_secondary']};\">{u90_max:.1f}</b> µg/m³"
                    f"</div>"
                )
            risk_pill_html = (
                f"<div style=\"margin-top: 6px; font-size: 10px; color: {badge_color}; font-weight: 800; "
                f"background: {badge_color}18; padding: 2px 9px; border-radius: 9999px; display: inline-block; "
                f"font-family: 'Prompt', sans-serif; border: 1px solid {badge_color}28;\">{badge_label}</div>"
                if prio >= 1
                else ""
            )
        else:
            pred_max = float(row["predicted"]) if pd.notna(row["predicted"]) else 0.0
            info = pm25_level_info(pred_max, dark_mode=dark_mode)
            sty = pcd_badge_style(info["hex_color"], dark_mode=dark_mode)
            border_color = info["hex_color"]
            risk_pill_html = ""
            if simple_mode:
                val_block = (
                    f"<div style=\"font-size: 13px; color: {pal['text_body']}; font-weight: 600; margin-bottom: 8px; font-family: 'Prompt', sans-serif;\">"
                    f"คาดว่าสูงสุด 24 ชม.: <span style=\"font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; color: {sty['text_accent']}; font-size: 16px;\">{pred_max:.0f}</span> µg/m³"
                    f"</div>"
                )
            else:
                val_block = (
                    f"<div style=\"font-size: 13px; color: {pal['text_body']}; font-weight: 600; margin-bottom: 8px; font-family: 'Prompt', sans-serif;\">"
                    f"พยากรณ์สูงสุด: <span style=\"font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; color: {sty['text_accent']}; font-size: 15px;\">{pred_max:.1f}</span> µg/m³"
                    f"</div>"
                )

        pcd_pill_html = render_pcd_pill_html(info, dark_mode=dark_mode, include_aqi=True, font_size_px=10)

        with cols[i % 4]:
            st.markdown(
                clean_html(f"""
                <div class="premium-card" style="border-top: 4px solid {border_color}; text-align: center; margin-bottom: 12px; min-height: 265px; display: flex; flex-direction: column; justify-content: space-between; padding: 18px 14px; backdrop-filter: blur(10px); background: {pal['bg_card']};">
                  <div>
                    <h4 style="margin: 0 0 4px; color: {pal['text_primary']}; font-size: 16px; font-weight: 750; font-family: 'Prompt', sans-serif;">📍 {prov_display}</h4>
                    <div style="font-size: 30px; margin: 6px 0; line-height: 1;">{info["emoji"]}</div>
                    <div style="font-size: 12px; color: {pal['text_muted']}; margin-bottom: 6px; font-family: 'Prompt', sans-serif;">
                      ปัจจุบัน: <b style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: {pal['text_secondary']};">{curr_val:.1f}</b> µg/m³
                    </div>
                    {val_block}
                  </div>
                  <div>
                    <div>{pcd_pill_html}</div>
                    {risk_pill_html}
                    <div style="font-size: 11px; color: {pal['text_body']}; line-height: 1.35; margin-top: 6px; font-family: 'Prompt', sans-serif;">
                      {info["advice_th"]}
                    </div>
                  </div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            # Select province button styled cleanly under the card (on_click runs before widget instantiation)
            btn_label = f"ดูข้อมูล {prov_display}" if simple_mode else f"เลือก {prov}"
            callback_args = (
                (prov, target_tab_key, target_tab_label)
                if target_tab_key and target_tab_label
                else (prov,)
            )
            st.button(
                btn_label,
                key=f"btn_{prov}",
                width="stretch",
                help=f"ดูรายละเอียดจังหวัด{prov_display}" if simple_mode else f"ดูรายละเอียดจังหวัด {prov}",
                on_click=_select_province_callback,
                args=callback_args,
            )

    st.caption(HOURLY_AQI_DISCLAIMER_TH)
