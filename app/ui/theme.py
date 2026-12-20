"""Theme palettes, Thai/PCD formatting helpers, CSS injection, and shared UI constants."""

from __future__ import annotations

import functools
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shapely
import streamlit as st
from shapely.geometry import Polygon, shape

REPO_ROOT = Path(__file__).resolve().parents[2]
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
    from app.notify import classify_risk_tier, format_prob_display
except ImportError:  # pragma: no cover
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
    from notify import classify_risk_tier, format_prob_display

from src.preprocessing.build_features import HORIZON_BUCKETS, get_horizon_bucket

PROVINCE_OPTIONS = sorted(PROVINCE_COORDS.keys())


def _sync_province_from(source_key: str) -> None:
    """Keep selected_province and both sidebar/main province selectboxes synchronized."""
    chosen = st.session_state.get(source_key)
    if chosen in PROVINCE_COORDS:
        st.session_state["selected_province"] = chosen
        st.session_state["province_selector"] = chosen
        st.session_state["province_selector_main"] = chosen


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
    info: Mapping[str, Any],
    dark_mode: bool = False,
    include_aqi: bool = True,
    font_size_px: int = 11,
) -> str:
    """Render an inline high-contrast Thai PCD color badge with optional Thai AQI sub-index."""
    sty = pcd_badge_style(str(info.get("hex_color") or info.get("color", "#94A3B8")), dark_mode=dark_mode)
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


def _detect_native_dark_mode() -> bool:
    """Safely detect Streamlit's active client theme ('dark' vs 'light')."""
    try:
        theme_obj = getattr(st.context, "theme", None)
        theme_type = getattr(theme_obj, "type", None)
        if theme_type is None and isinstance(theme_obj, dict):
            theme_type = theme_obj.get("type")
        return str(theme_type).lower() == "dark"
    except Exception:
        return False


def _inject_theme_css(pal: dict, dark_mode: bool, invert_dataframe: bool) -> None:
    """Inject theme-aware CSS tokens and component overrides."""
    df_css = ""
    if invert_dataframe:
        df_css = """
        [data-testid="stDataFrame"] {
            filter: invert(0.91) hue-rotate(180deg);
            border-radius: 12px;
            overflow: hidden;
        }
        """

    scroll_btn_shadow = (
        "0 2px 8px rgba(2, 6, 23, 0.55)" if dark_mode else "0 2px 8px rgba(15, 23, 42, 0.10)"
    )
    control_css = f"""
        header[data-testid="stHeader"], [data-testid="stToolbar"] {{
            color: {pal['text_primary']} !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="collapsedControl"] svg {{
            color: {pal['text_primary']} !important;
            fill: {pal['text_primary']} !important;
        }}
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] .stMarkdown {{
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] span {{
            color: {pal['text_muted']} !important;
            opacity: 1 !important;
        }}
        [data-testid="stTooltipIcon"] svg,
        [data-testid="stTooltipHoverTarget"] svg,
        [data-testid="stWidgetLabel"] button svg {{
            color: {pal['text_muted']} !important;
            fill: {pal['text_muted']} !important;
            opacity: 1 !important;
        }}
        [data-testid="stCheckbox"] [data-baseweb="checkbox"] > div:first-child {{
            background-color: {'#334155' if dark_mode else '#cbd5e1'} !important;
            border: 1px solid {pal['border_card']} !important;
        }}
        [data-testid="stCheckbox"] [data-baseweb="checkbox"] > div:first-child > div {{
            background-color: #ffffff !important;
        }}
        [data-testid="stCheckbox"] [data-baseweb="checkbox"]:has(input:checked) > div:first-child {{
            background-color: {pal['accent']} !important;
            border-color: {pal['accent']} !important;
        }}
        .stHeading h1, .stHeading h2, .stHeading h3, .stHeading h4,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stCheckbox"] label p,
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"] p {{
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {{
            color: {pal['text_muted']} !important;
            opacity: 1 !important;
        }}
        /* Selectbox & NumberInput theme surfaces (React Aria + BaseWeb fallback) */
        [data-testid="stSelectbox"] [role="group"],
        [data-testid="stSelectbox"] .react-aria-ComboBox > div,
        div[data-baseweb="select"],
        div[data-baseweb="select"] > div,
        div[data-baseweb="select"] > div > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="base-input"] > div,
        [data-testid="stNumberInput"] > div,
        [data-testid="stNumberInput"] > div > div,
        [data-testid="stNumberInput"] button {{
            background: {pal['bg_control']} !important;
            background-color: {pal['bg_control']} !important;
            background-image: none !important;
            color: {pal['text_primary']} !important;
            border-color: {pal['border_card']} !important;
        }}
        [data-testid="stSelectbox"] input[role="combobox"],
        [data-testid="stSelectbox"] button[aria-label="Open"] {{
            background: transparent !important;
            background-color: transparent !important;
            color: {pal['text_primary']} !important;
            -webkit-text-fill-color: {pal['text_primary']} !important;
            caret-color: {pal['text_primary']} !important;
        }}
        div[data-baseweb="base-input"] input,
        [data-testid="stNumberInput"] input {{
            background-color: {pal['bg_control']} !important;
            color: {pal['text_primary']} !important;
            -webkit-text-fill-color: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectbox"] svg,
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="select"] svg,
        [data-testid="stNumberInput"] svg {{
            color: {pal['text_primary']} !important;
            fill: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"],
        [data-testid="stSelectboxVirtualDropdown"] [role="listbox"],
        [data-baseweb="popover"],
        ul[data-baseweb="menu"],
        ul[data-baseweb="menu"] > div {{
            background: {pal['bg_card_solid']} !important;
            background-color: {pal['bg_card_solid']} !important;
            border: 1px solid {pal['border_card']} !important;
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"],
        ul[data-baseweb="menu"] li,
        ul[data-baseweb="menu"] li span {{
            background-color: {pal['bg_card_solid']} !important;
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"] [data-item-hl] {{
            background-color: transparent !important;
            color: inherit !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
        ul[data-baseweb="menu"] li:hover {{
            background-color: {pal['bg_hover']} !important;
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-selected="true"],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {{
            background-color: {pal['bg_hover']} !important;
            color: {pal['accent']} !important;
            font-weight: 600 !important;
        }}
        /* Tab list scroll buttons */
        .stTabs [data-testid="stTabsScrollLeft"],
        .stTabs [data-testid="stTabsScrollRight"],
        .stTabs button[aria-label*="Scroll"],
        .stTabs [data-testid="stBaseButton-headerNoPadding"] {{
            background: {pal['bg_control']} !important;
            background-color: {pal['bg_control']} !important;
            background-image: none !important;
            color: {pal['text_primary']} !important;
            border: 1px solid {pal['border_card']} !important;
            border-radius: 8px !important;
            box-shadow: {scroll_btn_shadow} !important;
        }}
        .stTabs [data-testid="stTabsScrollLeft"]::before,
        .stTabs [data-testid="stTabsScrollLeft"]::after,
        .stTabs [data-testid="stTabsScrollRight"]::before,
        .stTabs [data-testid="stTabsScrollRight"]::after,
        .stTabs button[aria-label*="Scroll"]::before,
        .stTabs button[aria-label*="Scroll"]::after {{
            background: transparent !important;
            background-image: none !important;
        }}
        .stTabs [data-testid="stTabsScrollLeft"] svg,
        .stTabs [data-testid="stTabsScrollRight"] svg,
        .stTabs button[aria-label*="Scroll"] svg {{
            fill: {pal['text_primary']} !important;
            color: {pal['text_primary']} !important;
        }}
        button[kind="secondary"],
        [data-testid="stBaseButton-secondary"],
        .stButton > button {{
            background: {pal['bg_control']} !important;
            background-color: {pal['bg_control']} !important;
            background-image: none !important;
            color: {pal['text_primary']} !important;
            border: 1px solid {pal['border_card']} !important;
            white-space: nowrap !important;
            font-size: 13px !important;
        }}
        button[kind="secondary"] p,
        button[kind="secondary"] span,
        [data-testid="stBaseButton-secondary"] p,
        [data-testid="stBaseButton-secondary"] span,
        .stButton > button p,
        .stButton > button span {{
            color: inherit !important;
        }}
        button[kind="secondary"]:hover,
        [data-testid="stBaseButton-secondary"]:hover,
        .stButton > button:hover {{
            border-color: {pal['accent']} !important;
            color: {pal['accent']} !important;
            background-color: {pal['bg_hover']} !important;
        }}
        [data-testid="stExpander"],
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
            background-color: {pal['bg_card_solid']} !important;
            border-color: {pal['border_card']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary:hover {{
            background-color: {pal['bg_control']} !important;
            color: {pal['text_primary']} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary svg {{
            color: {pal['text_primary']} !important;
            fill: {pal['text_primary']} !important;
        }}
        [data-testid="stAlert"] {{
            background-color: {pal['bg_card_solid']} !important;
            border: 1px solid {pal['border_card']} !important;
            color: {pal['text_secondary']} !important;
        }}
        [data-testid="stAlert"] p {{
            color: {pal['text_secondary']} !important;
        }}
        hr {{
            border-color: {pal['border_subtle']} !important;
        }}
    """

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Prompt:wght@300;400;500;600;700;800&display=swap');

        /* Apply Font & Base Surfaces Globally */
        html, body, .stApp, [data-testid="stAppViewContainer"] {{
            font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif !important;
            background-color: {pal['bg_app']} !important;
            color: {pal['text_primary']} !important;
            color-scheme: {'dark' if dark_mode else 'light'};
        }}
        [data-testid="stHeader"] {{
            background-color: {pal['bg_header']} !important;
            backdrop-filter: blur(8px);
        }}
        .stMarkdown, p, h1, h2, h3, h4, h5, h6 {{
            font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif !important;
        }}

        /* Modern Scrollbars */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        ::-webkit-scrollbar-track {{
            background: {pal['scrollbar_track']};
            border-radius: 9999px;
        }}
        ::-webkit-scrollbar-thumb {{
            background: {pal['scrollbar_thumb']};
            border-radius: 9999px;
            border: 2px solid transparent;
            background-clip: padding-box;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: {pal['text_muted']};
            border: 2px solid transparent;
            background-clip: padding-box;
        }}

        /* Clean custom sidebar style */
        [data-testid="stSidebar"] {{
            background-color: {pal['bg_sidebar']} !important;
            border-right: 1px solid {pal['border_subtle']} !important;
            backdrop-filter: blur(10px);
        }}

        /* Elegant tabs override */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px !important;
            border-bottom: 2px solid {pal['border_subtle']} !important;
            background-color: transparent !important;
            padding-top: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif !important;
            font-size: 14px !important;
            font-weight: 600 !important;
            color: {pal['text_muted']} !important;
            background-color: transparent !important;
            border-radius: 10px 10px 0px 0px !important;
            padding: 10px 14px !important;
            border: none !important;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
            margin-bottom: -2px !important;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            color: {pal['accent']} !important;
            background-color: {pal['bg_hover']} !important;
        }}
        .stTabs [data-baseweb="tab"][aria-selected="true"] {{
            color: {pal['accent']} !important;
            background-color: {pal['accent_soft']} !important;
            border-bottom: 3px solid {pal['accent']} !important;
        }}

        /* Calendar scroll list */
        .cal-grid {{
            display: flex;
            overflow-x: auto;
            gap: 14px;
            padding: 8px 4px 16px 4px;
            scroll-behavior: smooth;
            scroll-snap-type: x mandatory;
            -webkit-overflow-scrolling: touch;
        }}
        .cal-item {{
            min-width: 132px;
            flex: 1 1 0;
            scroll-snap-align: start;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }}
        .cal-item:hover {{
            transform: translateY(-6px);
            box-shadow: {pal['shadow_hover']} !important;
            border-color: {pal['accent']} !important;
        }}

        /* Cause pill banner (Simple Mode) */
        .cause-pill-banner {{
            background: {pal['shap_banner_bg']};
            border: 1px solid {pal['border_card']};
            border-left: 5px solid {pal['shap_banner_border']};
            color: {pal['shap_banner_text']};
            padding: 13px 18px;
            border-radius: 12px;
            margin: 14px 0 18px;
            font-size: 14px;
            line-height: 1.55;
            font-family: 'Prompt', sans-serif;
        }}

        /* Premium Cards base style */
        .premium-card {{
            background: {pal['bg_card_solid']} !important;
            border: 1px solid {pal['border_card']};
            border-radius: 16px;
            padding: 22px 24px;
            box-shadow: {pal['shadow_card']};
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            min-height: 145px;
            position: relative;
            overflow: hidden;
        }}
        .premium-card:hover {{
            transform: translateY(-5px);
            box-shadow: {pal['shadow_hover']};
            border-color: {pal['accent']};
        }}

        @media (max-width: 1150px) {{
            .premium-card {{
                padding: 16px 14px !important;
                min-height: 132px !important;
            }}
            .kpi-num {{
                font-size: 22px !important;
            }}
        }}

        @media (max-width: 768px) {{
            .simple-verdict-card {{
                padding: 18px 16px !important;
            }}
            .action-mini-card {{
                min-height: auto !important;
                padding: 14px !important;
            }}
            .premium-card {{
                padding: 16px !important;
                min-height: auto !important;
            }}
        }}
        {control_css}
        {df_css}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly_fig(fig: go.Figure, pal: dict) -> go.Figure:
    """Apply consistent theme-aware colors to Tab 5 Plotly charts."""
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        title=dict(font=dict(color=pal["text_primary"], family="Prompt, sans-serif")),
        legend=dict(
            font=dict(color=pal["text_body"], family="Prompt, sans-serif"),
            title=dict(font=dict(color=pal["text_body"], family="Prompt, sans-serif")),
        ),
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            bordercolor=pal["border_card"],
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        ),
    )
    fig.update_xaxes(
        gridcolor=pal["grid_color"],
        tickfont=dict(color=pal["text_muted"]),
        title_font=dict(color=pal["text_muted"]),
    )
    fig.update_yaxes(
        gridcolor=pal["grid_color"],
        tickfont=dict(color=pal["text_muted"]),
        title_font=dict(color=pal["text_muted"]),
    )
    return fig


__all__ = [
    "FEATURE_CAUSE_GROUPS",
    "FEATURE_DISPLAY_NAMES",
    "GEOJSON_PATH_REL",
    "HORIZON_BUCKETS",
    "HOURLY_AQI_DISCLAIMER_TH",
    "LEVELS",
    "PROVINCE_COORDS",
    "PROVINCE_OPTIONS",
    "REPO_ROOT",
    "THAI_PCD_TIERS",
    "TIMEZONE",
    "_classify_country_series",
    "_classify_feature_cause_group",
    "_detect_native_dark_mode",
    "_haversine_km",
    "_inject_theme_css",
    "_load_thailand_polygon",
    "_style_plotly_fig",
    "_sync_province_from",
    "append_thai_aqi_columns",
    "classify_pm25",
    "classify_risk_tier",
    "clean_html",
    "format_prob_display",
    "format_thai_aqi_short",
    "format_thai_datetime",
    "format_thai_short_date",
    "get_horizon_bucket",
    "get_province_display_name",
    "get_theme_palette",
    "pcd_badge_style",
    "pm25_level_info",
    "render_pcd_pill_html",
    "risk_tier_badge",
    "wind_deg_to_thai",
]
