"""Streamlit Dashboard — PM2.5 Early Warning System, Northern Thailand."""

import os
import sys

# Add repo root and app directory so imports work on Streamlit Cloud and pytest
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import streamlit as st

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="เช็คฝุ่น PM2.5 ภาคเหนือ — พยากรณ์ 7 วัน",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="auto",
)

from ui.data_loader import (
    _build_aci_state_df,
    _build_prob_backtest_overall_df,
    _build_prob_backtest_regime_season_df,
    _build_prob_cost_alerting_df,
    _compute_live_metrics_from_joined,
    _format_model_caption,
    _is_actual_mask,
    load_aci_state,
    load_dashboard_data,
    load_firms_data,
    load_model_artifacts,
    load_probabilistic_backtest_metrics,
)
from ui.tabs_expert import (
    EXPERT_TAB_ALERT,
    EXPERT_TAB_FORECAST,
    EXPERT_TAB_MAP,
    EXPERT_TAB_OVERVIEW,
    EXPERT_TAB_PERF,
    EXPERT_TAB_SHAP,
    render_expert_dashboard,
)
from ui.tabs_simple import (
    SIMPLE_TAB_COMPARE,
    SIMPLE_TAB_FIRE,
    SIMPLE_TAB_TODAY,
    render_simple_dashboard,
)
from ui.theme import (
    PROVINCE_COORDS,
    PROVINCE_OPTIONS,
    _detect_native_dark_mode,
    _inject_theme_css,
    _sync_province_from,
    format_thai_datetime,
    get_province_display_name,
    get_theme_palette,
)

__all__ = [
    "EXPERT_TAB_ALERT",
    "EXPERT_TAB_FORECAST",
    "EXPERT_TAB_MAP",
    "EXPERT_TAB_OVERVIEW",
    "EXPERT_TAB_PERF",
    "EXPERT_TAB_SHAP",
    "SIMPLE_TAB_COMPARE",
    "SIMPLE_TAB_FIRE",
    "SIMPLE_TAB_TODAY",
    "_build_aci_state_df",
    "_build_prob_backtest_overall_df",
    "_build_prob_backtest_regime_season_df",
    "_build_prob_cost_alerting_df",
    "_compute_live_metrics_from_joined",
    "_format_model_caption",
    "load_aci_state",
    "load_probabilistic_backtest_metrics",
]

# ─── Session State ────────────────────────────────────────────────────────────
if "selected_province" not in st.session_state or st.session_state["selected_province"] not in PROVINCE_COORDS:
    st.session_state["selected_province"] = "Chiang Mai"

st.session_state.setdefault("expert_mode", False)
st.session_state.setdefault("province_selector", st.session_state["selected_province"])
st.session_state.setdefault("province_selector_main", st.session_state["selected_province"])

_native_dark = _detect_native_dark_mode()
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = _native_dark
    st.session_state["_last_native_dark"] = _native_dark
elif st.session_state.get("_last_native_dark") != _native_dark:
    st.session_state["dark_mode"] = _native_dark
    st.session_state["_last_native_dark"] = _native_dark

# ─── Sidebar ──────────────────────────────────────────────────────────────────
all_data = load_dashboard_data()
model_bundle, feature_names = load_model_artifacts()

with st.sidebar:
    expert_mode = bool(st.session_state.get("expert_mode", False))
    if expert_mode:
        st.title("🌫️ PM2.5 Early Warning")
        st.caption("ระบบเตือนภัยล่วงหน้าฝุ่น PM2.5 ภาคเหนือ")
    else:
        st.title("🌫️ เช็คฝุ่นภาคเหนือ")
        st.caption("ติดตามค่าฝุ่น PM2.5 และคำแนะนำสุขภาพ")

    dark_mode = st.toggle("🌙 โหมดมืด (Dark Mode)", key="dark_mode")
    expert_mode = st.toggle(
        "🔬 โหมดผู้เชี่ยวชาญ / นักวิจัย",
        key="expert_mode",
        help="แสดงแท็บวิเคราะห์เชิงลึกสำหรับนักวิจัย (SHAP, CQR-ACI, Backtest, ACI 40 States)",
    )
    st.divider()

    province = st.selectbox(
        "📍 เลือกจังหวัด",
        PROVINCE_OPTIONS,
        format_func=get_province_display_name,
        key="province_selector",
        on_change=_sync_province_from,
        args=("province_selector",),
    )
    if province != st.session_state["selected_province"]:
        st.session_state["selected_province"] = province
        st.session_state["province_selector_main"] = province

    st.divider()
    st.markdown("**📡 แหล่งข้อมูล**")
    all_actual_mask = (
        _is_actual_mask(all_data["is_predicted"])
        & pd.to_numeric(all_data["PM25"], errors="coerce").notna()
        if {"is_predicted", "PM25"}.issubset(all_data.columns)
        else pd.Series(False, index=all_data.index)
    )
    actual_dts = pd.to_datetime(all_data.loc[all_actual_mask, "Datetime"], errors="coerce").dropna()
    last_actual_dt = pd.Timestamp(actual_dts.max()) if not actual_dts.empty else pd.NaT
    if expert_mode:
        st.caption("🛰️ ดาวเทียม: NASA FIRMS VIIRS · 🌤️ Open-Meteo API")
        st.caption(_format_model_caption(model_bundle, feature_names))
        ts_txt = (
            f"{last_actual_dt.strftime('%d %b %Y %H:%M')} ICT"
            if pd.notna(last_actual_dt)
            else "-"
        )
        st.caption(f"อัปเดตล่าสุด (ค่าตรวจวัดจริง): {ts_txt}")
    else:
        st.caption("🛰️ ดาวเทียมจุดความร้อน: NASA FIRMS · 🌤️ Open-Meteo")
        st.caption(f"อัปเดตล่าสุด: {format_thai_datetime(last_actual_dt)}")
        st.caption("ข้อมูลเพื่อการเฝ้าระวังและดูแลสุขภาพเบื้องต้น")

pal = get_theme_palette(dark_mode)
_inject_theme_css(pal, dark_mode=dark_mode, invert_dataframe=(dark_mode != _native_dark))

# ─── Main Content ─────────────────────────────────────────────────────────────
prov_data = all_data[all_data["Province"] == province].sort_values("Datetime").reset_index(drop=True)
if prov_data.empty:
    st.warning(f"⚠️ ยังไม่มีข้อมูลสำหรับจังหวัด {get_province_display_name(province)}")
    st.stop()
firms = load_firms_data()
now = pd.Timestamp.now(tz="Asia/Bangkok").tz_localize(None).floor("h")

data_age_hours = (now - last_actual_dt).total_seconds() / 3600.0 if pd.notna(last_actual_dt) else float("inf")
if data_age_hours > 24.0:
    if expert_mode:
        ts_disp = last_actual_dt.strftime("%d %b %Y %H:%M ICT") if pd.notna(last_actual_dt) else "ไม่พบข้อมูล"
        age_disp = f"{data_age_hours:.0f} ชม." if np.isfinite(data_age_hours) else ">24 ชม."
        st.warning(
            f"⚠️ ข้อมูลตรวจวัดล่าสุด ({ts_disp}) เก่ากว่าเวลาปัจจุบัน {age_disp} (>24h) — "
            "กรุณาตรวจสอบการทำงานของ GitHub Actions (`Daily PM2.5 Data Fetch`)"
        )
    else:
        st.warning(
            f"⚠️ ข้อมูลตรวจวัดล่าสุดค้างอยู่ที่ {format_thai_datetime(last_actual_dt)} (เก่ากว่า 24 ชั่วโมง) "
            "กรุณาติดตามรอบอัปเดตข้อมูลล่าสุด"
        )

is_actual_row = _is_actual_mask(prov_data["is_predicted"])
actual_data = prov_data[is_actual_row & pd.to_numeric(prov_data["PM25"], errors="coerce").notna()]
latest = actual_data.iloc[-1] if not actual_data.empty else prov_data.iloc[0]
fore_period = prov_data[(~is_actual_row) & pd.to_numeric(prov_data["predicted"], errors="coerce").notna()].head(168)

pm25_now = float(latest["PM25"]) if pd.notna(latest["PM25"]) else 0.0
pm25_pred_max = float(pd.to_numeric(fore_period["predicted"], errors="coerce").max()) if not fore_period.empty else pm25_now
has_prob_fore = (
    not fore_period.empty
    and {"pm25_p50", "ci90_upper"}.issubset(fore_period.columns)
    and pd.to_numeric(fore_period["pm25_p50"], errors="coerce").notna().any()
    and pd.to_numeric(fore_period["ci90_upper"], errors="coerce").notna().any()
)
p50_max_7d = float(pd.to_numeric(fore_period["pm25_p50"], errors="coerce").max()) if has_prob_fore else None
ci90_max_7d = float(pd.to_numeric(fore_period["ci90_upper"], errors="coerce").max()) if has_prob_fore else None
prob_37_5_max_7d = (
    float(pd.to_numeric(fore_period["prob_gt_37_5"], errors="coerce").max())
    if has_prob_fore and "prob_gt_37_5" in fore_period.columns and pd.to_numeric(fore_period["prob_gt_37_5"], errors="coerce").notna().any()
    else None
)
prob_75_0_max_7d = (
    float(pd.to_numeric(fore_period["prob_gt_75_0"], errors="coerce").max())
    if has_prob_fore and "prob_gt_75_0" in fore_period.columns and pd.to_numeric(fore_period["prob_gt_75_0"], errors="coerce").notna().any()
    else None
)
pm25_trend = (
    float(
        pd.to_numeric(fore_period["predicted"], errors="coerce").mean()
        - pd.to_numeric(actual_data.tail(168)["PM25"], errors="coerce").mean()
    )
    if not fore_period.empty and not actual_data.empty
    else 0.0
)
wind_deg = float(latest["wind_direction_10m"]) % 360.0 if "wind_direction_10m" in latest and pd.notna(latest["wind_direction_10m"]) else 0.0
temp_now = float(latest["temperature_2m"]) if "temperature_2m" in latest and pd.notna(latest["temperature_2m"]) else 0.0
rh_now = float(latest["relative_humidity_2m"]) if "relative_humidity_2m" in latest and pd.notna(latest["relative_humidity_2m"]) else 0.0

prev_24h_data = actual_data[actual_data["Datetime"] <= latest["Datetime"] - pd.Timedelta(days=1)] if not actual_data.empty else actual_data
prev_24h = prev_24h_data.iloc[-1] if not prev_24h_data.empty else latest
prev_pm25 = float(prev_24h["PM25"]) if pd.notna(prev_24h["PM25"]) else pm25_now
diff_24h = pm25_now - prev_pm25

fore_24h = fore_period[(fore_period["Datetime"] > now) & (fore_period["Datetime"] <= now + pd.Timedelta(hours=24))]
if fore_24h.empty:
    fore_24h = fore_period.head(24)

if has_prob_fore and not fore_24h.empty:
    p50_24h_series = pd.to_numeric(fore_24h["pm25_p50"], errors="coerce").dropna()
    ci90_24h_series = pd.to_numeric(fore_24h["ci90_upper"], errors="coerce").dropna()
    p50_24h_max = float(p50_24h_series.max()) if not p50_24h_series.empty else None
    ci90_24h_max = float(ci90_24h_series.max()) if not ci90_24h_series.empty else None
elif not fore_24h.empty:
    pred_24h_series = pd.to_numeric(fore_24h["predicted"], errors="coerce").dropna()
    p50_24h_max = float(pred_24h_series.max()) if not pred_24h_series.empty else None
    ci90_24h_max = None
else:
    p50_24h_max = None
    ci90_24h_max = None

if not expert_mode:
    render_simple_dashboard(
        all_data=all_data,
        prov_data=prov_data,
        fore_period=fore_period,
        firms=firms,
        province=province,
        now=now,
        latest=latest,
        pm25_now=pm25_now,
        diff_24h=diff_24h,
        p50_24h_max=p50_24h_max,
        ci90_24h_max=ci90_24h_max,
        has_prob_fore=has_prob_fore,
        wind_deg=wind_deg,
        temp_now=temp_now,
        rh_now=rh_now,
        model_bundle=model_bundle,
        feature_names=feature_names,
        pal=pal,
        dark_mode=dark_mode,
    )
else:
    render_expert_dashboard(
        all_data=all_data,
        prov_data=prov_data,
        fore_period=fore_period,
        firms=firms,
        province=province,
        now=now,
        latest=latest,
        pm25_now=pm25_now,
        pm25_pred_max=pm25_pred_max,
        pm25_trend=pm25_trend,
        diff_24h=diff_24h,
        p50_max_7d=p50_max_7d,
        ci90_max_7d=ci90_max_7d,
        prob_37_5_max_7d=prob_37_5_max_7d,
        prob_75_0_max_7d=prob_75_0_max_7d,
        has_prob_fore=has_prob_fore,
        wind_deg=wind_deg,
        temp_now=temp_now,
        rh_now=rh_now,
        model_bundle=model_bundle,
        feature_names=feature_names,
        pal=pal,
        dark_mode=dark_mode,
    )
