"""HTML card renderers, health action advice, hotspot summaries, and province overview UI."""

from __future__ import annotations

import html
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

try:
    from app.ui.charts import (
        _compute_shap,
        _select_precomputed_shap_rows,
    )
    from app.ui.theme import (
        FEATURE_CAUSE_GROUPS,
        FEATURE_DISPLAY_NAMES,
        HOURLY_AQI_DISCLAIMER_TH,
        PROVINCE_COORDS,
        _classify_feature_cause_group,
        _haversine_km,
        classify_pm25,
        classify_risk_tier,
        clean_html,
        format_prob_display,
        format_thai_aqi_short,
        format_thai_datetime,
        get_province_display_name,
        get_theme_palette,
        pcd_badge_style,
        pm25_level_info,
        render_pcd_pill_html,
        risk_tier_badge,
        wind_deg_to_thai,
    )
except ImportError:  # pragma: no cover
    from ui.charts import (
        _compute_shap,
        _select_precomputed_shap_rows,
    )
    from ui.theme import (
        FEATURE_CAUSE_GROUPS,
        FEATURE_DISPLAY_NAMES,
        HOURLY_AQI_DISCLAIMER_TH,
        PROVINCE_COORDS,
        _classify_feature_cause_group,
        _haversine_km,
        classify_pm25,
        classify_risk_tier,
        clean_html,
        format_prob_display,
        format_thai_aqi_short,
        format_thai_datetime,
        get_province_display_name,
        get_theme_palette,
        pcd_badge_style,
        pm25_level_info,
        render_pcd_pill_html,
        risk_tier_badge,
        wind_deg_to_thai,
    )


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

    groups: list[dict[str, Any]] = [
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
    fore_peak = float(p50_max_24h) if (has_fore and p50_max_24h is not None) else float(pm25_now)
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
        if ci90_upper_max_24h is not None and has_upper and float(ci90_upper_max_24h) > fore_peak + 1.0:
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
        if ci90_upper_max_24h is not None and has_upper and float(ci90_upper_max_24h) >= 37.5 and worst_pm25 < 37.5:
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


def render_simple_thai_ground_truth_card(
    province: str,
    obs_row: pd.Series | Mapping[str, Any],
    *,
    dark_mode: bool = False,
) -> None:
    """Render compact Thai official ground-truth comparison card (Air4Thai + GISTDA)."""
    pal = get_theme_palette(dark_mode)
    prov_th = get_province_display_name(province)

    def _get(key: str) -> Any:
        return obs_row.get(key) if isinstance(obs_row, Mapping) else (obs_row[key] if key in obs_row else None)

    def _opt_float(key: str) -> float | None:
        raw = _get(key)
        try:
            v = float(raw)
            return v if np.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    primary_val = _opt_float("air4thai_primary_pm25")
    median_val = _opt_float("air4thai_median_pm25")
    max_val = _opt_float("air4thai_max_pm25")
    dist_km = _opt_float("air4thai_primary_distance_km")
    fresh_n = _opt_float("air4thai_fresh_stations")
    total_n = _opt_float("air4thai_total_stations")
    gistda_24h = _opt_float("gistda_pm25_24h")
    gistda_1h = _opt_float("gistda_pm25_1h")

    if primary_val is None and gistda_24h is None and gistda_1h is None:
        return

    raw_stn_name = _get("air4thai_primary_station_name")
    stn_name = html.escape(str(raw_stn_name).strip()) if pd.notna(raw_stn_name) and str(raw_stn_name).strip() else "สถานีหลัก"
    raw_stn_id = _get("air4thai_primary_station_id")
    stn_id = html.escape(str(raw_stn_id).strip()) if pd.notna(raw_stn_id) and str(raw_stn_id).strip() else ""
    raw_max_name = _get("air4thai_max_station_name")
    max_name = html.escape(str(raw_max_name).strip()) if pd.notna(raw_max_name) and str(raw_max_name).strip() else ""

    raw_obs_dt = _get("air4thai_primary_obs_dt") or _get("gistda_obs_dt")
    obs_ts = pd.to_datetime(raw_obs_dt, errors="coerce")
    obs_time_txt = f" · อัปเดต {format_thai_datetime(obs_ts)}" if pd.notna(obs_ts) else ""

    fresh_txt = ""
    if fresh_n is not None and total_n is not None and int(total_n) > 0:
        fresh_txt = f" · สถานีปกติ {int(fresh_n)}/{int(total_n)} จุด"

    if primary_val is not None:
        info_a4t = classify_pm25(primary_val)
        accent = info_a4t["hex_color"]
        dist_txt = f" (ห่าง {dist_km:.1f} กม.)" if dist_km is not None else ""
        id_txt = f" [{stn_id}]" if stn_id else ""
        air_block = (
            f"<div style=\"display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px;\">"
            f"<span style=\"font-size: 24px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif;\">{primary_val:.1f}</span>"
            f"<span style=\"font-size: 12px; font-weight: 600; color: {pal['text_muted']};\">µg/m³ (เฉลี่ย 24 ชม.)</span>"
            f"{render_pcd_pill_html(info_a4t, dark_mode=dark_mode, include_aqi=True, font_size_px=11)}"
            f"</div>"
            f"<div style=\"margin-top: 4px; font-size: 12.5px; color: {pal['text_body']};\">"
            f"สถานีใกล้ตัวเมืองสุด: <b>{stn_name}</b>{id_txt}{dist_txt}"
            f"</div>"
        )
    else:
        accent = pal["border_card"]
        air_block = (
            f"<div style=\"font-size: 13px; font-weight: 600; color: {pal['text_muted']};\">"
            f"⚠️ ยังไม่มีสถานี Air4Thai ในจ.{prov_th} ที่อัปเดตภายใน 24 ชม. ล่าสุด"
            f"</div>"
        )

    extras: list[str] = []
    if (
        max_val is not None
        and (primary_val is None or max_val > primary_val + 0.5)
        and (fresh_n is None or int(fresh_n) > 1)
    ):
        max_loc = f" ({max_name})" if max_name else ""
        extras.append(f"🔺 สูงสุดในจังหวัด: <b>{max_val:.1f}</b> µg/m³{max_loc}")
    if median_val is not None and fresh_n is not None and int(fresh_n) > 1:
        extras.append(f"📊 ค่ากลางจังหวัด: <b>{median_val:.1f}</b> µg/m³")
    if gistda_24h is not None:
        g1_txt = f" (ราย ชม. {gistda_1h:.1f})" if gistda_1h is not None else ""
        extras.append(f"🛰️ ดาวเทียม GISTDA 24 ชม.: <b>{gistda_24h:.1f}</b> µg/m³{g1_txt}")

    extras_html = (
        f"<div style=\"margin-top: 8px; padding-top: 8px; border-top: 1px solid {pal['border_subtle']}; "
        f"display: flex; flex-wrap: wrap; gap: 14px; font-size: 12.5px; color: {pal['text_body']};\">"
        + "".join(f"<span>{item}</span>" for item in extras)
        + "</div>"
        if extras
        else ""
    )

    st.markdown(
        clean_html(f"""
        <div class="thai-ground-truth-card" style="background: {pal['bg_card']};
                    border: 1px solid {pal['border_card']};
                    border-left: 5px solid {accent};
                    box-shadow: {pal['shadow_card']};
                    padding: 15px 20px;
                    border-radius: 14px;
                    margin-bottom: 14px;
                    font-family: 'Prompt', sans-serif;">
          <div style="font-size: 12.5px; font-weight: 700; color: {pal['text_muted']}; margin-bottom: 6px;">
            📍 เทียบค่าจากสถานีตรวจวัดจริง Air4Thai (กรมควบคุมมลพิษ) · จ.{prov_th}{obs_time_txt}{fresh_txt}
          </div>
          {air_block}
          {extras_html}
          <div style="margin-top: 7px; font-size: 11px; color: {pal['text_muted']};">
            ℹ️ ค่าหลักและพยากรณ์ 7 วันด้านบนอ้างอิงแบบจำลอง Open-Meteo (CAMS ~45 กม.) · แถบนี้แสดงค่าตรวจวัดจริงจากสถานี คพ. และดาวเทียม GISTDA เพื่อเปรียบเทียบ
          </div>
        </div>
        """),
        unsafe_allow_html=True,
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
    headline_val = float(p50_max) if (has_prob and p50_max is not None) else float(pm25_max)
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

    if has_prob and p50_max is not None and ci90_upper_max is not None:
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
        ci90_upper_max=float(ci90_upper_max) if (has_prob and ci90_upper_max is not None) else None,
        dark_mode=dark_mode,
    )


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
    precomputed_shap: pd.DataFrame | None = None,
    province: str | None = None,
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
    precomputed_shap: pd.DataFrame | None = None,
    province: str | None = None,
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
