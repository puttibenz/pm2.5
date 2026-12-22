"""Citizen-friendly 3-tab Simple Mode dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

try:
    from app.ui.cards import (
        build_calendar_day_card_html,
        get_plain_shap_factors_html,
        render_province_overview,
        render_simple_air_summary,
        render_simple_thai_ground_truth_card,
        summarize_nearby_hotspots,
    )
    from app.ui.charts import plot_7day_forecast, plot_hotspot_priority_map
    from app.ui.data_loader import (
        _resolve_shap_explain_context,
        filter_firms_by_days,
        load_air4thai_stations,
        load_shap_data,
        load_thai_observations,
        resolve_firms_available_days,
    )
    from app.ui.theme import (
        HOURLY_AQI_DISCLAIMER_TH,
        PROVINCE_OPTIONS,
        _sync_province_from,
        append_thai_aqi_columns,
        classify_risk_tier,
        clean_html,
        format_thai_datetime,
        format_thai_short_date,
        get_province_display_name,
        risk_tier_badge,
        wind_deg_to_thai,
    )
except ImportError:  # pragma: no cover
    from ui.cards import (
        build_calendar_day_card_html,
        get_plain_shap_factors_html,
        render_province_overview,
        render_simple_air_summary,
        render_simple_thai_ground_truth_card,
        summarize_nearby_hotspots,
    )
    from ui.charts import plot_7day_forecast, plot_hotspot_priority_map
    from ui.data_loader import (
        _resolve_shap_explain_context,
        filter_firms_by_days,
        load_air4thai_stations,
        load_shap_data,
        load_thai_observations,
        resolve_firms_available_days,
    )
    from ui.theme import (
        HOURLY_AQI_DISCLAIMER_TH,
        PROVINCE_OPTIONS,
        _sync_province_from,
        append_thai_aqi_columns,
        classify_risk_tier,
        clean_html,
        format_thai_datetime,
        format_thai_short_date,
        get_province_display_name,
        risk_tier_badge,
        wind_deg_to_thai,
    )

SIMPLE_TAB_TODAY = "🌤️  วันนี้ & ล่วงหน้า 7 วัน"
SIMPLE_TAB_COMPARE = "🗺️  เปรียบเทียบ 8 จังหวัด"
SIMPLE_TAB_FIRE = "🔥  แผนที่ไฟป่า & ทิศลม"


def render_simple_dashboard(
    *,
    all_data: pd.DataFrame,
    prov_data: pd.DataFrame,
    fore_period: pd.DataFrame,
    firms: pd.DataFrame,
    province: str,
    now: pd.Timestamp,
    latest: pd.Series,
    pm25_now: float,
    diff_24h: float,
    p50_24h_max: float | None,
    ci90_24h_max: float | None,
    has_prob_fore: bool,
    wind_deg: float,
    temp_now: float,
    rh_now: float,
    model_bundle: dict | object,
    feature_names: list[str],
    pal: dict,
    dark_mode: bool,
) -> None:
    """Render the citizen-friendly 3-tab Simple Mode dashboard."""
    prov_th = get_province_display_name(province)
    if st.session_state.get("province_selector_main") != province:
        st.session_state["province_selector_main"] = province

    col_hdr, col_switch = st.columns([3.2, 1.3], vertical_alignment="center")
    with col_hdr:
        st.markdown(
            clean_html(f"""
            <div style="font-family: 'Prompt', sans-serif; padding: 4px 0 2px;">
              <h1 style="margin: 0; font-size: 26px; font-weight: 800; color: {pal['text_primary']}; line-height: 1.25;">
                🌫️ เช็คฝุ่น PM2.5 — จ.{prov_th}
              </h1>
              <div style="margin-top: 4px; font-size: 13px; color: {pal['text_muted']}; font-weight: 500;">
                อัปเดตล่าสุด {format_thai_datetime(latest['Datetime'])} · พยากรณ์ล่วงหน้า 7 วัน (8 จังหวัดภาคเหนือ)
              </div>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with col_switch:
        st.selectbox(
            "📍 เปลี่ยนจังหวัด",
            PROVINCE_OPTIONS,
            format_func=get_province_display_name,
            key="province_selector_main",
            on_change=_sync_province_from,
            args=("province_selector_main",),
        )

    avail_days, min_firms_dt, max_firms_dt = resolve_firms_available_days(firms)
    if "simple_fire_days_back" not in st.session_state:
        st.session_state["simple_fire_days_back"] = avail_days
    else:
        st.session_state["simple_fire_days_back"] = int(
            min(max(int(st.session_state["simple_fire_days_back"]), 1), avail_days)
        )
    st.session_state.setdefault("simple_fire_top_n", 20)
    if st.session_state.get("_simple_wind_prov") != province or "simple_fire_wind_deg" not in st.session_state:
        st.session_state["_simple_wind_prov"] = province
        st.session_state["simple_fire_wind_deg"] = float(wind_deg) % 360.0

    tab_today, tab_compare, tab_fire = st.tabs(
        [SIMPLE_TAB_TODAY, SIMPLE_TAB_COMPARE, SIMPLE_TAB_FIRE],
        key="simple_active_tab",
        on_change="rerun",
    )

    with tab_today:
        if tab_today.open:
            render_simple_air_summary(
                province=province,
                pm25_now=pm25_now,
                diff_24h=diff_24h,
                p50_max_24h=p50_24h_max,
                ci90_upper_max_24h=ci90_24h_max,
                temp_now=temp_now,
                rh_now=rh_now,
                wind_deg=wind_deg,
                updated_dt=pd.Timestamp(latest["Datetime"]),
                dark_mode=dark_mode,
            )

            thai_obs_df = load_thai_observations()
            if not thai_obs_df.empty:
                prov_thai_obs = thai_obs_df[thai_obs_df["Province"] == province].sort_values("obs_date")
                if not prov_thai_obs.empty:
                    render_simple_thai_ground_truth_card(
                        province=province,
                        obs_row=prov_thai_obs.iloc[-1],
                        dark_mode=dark_mode,
                    )

            air4thai_stns = load_air4thai_stations()
            if not air4thai_stns.empty:
                prov_stns = (
                    air4thai_stns[air4thai_stns["Province"] == province]
                    .sort_values(["distance_km", "station_id"])
                    .copy()
                )
                if not prov_stns.empty:
                    n_fresh_s = int(prov_stns["is_fresh"].sum()) if "is_fresh" in prov_stns.columns else 0
                    with st.expander(
                        f"📍 ดูรายสถานี Air4Thai ในจ.{prov_th} ({n_fresh_s}/{len(prov_stns)} สถานีปกติ)",
                        expanded=False,
                    ):
                        disp_stns = pd.DataFrame(
                            {
                                "รหัส": prov_stns["station_id"],
                                "ชื่อสถานี": prov_stns.get("name_th", ""),
                                "ระยะห่าง (กม.)": prov_stns.get("distance_km", np.nan),
                                "PM2.5 เฉลี่ย 24 ชม. (µg/m³)": prov_stns.get("pm25_24h", np.nan),
                                "Thai AQI": prov_stns.get("aqi", np.nan),
                                "อัปเดตล่าสุด": prov_stns.get("obs_dt", ""),
                                "สถานะ": prov_stns["is_fresh"].map(
                                    lambda ok: "✅ ปกติ" if bool(ok) else "⚠️ ค้าง >24 ชม."
                                ),
                            }
                        )
                        st.dataframe(disp_stns.round(1), width="stretch", hide_index=True)

            shap_df = load_shap_data()
            explained_dt, pm25_latest_pred, X_latest_full, explained_horizon_h = _resolve_shap_explain_context(
                prov_data, fore_period, province, model_bundle, feature_names, shap_df
            )
            plain_cause_html = get_plain_shap_factors_html(
                model_bundle,
                X_latest_full,
                feature_names,
                pm25_latest_pred,
                precomputed_shap=shap_df,
                province=province,
                target_datetime=explained_dt,
                horizon_h=explained_horizon_h,
            )
            if plain_cause_html:
                st.markdown(
                    f"<div class='cause-pill-banner'>{plain_cause_html}</div>",
                    unsafe_allow_html=True,
                )
                if explained_dt is not None:
                    st.caption(
                        f"อ้างอิงช่วงเวลาที่คาดว่าฝุ่นสูงสุดใน 24 ชม.: {format_thai_datetime(explained_dt)}"
                    )

            st.subheader("📅 แนวโน้ม 7 วันข้างหน้าแบบสรุป")
            if not fore_period.empty:
                daily_cal = fore_period.copy()
                daily_cal["date"] = daily_cal["Datetime"].dt.date
                if has_prob_fore:
                    daily_cal["p50_num"] = pd.to_numeric(daily_cal["pm25_p50"], errors="coerce")
                    daily_cal["u90_num"] = pd.to_numeric(daily_cal["ci90_upper"], errors="coerce")
                    daily_cal_df = daily_cal.groupby("date", as_index=False).agg(
                        val_main=("p50_num", "max"),
                        val_upper=("u90_num", "max"),
                    )
                else:
                    daily_cal["pred_num"] = pd.to_numeric(daily_cal["predicted"], errors="coerce")
                    daily_cal_df = daily_cal.groupby("date", as_index=False).agg(
                        val_main=("pred_num", "max"),
                    )
                    daily_cal_df["val_upper"] = np.nan

                cal_cards = []
                for row in daily_cal_df.itertuples(index=False):
                    if pd.isna(row.val_main):
                        continue
                    v_main = float(row.val_main)
                    cal_cards.append(
                        build_calendar_day_card_html(
                            format_thai_short_date(row.date, include_weekday=True),
                            v_main,
                            pal,
                            dark_mode=dark_mode,
                            value_prefix="~",
                            upper_val=row.val_upper,
                        )
                    )
                if cal_cards:
                    st.markdown(f"<div class='cal-grid'>{''.join(cal_cards)}</div>", unsafe_allow_html=True)
                    st.caption(HOURLY_AQI_DISCLAIMER_TH)

            st.plotly_chart(
                plot_7day_forecast(prov_data, province, now=now, dark_mode=dark_mode, simple_mode=True),
                width="stretch",
                theme=None,
            )
            if has_prob_fore:
                st.caption(
                    "💡 วิธีอ่านกราฟ: เส้นสีส้มคือค่าฝุ่นที่คาดการณ์ แถบสีเข้มคือช่วงที่มีโอกาสเกิดมาก และแถบสีจางด้านนอกคือช่วงเผื่อกรณีฝุ่นพุ่งสูง"
                )
            else:
                st.caption(
                    "💡 วิธีอ่านกราฟ: เส้นสีน้ำเงินคือค่าฝุ่นที่ผ่านมา เส้นสีส้มคือค่าฝุ่นที่คาดการณ์ และแถบสีจางคือช่วงเผื่อความคลาดเคลื่อน"
                )

            if not fore_period.empty:
                with st.expander("📋 ดูตารางพยากรณ์รายวัน 7 วัน", expanded=False):
                    daily_rows = fore_period.copy()
                    daily_rows["date_obj"] = daily_rows["Datetime"].dt.date
                    if has_prob_fore:
                        daily_rows["p50_num"] = pd.to_numeric(daily_rows["pm25_p50"], errors="coerce")
                        daily_rows["u90_num"] = pd.to_numeric(daily_rows["ci90_upper"], errors="coerce")
                        daily_tbl = daily_rows.groupby("date_obj", as_index=False).agg(
                            p50_max=("p50_num", "max"),
                            ci90_upper_max=("u90_num", "max"),
                        )
                        daily_tbl["วันที่"] = daily_tbl["date_obj"].apply(
                            lambda d: format_thai_short_date(d, include_weekday=True)
                        )
                        daily_tbl["สถานการณ์"] = [
                            risk_tier_badge(
                                classify_risk_tier(r.p50_max, r.ci90_upper_max)[0],
                                simple_mode=True,
                                dark_mode=dark_mode,
                            )[0]
                            if pd.notna(r.p50_max) and pd.notna(r.ci90_upper_max)
                            else "-"
                            for r in daily_tbl.itertuples(index=False)
                        ]
                        daily_tbl = append_thai_aqi_columns(daily_tbl, "p50_max", "ระดับคุณภาพอากาศ")
                        daily_tbl = daily_tbl.rename(columns={
                            "p50_max": "คาดว่าสูงสุด (µg/m³)",
                            "ci90_upper_max": "อาจพุ่งได้ถึง (µg/m³)",
                        })
                        st.dataframe(
                            daily_tbl[
                                [
                                    "วันที่",
                                    "คาดว่าสูงสุด (µg/m³)",
                                    "อาจพุ่งได้ถึง (µg/m³)",
                                    "สถานการณ์",
                                    "ระดับคุณภาพอากาศ",
                                    "Thai AQI (เทียบเท่ารายชั่วโมง)",
                                    "คำแนะนำสุขภาพ",
                                ]
                            ].round(1),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        daily_tbl = daily_rows.groupby("date_obj")["predicted"].agg(["mean", "max"]).reset_index()
                        daily_tbl["วันที่"] = daily_tbl["date_obj"].apply(
                            lambda d: format_thai_short_date(d, include_weekday=True)
                        )
                        daily_tbl = append_thai_aqi_columns(daily_tbl, "max", "ระดับคุณภาพอากาศ")
                        daily_tbl = daily_tbl.rename(columns={
                            "max": "คาดว่าสูงสุด (µg/m³)",
                            "mean": "ค่าเฉลี่ย (µg/m³)",
                        })
                        st.dataframe(
                            daily_tbl[
                                [
                                    "วันที่",
                                    "คาดว่าสูงสุด (µg/m³)",
                                    "ค่าเฉลี่ย (µg/m³)",
                                    "ระดับคุณภาพอากาศ",
                                    "Thai AQI (เทียบเท่ารายชั่วโมง)",
                                    "คำแนะนำสุขภาพ",
                                ]
                            ].round(1),
                            width="stretch",
                            hide_index=True,
                        )
                    st.caption(HOURLY_AQI_DISCLAIMER_TH)

    with tab_compare:
        if tab_compare.open:
            render_province_overview(
                all_data,
                now,
                dark_mode=dark_mode,
                simple_mode=True,
                target_tab_key="simple_active_tab",
                target_tab_label=SIMPLE_TAB_TODAY,
            )
            st.caption("เรียงลำดับจากจังหวัดที่มีแนวโน้มฝุ่นสูงที่สุดใน 24 ชั่วโมงข้างหน้า (กดปุ่มใต้การ์ดเพื่อสลับไปดูหน้าพยากรณ์ของจังหวัดนั้น)")

    with tab_fire:
        if tab_fire.open:
            days_back = int(st.session_state["simple_fire_days_back"])
            top_n = int(st.session_state["simple_fire_top_n"])
            wind_override = float(st.session_state["simple_fire_wind_deg"]) % 360.0

            recent_firms_tab = filter_firms_by_days(firms, days_back)
            if min_firms_dt is not None and max_firms_dt is not None:
                win_start = max(min_firms_dt, max_firms_dt - pd.Timedelta(days=max(days_back - 1, 0)))
                span_txt = f" · {win_start.strftime('%d %b')}–{max_firms_dt.strftime('%d %b')}"
            else:
                span_txt = ""
            hotspot_summary = summarize_nearby_hotspots(recent_firms_tab, province, radius_km=100.0)
            wind_label, wind_arrow = wind_deg_to_thai(wind_override)
            nearest_txt = (
                f"{hotspot_summary['nearest_km']:.0f} กม."
                if hotspot_summary["nearest_km"] is not None
                else "ไม่พบในพื้นที่"
            )

            f1, f2, f3 = st.columns(3)
            with f1:
                st.markdown(
                    clean_html(f"""
                    <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid #c2410c; min-height: 120px;">
                      <div style="font-size: 13px; font-weight: 700; color: {pal['text_muted']};">🔥 จุดเผาใกล้ จ.{prov_th} (รัศมี 100 กม.)</div>
                      <div style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; margin-top: 8px; font-family: 'Plus Jakarta Sans', sans-serif;">
                        {hotspot_summary['nearby_count']:,} <span style="font-size: 14px; font-weight: 600; color: {pal['text_muted']};">จุด</span>
                      </div>
                      <div style="font-size: 12px; color: {pal['text_body']}; margin-top: 4px;">
                        ทั้งหมดในภูมิภาค {hotspot_summary['total_count']:,} จุด (ย้อนหลัง {days_back} วัน{span_txt})
                      </div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
            with f2:
                st.markdown(
                    clean_html(f"""
                    <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid #b91c1c; min-height: 120px;">
                      <div style="font-size: 13px; font-weight: 700; color: {pal['text_muted']};">📍 จุดความร้อนที่ใกล้ที่สุด</div>
                      <div style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; margin-top: 8px; font-family: 'Plus Jakarta Sans', sans-serif;">
                        {nearest_txt}
                      </div>
                      <div style="font-size: 12px; color: {pal['text_body']}; margin-top: 4px;">
                        วัดระยะจากใจกลางจังหวัด{prov_th}
                      </div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
            with f3:
                st.markdown(
                    clean_html(f"""
                    <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid {pal['accent']}; min-height: 120px;">
                      <div style="font-size: 13px; font-weight: 700; color: {pal['text_muted']};">{wind_arrow} ทิศทางลมปัจจุบัน</div>
                      <div style="font-size: 24px; font-weight: 800; color: {pal['text_primary']}; margin-top: 8px; font-family: 'Prompt', sans-serif;">
                        ลมจาก{wind_label}
                      </div>
                      <div style="font-size: 12px; color: {pal['text_body']}; margin-top: 4px;">
                        จุดเผาที่อยู่ด้านต้นลมจะมีโอกาสพัดควันเข้าสู่พื้นที่มากกว่า
                      </div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

            st.plotly_chart(
                plot_hotspot_priority_map(
                    recent_firms_tab,
                    province,
                    wind_override,
                    top_n,
                    dark_mode=dark_mode,
                    simple_mode=True,
                ),
                width="stretch",
                theme=None,
            )

            with st.expander("⚙️ ปรับแต่งการแสดงผลแผนที่ (จำนวนวัน / ทิศลม)", expanded=False):
                c_f1, c_f2, c_f3 = st.columns(3)
                with c_f1:
                    if avail_days > 1:
                        st.slider("แสดงจุดความร้อนย้อนหลัง (วัน)", 1, avail_days, key="simple_fire_days_back")
                    else:
                        st.caption("ข้อมูลจุดความร้อนที่มีในระบบ: 1 วันล่าสุด")
                with c_f2:
                    st.slider("จำนวนจุดสำคัญที่เน้นบนแผนที่", 5, 50, key="simple_fire_top_n")
                with c_f3:
                    st.number_input("ลองปรับทิศทางลม (องศา)", 0.0, 360.0, step=5.0, key="simple_fire_wind_deg")
