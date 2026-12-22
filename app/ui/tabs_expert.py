"""Researcher-grade 6-tab Expert Mode dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.modeling.conformal import PROBABILISTIC_METRICS_COLS

try:
    from app.ui.cards import (
        build_calendar_day_card_html,
        get_shap_summary_html,
        render_alert_section,
        render_province_overview,
    )
    from app.ui.charts import (
        plot_7day_forecast,
        plot_feature_importance,
        plot_hotspot_priority_map,
        plot_shap_waterfall,
    )
    from app.ui.data_loader import (
        _build_aci_state_df,
        _build_backtest_onestep_df,
        _build_backtest_recursive_df,
        _build_backtest_summary_caption,
        _build_prob_backtest_overall_df,
        _build_prob_backtest_regime_season_df,
        _build_prob_cost_alerting_df,
        _compute_live_metrics_from_joined,
        _get_backtest_method_label,
        _is_actual_mask,
        _resolve_shap_explain_context,
        _weighted_mean,
        _weighted_rmse,
        filter_firms_by_days,
        load_aci_state,
        load_air4thai_stations,
        load_backtest_metrics,
        load_model_metrics,
        load_predictions_history,
        load_probabilistic_backtest_metrics,
        load_shap_data,
        load_thai_obs_status,
        load_thai_observations,
        load_thai_validation_metrics,
        resolve_firms_available_days,
        summarize_thai_validation,
    )
    from app.ui.theme import (
        HOURLY_AQI_DISCLAIMER_TH,
        _style_plotly_fig,
        append_thai_aqi_columns,
        classify_risk_tier,
        clean_html,
        format_prob_display,
        get_province_display_name,
        pcd_badge_style,
        pm25_level_info,
        render_pcd_pill_html,
        risk_tier_badge,
    )
except ImportError:  # pragma: no cover
    from ui.cards import (
        build_calendar_day_card_html,
        get_shap_summary_html,
        render_alert_section,
        render_province_overview,
    )
    from ui.charts import (
        plot_7day_forecast,
        plot_feature_importance,
        plot_hotspot_priority_map,
        plot_shap_waterfall,
    )
    from ui.data_loader import (
        _build_aci_state_df,
        _build_backtest_onestep_df,
        _build_backtest_recursive_df,
        _build_backtest_summary_caption,
        _build_prob_backtest_overall_df,
        _build_prob_backtest_regime_season_df,
        _build_prob_cost_alerting_df,
        _compute_live_metrics_from_joined,
        _get_backtest_method_label,
        _is_actual_mask,
        _resolve_shap_explain_context,
        _weighted_mean,
        _weighted_rmse,
        filter_firms_by_days,
        load_aci_state,
        load_air4thai_stations,
        load_backtest_metrics,
        load_model_metrics,
        load_predictions_history,
        load_probabilistic_backtest_metrics,
        load_shap_data,
        load_thai_obs_status,
        load_thai_observations,
        load_thai_validation_metrics,
        resolve_firms_available_days,
        summarize_thai_validation,
    )
    from ui.theme import (
        HOURLY_AQI_DISCLAIMER_TH,
        _style_plotly_fig,
        append_thai_aqi_columns,
        classify_risk_tier,
        clean_html,
        format_prob_display,
        get_province_display_name,
        pcd_badge_style,
        pm25_level_info,
        render_pcd_pill_html,
        risk_tier_badge,
    )

EXPERT_TAB_OVERVIEW = "📊  ภาพรวม 8 จังหวัด"
EXPERT_TAB_FORECAST = "🔮  พยากรณ์ 7 วัน"
EXPERT_TAB_ALERT = "🚨  ระบบแจ้งเตือน"
EXPERT_TAB_MAP = "🗺️  แผนที่จุดเสี่ยง"
EXPERT_TAB_SHAP = "🧠  อธิบายโมเดล (SHAP)"
EXPERT_TAB_PERF = "📈  Model Performance"


def render_expert_dashboard(
    *,
    all_data: pd.DataFrame,
    prov_data: pd.DataFrame,
    fore_period: pd.DataFrame,
    firms: pd.DataFrame,
    province: str,
    now: pd.Timestamp,
    latest: pd.Series,
    pm25_now: float,
    pm25_pred_max: float,
    pm25_trend: float,
    diff_24h: float,
    p50_max_7d: float | None,
    ci90_max_7d: float | None,
    prob_37_5_max_7d: float | None,
    prob_75_0_max_7d: float | None,
    has_prob_fore: bool,
    wind_deg: float,
    temp_now: float,
    rh_now: float,
    model_bundle: dict | object,
    feature_names: list[str],
    pal: dict,
    dark_mode: bool,
) -> None:
    """Render the researcher-grade 6-tab Expert Mode dashboard."""
    st.markdown(
        clean_html(f"""
        <div style="background: {pal['hero_gradient']};
                    padding: 30px 35px;
                    border-radius: 20px;
                    border: 1px solid rgba(255, 255, 255, 0.12);
                    box-shadow: 0 10px 30px -10px rgba(15, 98, 254, 0.28);
                    margin-bottom: 28px;
                    color: #ffffff;
                    position: relative;
                    overflow: hidden;">
            <!-- Decorative subtle background glow -->
            <div style="position: absolute; top: -50%; right: -15%; width: 260px; height: 260px;
                        background: rgba(255, 255, 255, 0.12); border-radius: 50%; filter: blur(45px); pointer-events: none;"></div>

            <div style="display: flex; align-items: center; gap: 20px;">
                <div style="font-size: 42px; background: rgba(255, 255, 255, 0.15); width: 76px; height: 76px;
                            display: flex; align-items: center; justify-content: center; border-radius: 16px;
                            backdrop-filter: blur(8px); border: 1px solid rgba(255, 255, 255, 0.25); box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.15);">
                    🌫️
                </div>
                <div>
                    <h1 style="margin: 0; font-size: 26px; font-weight: 800; letter-spacing: -0.5px; font-family: 'Prompt', sans-serif; color: #ffffff; line-height: 1.2;">
                        ระบบเตือนภัยล่วงหน้า PM2.5 — จ.{get_province_display_name(province)} ({province})
                    </h1>
                    <p style="margin: 8px 0 0 0; font-size: 14px; opacity: 0.92; font-weight: 500; font-family: 'Prompt', sans-serif; color: #f8fafc;">
                        ข้อมูล ณ เวลา: <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; background: rgba(255,255,255,0.16); padding: 2px 8px; border-radius: 6px; margin-right: 4px;">{latest['Datetime'].strftime('%d %b %Y %H:%M')}</span> ICT | ระบบประมวลผลสภาพอากาศอัจฉริยะ 8 จังหวัดภาคเหนือ
                    </p>
                </div>
            </div>
        </div>
        """),
        unsafe_allow_html=True
    )

    k1, k2, k3, k4 = st.columns(4)
    latest_firms_date = (
        firms["acq_date"].max()
        if not firms.empty and firms["acq_date"].notna().any()
        else pd.NaT
    )
    recent_firms = (
        firms[firms["acq_date"] == latest_firms_date]
        if pd.notna(latest_firms_date)
        else firms
    )
    firms_date_suffix = (
        f" · {pd.Timestamp(latest_firms_date).strftime('%d %b')}"
        if pd.notna(latest_firms_date)
        else ""
    )
    info_now = pm25_level_info(pm25_now, dark_mode=dark_mode)
    k2_headline_val = p50_max_7d if (has_prob_fore and p50_max_7d is not None) else pm25_pred_max
    info_fore = pm25_level_info(k2_headline_val, dark_mode=dark_mode)
    sty_now = pcd_badge_style(info_now["hex_color"], dark_mode=dark_mode)

    diff_color = "#f87171" if (dark_mode and diff_24h > 0) else ("#b91c1c" if diff_24h > 0 else ("#34d399" if dark_mode else "#047857"))
    diff_text = f"{diff_24h:+.1f} จาก 24h ก่อน"

    with k1:
        st.markdown(
            clean_html(f"""
            <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid {info_now['hex_color']};">
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; line-height: 1.3;">PM2.5 ปัจจุบัน</span>
                <span style="flex-shrink: 0; font-size: 20px; background: {sty_now['tint_bg']}; padding: 4px 8px; border-radius: 8px; line-height: 1;">{info_now['emoji']}</span>
              </div>
              <div style="margin-top: 12px; white-space: nowrap;">
                <span class="kpi-num" style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{pm25_now:.1f}</span>
                <span style="font-size: 13px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; margin-left: 4px;">µg/m³</span>
              </div>
              <div style="margin-top: 8px;">
                {render_pcd_pill_html(info_now, dark_mode=dark_mode, include_aqi=True, font_size_px=10)}
              </div>
              <div style="font-size: 12px; font-weight: 700; color: {diff_color}; margin-top: 8px; display: flex; align-items: center; gap: 4px; font-family: 'Prompt', sans-serif;">
                <span>{diff_text}</span>
              </div>
            </div>
            """),
            unsafe_allow_html=True
        )

    with k2:
        sty_fore = pcd_badge_style(info_fore["hex_color"], dark_mode=dark_mode)
        k2_title = "สูงสุดพยากรณ์ 7 วัน (P50)" if (has_prob_fore and p50_max_7d is not None) else "สูงสุดพยากรณ์ 7 วัน"
        ci90_sub_html = ""
        if has_prob_fore and ci90_max_7d is not None:
            prob_parts = []
            p37_disp = format_prob_display(prob_37_5_max_7d)
            p75_disp = format_prob_display(prob_75_0_max_7d)
            if p37_disp:
                prob_parts.append(f"&gt;37.5: {p37_disp}")
            if p75_disp:
                prob_parts.append(f"&gt;75: {p75_disp}")
            prob_line = (
                f"<div style=\"font-size: 10.5px; color: {pal['text_muted']}; margin-top: 3px; font-family: 'Prompt', sans-serif;\">"
                f"โอกาส {' · '.join(prob_parts)} (Point {pm25_pred_max:.1f})"
                f"</div>"
                if prob_parts
                else f"<div style=\"font-size: 10.5px; color: {pal['text_muted']}; margin-top: 3px;\">Point: {pm25_pred_max:.1f} µg/m³</div>"
            )
            ci90_sub_html = (
                f"<div style=\"font-size: 11px; font-weight: 600; color: {pal['text_muted']}; margin-top: 6px; font-family: 'Prompt', sans-serif;\">"
                f"ขอบบน 90%: <b style=\"font-family: 'Plus Jakarta Sans', sans-serif; color: {pal['text_secondary']};\">{ci90_max_7d:.1f}</b> µg/m³"
                f"</div>{prob_line}"
            )
        st.markdown(
            clean_html(f"""
            <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid {info_fore['hex_color']};">
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; line-height: 1.3;">{k2_title}</span>
                <span style="flex-shrink: 0; font-size: 20px; background: {sty_fore['tint_bg']}; padding: 4px 8px; border-radius: 8px; line-height: 1;">{info_fore['emoji']}</span>
              </div>
              <div style="margin-top: 12px; white-space: nowrap;">
                <span class="kpi-num" style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{k2_headline_val:.1f}</span>
                <span style="font-size: 13px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; margin-left: 4px;">µg/m³</span>
              </div>
              <div style="margin-top: 8px;">
                {render_pcd_pill_html(info_fore, dark_mode=dark_mode, include_aqi=True, font_size_px=10)}
              </div>
              {ci90_sub_html}
              <div style="font-size: 11px; color: {pal['text_body']}; margin-top: 6px; line-height: 1.35; font-family: 'Prompt', sans-serif;">
                {info_fore['advice_th']}
              </div>
            </div>
            """),
            unsafe_allow_html=True
        )

    with k3:
        st.markdown(
            clean_html(f"""
            <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid #ff7043;">
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; line-height: 1.3;">จุดความร้อน (24h ล่าสุด)</span>
                <span style="flex-shrink: 0; font-size: 20px; background: #ff704318; padding: 4px 8px; border-radius: 8px; line-height: 1;">🔥</span>
              </div>
              <div style="margin-top: 12px; white-space: nowrap;">
                <span class="kpi-num" style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{len(recent_firms):,}</span>
                <span style="font-size: 13px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; margin-left: 4px;">จุด</span>
              </div>
              <div style="font-size: 12px; font-weight: 600; color: {pal['text_body']}; margin-top: 10px; font-family: 'Prompt', sans-serif;">
                FRP รวม <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: #ff7043;">{recent_firms['frp'].sum() if not recent_firms.empty else 0:.0f}</span> MW{firms_date_suffix}
              </div>
            </div>
            """),
            unsafe_allow_html=True
        )

    with k4:
        st.markdown(
            clean_html(f"""
            <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid {pal['accent']};">
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; line-height: 1.3;">อุณหภูมิ / ความชื้น</span>
                <span style="flex-shrink: 0; font-size: 20px; background: {pal['accent_soft']}; padding: 4px 8px; border-radius: 8px; line-height: 1;">🌡️</span>
              </div>
              <div style="margin-top: 12px; white-space: nowrap;">
                <span class="kpi-num" style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{temp_now:.1f}</span>
                <span style="font-size: 13px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; margin-left: 4px;">°C</span>
              </div>
              <div style="font-size: 12px; font-weight: 600; color: {pal['text_body']}; margin-top: 10px; font-family: 'Prompt', sans-serif;">
                ความชื้น <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: {pal['accent']};">{rh_now:.0f}%</span>
              </div>
            </div>
            """),
            unsafe_allow_html=True
        )

    st.divider()

    tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            EXPERT_TAB_OVERVIEW,
            EXPERT_TAB_FORECAST,
            EXPERT_TAB_ALERT,
            EXPERT_TAB_MAP,
            EXPERT_TAB_SHAP,
            EXPERT_TAB_PERF,
        ],
        key="expert_active_tab",
        on_change="rerun",
    )

    with tab0:
        if tab0.open:
            render_province_overview(
                all_data,
                now,
                dark_mode=dark_mode,
                target_tab_key="expert_active_tab",
                target_tab_label=EXPERT_TAB_FORECAST,
            )

    with tab1:
        if tab1.open:
            st.plotly_chart(
                plot_7day_forecast(prov_data, province, now=now, dark_mode=dark_mode),
                width="stretch",
                theme=None,
            )
            st.subheader("📋 สรุปพยากรณ์รายวัน (7 วันข้างหน้า)")
            if not fore_period.empty:
                daily_rows = fore_period.copy()
                daily_rows["date_obj"] = daily_rows["Datetime"].dt.date
                if has_prob_fore:
                    daily_rows["pm25_p50_num"] = pd.to_numeric(daily_rows["pm25_p50"], errors="coerce")
                    daily_rows["ci90_upper_num"] = pd.to_numeric(daily_rows["ci90_upper"], errors="coerce")
                    daily_rows["ci90_lower_num"] = (
                        pd.to_numeric(daily_rows["ci90_lower"], errors="coerce")
                        if "ci90_lower" in daily_rows.columns
                        else np.nan
                    )
                    daily_rows["p37_num"] = (
                        pd.to_numeric(daily_rows["prob_gt_37_5"], errors="coerce")
                        if "prob_gt_37_5" in daily_rows.columns
                        else np.nan
                    )
                    daily_rows["p75_num"] = (
                        pd.to_numeric(daily_rows["prob_gt_75_0"], errors="coerce")
                        if "prob_gt_75_0" in daily_rows.columns
                        else np.nan
                    )
                    daily_tbl = daily_rows.groupby("date_obj", as_index=False).agg(
                        p50_max=("pm25_p50_num", "max"),
                        ci90_upper_max=("ci90_upper_num", "max"),
                        ci90_lower_min=("ci90_lower_num", "min"),
                        mean=("predicted", "mean"),
                        max=("predicted", "max"),
                        p37_max=("p37_num", "max"),
                        p75_max=("p75_num", "max"),
                    )
                    daily_tbl["วันที่"] = pd.to_datetime(daily_tbl["date_obj"]).dt.strftime("%d %b %Y")
                    daily_tbl["ความเสี่ยง (CQR-ACI)"] = [
                        risk_tier_badge(
                            classify_risk_tier(r.p50_max, r.ci90_upper_max)[0],
                            dark_mode=dark_mode,
                        )[0]
                        if pd.notna(r.p50_max) and pd.notna(r.ci90_upper_max)
                        else "-"
                        for r in daily_tbl.itertuples(index=False)
                    ]
                    daily_tbl["โอกาส >37.5 (%)"] = daily_tbl["p37_max"].apply(
                        lambda v: format_prob_display(v) or "-"
                    )
                    daily_tbl["โอกาส >75.0 (%)"] = daily_tbl["p75_max"].apply(
                        lambda v: format_prob_display(v) or "-"
                    )
                    daily_tbl = append_thai_aqi_columns(daily_tbl, "p50_max", "ระดับ")
                    daily_tbl = daily_tbl.rename(columns={
                        "p50_max": "ค่ากลาง (P50 สูงสุด)",
                        "ci90_upper_max": "ขอบบน 90% (CI90 Upper)",
                        "ci90_lower_min": "ขอบล่าง 90% (CI90 Lower)",
                        "mean": "ค่าเฉลี่ย (Point)",
                    })
                    st.dataframe(
                        daily_tbl[
                            [
                                "วันที่",
                                "ค่ากลาง (P50 สูงสุด)",
                                "ขอบบน 90% (CI90 Upper)",
                                "ขอบล่าง 90% (CI90 Lower)",
                                "ค่าเฉลี่ย (Point)",
                                "โอกาส >37.5 (%)",
                                "โอกาส >75.0 (%)",
                                "ความเสี่ยง (CQR-ACI)",
                                "ระดับ",
                                "Thai AQI (เทียบเท่ารายชั่วโมง)",
                                "คำแนะนำสุขภาพ",
                            ]
                        ].round(1),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    daily_tbl = daily_rows.groupby("date_obj")["predicted"].agg(["mean", "max", "min"]).reset_index()
                    daily_tbl["วันที่"] = pd.to_datetime(daily_tbl["date_obj"]).dt.strftime("%d %b %Y")
                    daily_tbl = append_thai_aqi_columns(daily_tbl, "max", "ระดับ")
                    st.dataframe(
                        daily_tbl[
                            ["วันที่", "mean", "max", "min", "ระดับ", "Thai AQI (เทียบเท่ารายชั่วโมง)", "คำแนะนำสุขภาพ"]
                        ].round(1),
                        width="stretch",
                        hide_index=True,
                    )
                st.caption(HOURLY_AQI_DISCLAIMER_TH)

    with tab2:
        if tab2.open:
            render_alert_section(
                pm25_pred_max,
                province,
                pm25_trend,
                dark_mode=dark_mode,
                p50_max=p50_max_7d,
                ci90_upper_max=ci90_max_7d,
                prob_gt_37_5_max=prob_37_5_max_7d,
                prob_gt_75_0_max=prob_75_0_max_7d,
            )
            st.divider()
            st.subheader("📅 ปฏิทินความเสี่ยง (7 วันข้างหน้า)")
            if not fore_period.empty:
                daily_cal = fore_period.copy()
                daily_cal["date"] = daily_cal["Datetime"].dt.date
                if has_prob_fore:
                    daily_cal["p50_num"] = pd.to_numeric(daily_cal["pm25_p50"], errors="coerce")
                    daily_cal["u90_num"] = pd.to_numeric(daily_cal["ci90_upper"], errors="coerce")
                    daily_max = daily_cal.groupby("date", as_index=False).agg(
                        val_main=("p50_num", "max"),
                        val_upper=("u90_num", "max"),
                    )
                else:
                    daily_max = daily_cal.groupby("date", as_index=False).agg(
                        val_main=("predicted", "max"),
                    )
                    daily_max["val_upper"] = np.nan

                cal_cards = []
                for row in daily_max.itertuples(index=False):
                    if pd.isna(row.val_main):
                        continue
                    v_main = float(row.val_main)
                    risk_html = ""
                    top_border = None
                    if pd.notna(row.val_upper):
                        v_up = float(row.val_upper)
                        tier_c, prio = classify_risk_tier(v_main, v_up)
                        badge_lbl, badge_col = risk_tier_badge(tier_c, simple_mode=False, dark_mode=dark_mode)
                        if prio >= 1:
                            top_border = badge_col
                        risk_html = (
                            f"<div style=\"margin-top: 6px; font-size: 10px; font-weight: 800; color: {badge_col}; "
                            f"background: {badge_col}18; padding: 2px 8px; border-radius: 6px; display: inline-block; "
                            f"font-family: 'Prompt', sans-serif; border: 1px solid {badge_col}28;\">{badge_lbl}</div>"
                        )
                    cal_cards.append(
                        build_calendar_day_card_html(
                            row.date.strftime("%d %b"),
                            v_main,
                            pal,
                            dark_mode=dark_mode,
                            upper_val=row.val_upper,
                            upper_label="CI90 ถึง",
                            risk_badge_html=risk_html,
                            top_border_color=top_border,
                            min_width_px=120,
                        )
                    )
                if cal_cards:
                    st.markdown(f"<div class='cal-grid'>{''.join(cal_cards)}</div>", unsafe_allow_html=True)
                    st.caption(HOURLY_AQI_DISCLAIMER_TH)

    with tab3:
        if tab3.open:
            avail_days, min_firms_dt, max_firms_dt = resolve_firms_available_days(firms)
            col_map, col_ctrl = st.columns([3, 1])
            with col_ctrl:
                st.subheader("⚙️ ตั้งค่า")
                if avail_days > 1:
                    days_back = st.slider("ย้อนหลัง (วัน)", 1, avail_days, avail_days)
                else:
                    days_back = 1
                    st.caption("ข้อมูลจุดความร้อนที่มีในระบบ: 1 วันล่าสุด")
                top_n = st.slider("Top N จุดสำคัญ", 5, 50, 20)
                wind_override = st.number_input("ทิศทางลม (องศา)", 0.0, 360.0, float(wind_deg) % 360.0, step=5.0)
                if min_firms_dt is not None and max_firms_dt is not None:
                    win_start = max(min_firms_dt, max_firms_dt - pd.Timedelta(days=max(days_back - 1, 0)))
                    st.caption(
                        f"ข้อมูลจริง: {win_start.strftime('%d %b')} – {max_firms_dt.strftime('%d %b %Y')} "
                        f"(รวม {days_back} วัน)"
                    )
            with col_map:
                recent_firms_tab = filter_firms_by_days(firms, days_back)
                st.plotly_chart(
                    plot_hotspot_priority_map(recent_firms_tab, province, wind_override, top_n, dark_mode=dark_mode),
                    width="stretch",
                    theme=None,
                )

    with tab4:
        if tab4.open:
            st.subheader("🧠 อธิบายการตัดสินใจของโมเดล (SHAP)")
            shap_df = load_shap_data()
            explained_dt, pm25_latest_pred, X_latest_full, explained_horizon_h = _resolve_shap_explain_context(
                prov_data, fore_period, province, model_bundle, feature_names, shap_df
            )

            if explained_dt is not None:
                st.caption(
                    f"🎯 อธิบายช่วงพยากรณ์สูงสุดใน 24 ชม. ข้างหน้า: "
                    f"**{explained_dt.strftime('%d %b %Y %H:%M')} ICT** "
                    f"(ค่าพยากรณ์ {pm25_latest_pred:.1f} µg/m³)"
                )

            summary_html = get_shap_summary_html(
                model_bundle,
                X_latest_full,
                feature_names,
                pm25_latest_pred,
                precomputed_shap=shap_df,
                province=province,
                target_datetime=explained_dt,
                horizon_h=explained_horizon_h,
            )
            if summary_html:
                st.markdown(
                    f"<div style='background:{pal['shap_banner_bg']};border-left:4px solid {pal['shap_banner_border']};padding:14px;border-radius:8px;margin-bottom:16px;color:{pal['shap_banner_text']}'>{summary_html}</div>",
                    unsafe_allow_html=True,
                )
            c1, c2 = st.columns(2)
            with c1:
                wf_fig = plot_shap_waterfall(
                    model_bundle,
                    X_latest_full,
                    feature_names,
                    precomputed_shap=shap_df,
                    province=province,
                    target_datetime=explained_dt,
                    dark_mode=dark_mode,
                    horizon_h=explained_horizon_h,
                )
                if wf_fig:
                    st.plotly_chart(wf_fig, width="stretch", theme=None)
                else:
                    st.warning("ไม่สามารถแสดง SHAP Waterfall ได้")
            with c2:
                st.plotly_chart(
                    plot_feature_importance(model_bundle, feature_names, dark_mode=dark_mode),
                    width="stretch",
                    theme=None,
                )

    with tab5:
        if tab5.open:
            st.subheader("📈 การติดตามความแม่นยำของโมเดล (Live Evaluation & Backtest)")
            try:
                metrics_df = load_model_metrics()
                hist_df = load_predictions_history()

                actual_all = all_data.copy()
                actual_mask = _is_actual_mask(actual_all["is_predicted"])
                actual_all["PM25"] = pd.to_numeric(actual_all["PM25"], errors="coerce")
                actual_all = (
                    actual_all[actual_mask & actual_all["PM25"].notna()][["Province", "Datetime", "PM25"]]
                    .drop_duplicates(subset=["Province", "Datetime"], keep="last")
                )

                live_joined = pd.DataFrame()
                if not hist_df.empty and not actual_all.empty:
                    live_joined = hist_df.merge(
                        actual_all,
                        left_on=["Province", "target_datetime"],
                        right_on=["Province", "Datetime"],
                        how="inner",
                    )

                live_eval_from_hist = _compute_live_metrics_from_joined(live_joined)
                if not metrics_df.empty and not live_eval_from_hist.empty:
                    # Prefer full-day rows from model_metrics.csv over truncated ~7-day live slices
                    merged_eval = (
                        pd.concat([metrics_df, live_eval_from_hist], ignore_index=True)
                        .drop_duplicates(subset=["date", "horizon_h"], keep="first")
                        .sort_values(["date", "horizon_h"])
                        .reset_index(drop=True)
                    )
                    # Backfill probabilistic metrics & n_samples_prob from live_eval_from_hist when missing in CSV
                    backfill_prob_cols = [*PROBABILISTIC_METRICS_COLS, "n_samples_prob"]
                    prob_src = live_eval_from_hist[["date", "horizon_h", *backfill_prob_cols]].drop_duplicates(
                        subset=["date", "horizon_h"], keep="last"
                    )
                    merged_eval = merged_eval.merge(
                        prob_src, on=["date", "horizon_h"], how="left", suffixes=("", "_live")
                    )
                    for p_col in backfill_prob_cols:
                        live_col = f"{p_col}_live"
                        if live_col in merged_eval.columns:
                            merged_eval[p_col] = merged_eval[p_col].fillna(merged_eval[live_col])
                            merged_eval = merged_eval.drop(columns=[live_col])
                    eval_df = merged_eval
                elif not metrics_df.empty:
                    eval_df = metrics_df.sort_values(["date", "horizon_h"]).reset_index(drop=True)
                else:
                    eval_df = live_eval_from_hist
                # Defensively mask h <= 1 Open-Meteo AQ on pre-fix CSV rows (CAMS analysis-time leakage)
                if not eval_df.empty and {"horizon_h", "mae_openmeteo", "rmse_openmeteo"}.issubset(eval_df.columns):
                    eval_df = eval_df.copy()
                    eval_df.loc[eval_df["horizon_h"] <= 1, ["mae_openmeteo", "rmse_openmeteo"]] = np.nan

                st.markdown("### 📡 Live Forecast Evaluation")
                st.caption(
                    "ℹ️ ฐานข้อมูลหลักสำหรับเทรนและประเมินผลแบบ Live ด้านล่างอ้างอิงจาก "
                    "**Open-Meteo Air Quality (CAMS Global Model Analysis ~45 กม.)** "
                    "ดูการเทียบกับสถานีตรวจวัดภาคพื้นดินของไทย (Air4Thai & GISTDA) ได้ที่หัวข้อด้านล่าง"
                )
                if eval_df.empty:
                    st.info(
                        "⏳ ระบบเพิ่งอัปเกรดเป็น long-format multi-horizon — "
                        "Metrics แบบ Live จะเริ่มแสดงหลังครบรอบการพยากรณ์และตรวจวัดจริง 24 ชม."
                    )
                    if not hist_df.empty:
                        latest_origin = hist_df["origin_datetime"].max()
                        origin_txt = latest_origin.strftime("%d %b %Y %H:%M ICT") if pd.notna(latest_origin) else "-"
                        st.caption(
                            f"บันทึกการพยากรณ์ล่วงหน้าแล้ว {len(hist_df):,} แถว "
                            f"(Origin ล่าสุด: {origin_txt}) รอค่าตรวจวัดจริงเพื่อคำนวณผลประเมิน"
                        )
                else:
                    focus_h = 24 if (eval_df["horizon_h"] == 24).any() else int(eval_df["horizon_h"].min())
                    focus_df = eval_df[eval_df["horizon_h"] == focus_h]

                    mae_xgb_h = _weighted_mean(focus_df, "mae_xgb")
                    rmse_xgb_h = _weighted_rmse(focus_df, "rmse_xgb")
                    mae_pers_h = _weighted_mean(focus_df, "mae_persistence")
                    mae_om_h = _weighted_mean(focus_df, "mae_openmeteo")
                    total_samples = int(eval_df["n_samples"].sum())
                    focus_samples = int(focus_df["n_samples"].sum())

                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric(
                        f"MAE ({focus_h}h XGBoost)",
                        f"{mae_xgb_h:.2f} µg/m³" if mae_xgb_h is not None else "N/A",
                    )
                    m2.metric(
                        f"RMSE ({focus_h}h XGBoost)",
                        f"{rmse_xgb_h:.2f} µg/m³" if rmse_xgb_h is not None else "N/A",
                    )
                    if mae_pers_h is not None and mae_xgb_h is not None:
                        m3.metric(
                            f"vs Persistence ({focus_h}h)",
                            f"{mae_pers_h:.2f} µg/m³",
                            delta=f"{mae_xgb_h - mae_pers_h:+.2f} MAE",
                            delta_color="inverse",
                        )
                    else:
                        m3.metric(f"vs Persistence ({focus_h}h)", "N/A")

                    if mae_om_h is not None and mae_xgb_h is not None:
                        m4.metric(
                            f"vs Open-Meteo AQ ({focus_h}h)",
                            f"{mae_om_h:.2f} µg/m³",
                            delta=f"{mae_xgb_h - mae_om_h:+.2f} MAE",
                            delta_color="inverse",
                        )
                    else:
                        m4.metric(f"vs Open-Meteo AQ ({focus_h}h)", "N/A")

                    m5.metric("Total Samples", f"{total_samples:,}", delta=f"{focus_h}h: {focus_samples:,}")

                    # Grouped bar chart across horizon_h
                    horizon_rows = []
                    for h, h_grp in eval_df.groupby("horizon_h", sort=True):
                        horizon_rows.append({
                            "horizon_h": int(h),
                            "horizon_label": f"{int(h)}h",
                            "mae_xgb": _weighted_mean(h_grp, "mae_xgb"),
                            "mae_persistence": _weighted_mean(h_grp, "mae_persistence"),
                            "mae_openmeteo": _weighted_mean(h_grp, "mae_openmeteo"),
                            "rmse_xgb": _weighted_rmse(h_grp, "rmse_xgb"),
                            "rmse_persistence": _weighted_rmse(h_grp, "rmse_persistence"),
                            "rmse_openmeteo": _weighted_rmse(h_grp, "rmse_openmeteo"),
                        })
                    horizon_summary = pd.DataFrame(horizon_rows).sort_values("horizon_h")

                    col_mae, col_rmse = st.columns(2)
                    with col_mae:
                        fig_mae_h = go.Figure()
                        fig_mae_h.add_trace(go.Bar(
                            name="XGBoost",
                            x=horizon_summary["horizon_label"],
                            y=horizon_summary["mae_xgb"],
                            marker_color=pal["accent"],
                        ))
                        if horizon_summary["mae_persistence"].notna().any():
                            fig_mae_h.add_trace(go.Bar(
                                name="Persistence",
                                x=horizon_summary["horizon_label"],
                                y=horizon_summary["mae_persistence"],
                                marker_color="#94a3b8",
                            ))
                        if horizon_summary["mae_openmeteo"].notna().any():
                            fig_mae_h.add_trace(go.Bar(
                                name="Open-Meteo AQ",
                                x=horizon_summary["horizon_label"],
                                y=horizon_summary["mae_openmeteo"],
                                marker_color=pal["forecast_line"],
                            ))
                        fig_mae_h.update_layout(
                            title="เปรียบเทียบ MAE ตาม Horizon",
                            barmode="group",
                            xaxis_title="Forecast Horizon",
                            yaxis_title="MAE (µg/m³)",
                            height=380,
                            legend=dict(orientation="h", y=1.12),
                        )
                        _style_plotly_fig(fig_mae_h, pal)
                        st.plotly_chart(fig_mae_h, width="stretch", theme=None)

                    with col_rmse:
                        fig_rmse_h = go.Figure()
                        fig_rmse_h.add_trace(go.Bar(
                            name="XGBoost",
                            x=horizon_summary["horizon_label"],
                            y=horizon_summary["rmse_xgb"],
                            marker_color=pal["accent"],
                        ))
                        if horizon_summary["rmse_persistence"].notna().any():
                            fig_rmse_h.add_trace(go.Bar(
                                name="Persistence",
                                x=horizon_summary["horizon_label"],
                                y=horizon_summary["rmse_persistence"],
                                marker_color="#94a3b8",
                            ))
                        if horizon_summary["rmse_openmeteo"].notna().any():
                            fig_rmse_h.add_trace(go.Bar(
                                name="Open-Meteo AQ",
                                x=horizon_summary["horizon_label"],
                                y=horizon_summary["rmse_openmeteo"],
                                marker_color=pal["forecast_line"],
                            ))
                        fig_rmse_h.update_layout(
                            title="เปรียบเทียบ RMSE ตาม Horizon",
                            barmode="group",
                            xaxis_title="Forecast Horizon",
                            yaxis_title="RMSE (µg/m³)",
                            height=380,
                            legend=dict(orientation="h", y=1.12),
                        )
                        _style_plotly_fig(fig_rmse_h, pal)
                        st.plotly_chart(fig_rmse_h, width="stretch", theme=None)

                    st.caption(
                        "ℹ️ หมายเหตุ: ไม่แสดงแท่ง Open-Meteo AQ ที่ `1h` เนื่องจากค่า CAMS ณ ชั่วโมงปัจจุบันเป็นค่า analysis "
                        "(ไม่ใช่การพยากรณ์ล่วงหน้าจริง) และไม่แสดงที่ `120h–168h` เนื่องจากเกินขอบเขตพยากรณ์ของ Open-Meteo AQ API"
                    )

                    # Daily MAE trend chart
                    avail_horizons = sorted(eval_df["horizon_h"].unique().tolist())
                    default_idx = avail_horizons.index(focus_h) if focus_h in avail_horizons else 0
                    selected_trend_h = st.selectbox(
                        "เลือก Horizon สำหรับแนวโน้ม MAE รายวัน",
                        avail_horizons,
                        index=default_idx,
                        format_func=lambda h: f"{h} ชั่วโมง ({h}h)",
                        key="perf_trend_horizon",
                    )
                    trend_df = eval_df[eval_df["horizon_h"] == selected_trend_h].sort_values("date")
                    fig_trend = go.Figure()
                    fig_trend.add_trace(go.Scatter(
                        x=trend_df["date"], y=trend_df["mae_xgb"],
                        name="XGBoost", mode="lines+markers",
                        line=dict(color=pal["accent"], width=2.5),
                    ))
                    if trend_df["mae_persistence"].notna().any():
                        fig_trend.add_trace(go.Scatter(
                            x=trend_df["date"], y=trend_df["mae_persistence"],
                            name="Persistence", mode="lines+markers",
                            line=dict(color="#94a3b8", width=2, dash="dash"),
                        ))
                    if trend_df["mae_openmeteo"].notna().any():
                        fig_trend.add_trace(go.Scatter(
                            x=trend_df["date"], y=trend_df["mae_openmeteo"],
                            name="Open-Meteo AQ", mode="lines+markers",
                            line=dict(color=pal["forecast_line"], width=2, dash="dot"),
                        ))
                    fig_trend.update_layout(
                        title=f"แนวโน้ม MAE รายวัน (Horizon {selected_trend_h}h)",
                        xaxis_title="วันที่",
                        yaxis_title="MAE (µg/m³)",
                        height=360,
                        hovermode="x unified",
                        legend=dict(orientation="h", y=1.12),
                    )
                    _style_plotly_fig(fig_trend, pal)
                    st.plotly_chart(fig_trend, width="stretch", theme=None)

                    # Per-province error breakdown
                    st.markdown("#### 🗺️ ความคลาดเคลื่อนรายจังหวัด (Live Overlap)")
                    if not live_joined.empty:
                        prov_records = []
                        for prov_name, grp in live_joined.groupby("Province", sort=True):
                            y_t = grp["PM25"].to_numpy(dtype=float)
                            y_p = grp["predicted_pm25"].to_numpy(dtype=float)
                            valid_pers = grp[grp["persistence_pred"].notna()]
                            pers_mae = (
                                float(mean_absolute_error(valid_pers["PM25"], valid_pers["persistence_pred"]))
                                if not valid_pers.empty
                                else np.nan
                            )
                            prov_records.append({
                                "Province": prov_name,
                                "Samples": int(len(grp)),
                                "MAE (XGBoost)": float(mean_absolute_error(y_t, y_p)),
                                "RMSE (XGBoost)": float(np.sqrt(mean_squared_error(y_t, y_p))),
                                "Bias (Pred - Actual)": float((y_p - y_t).mean()),
                                "MAE (Persistence)": pers_mae,
                            })
                        prov_df = pd.DataFrame(prov_records).sort_values("MAE (XGBoost)", ascending=False)
                        c_pbar, c_ptbl = st.columns([1.2, 1])
                        with c_pbar:
                            fig_prov = px.bar(
                                prov_df.sort_values("MAE (XGBoost)"),
                                x="MAE (XGBoost)",
                                y="Province",
                                orientation="h",
                                color="MAE (XGBoost)",
                                color_continuous_scale=pal["gain_scale"],
                                title="MAE รายจังหวัด (ทุก Horizon รวม)",
                            )
                            fig_prov.update_layout(
                                height=360,
                                showlegend=False,
                                coloraxis_showscale=False,
                            )
                            _style_plotly_fig(fig_prov, pal)
                            st.plotly_chart(fig_prov, width="stretch", theme=None)
                        with c_ptbl:
                            st.dataframe(prov_df.round(2), width="stretch", hide_index=True)
                    else:
                        st.caption("ยังไม่พบช่วงเวลาซ้อนทับระหว่าง `predictions_history.csv` และ `dashboard_data.csv` สำหรับจำแนกรายจังหวัด")

                    # Block 1: Live Probabilistic Calibration KPIs
                    st.markdown("#### 🎯 Live Probabilistic Calibration (CQR-ACI)")
                    prob_focus_df = focus_df[focus_df["picp_90"].notna()] if "picp_90" in focus_df.columns else pd.DataFrame()
                    prob_all_df = eval_df[eval_df["picp_90"].notna()] if "picp_90" in eval_df.columns else pd.DataFrame()
                    prob_kpi_src = prob_focus_df if not prob_focus_df.empty else prob_all_df
                    if not prob_kpi_src.empty:
                        scope_label = f"{focus_h}h" if not prob_focus_df.empty else "ทุก Horizon"
                        prob_kpi_src = prob_kpi_src.copy()
                        if "n_samples_prob" in prob_kpi_src.columns:
                            prob_kpi_src["_prob_weight"] = prob_kpi_src["n_samples_prob"].where(
                                prob_kpi_src["n_samples_prob"].notna() & (prob_kpi_src["n_samples_prob"] > 0),
                                prob_kpi_src["n_samples"],
                            )
                        else:
                            prob_kpi_src["_prob_weight"] = prob_kpi_src["n_samples"]
                        live_picp90 = _weighted_mean(prob_kpi_src, "picp_90", w_col="_prob_weight")
                        live_picp50 = _weighted_mean(prob_kpi_src, "picp_50", w_col="_prob_weight")
                        live_mpiw90 = _weighted_mean(prob_kpi_src, "mpiw_90", w_col="_prob_weight")
                        live_wink90 = _weighted_mean(prob_kpi_src, "winkler_90", w_col="_prob_weight")

                        pm1, pm2, pm3, pm4 = st.columns(4)
                        if live_picp90 is not None:
                            pm1.metric(
                                f"PICP 90% ({scope_label})",
                                f"{live_picp90 * 100:.1f}%",
                                delta=f"{(live_picp90 - 0.90) * 100:+.1f}% vs 90.0%",
                                delta_color="off",
                            )
                        else:
                            pm1.metric(f"PICP 90% ({scope_label})", "N/A")
                        pm2.metric(
                            f"PICP 50% ({scope_label})",
                            f"{live_picp50 * 100:.1f}%" if live_picp50 is not None else "N/A",
                        )
                        pm3.metric(
                            f"MPIW 90% ({scope_label})",
                            f"{live_mpiw90:.2f} µg/m³" if live_mpiw90 is not None else "N/A",
                        )
                        pm4.metric(
                            f"Winkler Score 90% ({scope_label})",
                            f"{live_wink90:.2f}" if live_wink90 is not None else "N/A",
                        )
                    else:
                        st.info(
                            "⏳ Live Probabilistic Coverage (`PICP 90%`, `MPIW 90%`, `Winkler Score 90%`) "
                            "จะเริ่มคำนวณอัตโนมัติหลังพยากรณ์ชุด v3 แรกครบกำหนดตรวจวัดจริง"
                        )

                st.divider()
                backtest_metrics = load_backtest_metrics()
                bt_meta_top = (
                    backtest_metrics.get("metadata", {})
                    if isinstance(backtest_metrics, dict) and isinstance(backtest_metrics.get("metadata"), dict)
                    else {}
                )
                bt_model_type = str(bt_meta_top.get("model_type", "direct_residual"))
                if bt_model_type == "direct_residual":
                    st.markdown("### 🧪 Offline 2025 Backtest Benchmark (Multi-Horizon Direct Residual)")
                elif bt_model_type == "residual_recursive":
                    st.markdown("### 🧪 Offline 2025 Backtest Benchmark (Residual Recursive)")
                else:
                    st.markdown("### 🧪 Offline 2025 Recursive Backtest Benchmark")

                if backtest_metrics is None:
                    st.info(
                        "ℹ️ ยังไม่มีไฟล์ผล Backtest ออฟไลน์ (`data/processed/backtest_metrics.json`) — "
                        "สามารถสร้างได้ด้วย `python src/modeling/evaluate.py`"
                    )
                else:
                    bt_caption = _build_backtest_summary_caption(backtest_metrics)
                    if bt_caption:
                        st.caption(bt_caption)

                    rec_df = _build_backtest_recursive_df(backtest_metrics)
                    if not rec_df.empty:
                        prod_method = _get_backtest_method_label(backtest_metrics)
                        bt_rec_meta = (
                            bt_meta_top.get("recursive_backtest", {})
                            if isinstance(bt_meta_top.get("recursive_backtest"), dict)
                            else {}
                        )
                        n_traj = bt_rec_meta.get("n_trajectories")
                        bt_title = (
                            f"2025 Backtest — Window MAE<br><sup>{int(n_traj):,} Trajectories (8 จังหวัดภาคเหนือ)</sup>"
                            if n_traj
                            else "2025 Backtest — Window MAE"
                        )

                        c_bt_chart, c_bt_tbl = st.columns([1, 1.35])
                        with c_bt_chart:
                            fig_bt = px.bar(
                                rec_df,
                                x="Horizon",
                                y="Window MAE",
                                color="Method",
                                barmode="group",
                                color_discrete_map={
                                    prod_method: pal["accent"],
                                    "Persistence": "#94a3b8",
                                    "Diurnal Persistence": pal["forecast_line"],
                                },
                                title=bt_title,
                            )
                            fig_bt.update_layout(
                                height=390,
                                margin=dict(t=92),
                                legend=dict(orientation="h", y=1.10, title_text=""),
                            )
                            _style_plotly_fig(fig_bt, pal)
                            st.plotly_chart(fig_bt, width="stretch", theme=None)
                        with c_bt_tbl:
                            st.dataframe(rec_df.round(3), width="stretch", hide_index=True)

                    one_step_df = _build_backtest_onestep_df(backtest_metrics)
                    if not one_step_df.empty:
                        one_step_title = (
                            "📊 Horizon h=1 Evaluation (Train / Val / Test 2025)"
                            if bt_model_type == "direct_residual"
                            else "📊 1-Step Teacher-Forced Evaluation (Train / Val / Test 2025)"
                        )
                        with st.expander(one_step_title, expanded=False):
                            st.dataframe(one_step_df.round(4), width="stretch", hide_index=True)

                # Block 2: Offline 2025 Probabilistic Backtest (M0-M4)
                prob_bt = load_probabilistic_backtest_metrics()
                if prob_bt is not None:
                    st.divider()
                    st.markdown("### 🎯 Offline 2025 Probabilistic Backtest (M0–M4 Ablation)")
                    prob_meta = prob_bt.get("metadata", {}) if isinstance(prob_bt.get("metadata"), dict) else {}
                    n_pts = prob_meta.get("n_total_points")
                    n_orig = prob_meta.get("n_test_origins")
                    pts_txt = f"{int(n_pts):,} จุด ({int(n_orig):,} วัน × 8 จังหวัด × 168h)" if n_pts and n_orig else "Online Test 2025"
                    st.caption(
                        f"Train 2023 → Cal 2024 → Online Test 2025 ({pts_txt}) · "
                        "เปรียบเทียบ M0 (Gaussian) ถึง M4 (Asymmetric CQR + Delayed ACI + Hotspot Volatility)"
                    )

                    prob_overall_df = _build_prob_backtest_overall_df(prob_bt)
                    if not prob_overall_df.empty:
                        c_pb_w, c_pb_p = st.columns(2)
                        with c_pb_w:
                            fig_wink = px.bar(
                                prob_overall_df,
                                x="Model",
                                y="Winkler 90%",
                                color="Model",
                                title="Winkler Interval Score 90% (ยิ่งต่ำยิ่งดี)",
                            )
                            fig_wink.update_layout(height=360, showlegend=False, xaxis_title="")
                            _style_plotly_fig(fig_wink, pal)
                            st.plotly_chart(fig_wink, width="stretch", theme=None)
                        with c_pb_p:
                            fig_picp = px.bar(
                                prob_overall_df,
                                x="Model",
                                y="PICP 90% (%)",
                                color="Model",
                                title="Empirical Coverage PICP 90% (เป้าหมาย 90%)",
                            )
                            fig_picp.add_hline(y=90.0, line_dash="dash", line_color="#047857" if not dark_mode else "#34d399", line_width=2)
                            fig_picp.update_layout(height=360, showlegend=False, xaxis_title="", yaxis_range=[0, 100])
                            _style_plotly_fig(fig_picp, pal)
                            st.plotly_chart(fig_picp, width="stretch", theme=None)

                        st.dataframe(prob_overall_df.round(3), width="stretch", hide_index=True)

                    regime_season_df = _build_prob_backtest_regime_season_df(prob_bt)
                    if not regime_season_df.empty:
                        with st.expander(
                            "📊 ผลแยกตามเกณฑ์ฝุ่นไทย (<37.5 / 37.5–75 / >75 µg/m³) และฤดูกาล (Burning vs Non-Burning)",
                            expanded=False,
                        ):
                            st.dataframe(regime_season_df.round(3), width="stretch", hide_index=True)

                    cost_alert_df = _build_prob_cost_alerting_df(prob_bt)
                    if not cost_alert_df.empty:
                        with st.expander(
                            "🚨 ประสิทธิภาพการแจ้งเตือน 24h Peak Alerting (Cost-Sensitive Evaluation)",
                            expanded=False,
                        ):
                            st.dataframe(cost_alert_df.round(3), width="stretch", hide_index=True)

                # Block 3: Live 40-State ACI Snapshot
                aci_state = load_aci_state()
                if aci_state is not None:
                    aci_df = _build_aci_state_df(aci_state)
                    if not aci_df.empty:
                        st.divider()
                        with st.expander(
                            "🎛️ สถานะ Adaptive Conformal Inference (40 States: 8 จังหวัด × 5 Buckets)",
                            expanded=False,
                        ):
                            total_updates = int(aci_df["Updates"].sum())
                            updated_utc = aci_state.get("updated_at_utc") or "-"
                            alpha_target = aci_state.get("alpha_target", 0.10)
                            st.caption(
                                f"อัปเดตล่าสุด (UTC): {updated_utc} | α เป้าหมาย: {alpha_target} "
                                f"| อัปเดตสะสม: {total_updates:,} ครั้ง ({len(aci_df)} states)"
                            )
                            st.dataframe(aci_df.round(4), width="stretch", hide_index=True)

                # Block 4: Thai Official Ground-Truth Cross-Check (Air4Thai PCD + GISTDA PM2.5)
                st.divider()
                st.markdown("### 🇹🇭 Thai Ground-Truth Cross-Check (Air4Thai & GISTDA)")
                thai_status = load_thai_obs_status()
                if thai_status is not None:
                    raw_a4t = thai_status.get("air4thai")
                    raw_gis = thai_status.get("gistda")
                    a4t_meta: dict[str, object] = raw_a4t if isinstance(raw_a4t, dict) else {}
                    gis_meta: dict[str, object] = raw_gis if isinstance(raw_gis, dict) else {}
                    aia_txt = " · AIA TLS" if a4t_meta.get("aia_tls_fallback_used") else ""
                    st.caption(
                        f"สถานะล่าสุด ({thai_status.get('obs_date', '-')}) — "
                        f"Overall: `{thai_status.get('status', 'unknown')}` | "
                        f"Air4Thai: `{a4t_meta.get('status', '-')}` "
                        f"({a4t_meta.get('stations_fresh', 0)}/{a4t_meta.get('stations_matched', 0)} สถานีสด{aia_txt}) | "
                        f"GISTDA: `{gis_meta.get('status', '-')}` ({gis_meta.get('provinces_matched', 0)}/8 จังหวัด)"
                    )

                thai_obs_df = load_thai_observations()
                thai_val_df = load_thai_validation_metrics()
                air4thai_stns_df = load_air4thai_stations()

                if thai_obs_df.empty and thai_val_df.empty:
                    st.info(
                        "⏳ ยังไม่มีข้อมูลอ้างอิงจากสถานี Air4Thai และ GISTDA ในคลัง — "
                        "ระบบจะดึงและบันทึกอัตโนมัติในรอบ Daily Workflow ถัดไป (17:17 น.)"
                    )
                else:
                    if not thai_obs_df.empty:
                        latest_obs_date = str(thai_obs_df["obs_date"].max())
                        latest_thai = (
                            thai_obs_df[thai_obs_df["obs_date"] == latest_obs_date]
                            .sort_values("Province")
                            .copy()
                        )
                        st.markdown(f"#### 📍 ค่าเปรียบเทียบล่าสุด 8 จังหวัดภาคเหนือ ({latest_obs_date})")
                        snap_tbl = pd.DataFrame(
                            {
                                "จังหวัด": latest_thai["Province"].map(get_province_display_name),
                                "สถานีหลัก Air4Thai": latest_thai.apply(
                                    lambda r: (
                                        f"{r.get('air4thai_primary_station_id', '-')} "
                                        f"({float(r['air4thai_primary_distance_km']):.1f} กม.)"
                                        if pd.notna(r.get("air4thai_primary_station_id"))
                                        and pd.notna(r.get("air4thai_primary_distance_km"))
                                        else "-"
                                    ),
                                    axis=1,
                                ),
                                "Air4Thai Primary 24h": latest_thai.get("air4thai_primary_pm25", np.nan),
                                "Air4Thai Median 24h": latest_thai.get("air4thai_median_pm25", np.nan),
                                "Air4Thai Max 24h": latest_thai.get("air4thai_max_pm25", np.nan),
                                "GISTDA 24h": latest_thai.get("gistda_pm25_24h", np.nan),
                                "GISTDA 1h": latest_thai.get("gistda_pm25_1h", np.nan),
                                "สถานีสด": latest_thai.apply(
                                    lambda r: (
                                        f"{int(r['air4thai_fresh_stations'])}/{int(r['air4thai_total_stations'])}"
                                        if pd.notna(r.get("air4thai_fresh_stations"))
                                        and pd.notna(r.get("air4thai_total_stations"))
                                        else "-"
                                    ),
                                    axis=1,
                                ),
                            }
                        )
                        st.dataframe(snap_tbl.round(1), width="stretch", hide_index=True)

                    val_summary = summarize_thai_validation(thai_val_df)
                    val_metrics = val_summary["metrics"] if isinstance(val_summary.get("metrics"), dict) else {}
                    val_chart_df = val_summary.get("chart_df")
                    n_val_days = int(val_summary.get("n_days", 0)) if isinstance(val_summary.get("n_days"), int) else 0

                    if isinstance(val_chart_df, pd.DataFrame) and not val_chart_df.empty:
                        st.markdown(
                            f"#### 📊 สถิติความคลาดเคลื่อนสะสมเทียบสถานีจริง ({n_val_days} วัน — เทียบตรงหน่วย 24h/1h)"
                        )
                        m_xgb_a4t = val_metrics.get("xgb_vs_air4thai_primary", {})
                        m_cams_a4t = val_metrics.get("cams_vs_air4thai_primary", {})
                        m_xgb_gis = val_metrics.get("xgb_vs_gistda_24h", {})

                        tk1, tk2, tk3, tk4 = st.columns(4)
                        tk1.metric(
                            "MAE: XGBoost vs Air4Thai (24h)",
                            f"{m_xgb_a4t['mae']:.2f} µg/m³" if m_xgb_a4t.get("mae") is not None else "N/A",
                            delta=f"n={m_xgb_a4t.get('n', 0)}",
                            delta_color="off",
                        )
                        tk2.metric(
                            "MAE: CAMS vs Air4Thai (24h)",
                            f"{m_cams_a4t['mae']:.2f} µg/m³" if m_cams_a4t.get("mae") is not None else "N/A",
                            delta=f"n={m_cams_a4t.get('n', 0)}",
                            delta_color="off",
                        )
                        tk3.metric(
                            "Bias: XGBoost − Air4Thai",
                            f"{m_xgb_a4t['bias']:+.2f} µg/m³" if m_xgb_a4t.get("bias") is not None else "N/A",
                        )
                        tk4.metric(
                            "MAE: XGBoost vs GISTDA (24h)",
                            f"{m_xgb_gis['mae']:.2f} µg/m³" if m_xgb_gis.get("mae") is not None else "N/A",
                            delta=f"n={m_xgb_gis.get('n', 0)}",
                            delta_color="off",
                        )

                        fig_thai_val = go.Figure()
                        fig_thai_val.add_trace(
                            go.Bar(
                                name="MAE (µg/m³)",
                                x=val_chart_df["Comparison"],
                                y=val_chart_df["MAE (µg/m³)"],
                                marker_color=pal["accent"],
                            )
                        )
                        fig_thai_val.add_trace(
                            go.Bar(
                                name="Mean Bias (Pred − Obs)",
                                x=val_chart_df["Comparison"],
                                y=val_chart_df["Bias (µg/m³)"],
                                marker_color=pal["forecast_line"],
                            )
                        )
                        fig_thai_val.update_layout(
                            title="เปรียบเทียบ MAE & Mean Bias กับสถานี Air4Thai และดาวเทียม GISTDA",
                            barmode="group",
                            xaxis_title="",
                            yaxis_title="µg/m³",
                            height=360,
                            legend=dict(orientation="h", y=1.12),
                        )
                        _style_plotly_fig(fig_thai_val, pal)
                        st.plotly_chart(fig_thai_val, width="stretch", theme=None)
                    else:
                        st.caption(
                            "⏳ รอสะสมผลการจับคู่พยากรณ์ 24 ชม. กับสถานี Air4Thai / GISTDA "
                            "(เริ่มบันทึกอัตโนมัติในรอบ `evaluate_daily.py` ถัดไป)"
                        )

                    if not air4thai_stns_df.empty:
                        n_fresh_all = int(air4thai_stns_df["is_fresh"].sum()) if "is_fresh" in air4thai_stns_df.columns else 0
                        with st.expander(
                            f"📍 รายละเอียดสถานี Air4Thai ทั้ง 8 จังหวัด ({n_fresh_all}/{len(air4thai_stns_df)} สถานีปกติ)",
                            expanded=False,
                        ):
                            stns_view = air4thai_stns_df.sort_values(
                                ["Province", "distance_km", "station_id"]
                            ).copy()
                            stns_tbl = pd.DataFrame(
                                {
                                    "จังหวัด": stns_view["Province"].map(get_province_display_name),
                                    "รหัส": stns_view["station_id"],
                                    "ชื่อสถานี": stns_view.get("name_th", ""),
                                    "ระยะห่าง (กม.)": stns_view.get("distance_km", np.nan),
                                    "PM2.5 24h": stns_view.get("pm25_24h", np.nan),
                                    "AQI": stns_view.get("aqi", np.nan),
                                    "อัปเดตล่าสุด": stns_view.get("obs_dt", ""),
                                    "สถานะ": stns_view.apply(
                                        lambda r: (
                                            "⭐ สถานีหลัก (ปกติ)"
                                            if bool(r.get("is_primary"))
                                            else ("✅ ปกติ" if bool(r.get("is_fresh")) else "⚠️ ค้าง >24 ชม.")
                                        ),
                                        axis=1,
                                    ),
                                }
                            )
                            st.dataframe(stns_tbl.round(1), width="stretch", hide_index=True)
            except Exception as e:
                st.error(f"เกิดข้อผิดพลาดในการโหลดข้อมูลประสิทธิภาพโมเดล: {e}")
