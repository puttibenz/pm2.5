"""Backward-compatible re-export facade for ``app.ui`` components.

Keep ``import streamlit as st`` here so existing tests that monkeypatch
``components.st.*`` continue to intercept the singleton ``streamlit`` module.
"""

from __future__ import annotations

import streamlit as st

try:
    from app.ui.cards import (
        _render_institutional_action_cards,
        build_calendar_day_card_html,
        get_daily_action_cards,
        get_plain_shap_factors_html,
        get_shap_summary_html,
        render_alert_section,
        render_province_overview,
        render_simple_air_summary,
        render_simple_thai_ground_truth_card,
        summarize_nearby_hotspots,
    )
    from app.ui.charts import (
        plot_7day_forecast,
        plot_feature_importance,
        plot_hotspot_priority_map,
        plot_shap_waterfall,
    )
    from app.ui.theme import (
        FEATURE_CAUSE_GROUPS,
        FEATURE_DISPLAY_NAMES,
        PROVINCE_COORDS,
        _classify_country_series,
        _classify_feature_cause_group,
        append_thai_aqi_columns,
        clean_html,
        format_thai_datetime,
        format_thai_short_date,
        get_theme_palette,
        pcd_badge_style,
        pm25_level_info,
        render_pcd_pill_html,
        risk_tier_badge,
        wind_deg_to_thai,
    )
except ImportError:  # pragma: no cover
    from ui.cards import (
        _render_institutional_action_cards,
        build_calendar_day_card_html,
        get_daily_action_cards,
        get_plain_shap_factors_html,
        get_shap_summary_html,
        render_alert_section,
        render_province_overview,
        render_simple_air_summary,
        render_simple_thai_ground_truth_card,
        summarize_nearby_hotspots,
    )
    from ui.charts import (
        plot_7day_forecast,
        plot_feature_importance,
        plot_hotspot_priority_map,
        plot_shap_waterfall,
    )
    from ui.theme import (
        FEATURE_CAUSE_GROUPS,
        FEATURE_DISPLAY_NAMES,
        PROVINCE_COORDS,
        _classify_country_series,
        _classify_feature_cause_group,
        append_thai_aqi_columns,
        clean_html,
        format_thai_datetime,
        format_thai_short_date,
        get_theme_palette,
        pcd_badge_style,
        pm25_level_info,
        render_pcd_pill_html,
        risk_tier_badge,
        wind_deg_to_thai,
    )

__all__ = [
    "FEATURE_CAUSE_GROUPS",
    "FEATURE_DISPLAY_NAMES",
    "PROVINCE_COORDS",
    "_classify_country_series",
    "_classify_feature_cause_group",
    "_render_institutional_action_cards",
    "append_thai_aqi_columns",
    "build_calendar_day_card_html",
    "clean_html",
    "format_thai_datetime",
    "format_thai_short_date",
    "get_daily_action_cards",
    "get_plain_shap_factors_html",
    "get_shap_summary_html",
    "get_theme_palette",
    "pcd_badge_style",
    "plot_7day_forecast",
    "plot_feature_importance",
    "plot_hotspot_priority_map",
    "plot_shap_waterfall",
    "pm25_level_info",
    "render_alert_section",
    "render_pcd_pill_html",
    "render_province_overview",
    "render_simple_air_summary",
    "render_simple_thai_ground_truth_card",
    "risk_tier_badge",
    "st",
    "summarize_nearby_hotspots",
    "wind_deg_to_thai",
]
