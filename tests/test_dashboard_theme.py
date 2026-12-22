"""Tests for Streamlit Light & Dark mode theme configuration and rendering."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "app"))

import app.components as components
import app.main as app_main
from app.config import PROVINCE_NAMES_TH, PROVINCES, get_province_display_name
from src.modeling.conformal import PROBABILISTIC_PRED_COLS
from src.preprocessing.build_features import (
    ALL_FEATURES,
    DIRECT_FEATURES,
    build_direct_horizon_features,
    load_model_bundle,
)


def test_streamlit_config_supports_both_light_and_dark_themes() -> None:
    cfg_path = REPO_ROOT / ".streamlit" / "config.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    theme = cfg["theme"]

    assert "base" not in theme  # Must not lock users to a single base theme
    assert "light" in theme and "dark" in theme
    assert theme["light"]["backgroundColor"] == "#f8fafc"
    assert theme["dark"]["backgroundColor"] == "#0b1120"
    assert theme["dark"]["textColor"] == "#f1f5f9"


def test_component_theme_palettes_and_charts_in_dark_mode() -> None:
    light = components.get_theme_palette(dark_mode=False)
    dark = components.get_theme_palette(dark_mode=True)

    assert light["mapbox_style"] == "carto-positron"
    assert dark["mapbox_style"] == "carto-darkmatter"
    assert light["text_primary"] != dark["text_primary"]
    assert light["bg_card"] != dark["bg_card"]

    now = pd.Timestamp("2026-12-08 18:00:00")
    dts = pd.date_range("2026-12-08 00:00:00", periods=48, freq="h")
    prov_df = pd.DataFrame({
        "Datetime": dts,
        "PM25": np.where(np.arange(48) < 18, 22.0, np.nan),
        "predicted": np.full(48, 24.5),
        "is_predicted": np.arange(48) >= 18,
    })
    fig_fore = components.plot_7day_forecast(prov_df, "Chiang Mai", now=now, dark_mode=True)
    assert fig_fore.layout.font.color == dark["text_primary"]
    assert fig_fore.layout.xaxis.gridcolor == dark["grid_color"]

    firms_df = pd.DataFrame({
        "acq_date": pd.to_datetime(["2026-12-08"]),
        "latitude": [18.85],
        "longitude": [98.95],
        "frp": [12.5],
    })
    fig_map = components.plot_hotspot_priority_map(firms_df, "Chiang Mai", dark_mode=True)
    assert fig_map.layout.map.style == "carto-darkmatter"
    assert fig_map.layout.font.color == dark["text_primary"]

    fig_map_empty = components.plot_hotspot_priority_map(pd.DataFrame(), "Chiang Mai", dark_mode=True)
    assert fig_map_empty.layout.map.style == "carto-darkmatter"

    shap_df = pd.DataFrame({
        "Province": ["Chiang Mai", "Chiang Mai"],
        "target_datetime": ["2026-12-08 18:00:00", "2026-12-08 18:00:00"],
        "base_value": [20.0, 20.0],
        "predicted_pm25": [23.0, 23.0],
        "feature_name": ["pm25_lag1", "wind_speed"],
        "shap_value": [4.15, -1.15],
        "feature_value": [32.0, 4.5],
    })
    fig_shap = components.plot_shap_waterfall(
        None,
        pd.DataFrame(),
        [],
        precomputed_shap=shap_df,
        province="Chiang Mai",
        dark_mode=True,
    )
    assert fig_shap is not None
    assert fig_shap.layout.font.color == dark["text_primary"]
    assert fig_shap.layout.xaxis.range[0] < -2.0  # Left padding prevents negative bar text overlapping y labels
    assert fig_shap.layout.xaxis.range[1] > 5.0


def test_phase2_bundle_feature_importance_labels_and_shap_fallbacks() -> None:
    # All 59 DIRECT_FEATURES and 69 legacy ALL_FEATURES must have non-empty Thai display labels
    for feat in list(DIRECT_FEATURES) + list(ALL_FEATURES):
        label = components.FEATURE_DISPLAY_NAMES.get(feat, "")
        assert isinstance(label, str) and len(label.strip()) > 0, f"Missing display name for {feat}"

    bundle = load_model_bundle(REPO_ROOT / "artifacts")
    assert bundle["model_type"] == "direct_residual"
    feature_names = bundle["feature_list"]
    assert len(feature_names) == 59

    dark = components.get_theme_palette(dark_mode=True)
    light = components.get_theme_palette(dark_mode=False)

    fig_fi_dark = components.plot_feature_importance(bundle, feature_names, dark_mode=True)
    fig_fi_light = components.plot_feature_importance(bundle, feature_names, dark_mode=False)
    assert len(fig_fi_dark.data[0].y) == 20
    assert len(fig_fi_light.data[0].y) == 20
    assert fig_fi_dark.layout.font.color == dark["text_primary"]
    assert fig_fi_light.layout.font.color == light["text_primary"]
    assert "Multi-Horizon" in fig_fi_dark.layout.title.text
    assert np.all(np.asarray(fig_fi_dark.data[0].x, dtype=float) > 0.0)
    assert all(lbl not in DIRECT_FEATURES for lbl in fig_fi_dark.data[0].y)

    # Single XGBRegressor remains supported cleanly
    single_model = bundle["models"]["h1_6"]
    fig_fi_single = components.plot_feature_importance(single_model, feature_names, dark_mode=True)
    assert len(fig_fi_single.data[0].y) == 20

    # Live SHAP fallback handles both empty frames (graceful None/"") and valid 1x59 bundle rows
    assert (
        components.plot_shap_waterfall(
            bundle, pd.DataFrame(), feature_names, precomputed_shap=None, dark_mode=True
        )
        is None
    )
    assert (
        components.get_shap_summary_html(
            bundle, pd.DataFrame(), feature_names, 20.0, precomputed_shap=None
        )
        == ""
    )

    dts = pd.date_range("2026-03-10 00:00:00", periods=48, freq="h")
    synth_df = pd.DataFrame({
        "Datetime": dts,
        "Province": "Chiang Mai",
        "PM25": np.concatenate([26.0 + 4.0 * np.sin(np.arange(30) / 4.0), np.full(18, np.nan)]),
        "temperature_2m": 28.0 + 3.0 * np.cos(np.arange(48) / 4.0),
        "relative_humidity_2m": 55.0 - 8.0 * np.cos(np.arange(48) / 4.0),
        "precipitation": np.zeros(48),
        "surface_pressure": np.full(48, 1010.0),
        "wind_speed_10m": np.full(48, 4.2),
        "wind_direction_10m": np.full(48, 210.0),
        "hotspot_count": np.full(48, 2.0),
        "frp_sum": np.full(48, 25.0),
        "frp_mean": np.full(48, 12.5),
    })
    X_direct = build_direct_horizon_features(
        synth_df, origin_idx=29, horizons=[12], feature_list=feature_names
    )
    fig_live = components.plot_shap_waterfall(
        bundle,
        X_direct,
        feature_names,
        precomputed_shap=None,
        province="Chiang Mai",
        target_datetime=dts[41],
        dark_mode=True,
        horizon_h=12,
    )
    assert fig_live is not None
    assert fig_live.layout.font.color == dark["text_primary"]
    summary_live = components.get_shap_summary_html(
        bundle,
        X_direct,
        feature_names,
        None,
        precomputed_shap=None,
        province="Chiang Mai",
        target_datetime=dts[41],
        horizon_h=12,
    )
    assert "µg/m³" in summary_live


def test_air4thai_levels_and_daily_action_cards() -> None:
    expected_levels = [
        (10.0, "ดีมาก", "🔵", "#00B0F0", 17),
        (15.0, "ดีมาก", "🔵", "#00B0F0", 25),
        (15.05, "ดี", "🟢", "#92D050", 26),
        (20.0, "ดี", "🟢", "#92D050", 38),
        (25.0, "ดี", "🟢", "#92D050", 50),
        (30.0, "ปานกลาง", "🟡", "#FFFF00", 70),
        (37.5, "ปานกลาง", "🟡", "#FFFF00", 100),
        (50.0, "เริ่มมีผลกระทบต่อสุขภาพ", "🟠", "#FF9900", 133),
        (75.0, "เริ่มมีผลกระทบต่อสุขภาพ", "🟠", "#FF9900", 200),
        (80.0, "มีผลกระทบต่อสุขภาพ", "🔴", "#FF0000", 207),
    ]
    for val, label, emoji, hex_color, expected_aqi in expected_levels:
        info = components.pm25_level_info(val)
        assert info["label"] == label
        assert info["level_th"] == label
        assert info["emoji"] == emoji
        assert info["color"] == hex_color
        assert info["hex_color"] == hex_color
        assert info["thai_aqi"] == expected_aqi
        assert info["advice"]
        assert info["advice_th"]

        cards = components.get_daily_action_cards(val)
        assert len(cards) == 4
        assert all(c["title"] and c["badge"] and c["summary"] and c["color"] == hex_color for c in cards)

    yellow_light = components.pcd_badge_style("#FFFF00", dark_mode=False)
    yellow_dark = components.pcd_badge_style("#FFFF00", dark_mode=True)
    assert yellow_light["bg"] == "#FFFF00"
    assert yellow_light["fg"] == "#0f172a"
    assert yellow_light["text_accent"] != "#FFFF00"
    assert yellow_dark["text_accent"] == "#fde047"

    for tier in ("CONFIRMED_RED", "WATCH_RED", "CONFIRMED_ORANGE", "WATCH_ORANGE", "NORMAL"):
        lbl_simple, col_simple = components.risk_tier_badge(tier, simple_mode=True)
        assert lbl_simple and col_simple.startswith("#")
        assert "Watch" not in lbl_simple and "Confirmed" not in lbl_simple


def test_institutional_action_cards_match_normal_vs_alert_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummyCol:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(components.st, "columns", lambda n: [DummyCol() for _ in range(n)])
    light = components.get_theme_palette(dark_mode=False)

    rendered_normal: list[str] = []
    monkeypatch.setattr(components.st, "markdown", lambda body, **kwargs: rendered_normal.append(str(body)))
    components._render_institutional_action_cards(18.0, light)
    normal_html = "\n".join(rendered_normal)
    assert "✅ ปกติและปลอดภัย" in normal_html
    assert f"background: {light['bg_card_solid']}" in normal_html
    assert "ตามปกติ" in normal_html
    assert "เตรียมรับผู้ป่วยโรคระบบทางเดินหายใจเพิ่ม" not in normal_html
    assert "ยกเลิก / เลื่อนกิจกรรมกีฬากลางแจ้ง" not in normal_html

    rendered_alert: list[str] = []
    monkeypatch.setattr(components.st, "markdown", lambda body, **kwargs: rendered_alert.append(str(body)))
    components._render_institutional_action_cards(82.0, light)
    alert_html = "\n".join(rendered_alert)
    assert "⚠️ แจ้งเตือนระดับสูง" in alert_html
    assert "เตรียมรับผู้ป่วยโรคระบบทางเดินหายใจเพิ่ม" in alert_html
    assert "ยกเลิก / เลื่อนกิจกรรมกีฬากลางแจ้ง" in alert_html
    assert "สวมหน้ากาก N95 หากออกนอกบ้าน" in alert_html


def test_thai_province_names_and_wind_compass() -> None:
    assert set(PROVINCE_NAMES_TH.keys()) == set(PROVINCES)
    for prov in PROVINCES:
        th = get_province_display_name(prov)
        assert th and th != prov
        assert get_province_display_name(prov, include_en=True) == f"{th} ({prov})"

    expected_wind = {
        0.0: "ทิศเหนือ",
        45.0: "ทิศตะวันออกเฉียงเหนือ",
        90.0: "ทิศตะวันออก",
        135.0: "ทิศตะวันออกเฉียงใต้",
        180.0: "ทิศใต้",
        225.0: "ทิศตะวันตกเฉียงใต้",
        270.0: "ทิศตะวันตก",
        315.0: "ทิศตะวันตกเฉียงเหนือ",
        360.0: "ทิศเหนือ",
    }
    for deg, expected_label in expected_wind.items():
        lbl, arrow = components.wind_deg_to_thai(deg)
        assert lbl == expected_label
        assert arrow
    assert components.wind_deg_to_thai(None)[0] == "ไม่ทราบ"
    assert components.wind_deg_to_thai(float("nan"))[0] == "ไม่ทราบ"

    empty_sum = components.summarize_nearby_hotspots(pd.DataFrame(), "Chiang Mai")
    assert empty_sum["total_count"] == 0 and empty_sum["nearby_count"] == 0 and empty_sum["nearest_km"] is None

    firms_df = pd.DataFrame({
        "latitude": [18.85, 13.75],   # ~7 km from Chiang Mai, ~580 km away (Bangkok)
        "longitude": [98.95, 100.50],
        "frp": [12.0, 40.0],
    })
    summary = components.summarize_nearby_hotspots(firms_df, "Chiang Mai", radius_km=100.0)
    assert summary["total_count"] == 2
    assert summary["nearby_count"] == 1
    assert summary["nearest_km"] is not None and summary["nearest_km"] < 20.0


def test_simple_mode_fan_chart_and_plain_shap_factors(monkeypatch: pytest.MonkeyPatch) -> None:
    now = pd.Timestamp("2026-03-15 00:00:00")
    dts = pd.date_range("2026-03-14 00:00:00", periods=48, freq="h")
    is_pred = np.arange(48) >= 24

    pm25_actual = np.where(~is_pred, 30.0, np.nan)
    p50_vals = np.where(is_pred, 45.0, np.nan)
    ci50_lo = np.where(is_pred, 38.0, np.nan)
    ci50_hi = np.where(is_pred, 52.0, np.nan)
    ci90_lo = np.where(is_pred, 28.0, np.nan)
    ci90_hi = np.where(is_pred, 68.0, np.nan)
    pred_vals = np.where(is_pred, 46.0, np.nan)
    p50_vals[36] = 62.0
    ci90_hi[36] = 95.0

    prov_df = pd.DataFrame({
        "Datetime": dts,
        "PM25": pm25_actual,
        "predicted": pred_vals,
        "is_predicted": is_pred,
        "pm25_p50": p50_vals,
        "ci50_lower": ci50_lo,
        "ci50_upper": ci50_hi,
        "ci90_lower": ci90_lo,
        "ci90_upper": ci90_hi,
    })

    for dark_mode in (False, True):
        fig = components.plot_7day_forecast(prov_df, "Chiang Mai", now=now, dark_mode=dark_mode, simple_mode=True)
        trace_names = {t.name for t in fig.data}
        assert trace_names == {
            "เผื่อกรณีฝุ่นพุ่งสูง",
            "ช่วงที่มีโอกาสเกิดมาก",
            "ค่าฝุ่นที่ผ่านมา",
            "ค่าที่คาดการณ์",
        }
        assert "จ.เชียงใหม่" in fig.layout.title.text
        assert not any("CQR-ACI" in n or "Median P50" in n for n in trace_names)
        ann_texts = [a.text or "" for a in fig.layout.annotations]
        assert any("คาดว่าสูงสุด ~62 (อาจถึง 95)" in t for t in ann_texts)

    # Simple-mode hotspot map uses Thai province label & citizen legend
    firms_df = pd.DataFrame({
        "acq_date": pd.to_datetime(["2026-03-14"]),
        "latitude": [18.85],
        "longitude": [98.95],
        "frp": [18.0],
    })
    fig_map = components.plot_hotspot_priority_map(firms_df, "Chiang Mai", dark_mode=False, simple_mode=True)
    assert "จ.เชียงใหม่" in fig_map.layout.title.text
    assert any("จุดเผาที่ต้องเฝ้าระวังใกล้พื้นที่" in (t.name or "") for t in fig_map.data)
    assert all("text" not in str(getattr(t, "mode", "") or "") for t in fig_map.data)
    assert any("จ.เชียงใหม่" in (t.name or "") for t in fig_map.data)

    # All 59 DIRECT_FEATURES and 69 ALL_FEATURES classify cleanly into plain cause groups
    for feat in list(DIRECT_FEATURES) + list(ALL_FEATURES):
        grp = components._classify_feature_cause_group(feat)
        assert grp in components.FEATURE_CAUSE_GROUPS

    shap_df = pd.DataFrame({
        "Province": ["Chiang Mai", "Chiang Mai", "Chiang Mai"],
        "target_datetime": ["2026-03-15 12:00:00"] * 3,
        "base_value": [20.0, 20.0, 20.0],
        "predicted_pm25": [55.0, 55.0, 55.0],
        "feature_name": ["origin_pm25", "hotspot_log", "wind_speed_10m"],
        "shap_value": [25.0, 12.0, -4.0],
        "feature_value": [40.0, 3.0, 5.0],
    })
    plain_html = components.get_plain_shap_factors_html(
        None, pd.DataFrame(), [], None, precomputed_shap=shap_df, province="Chiang Mai"
    )
    assert "ปัจจัยหลักของวันนี้" in plain_html
    assert "ฝุ่นสะสมเดิมและแนวโน้มล่าสุด" in plain_html
    assert "ไฟป่าและจุดความร้อน" in plain_html
    assert "SHAP" not in plain_html and "origin_pm25" not in plain_html

    # Simple-mode province overview shows Thai names and hides P50/Watch labels
    all_data = pd.DataFrame([
        {
            "Datetime": pd.Timestamp("2026-03-15 05:00:00"),
            "Province": "Chiang Mai",
            "PM25": 42.0,
            "predicted": 42.0,
            "is_predicted": False,
            "pm25_p50": np.nan,
            "ci90_upper": np.nan,
        },
        {
            "Datetime": pd.Timestamp("2026-03-15 14:00:00"),
            "Province": "Chiang Mai",
            "PM25": np.nan,
            "predicted": 62.0,
            "is_predicted": True,
            "pm25_p50": 63.0,
            "ci90_upper": 82.0,
        },
    ])
    rendered_html: list[str] = []
    button_labels: list[str] = []

    class DummyCol:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(components.st, "subheader", lambda *args, **kwargs: None)
    monkeypatch.setattr(components.st, "columns", lambda n: [DummyCol() for _ in range(n)])
    monkeypatch.setattr(components.st, "markdown", lambda body, **kwargs: rendered_html.append(str(body)))
    monkeypatch.setattr(components.st, "button", lambda label, **kwargs: button_labels.append(str(label)) or False)

    components.render_province_overview(all_data, pd.Timestamp("2026-03-15 06:00:00"), dark_mode=False, simple_mode=True)
    assert button_labels == ["ดูข้อมูล เชียงใหม่"]
    joined = "\n".join(rendered_html)
    assert "เชียงใหม่" in joined
    assert "คาดว่าสูงสุด 24 ชม.:" in joined
    assert "P50 สูงสุด:" not in joined
    assert "Watch Red" not in joined


def test_streamlit_apptest_renders_light_and_dark_mode_without_errors() -> None:
    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.error

    # Default launch opens in citizen-friendly Simple Mode
    assert at.session_state["expert_mode"] is False
    expert_toggles = [t for t in at.toggle if "ผู้เชี่ยวชาญ" in t.label]
    assert len(expert_toggles) == 1
    assert expert_toggles[0].value is False

    simple_html = "\n".join(m.value for m in at.markdown)
    simple_captions = "\n".join(c.value for c in at.caption)
    assert "จ.เชียงใหม่" in simple_html
    assert "หน้ากากป้องกัน" in simple_html
    assert "กิจกรรมกลางแจ้ง" in simple_html
    assert "ปัจจัยหลักของวันนี้" in simple_html
    assert "Winkler 90%" not in simple_html
    assert "Adaptive Conformal Inference" not in simple_html
    assert "XGBoost Multi-Horizon" not in simple_captions

    # Switch province using the mobile-friendly quick province selector in Simple Mode
    at.selectbox("province_selector_main").set_value("Nan").run()
    assert not at.exception
    assert not at.error
    assert at.session_state["selected_province"] == "Nan"
    assert at.session_state["province_selector"] == "Nan"
    assert "จ.น่าน" in "\n".join(m.value for m in at.markdown)

    # Switch to Compare tab, then click province card button in Simple Mode -> returns to Today tab
    at.session_state["simple_active_tab"] = app_main.SIMPLE_TAB_COMPARE
    at.run()
    assert at.session_state["simple_active_tab"] == app_main.SIMPLE_TAB_COMPARE

    at.button("btn_Lampang").click().run()
    assert not at.exception
    assert not at.error
    assert at.session_state["selected_province"] == "Lampang"
    assert at.session_state["province_selector"] == "Lampang"
    assert at.session_state["province_selector_main"] == "Lampang"
    assert at.session_state["simple_active_tab"] == app_main.SIMPLE_TAB_TODAY
    assert "จ.ลำปาง" in "\n".join(m.value for m in at.markdown)

    # Toggle Dark Mode on in sidebar while in Simple Mode
    dark_toggles = [t for t in at.toggle if "Dark Mode" in t.label]
    assert len(dark_toggles) == 1
    assert dark_toggles[0].value is False

    dark_toggles[0].set_value(True).run()
    assert not at.exception
    assert not at.error
    assert at.session_state["dark_mode"] is True

    # Switch province via sidebar selector while in Dark Mode & Simple Mode
    at.selectbox("province_selector").set_value("Chiang Rai").run()
    assert not at.exception
    assert not at.error
    assert at.session_state["dark_mode"] is True
    assert at.session_state["selected_province"] == "Chiang Rai"
    assert at.session_state["province_selector_main"] == "Chiang Rai"

    # Toggle Expert Mode ON and verify full v3 research dashboard renders cleanly
    expert_toggles = [t for t in at.toggle if "ผู้เชี่ยวชาญ" in t.label]
    expert_toggles[0].set_value(True).run()
    assert not at.exception
    assert not at.error
    assert at.session_state["expert_mode"] is True
    assert at.session_state["dark_mode"] is True

    captions_text = "\n".join(c.value for c in at.caption)
    assert "XGBoost Multi-Horizon (59 features)" in captions_text
    assert "69 features" not in captions_text

    # Switch province via sidebar in Expert Mode & Dark Mode (while on Overview tab)
    at.selectbox("province_selector").set_value("Chiang Mai").run()
    assert not at.exception
    assert not at.error
    assert at.session_state["dark_mode"] is True
    assert at.session_state["expert_mode"] is True

    # Click province overview button in Expert Mode -> updates province & switches to 7-day Forecast tab
    assert at.session_state["expert_active_tab"] == app_main.EXPERT_TAB_OVERVIEW
    at.button("btn_Phrae").click().run()
    assert not at.exception
    assert not at.error
    assert at.session_state["selected_province"] == "Phrae"
    assert at.session_state["province_selector"] == "Phrae"
    assert at.session_state["expert_active_tab"] == app_main.EXPERT_TAB_FORECAST
    assert "จ.แพร่ (Phrae)" in "\n".join(m.value for m in at.markdown)

    # Navigate across lazy Expert Tabs (Alert, Map, SHAP, Performance)
    for tab_lbl in (
        app_main.EXPERT_TAB_ALERT,
        app_main.EXPERT_TAB_MAP,
        app_main.EXPERT_TAB_SHAP,
        app_main.EXPERT_TAB_PERF,
    ):
        at.session_state["expert_active_tab"] = tab_lbl
        at.run()
        assert not at.exception
        assert not at.error

    # Verify Tab 5 renders only the promoted Phase 2 model vs baselines (no old Phase 1 clutter)
    bt_tables = [d.value for d in at.dataframe if "Method" in d.value.columns]
    assert len(bt_tables) == 1
    bt_methods = set(bt_tables[0]["Method"].tolist())
    assert bt_methods == {"XGBoost (Direct Multi-Horizon)", "Persistence", "Diurnal Persistence"}
    assert "XGBoost (Recursive)" not in bt_methods
    assert any("Horizon h=1 Evaluation" in e.label for e in at.expander)

    # Verify Tab 5 probabilistic backtest & 40-state ACI expander render cleanly without 'Method' collisions
    prob_bt_tables = [
        d.value for d in at.dataframe
        if "Model" in d.value.columns and "Winkler 90%" in d.value.columns and "Slice" not in d.value.columns
    ]
    assert len(prob_bt_tables) == 1
    assert len(prob_bt_tables[0]) == 5
    assert any("Adaptive Conformal Inference" in e.label for e in at.expander)

    # Toggle Expert Mode back OFF and verify Simple Mode (including Tab 3 wind key) recovers cleanly
    expert_toggles = [t for t in at.toggle if "ผู้เชี่ยวชาญ" in t.label]
    expert_toggles[0].set_value(False).run()
    assert not at.exception
    assert not at.error
    assert at.session_state["expert_mode"] is False
    assert "simple_fire_wind_deg" in at.session_state

    # Open Simple Mode Fire Map tab and verify clean render
    at.session_state["simple_active_tab"] = app_main.SIMPLE_TAB_FIRE
    at.run()
    assert not at.exception
    assert not at.error


def test_plot_7day_forecast_probabilistic_fan_chart_light_and_dark() -> None:
    now = pd.Timestamp("2026-03-15 00:00:00")
    dts = pd.date_range("2026-03-14 00:00:00", periods=48, freq="h")
    is_pred = np.arange(48) >= 24

    # Historical actuals include 120.0 (higher than forecast peak 62.0) to prove
    # peak annotation targets forecast rows only and ignores the stitched anchor.
    pm25_actual = np.where(~is_pred, 40.0, np.nan)
    pm25_actual[12] = 120.0
    pm25_actual[23] = 35.0

    p50_vals = np.full(48, np.nan)
    ci50_lo = np.full(48, np.nan)
    ci50_hi = np.full(48, np.nan)
    ci90_lo = np.full(48, np.nan)
    ci90_hi = np.full(48, np.nan)
    pred_vals = np.where(is_pred, 50.0, np.nan)

    p50_vals[24:] = 45.0
    ci50_lo[24:] = 38.0
    ci50_hi[24:] = 52.0
    ci90_lo[24:] = 28.0
    ci90_hi[24:] = 68.0
    # Forecast peak at index 36 (2026-03-15 12:00)
    p50_vals[36] = 62.0
    ci50_lo[36] = 54.0
    ci50_hi[36] = 74.0
    ci90_lo[36] = 44.0
    ci90_hi[36] = 95.0
    pred_vals[36] = 61.0

    prov_df = pd.DataFrame({
        "Datetime": dts,
        "PM25": pm25_actual,
        "predicted": pred_vals,
        "is_predicted": is_pred,
        "pm25_p50": p50_vals,
        "ci50_lower": ci50_lo,
        "ci50_upper": ci50_hi,
        "ci90_lower": ci90_lo,
        "ci90_upper": ci90_hi,
    })

    for dark_mode in (False, True):
        pal = components.get_theme_palette(dark_mode=dark_mode)
        fig = components.plot_7day_forecast(prov_df, "Chiang Mai", now=now, dark_mode=dark_mode)
        trace_by_name = {t.name: t for t in fig.data}

        assert "ช่วงความเชื่อมั่น 90% (CQR-ACI)" in trace_by_name
        assert "ช่วงความเชื่อมั่น 50%" in trace_by_name
        assert "อดีต (Actual)" in trace_by_name
        assert "พยากรณ์กลาง (Median P50)" in trace_by_name

        t90 = trace_by_name["ช่วงความเชื่อมั่น 90% (CQR-ACI)"]
        t50 = trace_by_name["ช่วงความเชื่อมั่น 50%"]
        tp50 = trace_by_name["พยากรณ์กลาง (Median P50)"]

        assert t90.fillcolor == pal["fan90_fill"]
        assert t50.fillcolor == pal["fan50_fill"]
        assert tp50.line.color == pal["p50_line"]
        assert t90.line.shape == "linear"
        assert t50.line.shape == "linear"
        assert tp50.line.shape == "linear"
        # Stitched anchor from last actual (35.0) ensures continuous fan start
        assert float(tp50.y[0]) == 35.0
        assert float(t90.y[0]) == 35.0

        peak_ann = [a for a in fig.layout.annotations if "สูงสุด P50:" in (a.text or "")]
        assert len(peak_ann) == 1
        assert pd.Timestamp(peak_ann[0].x) == dts[36]
        assert "62" in peak_ann[0].text and "90% ถึง 95" in peak_ann[0].text
        assert float(fig.layout.yaxis.range[1]) >= 95.0 * 1.07


def test_render_province_overview_probabilistic_and_tab5_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. render_province_overview v3 risk-tier ranking & badges
    now = pd.Timestamp("2026-03-15 06:00:00")
    all_data = pd.DataFrame([
        {
            "Datetime": pd.Timestamp("2026-03-15 05:00:00"),
            "Province": "Chiang Mai",
            "PM25": 42.0,
            "predicted": 42.0,
            "is_predicted": False,
            "pm25_p50": np.nan,
            "ci90_upper": np.nan,
        },
        {
            "Datetime": pd.Timestamp("2026-03-15 05:00:00"),
            "Province": "Nan",
            "PM25": 25.0,
            "predicted": 25.0,
            "is_predicted": False,
            "pm25_p50": np.nan,
            "ci90_upper": np.nan,
        },
        {
            "Datetime": pd.Timestamp("2026-03-15 14:00:00"),
            "Province": "Nan",
            "PM25": np.nan,
            "predicted": 30.0,
            "is_predicted": True,
            "pm25_p50": 31.2,
            "ci90_upper": 41.5,
        },
        {
            "Datetime": pd.Timestamp("2026-03-15 14:00:00"),
            "Province": "Chiang Mai",
            "PM25": np.nan,
            "predicted": 62.0,
            "is_predicted": True,
            "pm25_p50": 63.0,
            "ci90_upper": 82.0,
        },
    ])

    rendered_html: list[str] = []
    button_labels: list[str] = []

    class DummyCol:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    captions_text: list[str] = []
    monkeypatch.setattr(components.st, "subheader", lambda *args, **kwargs: None)
    monkeypatch.setattr(components.st, "columns", lambda n: [DummyCol() for _ in range(n)])
    monkeypatch.setattr(components.st, "markdown", lambda body, **kwargs: rendered_html.append(str(body)))
    monkeypatch.setattr(components.st, "button", lambda label, **kwargs: button_labels.append(str(label)) or False)
    monkeypatch.setattr(components.st, "caption", lambda body, **kwargs: captions_text.append(str(body)))

    components.render_province_overview(all_data, now, dark_mode=False)
    assert button_labels == ["เลือก Chiang Mai", "เลือก Nan"]  # WATCH_RED ranked before WATCH_ORANGE
    joined_html = "\n".join(rendered_html)
    assert "P50 สูงสุด:" in joined_html
    assert "90% สูงสุด:" in joined_html
    assert "Watch Red" in joined_html and "Watch Orange" in joined_html
    assert "Thai AQI 168" in joined_html  # 63.0 -> 168
    assert "Thai AQI 75" in joined_html   # 31.2 -> 75
    assert "#FF9900" in joined_html and "#FFFF00" in joined_html
    assert "\n\n" not in joined_html
    assert any("เทียบเท่ารายชั่วโมง" in c for c in captions_text)

    cal_html_simple = components.build_calendar_day_card_html(
        "จ. 14 ธ.ค.", 17.0, components.get_theme_palette(dark_mode=True), dark_mode=True, value_prefix="~", upper_val=21.0
    )
    cal_html_bare = components.build_calendar_day_card_html(
        "14 Dec", 17.0, components.get_theme_palette(dark_mode=False), dark_mode=False
    )
    assert "\n\n" not in cal_html_simple
    assert "\n\n" not in cal_html_bare
    assert "Thai AQI 30" in cal_html_simple

    # 2. _compute_live_metrics_from_joined preserves probabilistic metrics
    joined = pd.DataFrame([
        {
            "target_datetime": pd.Timestamp("2026-03-15 12:00:00"),
            "horizon_h": 24,
            "PM25": 40.0,
            "predicted_pm25": 38.0,
            "persistence_pred": 35.0,
            "openmeteo_aq_pred": 39.0,
            "ci50_lower": 34.0,
            "ci50_upper": 44.0,
            "ci90_lower": 28.0,
            "ci90_upper": 50.0,
        },
        {
            "target_datetime": pd.Timestamp("2026-03-15 13:00:00"),
            "horizon_h": 24,
            "PM25": 60.0,
            "predicted_pm25": 50.0,
            "persistence_pred": 42.0,
            "openmeteo_aq_pred": 48.0,
            "ci50_lower": 45.0,
            "ci50_upper": 55.0,
            "ci90_lower": 36.0,
            "ci90_upper": 58.0,
        },
    ])
    live_df = app_main._compute_live_metrics_from_joined(joined)
    assert {"picp_90", "picp_50", "mpiw_90", "winkler_90"}.issubset(live_df.columns)
    assert np.isclose(float(live_df.loc[0, "picp_90"]), 0.5)
    assert np.isclose(float(live_df.loc[0, "picp_50"]), 0.5)
    assert np.isclose(float(live_df.loc[0, "mpiw_90"]), 22.0)
    # Sample 1 inside -> winkler=22.0; Sample 2 miss by 2.0 -> 22.0 + 20*2.0 = 62.0 -> mean 42.0
    assert np.isclose(float(live_df.loc[0, "winkler_90"]), 42.0)

    # 3. Tab 5 Probabilistic Backtest & ACI builders against live artifacts
    prob_bt = app_main.load_probabilistic_backtest_metrics()
    assert prob_bt is not None
    overall_df = app_main._build_prob_backtest_overall_df(prob_bt)
    assert len(overall_df) == 5
    assert "Model" in overall_df.columns
    assert "Method" not in overall_df.columns
    assert np.isclose(
        float(overall_df.loc[overall_df["Model"].str.startswith("M4"), "Winkler 90%"].iloc[0]),
        float(prob_bt["overall"]["M4"]["winkler_90"]),
    )

    regime_df = app_main._build_prob_backtest_regime_season_df(prob_bt)
    assert len(regime_df) == 25  # 5 slices x 5 models
    assert "Model" in regime_df.columns and "Method" not in regime_df.columns

    cost_df = app_main._build_prob_cost_alerting_df(prob_bt)
    assert len(cost_df) == 14  # 2 thresholds x 7 triggers

    aci_state = app_main.load_aci_state()
    assert aci_state is not None
    aci_df = app_main._build_aci_state_df(aci_state)
    assert len(aci_df) == 40  # 8 provinces x 5 horizon buckets


def test_streamlit_apptest_v3_probabilistic_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = pd.Timestamp.now(tz="Asia/Bangkok").tz_localize(None).floor("h")
    act_dts = pd.date_range(now - pd.Timedelta(hours=23), periods=24, freq="h")
    fore_dts = pd.date_range(now + pd.Timedelta(hours=1), periods=72, freq="h")

    rows: list[dict] = []
    for p_idx, prov in enumerate(PROVINCES):
        for h_i, dt in enumerate(act_dts):
            rec = {
                "Datetime": dt,
                "Province": prov,
                "PM25": 24.0 + p_idx + 0.2 * h_i,
                "predicted": 24.0 + p_idx + 0.2 * h_i,
                "is_predicted": False,
                "temperature_2m": 28.0,
                "relative_humidity_2m": 55.0,
                "precipitation": 0.0,
                "surface_pressure": 1011.0,
                "wind_speed_10m": 4.0,
                "wind_direction_10m": 210.0,
                "hotspot_count": 2.0,
                "frp_sum": 15.0,
                "frp_mean": 7.5,
            }
            for col in PROBABILISTIC_PRED_COLS:
                rec[col] = np.nan
            rows.append(rec)

        for f_i, dt in enumerate(fore_dts):
            if prov == "Chiang Mai":
                p50 = 64.0 if f_i < 24 else 42.0
                u90 = 86.0 if f_i < 24 else 56.0
                p37, p75 = 0.92, 0.22
            elif prov == "Nan":
                p50 = 33.0 if f_i < 24 else 25.0
                u90 = 44.0 if f_i < 24 else 33.0
                p37, p75 = 0.26, 0.05
            else:
                p50 = 20.0 + p_idx
                u90 = p50 + 8.0
                p37, p75 = 0.05, 0.05

            rows.append(
                {
                    "Datetime": dt,
                    "Province": prov,
                    "PM25": np.nan,
                    "predicted": p50 - 1.0,
                    "is_predicted": True,
                    "temperature_2m": 30.0,
                    "relative_humidity_2m": 48.0,
                    "precipitation": 0.0,
                    "surface_pressure": 1010.0,
                    "wind_speed_10m": 3.5,
                    "wind_direction_10m": 220.0,
                    "hotspot_count": 3.0,
                    "frp_sum": 20.0,
                    "frp_mean": 6.7,
                    "pm25_p50": p50,
                    "ci50_lower": max(0.0, p50 - 4.0),
                    "ci50_upper": p50 + 5.0,
                    "ci90_lower": max(0.0, p50 - 9.0),
                    "ci90_upper": u90,
                    "prob_gt_37_5": p37,
                    "prob_gt_75_0": p75,
                }
            )

    dash_path = tmp_path / "v3_dashboard_data.csv"
    pd.DataFrame(rows).to_csv(dash_path, index=False)

    metrics_path = tmp_path / "v3_model_metrics.csv"
    pd.DataFrame(
        [
            {
                "date": now.strftime("%Y-%m-%d"),
                "horizon_h": 24,
                "n_samples": 16,
                "mae_xgb": 3.20,
                "rmse_xgb": 4.40,
                "bias_xgb": -0.15,
                "mae_persistence": 5.10,
                "rmse_persistence": 6.80,
                "mae_openmeteo": 4.30,
                "rmse_openmeteo": 5.60,
                "picp_90": 0.915,
                "picp_50": 0.525,
                "mpiw_90": 21.50,
                "winkler_90": 31.20,
            }
        ]
    ).to_csv(metrics_path, index=False)

    monkeypatch.setenv("PM25_DASHBOARD_DATA_PATH", str(dash_path))
    monkeypatch.setenv("PM25_MODEL_METRICS_PATH", str(metrics_path))
    monkeypatch.setenv("PM25_PREDICTIONS_HISTORY_PATH", str(tmp_path / "empty_history.csv"))

    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.error

    # Verify v3 Simple Mode renders plain-Thai forecast bands & daily table without jargon
    assert at.session_state["expert_mode"] is False
    simple_html = "\n".join(m.value for m in at.markdown)
    assert "จ.เชียงใหม่" in simple_html
    assert "อาจพุ่งได้ถึง" in simple_html
    assert "P50 สูงสุด:" not in simple_html
    assert "Watch Red" not in simple_html
    simple_tables = [
        d.value for d in at.dataframe
        if {"คาดว่าสูงสุด (µg/m³)", "อาจพุ่งได้ถึง (µg/m³)", "สถานการณ์"}.issubset(d.value.columns)
    ]
    assert len(simple_tables) == 1
    assert len(simple_tables[0]) >= 3
    assert {"Thai AQI (เทียบเท่ารายชั่วโมง)", "คำแนะนำสุขภาพ"}.issubset(simple_tables[0].columns)
    assert "Thai AQI" in simple_html
    assert "เทียบเท่ารายชั่วโมง" in simple_html

    # Toggle Expert Mode ON for full v3 probabilistic validation
    expert_toggles = [t for t in at.toggle if "ผู้เชี่ยวชาญ" in t.label]
    assert len(expert_toggles) == 1
    expert_toggles[0].set_value(True).run()
    assert not at.exception
    assert not at.error

    captions_text = "\n".join(c.value for c in at.caption)
    assert "XGBoost Multi-Horizon (59 features) + CQR-ACI" in captions_text

    markdown_html = "\n".join(m.value for m in at.markdown)
    assert "ขอบบน 90%:" in markdown_html
    assert "P50 สูงสุด:" in markdown_html
    assert "Watch Red" in markdown_html
    assert "Watch Orange" in markdown_html

    # Open Expert Tab 1 (Forecast) and verify exceedance probability columns
    at.session_state["expert_active_tab"] = app_main.EXPERT_TAB_FORECAST
    at.run()
    assert not at.exception
    assert not at.error
    tab1_tables = [
        d.value for d in at.dataframe
        if {
            "ค่ากลาง (P50 สูงสุด)",
            "ขอบบน 90% (CI90 Upper)",
            "ความเสี่ยง (CQR-ACI)",
            "โอกาส >37.5 (%)",
            "โอกาส >75.0 (%)",
        }.issubset(d.value.columns)
    ]
    assert len(tab1_tables) == 1
    assert len(tab1_tables[0]) >= 3
    assert {"Thai AQI (เทียบเท่ารายชั่วโมง)", "คำแนะนำสุขภาพ"}.issubset(tab1_tables[0].columns)
    assert "Thai AQI" in markdown_html
    assert "เทียบเท่ารายชั่วโมง" in captions_text

    # Open Expert Tab 2 (Alert) and verify CQR-ACI Two-Tier Risk + display-only exceedance probs
    at.session_state["expert_active_tab"] = app_main.EXPERT_TAB_ALERT
    at.run()
    assert not at.exception
    assert not at.error
    tab2_html = "\n".join(m.value for m in at.markdown)
    assert "CQR-ACI:" in tab2_html
    assert "P(PM2.5 &gt; 37.5):" in tab2_html
    assert "CI90 ถึง" in tab2_html

    # Open Expert Tab 5 (Model Performance) and verify live calibration KPIs & backtest table
    at.session_state["expert_active_tab"] = app_main.EXPERT_TAB_PERF
    at.run()
    assert not at.exception
    assert not at.error
    metrics_by_label = {m.label: m.value for m in at.metric}
    assert metrics_by_label["PICP 90% (24h)"] == "91.5%"
    assert metrics_by_label["PICP 50% (24h)"] == "52.5%"
    assert metrics_by_label["MPIW 90% (24h)"] == "21.50 µg/m³"
    assert metrics_by_label["Winkler Score 90% (24h)"] == "31.20"

    bt_tables = [d.value for d in at.dataframe if "Method" in d.value.columns]
    assert len(bt_tables) == 1

    # Toggle Dark Mode on v3 dashboard data
    dark_toggles = [t for t in at.toggle if "Dark Mode" in t.label]
    dark_toggles[0].set_value(True).run()
    assert not at.exception
    assert not at.error
    assert at.session_state["dark_mode"] is True


def test_pm25_level_info_nan_and_hotspot_map_nan_frp_and_border_polygons() -> None:
    # 1. NaN / None inputs return neutral "ไม่มีข้อมูล"
    for bad_val in (float("nan"), float("inf"), None):
        info_l = components.pm25_level_info(bad_val, dark_mode=False)
        info_d = components.pm25_level_info(bad_val, dark_mode=True)
        assert info_l["label"] == "ไม่มีข้อมูล" and info_l["emoji"] == "⚪"
        assert info_d["label"] == "ไม่มีข้อมูล" and info_d["emoji"] == "⚪"

    # 2. Shapely polygon border classification: Thailand vs Shan State (Myanmar) & Bokeo (Laos)
    pts_lat = pd.Series([18.80, 13.75, 20.20, 20.30])
    pts_lon = pd.Series([99.00, 100.50, 99.20, 100.60])
    labels_th = components._classify_country_series(pts_lat, pts_lon, simple_mode=True).tolist()
    labels_en = components._classify_country_series(pts_lat, pts_lon, simple_mode=False).tolist()
    assert labels_th == ["ในประเทศไทย", "ในประเทศไทย", "ประเทศเพื่อนบ้าน", "ประเทศเพื่อนบ้าน"]
    assert labels_en == ["Thailand", "Thailand", "Cross-border", "Cross-border"]

    # 3. plot_hotspot_priority_map tolerates NaN FRP without crashing
    firms_nan = pd.DataFrame(
        {
            "acq_date": pd.to_datetime(["2026-03-14", "2026-03-14", "2026-03-14"]),
            "latitude": [18.80, 20.20, 20.30],
            "longitude": [99.00, 99.20, 100.60],
            "frp": [np.nan, 25.0, float("nan")],
        }
    )
    fig_map = components.plot_hotspot_priority_map(firms_nan, "Chiang Mai", dark_mode=False, simple_mode=True)
    assert fig_map is not None and len(fig_map.data) >= 2


def test_format_model_caption_with_load_quantiles_false_and_plotly_theme_none_ast() -> None:
    import ast

    # 1. _format_model_caption still shows + CQR-ACI when quantile_models is empty (load_quantiles=False)
    lite_bundle = load_model_bundle(REPO_ROOT / "artifacts", load_quantiles=False)
    assert lite_bundle["quantile_models"] == {}
    caption = app_main._format_model_caption(lite_bundle, lite_bundle["feature_list"])
    assert "+ CQR-ACI" in caption

    # 2. AST verification: every st.plotly_chart() call in app/main.py and app/ui/*.py explicitly passes theme=None
    scan_paths = [REPO_ROOT / "app" / "main.py", *sorted((REPO_ROOT / "app" / "ui").glob("*.py"))]
    plotly_calls: list[tuple[str, ast.Call]] = []
    for path in scan_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "plotly_chart"
            ):
                plotly_calls.append((path.name, node))

    assert len(plotly_calls) >= 13
    for fname, call in plotly_calls:
        theme_kws = [kw for kw in call.keywords if kw.arg == "theme"]
        assert len(theme_kws) == 1, f"st.plotly_chart in {fname}:{call.lineno} missing theme=None"
        val_node = theme_kws[0].value
        assert isinstance(val_node, ast.Constant) and val_node.value is None, (
            f"st.plotly_chart in {fname}:{call.lineno} must pass theme=None"
        )


def test_plot_7day_forecast_caps_horizon_at_168h() -> None:
    """plot_7day_forecast must plot at most 168 forecast hours (+1 anchor) even on legacy 186h CSVs."""
    now_th = pd.Timestamp("2026-03-15 06:00:00")
    hist_dts = pd.date_range(end=now_th - pd.Timedelta(hours=1), periods=200, freq="h")
    fore_dts = pd.date_range(start=now_th, periods=186, freq="h")

    rows = []
    for dt in hist_dts:
        rows.append(
            {
                "Datetime": dt,
                "Province": "Chiang Mai",
                "PM25": 25.0,
                "predicted": 25.0,
                "is_predicted": False,
                "pm25_p50": np.nan,
                "ci50_lower": np.nan,
                "ci50_upper": np.nan,
                "ci90_lower": np.nan,
                "ci90_upper": np.nan,
            }
        )
    for i, dt in enumerate(fore_dts):
        p50 = 30.0 + (i % 10)
        rows.append(
            {
                "Datetime": dt,
                "Province": "Chiang Mai",
                "PM25": np.nan,
                "predicted": p50,
                "is_predicted": True,
                "pm25_p50": p50,
                "ci50_lower": p50 - 5.0,
                "ci50_upper": p50 + 5.0,
                "ci90_lower": p50 - 10.0,
                "ci90_upper": p50 + 10.0,
            }
        )
    df_prov = pd.DataFrame(rows)
    fig = components.plot_7day_forecast(df_prov, "Chiang Mai", now=now_th, dark_mode=False)

    # Median centerline trace has 1 anchor + 168 forecast hours = 169 points (not 187)
    p50_traces = [tr for tr in fig.data if getattr(tr, "mode", None) == "lines" and tr.name and ("P50" in tr.name or "ค่าคาดการณ์" in tr.name)]
    assert len(p50_traces) == 1
    assert len(p50_traces[0].x) == 169
    assert pd.Timestamp(p50_traces[0].x[-1]) == fore_dts[167]


def test_expert_kpi3_counts_exact_latest_firms_day(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Expert KPI #3 ('จุดความร้อน (24h ล่าสุด)') must count exact max acq_date (1 day), not 2 days."""
    firms_sample = pd.DataFrame(
        {
            "acq_date": pd.to_datetime(["2026-12-18", "2026-12-18", "2026-12-19"]),
            "latitude": [18.80, 18.90, 19.00],
            "longitude": [99.00, 99.10, 99.20],
            "frp": [10.0, 20.0, 35.0],
        }
    )
    import ui.data_loader as ui_dl

    monkeypatch.setattr(ui_dl, "load_firms_data", lambda: firms_sample)

    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
    at.run()
    expert_toggles = [t for t in at.toggle if "ผู้เชี่ยวชาญ" in t.label]
    assert len(expert_toggles) == 1
    expert_toggles[0].set_value(True).run()
    assert not at.exception
    assert not at.error

    html = "\n".join(m.value for m in at.markdown)
    # Exactly 1 hotspot (FRP 35 MW on 19 Dec), NOT 3 hotspots (Dec 18 + Dec 19 = 65 MW)
    assert "FRP รวม <span style=\"font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: #ff7043;\">35</span> MW · 19 Dec" in html
    assert ">65</span> MW" not in html


def test_firms_window_helpers_and_hotspot_tabs_dynamic_sliders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact calendar-day FIRMS filtering (no off-by-one) and dynamic sliders on 4d and 1d data."""
    from app.ui.data_loader import filter_firms_by_days, resolve_firms_available_days

    firms_4d = pd.DataFrame(
        {
            "acq_date": pd.to_datetime(["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-19"]),
            "latitude": [18.80, 18.85, 18.90, 19.00],
            "longitude": [99.00, 99.05, 99.10, 99.20],
            "frp": [10.0, 15.0, 20.0, 25.0],
        }
    )
    avail, min_dt, max_dt = resolve_firms_available_days(firms_4d)
    assert avail == 4
    assert min_dt == pd.Timestamp("2026-12-16")
    assert max_dt == pd.Timestamp("2026-12-19")
    assert len(filter_firms_by_days(firms_4d, 1)) == 1
    assert len(filter_firms_by_days(firms_4d, 3)) == 3
    assert len(filter_firms_by_days(firms_4d, 4)) == 4

    firms_1d = firms_4d.tail(1).reset_index(drop=True)
    assert resolve_firms_available_days(firms_1d)[0] == 1
    assert resolve_firms_available_days(pd.DataFrame())[0] == 1

    import ui.data_loader as ui_dl

    for sample in (firms_4d, firms_1d):
        monkeypatch.setattr(ui_dl, "load_firms_data", lambda s=sample: s)
        at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
        at.run()
        at.session_state["simple_active_tab"] = app_main.SIMPLE_TAB_FIRE
        at.run()
        assert not at.exception
        assert not at.error

        expert_toggles = [t for t in at.toggle if "ผู้เชี่ยวชาญ" in t.label]
        expert_toggles[0].set_value(True).run()
        at.session_state["expert_active_tab"] = app_main.EXPERT_TAB_MAP
        at.run()
        assert not at.exception
        assert not at.error


def test_live_metrics_n_samples_prob_weighting_and_h1_openmeteo_mask() -> None:
    """Verify _compute_live_metrics_from_joined emits n_samples_prob and masks h=1 Open-Meteo AQ."""
    from app.ui.data_loader import _compute_live_metrics_from_joined, _weighted_mean

    joined = pd.DataFrame(
        [
            {
                "Province": "Chiang Mai",
                "target_datetime": pd.Timestamp("2026-12-15 06:00:00"),
                "horizon_h": 1,
                "PM25": 25.0,
                "predicted_pm25": 27.0,
                "persistence_pred": 24.0,
                "openmeteo_aq_pred": 25.0,
                "ci90_lower": 20.0,
                "ci90_upper": 35.0,
                "ci50_lower": 23.0,
                "ci50_upper": 30.0,
            },
            {
                "Province": "Chiang Mai",
                "target_datetime": pd.Timestamp("2026-12-15 10:00:00"),
                "horizon_h": 24,
                "PM25": 30.0,
                "predicted_pm25": 31.0,
                "persistence_pred": 28.0,
                "openmeteo_aq_pred": 33.0,
                "ci90_lower": np.nan,
                "ci90_upper": np.nan,
                "ci50_lower": np.nan,
                "ci50_upper": np.nan,
            },
            {
                "Province": "Nan",
                "target_datetime": pd.Timestamp("2026-12-15 10:00:00"),
                "horizon_h": 24,
                "PM25": 40.0,
                "predicted_pm25": 39.0,
                "persistence_pred": 35.0,
                "openmeteo_aq_pred": 42.0,
                "ci90_lower": 32.0,
                "ci90_upper": 48.0,
                "ci50_lower": 36.0,
                "ci50_upper": 43.0,
            },
        ]
    )
    out = _compute_live_metrics_from_joined(joined)
    assert "n_samples_prob" in out.columns
    r1 = out[out["horizon_h"] == 1].iloc[0]
    assert pd.isna(r1["mae_openmeteo"]) and pd.isna(r1["rmse_openmeteo"])
    assert r1["n_samples_prob"] == 1

    r24 = out[out["horizon_h"] == 24].iloc[0]
    assert r24["n_samples"] == 2
    assert r24["n_samples_prob"] == 1
    assert r24["mae_openmeteo"] == pytest.approx(2.5)

    # Mixed transition weighting: n_samples_prob (8 vs 8) instead of n_samples (16 vs 8)
    mix = pd.DataFrame(
        [
            {"n_samples": 16, "n_samples_prob": 8, "picp_90": 0.50},
            {"n_samples": 8, "n_samples_prob": 8, "picp_90": 1.00},
        ]
    )
    assert _weighted_mean(mix, "picp_90", w_col="n_samples_prob") == pytest.approx(0.75)


def test_thai_ground_truth_card_and_validation_summary_and_apptest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Light/Dark Air4Thai card (with HTML escape & stale fallback), summary helper, and AppTest."""
    import json

    from app.ui.data_loader import summarize_thai_validation

    # 1. Card renders cleanly in Light & Dark modes and escapes station names
    rendered_html: list[str] = []
    obs_sample = {
        "air4thai_primary_pm25": 15.8,
        "air4thai_primary_station_id": "36t",
        "air4thai_primary_station_name": "รร.ยุพราช <script>",
        "air4thai_primary_distance_km": 0.6,
        "air4thai_primary_obs_dt": "2026-12-22 17:00:00",
        "air4thai_median_pm25": 21.8,
        "air4thai_max_pm25": 29.1,
        "air4thai_max_station_name": "รพ.แม่แจ่ม",
        "air4thai_fresh_stations": 6,
        "air4thai_total_stations": 6,
        "gistda_pm25_1h": 21.9,
        "gistda_pm25_24h": 22.0,
    }
    with monkeypatch.context() as mp:
        mp.setattr(components.st, "markdown", lambda body, **kwargs: rendered_html.append(str(body)))
        for dark in (False, True):
            rendered_html.clear()
            components.render_simple_thai_ground_truth_card("Chiang Mai", obs_sample, dark_mode=dark)
            assert len(rendered_html) == 1
            body = rendered_html[0]
            assert "15.8" in body
            assert "29.1" in body
            assert "GISTDA" in body
            assert "<script>" not in body
            assert "&lt;script&gt;" in body
            assert "\n\n" not in body

        # All-stale Air4Thai fallback still renders cleanly when GISTDA is present
        rendered_html.clear()
        components.render_simple_thai_ground_truth_card(
            "Mae Hong Son",
            {
                "air4thai_primary_pm25": np.nan,
                "air4thai_fresh_stations": 0,
                "air4thai_total_stations": 3,
                "gistda_pm25_24h": 27.1,
                "gistda_obs_dt": "2026-12-22 17:00:00",
            },
            dark_mode=False,
        )
        assert len(rendered_html) == 1
        assert "ยังไม่มีสถานี Air4Thai" in rendered_html[0]
        assert "27.1" in rendered_html[0]

    # 2. summarize_thai_validation aggregates MAE, Bias, and Samples
    val_df = pd.DataFrame(
        [
            {
                "obs_date": "2026-12-22",
                "Province": "Chiang Mai",
                "bias_xgb_vs_air4thai_primary": 4.0,
                "abs_err_xgb_vs_air4thai_primary": 4.0,
                "bias_cams_vs_air4thai_primary": 2.0,
                "abs_err_cams_vs_air4thai_primary": 2.0,
                "bias_xgb_vs_air4thai_median": -1.0,
                "abs_err_xgb_vs_air4thai_median": 1.0,
                "bias_cams_vs_air4thai_median": -0.5,
                "abs_err_cams_vs_air4thai_median": 0.5,
                "bias_xgb_vs_gistda_24h": 2.5,
                "abs_err_xgb_vs_gistda_24h": 2.5,
                "bias_xgb_vs_gistda_1h": 1.5,
                "abs_err_xgb_vs_gistda_1h": 1.5,
            },
            {
                "obs_date": "2026-12-22",
                "Province": "Nan",
                "bias_xgb_vs_air4thai_primary": -2.0,
                "abs_err_xgb_vs_air4thai_primary": 2.0,
                "bias_cams_vs_air4thai_primary": -4.0,
                "abs_err_cams_vs_air4thai_primary": 4.0,
                "bias_xgb_vs_air4thai_median": 3.0,
                "abs_err_xgb_vs_air4thai_median": 3.0,
                "bias_cams_vs_air4thai_median": 1.5,
                "abs_err_cams_vs_air4thai_median": 1.5,
                "bias_xgb_vs_gistda_24h": -0.5,
                "abs_err_xgb_vs_gistda_24h": 0.5,
                "bias_xgb_vs_gistda_1h": 0.5,
                "abs_err_xgb_vs_gistda_1h": 0.5,
            },
        ]
    )
    summary = summarize_thai_validation(val_df)
    assert summary["n_days"] == 1
    assert summary["metrics"]["xgb_vs_air4thai_primary"]["mae"] == pytest.approx(3.0)
    assert summary["metrics"]["xgb_vs_air4thai_primary"]["bias"] == pytest.approx(1.0)
    assert len(summary["chart_df"]) == 6

    # 3. End-to-end AppTest with env-overridden Thai files (Simple Today + Expert Tab 5)
    obs_csv = tmp_path / "thai_observations.csv"
    stn_csv = tmp_path / "air4thai_stations_latest.csv"
    val_csv = tmp_path / "thai_validation_metrics.csv"
    stat_json = tmp_path / "thai_obs_status.json"

    pd.DataFrame(
        [
            {
                "obs_date": "2026-12-22",
                "Province": "Chiang Mai",
                **obs_sample,
                "air4thai_primary_station_name": "รร.ยุพราชวิทยาลัย",
                "gistda_obs_dt": "2026-12-22 17:00:00",
            }
        ]
    ).to_csv(obs_csv, index=False)
    pd.DataFrame(
        [
            {
                "Province": "Chiang Mai",
                "station_id": "36t",
                "name_th": "รร.ยุพราชวิทยาลัย",
                "area_th": "อ.เมือง, เชียงใหม่",
                "lat": 18.79,
                "lon": 98.98,
                "distance_km": 0.6,
                "obs_dt": "2026-12-22 17:00:00",
                "age_hours": 0.3,
                "is_fresh": True,
                "is_primary": True,
                "pm25_24h": 15.8,
                "aqi": 28.0,
            }
        ]
    ).to_csv(stn_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    stat_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "ok",
                "obs_date": "2026-12-22",
                "air4thai": {"status": "ok", "stations_fresh": 21, "stations_matched": 22, "aia_tls_fallback_used": True},
                "gistda": {"status": "ok", "provinces_matched": 8},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("PM25_THAI_OBSERVATIONS_PATH", str(obs_csv))
    monkeypatch.setenv("PM25_AIR4THAI_STATIONS_PATH", str(stn_csv))
    monkeypatch.setenv("PM25_THAI_VALIDATION_METRICS_PATH", str(val_csv))
    monkeypatch.setenv("PM25_THAI_OBS_STATUS_PATH", str(stat_json))

    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.error
    simple_md = "\n".join(m.value for m in at.markdown)
    assert "thai-ground-truth-card" in simple_md

    expert_toggles = [t for t in at.toggle if "ผู้เชี่ยวชาญ" in t.label]
    expert_toggles[0].set_value(True).run()
    at.session_state["expert_active_tab"] = app_main.EXPERT_TAB_PERF
    at.run()
    assert not at.exception
    assert not at.error
    expert_md = "\n".join(m.value for m in at.markdown)
    assert "Thai Ground-Truth Cross-Check" in expert_md


