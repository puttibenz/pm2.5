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
from app.config import PROVINCES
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
    assert fig_map.layout.mapbox.style == "carto-darkmatter"
    assert fig_map.layout.font.color == dark["text_primary"]

    fig_map_empty = components.plot_hotspot_priority_map(pd.DataFrame(), "Chiang Mai", dark_mode=True)
    assert fig_map_empty.layout.mapbox.style == "carto-darkmatter"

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


def test_streamlit_apptest_renders_light_and_dark_mode_without_errors() -> None:
    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.error

    captions_text = "\n".join(c.value for c in at.caption)
    assert "XGBoost Multi-Horizon (59 features)" in captions_text
    assert "69 features" not in captions_text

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

    # Toggle Dark Mode on in sidebar and verify clean re-render
    dark_toggles = [t for t in at.toggle if "Dark Mode" in t.label]
    assert len(dark_toggles) == 1
    assert dark_toggles[0].value is False

    dark_toggles[0].set_value(True).run()
    assert not at.exception
    assert not at.error
    assert at.session_state["dark_mode"] is True

    # Switch province while in Dark Mode
    at.selectbox("province_selector").set_value("Chiang Rai").run()
    assert not at.exception
    assert not at.error
    assert at.session_state["dark_mode"] is True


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

    monkeypatch.setattr(components.st, "subheader", lambda *args, **kwargs: None)
    monkeypatch.setattr(components.st, "columns", lambda n: [DummyCol() for _ in range(n)])
    monkeypatch.setattr(components.st, "markdown", lambda body, **kwargs: rendered_html.append(str(body)))
    monkeypatch.setattr(components.st, "button", lambda label, **kwargs: button_labels.append(str(label)) or False)

    components.render_province_overview(all_data, now, dark_mode=False)
    assert button_labels == ["เลือก Chiang Mai", "เลือก Nan"]  # WATCH_RED ranked before WATCH_ORANGE
    joined_html = "\n".join(rendered_html)
    assert "P50 สูงสุด:" in joined_html
    assert "90% สูงสุด:" in joined_html
    assert "Watch Red" in joined_html and "Watch Orange" in joined_html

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

    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.error

    captions_text = "\n".join(c.value for c in at.caption)
    assert "XGBoost Multi-Horizon (59 features) + CQR-ACI" in captions_text

    markdown_html = "\n".join(m.value for m in at.markdown)
    assert "ขอบบน 90%:" in markdown_html
    assert "P50 สูงสุด:" in markdown_html
    assert "Watch Red" in markdown_html
    assert "Watch Orange" in markdown_html

    tab1_tables = [
        d.value for d in at.dataframe
        if {"ค่ากลาง (P50 สูงสุด)", "ขอบบน 90% (CI90 Upper)", "ความเสี่ยง (CQR-ACI)"}.issubset(d.value.columns)
    ]
    assert len(tab1_tables) == 1
    assert len(tab1_tables[0]) >= 3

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
