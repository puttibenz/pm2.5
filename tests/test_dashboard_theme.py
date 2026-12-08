"""Tests for Streamlit Light & Dark mode theme configuration and rendering."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "app"))

import app.components as components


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


def test_streamlit_apptest_renders_light_and_dark_mode_without_errors() -> None:
    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.error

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
