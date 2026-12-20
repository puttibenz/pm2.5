"""Unit tests for the Thai PCD (2023) 5-tier PM2.5 & Thai AQI mapper."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.aqi import (  # noqa: E402
    HOURLY_AQI_DISCLAIMER_TH,
    classify_pm25,
    format_thai_aqi_short,
)

REQUIRED_KEYS = {
    "pm25_ugm3",
    "thai_aqi",
    "level_th",
    "level_en",
    "color_name",
    "hex_color",
    "emoji",
    "advice_th",
}


@pytest.mark.parametrize(
    ("pm25", "expected_aqi", "expected_th", "expected_en", "expected_color", "expected_hex"),
    [
        (0.0, 0, "ดีมาก", "Very Good", "blue", "#00B0F0"),
        (7.5, 13, "ดีมาก", "Very Good", "blue", "#00B0F0"),
        (15.0, 25, "ดีมาก", "Very Good", "blue", "#00B0F0"),
        (15.05, 26, "ดี", "Good", "green", "#92D050"),
        (20.0, 38, "ดี", "Good", "green", "#92D050"),
        (25.0, 50, "ดี", "Good", "green", "#92D050"),
        (25.05, 51, "ปานกลาง", "Moderate", "yellow", "#FFFF00"),
        (31.25, 75, "ปานกลาง", "Moderate", "yellow", "#FFFF00"),
        (37.5, 100, "ปานกลาง", "Moderate", "yellow", "#FFFF00"),
        (37.6, 101, "เริ่มมีผลกระทบต่อสุขภาพ", "Unhealthy for Sensitive Groups", "orange", "#FF9900"),
        (56.25, 150, "เริ่มมีผลกระทบต่อสุขภาพ", "Unhealthy for Sensitive Groups", "orange", "#FF9900"),
        (75.0, 200, "เริ่มมีผลกระทบต่อสุขภาพ", "Unhealthy for Sensitive Groups", "orange", "#FF9900"),
        (75.1, 201, "มีผลกระทบต่อสุขภาพ", "Unhealthy", "red", "#FF0000"),
        (120.0, 260, "มีผลกระทบต่อสุขภาพ", "Unhealthy", "red", "#FF0000"),
    ],
)
def test_thai_pcd_boundaries_and_piecewise_aqi(
    pm25: float,
    expected_aqi: int,
    expected_th: str,
    expected_en: str,
    expected_color: str,
    expected_hex: str,
) -> None:
    res = classify_pm25(pm25)
    assert REQUIRED_KEYS.issubset(res.keys())
    assert res["pm25_ugm3"] == pytest.approx(pm25)
    assert isinstance(res["thai_aqi"], int)
    assert res["thai_aqi"] == expected_aqi
    assert res["level_th"] == expected_th
    assert res["level_en"] == expected_en
    assert res["color_name"] == expected_color
    assert res["hex_color"] == expected_hex
    assert res["advice_th"]
    assert format_thai_aqi_short(res) == f"Thai AQI {expected_aqi}"


@pytest.mark.parametrize("neg_val", [-0.0, -0.1, -42.5, np.float64(-10.0)])
def test_negative_inputs_clamp_to_zero(neg_val: float) -> None:
    res = classify_pm25(neg_val)
    assert res["pm25_ugm3"] == 0.0
    assert math.copysign(1.0, res["pm25_ugm3"]) > 0.0
    assert res["thai_aqi"] == 0
    assert res["level_th"] == "ดีมาก"
    assert res["color_name"] == "blue"
    assert res["hex_color"] == "#00B0F0"


@pytest.mark.parametrize(
    "bad_val",
    [None, float("nan"), float("inf"), float("-inf"), np.nan, "invalid", True, False],
)
def test_missing_and_non_finite_inputs_return_safe_sentinel(bad_val: object) -> None:
    res = classify_pm25(bad_val)  # type: ignore[arg-type]
    assert REQUIRED_KEYS.issubset(res.keys())
    assert res["pm25_ugm3"] is None
    assert res["thai_aqi"] is None
    assert res["level_th"] == "ไม่มีข้อมูล"
    assert res["level_en"] == "No Data"
    assert res["color_name"] == "gray"
    assert res["hex_color"] == "#94A3B8"
    assert res["advice_th"]
    assert format_thai_aqi_short(res) == "Thai AQI -"


def test_monotonicity_and_tier_aqi_band_consistency() -> None:
    grid = [round(i * 0.1, 1) for i in range(0, 2501)]
    prev_aqi = -1
    band_ranges = {
        "blue": (0, 25),
        "green": (26, 50),
        "yellow": (51, 100),
        "orange": (101, 200),
        "red": (201, 10_000),
    }

    for pm25 in grid:
        res = classify_pm25(pm25)
        aqi = res["thai_aqi"]
        assert aqi is not None
        assert aqi >= prev_aqi
        prev_aqi = aqi

        lo, hi = band_ranges[res["color_name"]]
        assert lo <= aqi <= hi, f"PM2.5={pm25} mapped to {res['color_name']} with out-of-band AQI={aqi}"


def test_value_agnostic_classification_and_disclaimer() -> None:
    point_pred = 32.0
    upper_bound = 48.0
    c_point = classify_pm25(point_pred)
    c_upper = classify_pm25(upper_bound)

    assert c_point["color_name"] == "yellow"
    assert c_upper["color_name"] == "orange"
    assert c_upper["thai_aqi"] is not None and c_upper["thai_aqi"] > 100
    assert "รายชั่วโมง" in HOURLY_AQI_DISCLAIMER_TH
