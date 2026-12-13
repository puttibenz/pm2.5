"""Fast deterministic unit tests for Phase 3 probabilistic ablation benchmark."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modeling.benchmark_probabilistic import (  # noqa: E402
    DEFAULT_OUTPUT_JSON,
    MODEL_ORDER,
    Z_50,
    Z_90,
    compute_province_mean_map_2023,
    evaluate_cost_sensitive_alerting,
    fit_and_predict_m0_gaussian,
    fit_and_predict_m1_split_conformal,
    run_wilcoxon_suite,
)


def _assert_finite_tree(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_tree(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite_tree(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"


def test_compute_province_mean_map_2023_zero_future_leakage() -> None:
    df = pd.DataFrame(
        {
            "Datetime": pd.to_datetime(
                [
                    "2023-01-01 00:00:00",
                    "2023-12-31 23:00:00",
                    "2024-01-01 00:00:00",
                    "2025-03-15 12:00:00",
                    "2023-06-15 00:00:00",
                    "2024-06-15 00:00:00",
                ]
            ),
            "Province": [
                "Chiang Mai",
                "Chiang Mai",
                "Chiang Mai",
                "Chiang Mai",
                "Nan",
                "Nan",
            ],
            "PM25": [10.0, 20.0, 9999.0, 9999.0, 12.5, 9999.0],
        }
    )

    means = compute_province_mean_map_2023(df)
    assert means["Chiang Mai"] == pytest.approx(15.0)
    assert means["Nan"] == pytest.approx(12.5)


def test_m0_gaussian_and_m1_split_conformal_monotonic_and_non_negative() -> None:
    rng = np.random.default_rng(7)
    y_cal = np.linspace(5.0, 45.0, 40, dtype=float).reshape(2, 5, 4)
    pred_cal = y_cal + rng.normal(0.0, 3.0, size=y_cal.shape)
    pred_test = np.array([[[0.5, 10.0, 55.0], [2.0, 25.0, 80.0]]], dtype=float)

    expected_s = float(np.std((y_cal - pred_cal).reshape(-1), ddof=1))
    m0_bands, m0_params = fit_and_predict_m0_gaussian(y_cal, pred_cal, pred_test)
    assert m0_params["sigma_gaussian"] == pytest.approx(round(expected_s, 6))
    np.testing.assert_allclose(m0_bands["ci90_upper"], pred_test + Z_90 * expected_s)
    np.testing.assert_allclose(m0_bands["ci90_lower"], np.maximum(0.0, pred_test - Z_90 * expected_s))
    np.testing.assert_allclose(m0_bands["ci50_upper"], pred_test + Z_50 * expected_s)

    abs_res = np.abs(y_cal - pred_cal).reshape(-1)
    n = len(abs_res)
    exp_q90 = float(np.quantile(abs_res, min(1.0, math.ceil((n + 1) * 0.90) / n), method="higher"))
    exp_q50 = min(exp_q90, float(np.quantile(abs_res, min(1.0, math.ceil((n + 1) * 0.50) / n), method="higher")))

    m1_bands, m1_params = fit_and_predict_m1_split_conformal(y_cal, pred_cal, pred_test)
    assert m1_params["q90_abs"] == pytest.approx(round(exp_q90, 6))
    assert m1_params["q50_abs"] == pytest.approx(round(exp_q50, 6))
    np.testing.assert_allclose(m1_bands["ci90_upper"], pred_test + exp_q90)

    for bands in (m0_bands, m1_bands):
        assert (bands["ci90_lower"] >= 0.0).all()
        assert (bands["ci90_lower"] <= bands["ci50_lower"]).all()
        assert (bands["ci50_lower"] <= bands["pm25_p50"]).all()
        assert (bands["pm25_p50"] <= bands["ci50_upper"]).all()
        assert (bands["ci50_upper"] <= bands["ci90_upper"]).all()


def test_run_wilcoxon_suite_holm_bonferroni_and_zero_diff_safety() -> None:
    rng = np.random.default_rng(123)
    w_m4 = rng.uniform(10.0, 20.0, size=60)
    daily_winkler = {
        "M4": w_m4,
        "M0": w_m4 + 8.0,  # strongly worse
        "M1": w_m4 + 3.0,  # moderately worse
        "M2": w_m4 + 0.5,  # slightly worse
        "M3": w_m4.copy(), # exact tie -> zero diff safety
    }

    res = run_wilcoxon_suite(daily_winkler)
    assert set(res.keys()) == {"M4_vs_M0", "M4_vs_M1", "M4_vs_M2", "M4_vs_M3"}

    for key in ("M4_vs_M0", "M4_vs_M1", "M4_vs_M2"):
        row = res[key]
        assert row["rank_biserial"] > 0.0
        assert 0.0 <= row["p_raw"] <= row["p_holm"] <= 1.0
        assert row["significant_05"] is True

    tie_row = res["M4_vs_M3"]
    assert tie_row["n_nonzero"] == 0
    assert tie_row["p_raw"] == 1.0
    assert tie_row["p_value"] == 1.0
    assert tie_row["p_holm"] == 1.0
    assert tie_row["rank_biserial"] == 0.0
    assert tie_row["significant_05"] is False


def test_evaluate_cost_sensitive_alerting_exact_counts_and_costs() -> None:
    # 4 events across 24h peak: peaks = [80, 40, 20, 10]
    y_true = np.array(
        [
            [80.0, 10.0],
            [40.0, 5.0],
            [20.0, 2.0],
            [10.0, 1.0],
        ]
    )
    # trigger peaks = [80, 30, 50, 10] -> at T=37.5: TP=1 (80), FN=1 (40 vs 30), FP=1 (20 vs 50), TN=1
    trig_a = np.array(
        [
            [80.0, 5.0],
            [30.0, 5.0],
            [50.0, 5.0],
            [10.0, 5.0],
        ]
    )
    res = evaluate_cost_sensitive_alerting(
        y_true,
        {"point": trig_a},
        thresholds=(37.5, 75.0),
        cost_ratios=(1, 2, 5, 10),
    )

    m_37 = res["37.5"]["triggers"]["point"]
    assert (m_37["tp"], m_37["fp"], m_37["fn"], m_37["tn"]) == (1, 1, 1, 1)
    assert m_37["recall"] == pytest.approx(0.5)
    assert m_37["precision"] == pytest.approx(0.5)
    assert m_37["f1"] == pytest.approx(0.5)
    assert m_37["expected_cost_by_ratio"]["1"] == pytest.approx((1 * 1 + 1) / 4)
    assert m_37["expected_cost_by_ratio"]["2"] == pytest.approx((2 * 1 + 1) / 4)
    assert m_37["expected_cost_by_ratio"]["5"] == pytest.approx((5 * 1 + 1) / 4)
    assert m_37["expected_cost_by_ratio"]["10"] == pytest.approx((10 * 1 + 1) / 4)

    # At T=75.0: y_peak >= 75 -> [True, False, False, False]; trig >= 75 -> [True, False, False, False]
    m_75 = res["75.0"]["triggers"]["point"]
    assert (m_75["tp"], m_75["fp"], m_75["fn"], m_75["tn"]) == (1, 0, 0, 3)
    assert m_75["expected_cost_by_ratio"]["10"] == pytest.approx(0.0)


def test_probabilistic_backtest_metrics_json_schema_if_present() -> None:
    if not DEFAULT_OUTPUT_JSON.exists():
        pytest.skip("probabilistic_backtest_metrics.json not generated yet.")

    assert DEFAULT_OUTPUT_JSON.stat().st_size < 500 * 1024
    data = json.loads(DEFAULT_OUTPUT_JSON.read_text(encoding="utf-8"))

    expected_keys = {
        "metadata",
        "overall",
        "by_bucket",
        "by_day",
        "by_regime",
        "by_season",
        "by_province",
        "wilcoxon_tests",
        "cost_sensitive_alerting",
    }
    assert set(data.keys()) == expected_keys
    assert set(data["overall"].keys()) == set(MODEL_ORDER)
    for m in MODEL_ORDER:
        assert data["overall"][m]["n_samples"] == 481152

    assert set(data["by_season"].keys()) == {"burning_jan_apr", "non_burning_may_dec"}
    assert set(data["wilcoxon_tests"].keys()) == {"overall", "by_bucket", "burning_jan_apr"}
    assert set(data["cost_sensitive_alerting"].keys()) == {"37.5", "75.0"}
    assert len(data["by_province"]) == 8
    _assert_finite_tree(data)
