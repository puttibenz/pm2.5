"""Unit tests for Phase 1 Conformal Prediction, Volatility Scaling, and Delayed-Feedback ACI."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import PROVINCES  # noqa: E402
from src.modeling.conformal import (  # noqa: E402
    DelayedFeedbackACI,
    build_score_grid,
    compute_exceedance_prob,
    compute_fire_intensity,
    compute_local_sigma,
    construct_conformal_bands,
    fit_cqr_bucket_calibration,
    lookup_conformal_quantile,
    pinball_loss,
    rearrange_quantiles,
    summarize_interval_metrics,
    winkler_score,
)
from src.preprocessing.build_features import HORIZON_BUCKETS  # noqa: E402


def test_rearrange_quantiles_non_negative_and_monotonic() -> None:
    raw = np.array([
        [-5.2, 18.0, 12.5, 25.0, 20.1],
        [45.0, 30.0, 20.0, 10.0, -3.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    arr = rearrange_quantiles(raw)
    assert arr.shape == raw.shape
    assert (arr >= 0.0).all()
    assert (np.diff(arr, axis=1) >= 0.0).all()
    np.testing.assert_allclose(arr[0], [0.0, 12.5, 18.0, 20.1, 25.0])
    np.testing.assert_allclose(arr[1], [0.0, 10.0, 20.0, 30.0, 45.0])

    # 1D vector and validation checks
    vec = rearrange_quantiles(np.array([10.0, -1.0, 5.0, 8.0, 3.0]))
    np.testing.assert_allclose(vec, [0.0, 3.0, 5.0, 8.0, 10.0])

    with pytest.raises(ValueError):
        rearrange_quantiles(np.array([[1.0, 2.0, 3.0]]))
    with pytest.raises(ValueError):
        rearrange_quantiles(np.array([[1.0, np.nan, 3.0, 4.0, 5.0]]))


def test_construct_conformal_bands_never_cross_extreme_alpha() -> None:
    rng = np.random.default_rng(123)
    n_cal = 500
    y_cal = rng.uniform(5.0, 90.0, size=n_cal)
    q_base = y_cal[:, None] + np.array([-12.0, -5.0, 0.0, 6.0, 15.0])
    q_cal = rearrange_quantiles(q_base + rng.normal(0.0, 2.5, size=q_base.shape))
    bucket_cal = fit_cqr_bucket_calibration(y_cal, q_cal, sigma=np.ones(n_cal))

    q_test_raw = np.array([
        [2.0, 1.0, 0.5, 3.0, 2.5],     # severely crossed near zero
        [30.0, 28.0, 32.0, 31.0, 40.0], # moderate crossed
        [80.0, 90.0, 95.0, 105.0, 120.0],
    ])
    q_test = rearrange_quantiles(q_test_raw)

    for a_lo in (0.0025, 0.01, 0.05, 0.15, 0.25):
        for a_hi in (0.0025, 0.01, 0.05, 0.15, 0.25):
            for sig in (0.5, 1.0, 3.0):
                bands = construct_conformal_bands(
                    q_test, bucket_cal, sigma=sig, alpha_lo=a_lo, alpha_hi=a_hi
                )
                lo90 = bands["ci90_lower"]
                lo50 = bands["ci50_lower"]
                p50 = bands["pm25_p50"]
                hi50 = bands["ci50_upper"]
                hi90 = bands["ci90_upper"]

                for arr in (lo90, lo50, p50, hi50, hi90):
                    assert np.isfinite(arr).all()

                assert (lo90 >= 0.0).all()
                assert (lo90 <= lo50 + 1e-12).all()
                assert (lo50 <= p50 + 1e-12).all()
                assert (p50 <= hi50 + 1e-12).all()
                assert (hi50 <= hi90 + 1e-12).all()

    # Extreme tail safety: lookup never returns inf or NaN even when beta -> 0
    neg_grid = build_score_grid(np.array([-5.0, -3.0, -1.0, -0.5]))
    q_neg = lookup_conformal_quantile(neg_grid, n_cal=4, beta=0.001)
    assert np.isfinite(q_neg) and q_neg >= -0.5


def test_delayed_feedback_aci_zero_future_leakage() -> None:
    t0 = pd.Timestamp("2025-03-10 06:00:00")

    matured_rows = [
        # Matured day 1: upper misses (y > ci90_upper) -> should lower alpha_hi
        {
            "Province": "Chiang Mai",
            "horizon_h": 6,
            "target_datetime": "2025-03-09 06:00:00",
            "PM25": 85.0,
            "pm25_p50": 50.0,
            "ci90_lower": 35.0,
            "ci90_upper": 70.0,
        },
        {
            "Province": "Chiang Mai",
            "horizon_h": 24,
            "target_datetime": "2025-03-10 06:00:00",  # exact t0 boundary -> matured!
            "PM25": 95.0,
            "pm25_p50": 55.0,
            "ci90_lower": 40.0,
            "ci90_upper": 75.0,
        },
    ]
    future_corrupted_rows = [
        # Strictly after t0 -> MUST be ignored even with extreme PM25=9999.0
        {
            "Province": "Chiang Mai",
            "horizon_h": 6,
            "target_datetime": "2025-03-10 07:00:00",
            "PM25": 9999.0,
            "pm25_p50": 10.0,
            "ci90_lower": 5.0,
            "ci90_upper": 20.0,
        },
        {
            "Province": "Chiang Mai",
            "horizon_h": 24,
            "target_datetime": "2025-03-11 06:00:00",
            "PM25": 9999.0,
            "pm25_p50": 10.0,
            "ci90_lower": 5.0,
            "ci90_upper": 20.0,
        },
    ]

    aci_clean = DelayedFeedbackACI.from_calibration()
    aci_with_future = DelayedFeedbackACI.from_calibration()

    n_clean = aci_clean.update_from_matured_df(pd.DataFrame(matured_rows), now_dt=t0)
    n_future = aci_with_future.update_from_matured_df(
        pd.DataFrame(matured_rows + future_corrupted_rows), now_dt=t0
    )

    assert n_clean == 2
    assert n_future == n_clean
    assert aci_clean.state["provinces"] == aci_with_future.state["provinces"]

    # Verify upper miss tightened alpha_hi (< 0.05) and no lower miss loosened alpha_lo (> 0.05)
    cm_h1_6 = aci_clean.get_state("Chiang Mai", "h1_6")
    assert cm_h1_6["alpha_hi"] < 0.05
    assert cm_h1_6["alpha_lo"] > 0.05
    assert cm_h1_6["last_matured_target_datetime"] == "2025-03-09T06:00:00"

    # Non-updated province/bucket stays untouched
    nan_h73 = aci_clean.get_state("Nan", "h73_168")
    assert nan_h73["alpha_lo"] == 0.05
    assert nan_h73["alpha_hi"] == 0.05
    assert nan_h73["n_updates"] == 0


def test_delayed_feedback_aci_idempotency_and_40_states(tmp_path: Path) -> None:
    cal_mock = {
        "alpha_target": 0.10,
        "aci": {
            "alpha_min": 0.0025,
            "alpha_max": 0.25,
            "gamma_by_bucket": {b: 0.02 for b, _, _ in HORIZON_BUCKETS},
        },
        "volatility": {
            "v_cal_by_province_bucket": {
                p: {b: 3.5 for b, _, _ in HORIZON_BUCKETS} for p in PROVINCES
            }
        },
    }
    aci = DelayedFeedbackACI.from_calibration(cal_mock)
    assert len(aci.state["provinces"]) == 8
    total_states = sum(len(b_map) for b_map in aci.state["provinces"].values())
    assert total_states == 40

    df_matured = pd.DataFrame([
        {
            "Province": "Chiang Rai",
            "horizon_bucket": "h7_24",
            "target_datetime": "2025-02-15 12:00:00",
            "PM25": 42.0,
            "pm25_p50": 40.0,
            "ci90_lower": 30.0,
            "ci90_upper": 55.0,
        },
        {
            "Province": "Chiang Rai",
            "horizon_bucket": "h7_24",
            "target_datetime": "2025-02-16 12:00:00",
            "PM25": 15.0,
            "pm25_p50": 35.0,
            "ci90_lower": 25.0,
            "ci90_upper": 50.0,
        },
    ])

    first_updates = aci.update_from_matured_df(df_matured, now_dt="2025-02-17 06:00:00")
    assert first_updates == 2
    snapshot_after_first = copy.deepcopy(aci.state["provinces"])

    # Calling again with identical data MUST apply 0 updates and leave state unchanged
    second_updates = aci.update_from_matured_df(df_matured, now_dt="2025-02-17 06:00:00")
    assert second_updates == 0
    assert aci.state["provinces"] == snapshot_after_first

    # JSON save/load round-trip
    state_path = tmp_path / "aci_state.json"
    aci.save(state_path)
    loaded = DelayedFeedbackACI.load(state_path, calibration=cal_mock)
    assert loaded.state["provinces"] == snapshot_after_first


def test_hotspot_volatility_scaling_and_exceedance_prob() -> None:
    # Zero fire intensity -> factor = 1.0 when v_current == v_cal
    fire_zero = compute_fire_intensity(0.0, 0.0, s_hs_cal=3.5, s_frp_cal=6.0)
    assert float(fire_zero) == 0.0
    sig_baseline = compute_local_sigma(4.0, 4.0, fire_zero, lambda_b=0.3)
    assert float(sig_baseline) == pytest.approx(1.0)

    # High fire + elevated residual volatility -> widened sigma capped at sigma_max
    fire_high = compute_fire_intensity(np.array([20.0, 10000.0]), np.array([200.0, 1e6]), 3.5, 6.0)
    assert (fire_high > 0.0).all()
    assert (fire_high <= 2.0).all()
    sig_high = compute_local_sigma(np.array([8.0, 100.0]), 4.0, fire_high, lambda_b=0.5)
    assert (sig_high > 1.0).all()
    assert (sig_high <= 3.0).all()

    # Exceedance probability with normal, extreme, and tied knots
    bands = np.array([
        [10.0, 20.0, 37.5, 50.0, 75.0],  # T=37.5 at median -> 0.50; T=75.0 at q95 -> 0.05
        [10.0, 37.5, 37.5, 37.5, 60.0],  # tied knots at T=37.5 -> highest tau=0.75 -> P(>37.5)=0.25
        [0.0, 0.0, 0.0, 0.0, 0.0],       # all zeros -> T=37.5 > q95 -> 0.05
        [80.0, 90.0, 100.0, 110.0, 120.0],  # T=37.5 < q05 -> 0.95
    ])
    p37 = compute_exceedance_prob(bands, 37.5)
    p75 = compute_exceedance_prob(bands, 75.0)
    assert np.isfinite(p37).all() and np.isfinite(p75).all()
    assert ((p37 >= 0.05) & (p37 <= 0.95)).all()
    assert ((p75 >= 0.05) & (p75 <= 0.95)).all()
    assert (p75 <= p37 + 1e-12).all()

    assert p37[0] == pytest.approx(0.50)
    assert p75[0] == pytest.approx(0.05)
    assert p37[1] == pytest.approx(0.25)
    assert p37[2] == pytest.approx(0.05)
    assert p37[3] == pytest.approx(0.95)


def test_fit_cqr_bucket_calibration_and_interval_metrics() -> None:
    rng = np.random.default_rng(7)
    y = rng.uniform(10.0, 60.0, size=200)
    q = rearrange_quantiles(y[:, None] + np.array([-8.0, -3.0, 0.0, 3.0, 8.0]))
    bucket_cal = fit_cqr_bucket_calibration(y, q, sigma=np.ones(len(y)), grid_size=1001)
    assert bucket_cal["n_cal"] == 200
    assert len(bucket_cal["scores_90_lo_grid"]) == 1001
    assert len(bucket_cal["scores_90_hi_grid"]) == 1001
    assert len(bucket_cal["scores_50_lo_grid"]) == 1001
    assert len(bucket_cal["scores_50_hi_grid"]) == 1001

    bands = construct_conformal_bands(
        q[:20],
        bucket_cal,
        sigma=1.0,
        alpha_lo=0.05,
        alpha_hi=0.05,
        alpha_target=0.10,
    )
    assert (bands["ci90_lower"] >= 0.0).all()
    assert (bands["ci90_lower"] <= bands["ci50_lower"] + 1e-12).all()
    assert (bands["ci50_lower"] <= bands["pm25_p50"] + 1e-12).all()
    assert (bands["pm25_p50"] <= bands["ci50_upper"] + 1e-12).all()
    assert (bands["ci50_upper"] <= bands["ci90_upper"] + 1e-12).all()

    summary = summarize_interval_metrics(y[:20], bands)
    assert summary["n_samples"] == 20
    assert 0.0 <= summary["picp_90"] <= 1.0
    assert summary["winkler_90"] >= summary["mpiw_90"] >= 0.0
    assert np.isfinite(summary["avg_pinball"])

    # Direct winkler & pinball checks
    ws = winkler_score(np.array([10.0, 30.0]), np.array([12.0, 20.0]), np.array([22.0, 25.0]), alpha=0.10)
    assert ws[0] == pytest.approx(10.0 + 20.0 * 2.0)
    assert ws[1] == pytest.approx(5.0 + 20.0 * 5.0)
    pb = pinball_loss(np.array([15.0, 5.0]), np.array([10.0, 10.0]), tau=0.8)
    assert pb[0] == pytest.approx(0.8 * 5.0)
    assert pb[1] == pytest.approx(0.2 * 5.0)


def test_delayed_feedback_aci_h7_24_single_daily_step_across_midnight() -> None:
    """Daily 06:23 ICT run maturing h=12 (Day D 17:00) + h=24 (Day D+1 05:00) must take 1 ACI step, not 2."""
    aci = DelayedFeedbackACI.from_calibration()
    now_run = pd.Timestamp("2025-03-11 06:23:00")
    df_daily_batch = pd.DataFrame(
        [
            {
                "Province": "Chiang Mai",
                "horizon_h": 12,
                "target_datetime": "2025-03-10 17:00:00",  # 13h23m before now -> cycle 0
                "PM25": 88.0,
                "pm25_p50": 50.0,
                "ci90_lower": 35.0,
                "ci90_upper": 70.0,
            },
            {
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "target_datetime": "2025-03-11 05:00:00",  # 1h23m before now -> cycle 0
                "PM25": 92.0,
                "pm25_p50": 52.0,
                "ci90_lower": 36.0,
                "ci90_upper": 72.0,
            },
        ]
    )
    updates = aci.update_from_matured_df(df_daily_batch, now_dt=now_run)
    assert updates == 1
    cm_state = aci.get_state("Chiang Mai", "h7_24")
    assert cm_state["n_updates"] == 1
    assert cm_state["last_matured_target_datetime"] == "2025-03-11T05:00:00"

    # Multi-day outage catch-up (2 separate 24h cycles) still applies 2 sequential steps
    aci_catchup = DelayedFeedbackACI.from_calibration()
    df_two_days = pd.DataFrame(
        [
            {
                "Province": "Nan",
                "horizon_h": 24,
                "target_datetime": "2025-03-09 05:00:00",  # cycle 2
                "PM25": 60.0,
                "pm25_p50": 45.0,
                "ci90_lower": 30.0,
                "ci90_upper": 55.0,
            },
            {
                "Province": "Nan",
                "horizon_h": 24,
                "target_datetime": "2025-03-11 05:00:00",  # cycle 0
                "PM25": 65.0,
                "pm25_p50": 45.0,
                "ci90_lower": 30.0,
                "ci90_upper": 55.0,
            },
        ]
    )
    assert aci_catchup.update_from_matured_df(df_two_days, now_dt=now_run) == 2
    assert aci_catchup.get_state("Nan", "h7_24")["n_updates"] == 2


def test_delayed_feedback_aci_h1_6_single_daily_step_and_jitter_resilience() -> None:
    """Daily run maturing h=1 (D-1 06:00) + h=6 (D-1 11:00) must take 1 ACI step even under cron jitter."""
    df_h1_6 = pd.DataFrame(
        [
            {
                "Province": "Chiang Mai",
                "horizon_h": 1,
                "target_datetime": "2025-03-10 06:00:00",  # age 24h at 06:00, 25.5h at 07:30
                "PM25": 42.0,
                "pm25_p50": 35.0,
                "ci90_lower": 25.0,
                "ci90_upper": 45.0,
            },
            {
                "Province": "Chiang Mai",
                "horizon_h": 6,
                "target_datetime": "2025-03-10 11:00:00",  # age 19h at 06:00, 20.5h at 07:30
                "PM25": 58.0,
                "pm25_p50": 40.0,
                "ci90_lower": 28.0,
                "ci90_upper": 52.0,
            },
        ]
    )

    # 1. Standard 06:00 cutoff (h=1 is exactly 24h old)
    aci_std = DelayedFeedbackACI.from_calibration()
    assert aci_std.update_from_matured_df(df_h1_6, now_dt=pd.Timestamp("2025-03-11 06:00:00")) == 1
    cm_h1_6 = aci_std.get_state("Chiang Mai", "h1_6")
    assert cm_h1_6["n_updates"] == 1
    assert cm_h1_6["last_matured_target_datetime"] == "2025-03-10T11:00:00"

    # 2. Cron jitter 07:30 cutoff (h=1 is 25.5h old, h=6 is 20.5h old)
    aci_jitter = DelayedFeedbackACI.from_calibration()
    assert aci_jitter.update_from_matured_df(df_h1_6, now_dt=pd.Timestamp("2025-03-11 07:30:00")) == 1
    assert aci_jitter.get_state("Chiang Mai", "h1_6")["n_updates"] == 1

    # 3. Idempotency: re-running same matured rows produces 0 updates
    assert aci_jitter.update_from_matured_df(df_h1_6, now_dt=pd.Timestamp("2025-03-11 08:00:00")) == 0
    assert aci_jitter.get_state("Chiang Mai", "h1_6")["n_updates"] == 1

    # 4. h73_168 sharing target_datetime (h=120 from D-5 + h=168 from D-7) -> 1 step
    aci_long = DelayedFeedbackACI.from_calibration()
    df_h73_168 = pd.DataFrame(
        [
            {
                "Province": "Chiang Rai",
                "horizon_h": 120,
                "target_datetime": "2025-03-11 05:00:00",
                "PM25": 48.0,
                "pm25_p50": 40.0,
                "ci90_lower": 25.0,
                "ci90_upper": 55.0,
            },
            {
                "Province": "Chiang Rai",
                "horizon_h": 168,
                "target_datetime": "2025-03-11 05:00:00",
                "PM25": 48.0,
                "pm25_p50": 39.0,
                "ci90_lower": 24.0,
                "ci90_upper": 54.0,
            },
        ]
    )
    assert aci_long.update_from_matured_df(df_h73_168, now_dt=pd.Timestamp("2025-03-11 06:00:00")) == 1
    assert aci_long.get_state("Chiang Rai", "h73_168")["n_updates"] == 1

    # 5. Multi-day catch-up for h1_6 (2 consecutive days) -> 2 sequential steps
    aci_catchup = DelayedFeedbackACI.from_calibration()
    df_two_days_h1_6 = pd.concat(
        [
            df_h1_6.assign(
                target_datetime=["2025-03-09 06:00:00", "2025-03-09 11:00:00"],
            ),
            df_h1_6,
        ],
        ignore_index=True,
    )
    assert aci_catchup.update_from_matured_df(
        df_two_days_h1_6, now_dt=pd.Timestamp("2025-03-11 06:00:00")
    ) == 2
    assert aci_catchup.get_state("Chiang Mai", "h1_6")["n_updates"] == 2


def test_delayed_feedback_aci_corrupt_json_out_of_range_horizon_and_nan_exceedance(
    tmp_path: Path,
) -> None:
    # 1. Corrupt JSON recovers cleanly with 40 initialized states
    bad_path = tmp_path / "corrupt_aci.json"
    bad_path.write_text("{corrupt json!!!", encoding="utf-8")
    recovered = DelayedFeedbackACI.load(bad_path)
    total_states = sum(len(b_map) for b_map in recovered.state["provinces"].values())
    assert total_states == 40

    # 2. Out-of-range horizon_h (0, 169) safely skipped without crashing
    df_bad_h = pd.DataFrame(
        [
            {
                "Province": "Chiang Mai",
                "horizon_h": 0,
                "target_datetime": "2025-03-10 05:00:00",
                "PM25": 50.0,
                "pm25_p50": 40.0,
                "ci90_lower": 20.0,
                "ci90_upper": 60.0,
            },
            {
                "Province": "Chiang Mai",
                "horizon_h": 169,
                "target_datetime": "2025-03-10 06:00:00",
                "PM25": 50.0,
                "pm25_p50": 40.0,
                "ci90_lower": 20.0,
                "ci90_upper": 60.0,
            },
        ]
    )
    assert recovered.update_from_matured_df(df_bad_h, now_dt="2025-03-11 06:00:00") == 0

    # 3. NaN knot in compute_exceedance_prob returns NaN instead of uninitialized memory
    bands = np.array(
        [
            [10.0, 20.0, 37.5, 50.0, 75.0],
            [10.0, np.nan, 37.5, 50.0, 75.0],
        ]
    )
    probs = compute_exceedance_prob(bands, 37.5)
    assert probs[0] == pytest.approx(0.50)
    assert np.isnan(probs[1])


def test_evaluate_daily_boundary_day_protection_preserves_full_day_metrics(tmp_path: Path) -> None:
    from app.evaluate_daily import evaluate_predictions

    metrics_path = tmp_path / "model_metrics.csv"
    hist_path = tmp_path / "predictions_history.csv"
    raw_path = tmp_path / "openmeteo_all_provinces.csv"

    # Existing full-day metrics (8 samples for 2026-03-15, horizon_h=24)
    pd.DataFrame(
        [
            {
                "date": "2026-03-15",
                "horizon_h": 24,
                "n_samples": 8,
                "mae_xgb": 3.50,
                "rmse_xgb": 4.20,
                "bias_xgb": -0.10,
                "mae_persistence": 5.00,
                "rmse_persistence": 6.10,
                "mae_openmeteo": 4.40,
                "rmse_openmeteo": 5.20,
                "picp_90": 0.875,
                "picp_50": 0.500,
                "mpiw_90": 20.0,
                "winkler_90": 26.0,
            }
        ]
    ).to_csv(metrics_path, index=False)

    # New partial run has only 1 sample for 2026-03-15 (must NOT overwrite n_samples=8)
    pd.DataFrame(
        [
            {
                "origin_datetime": "2026-03-14 05:00:00",
                "target_datetime": "2026-03-15 05:00:00",
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 40.0,
                "openmeteo_aq_pred": 38.0,
                "persistence_pred": 35.0,
            }
        ]
    ).to_csv(hist_path, index=False)
    pd.DataFrame(
        [
            {
                "Datetime": "2026-03-15 05:00:00",
                "Province": "Chiang Mai",
                "PM25": 95.0,
            }
        ]
    ).to_csv(raw_path, index=False)

    evaluate_predictions(
        history_path=hist_path,
        raw_data_path=raw_path,
        metrics_path=metrics_path,
        now_th=pd.Timestamp("2026-03-15 12:00:00"),
    )
    saved = pd.read_csv(metrics_path)
    row = saved[(saved["date"] == "2026-03-15") & (saved["horizon_h"] == 24)].iloc[0]
    assert int(row["n_samples"]) == 8
    assert float(row["mae_xgb"]) == pytest.approx(3.50)

