"""Fast deterministic unit tests for Phase 2 quantile training & OOF calibration helpers."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import PROVINCES  # noqa: E402
from src.modeling.conformal import (  # noqa: E402
    QUANTILE_LEVELS,
    DelayedFeedbackACI,
    fit_cqr_bucket_calibration,
    rearrange_quantiles,
)
from src.modeling.train_quantile import (  # noqa: E402
    load_or_convert_point_models_to_ubj,
    make_blocked_temporal_folds,
    safe_init_aci_state,
    simulate_causal_bucket_aci,
    tune_and_fit_calibration,
)
from src.preprocessing.build_features import DIRECT_FEATURES, HORIZON_BUCKETS  # noqa: E402


def test_make_blocked_temporal_folds_enforces_7day_purge_gap() -> None:
    for freq in ("6h", "D"):
        origins = pd.date_range("2024-01-01 00:00:00", "2024-12-24 00:00:00", freq=freq)
        folds = make_blocked_temporal_folds(origins, n_folds=4, purge_hours=168)
        assert len(folds) == 4

        covered_val = np.concatenate([val_idx for _, val_idx in folds])
        assert np.array_equal(np.sort(covered_val), np.arange(len(origins)))

        for train_idx, val_idx in folds:
            assert len(train_idx) > 0 and len(val_idx) > 0
            assert np.intersect1d(train_idx, val_idx).size == 0

            # Every training origin window [t0 + 1h, t0 + 168h] must be disjoint from val target span
            val_min_targ = origins[val_idx[0]] + pd.Timedelta(hours=1)
            val_max_targ = origins[val_idx[-1]] + pd.Timedelta(hours=168)
            tr_origins = origins[train_idx]
            disjoint = ((tr_origins + pd.Timedelta(hours=168)) < val_min_targ) | (
                (tr_origins + pd.Timedelta(hours=1)) > val_max_targ
            )
            assert bool(disjoint.all())


def test_simulate_causal_bucket_aci_zero_future_leakage() -> None:
    rng = np.random.default_rng(7)
    n_prov = 3
    n_orig = 20
    horizons = np.arange(25, 49, dtype=int)  # matures at lag_d = 2 (48h)
    n_h = len(horizons)
    origins = pd.date_range("2025-03-01 00:00:00", periods=n_orig, freq="D")

    y_clean = 30.0 + rng.normal(0.0, 6.0, size=(n_prov, n_orig, n_h))
    y_clean = np.clip(y_clean, 1.0, None)
    q_4d = rearrange_quantiles(
        y_clean[:, :, :, None] + np.array([-10.0, -4.0, 0.0, 4.0, 10.0])[None, None, None, :]
    )

    bucket_cal = fit_cqr_bucket_calibration(
        y_clean[:, :8, :].reshape(-1),
        q_4d[:, :8, :, :].reshape(-1, len(QUANTILE_LEVELS)),
        sigma=np.ones(n_prov * 8 * n_h),
    )

    hs_72h = rng.uniform(0.0, 15.0, size=(n_prov, n_orig))
    frp_72h = hs_72h * 8.0
    v_cal = np.full(n_prov, 4.5, dtype=float)

    y_corrupted = y_clean.copy()
    # Corrupt day >= 10 ground truth; day <= 10 forecasts must NOT see targets on day >= 10!
    y_corrupted[:, 10:, :] = 9999.0
    # Wait: horizon 25..48 from day d=9 matures on day d=11 (not <= day 10),
    # whereas day d=10 target itself starts at origins[10]+25h (strictly after origins[10]!).
    res_clean = simulate_causal_bucket_aci(
        y_clean,
        q_4d,
        hs_72h,
        frp_72h,
        horizons,
        bucket_cal,
        s_hs_cal=3.0,
        s_frp_cal=5.0,
        v_cal_by_prov=v_cal,
        lambda_b=0.20,
        gamma_b=0.03,
        use_volatility=True,
        origins=origins,
    )
    res_future = simulate_causal_bucket_aci(
        y_corrupted,
        q_4d,
        hs_72h,
        frp_72h,
        horizons,
        bucket_cal,
        s_hs_cal=3.0,
        s_frp_cal=5.0,
        v_cal_by_prov=v_cal,
        lambda_b=0.20,
        gamma_b=0.03,
        use_volatility=True,
        origins=origins,
    )

    # Through day index 11 (since y_corrupted[:, 10, :] first matures on day d=10+2=12):
    # days 0..11 must be 100% bit-identical!
    for key in (
        "pm25_p50",
        "ci50_lower",
        "ci50_upper",
        "ci90_lower",
        "ci90_upper",
        "alpha_lo_used",
        "alpha_hi_used",
        "sigma_used",
    ):
        np.testing.assert_array_equal(res_clean[key][:, :12], res_future[key][:, :12])

    # Verify monotonicity and non-negativity across all days on clean run
    assert (res_clean["ci90_lower"] >= 0.0).all()
    assert (res_clean["ci90_lower"] <= res_clean["ci50_lower"] + 1e-12).all()
    assert (res_clean["ci50_lower"] <= res_clean["pm25_p50"] + 1e-12).all()
    assert (res_clean["pm25_p50"] <= res_clean["ci50_upper"] + 1e-12).all()
    assert (res_clean["ci50_upper"] <= res_clean["ci90_upper"] + 1e-12).all()


def test_point_model_json_to_ubj_conversion_idempotent(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((120, len(DIRECT_FEATURES))).astype(np.float32)
    y = rng.normal(5.0, 2.0, size=120).astype(np.float32)

    artifacts_dir = tmp_path / "artifacts"
    src_models = artifacts_dir / "models"
    src_models.mkdir(parents=True)

    for b_name, _, _ in HORIZON_BUCKETS:
        m = XGBRegressor(
            n_estimators=8,
            max_depth=2,
            objective="reg:absoluteerror",
            tree_method="hist",
            random_state=42,
        )
        m.fit(X, y)
        m.save_model(str(src_models / f"xgb_{b_name}.json"))

    # Pass 1: convert from .json -> staged .ubj with parity check < 1e-5
    stage_1 = tmp_path / "stage_1" / "models"
    rep_1 = load_or_convert_point_models_to_ubj(artifacts_dir, stage_1, X[:10])
    assert len(rep_1) == len(HORIZON_BUCKETS)
    for b_name, info in rep_1.items():
        assert info["source"] == "json_converted"
        assert info["max_abs_diff"] < 1e-5
        # Promote staged .ubj and simulate legacy .json removal
        (stage_1 / f"xgb_{b_name}.ubj").replace(src_models / f"xgb_{b_name}.ubj")
        (src_models / f"xgb_{b_name}.json").unlink()

    # Pass 2: idempotent re-run when only .ubj exists
    stage_2 = tmp_path / "stage_2" / "models"
    rep_2 = load_or_convert_point_models_to_ubj(artifacts_dir, stage_2, X[:10])
    assert len(rep_2) == len(HORIZON_BUCKETS)
    for b_name, info in rep_2.items():
        assert info["source"] == "ubj_existing"
        assert (stage_2 / f"xgb_{b_name}.ubj").exists()


def test_safe_init_aci_state_protects_live_updates(tmp_path: Path) -> None:
    aci_path = tmp_path / "aci_state.json"
    cal = {"alpha_target": 0.10, "aci": {"alpha_min": 0.0025, "alpha_max": 0.25}}

    # Fresh write succeeds
    assert safe_init_aci_state(aci_path, cal, provinces=PROVINCES) is True
    payload = json.loads(aci_path.read_text(encoding="utf-8"))
    assert sum(len(v) for v in payload["provinces"].values()) == 40

    # Re-init succeeds when all n_updates == 0
    assert safe_init_aci_state(aci_path, cal, provinces=PROVINCES) is True

    # Simulate live production state (n_updates > 0) -> refusal unless force_reset=True
    live = copy.deepcopy(payload)
    live["provinces"]["Chiang Mai"]["h1_6"]["n_updates"] = 3
    DelayedFeedbackACI(live).save(aci_path)

    with pytest.raises(RuntimeError, match="live ACI states"):
        safe_init_aci_state(aci_path, cal, provinces=PROVINCES, force_reset=False)

    # Explicit force_reset=True resets back to n_updates == 0
    assert safe_init_aci_state(aci_path, cal, provinces=PROVINCES, force_reset=True) is True
    reset_payload = json.loads(aci_path.read_text(encoding="utf-8"))
    assert reset_payload["provinces"]["Chiang Mai"]["h1_6"]["n_updates"] == 0



def test_tune_and_fit_calibration_synthetic() -> None:
    rng = np.random.default_rng(99)
    n_prov = len(PROVINCES)
    n_orig = 60
    origins = pd.date_range("2024-01-01 00:00:00", periods=n_orig, freq="D")
    hs_72h = rng.uniform(0.0, 20.0, size=(n_prov, n_orig))
    frp_72h = hs_72h * 10.0

    cal_arrays: dict[str, dict] = {}
    offsets = np.array([-10.0, -4.0, 0.0, 4.0, 10.0])[None, None, None, :]
    for b_name, h_lo, h_hi in HORIZON_BUCKETS:
        horizons = np.array([h_lo, h_hi], dtype=int)
        n_h = len(horizons)
        y_3d = np.clip(25.0 + rng.normal(0.0, 5.0, size=(n_prov, n_orig, n_h)), 0.5, None)
        q_4d = rearrange_quantiles(y_3d[:, :, :, None] + offsets)
        cal_arrays[b_name] = {
            "provs": list(PROVINCES),
            "origins": origins,
            "horizons": horizons,
            "y_3d": y_3d,
            "q_4d": q_4d,
            "hs_72h": hs_72h,
            "frp_72h": frp_72h,
        }

    cal_payload, diag = tune_and_fit_calibration(
        cal_arrays,
        lambda_grid=(0.0, 0.15),
        gamma_grid=(0.01, 0.03),
        n_folds=4,
        purge_hours=168,
        use_volatility=True,
    )
    assert set(cal_payload["buckets"].keys()) == {b for b, _, _ in HORIZON_BUCKETS}
    assert set(cal_payload["volatility"]["v_cal_by_province_bucket"].keys()) == set(PROVINCES)
    for b_name, _, _ in HORIZON_BUCKETS:
        assert len(cal_payload["buckets"][b_name]["scores_90_hi_grid"]) == 1001
        assert np.isfinite(diag[b_name]["selected"]["winkler_90"])
