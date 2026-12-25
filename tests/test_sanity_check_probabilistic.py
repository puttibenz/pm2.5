"""Fast offline unit tests for Phase 4 probabilistic checks in app/sanity_check.py.

Kept separate from tests/test_geo_and_sanity.py (which imports geopandas) so all Phase 4
probabilistic, history-band, and 40-state ACI validation paths run cleanly locally and in CI.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import sanity_check  # noqa: E402
from app.config import HISTORY_HORIZONS, PROVINCES  # noqa: E402
from app.sanity_check import run_sanity_checks  # noqa: E402
from src.modeling.conformal import DelayedFeedbackACI  # noqa: E402
from src.preprocessing.build_features import DIRECT_FEATURES, get_horizon_bucket  # noqa: E402


def _create_valid_v3_sanity_bundle(
    base_dir: Path,
    *,
    with_prob_pred: bool = True,
    with_prob_hist: bool = True,
    with_aci: bool = True,
) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    pred_path = base_dir / "predictions_7d.csv"
    shap_path = base_dir / "shap_latest.csv"
    history_path = base_dir / "predictions_history.csv"
    dashboard_path = base_dir / "dashboard_data.csv"
    aci_path = base_dir / "aci_state.json"

    origin_dt = pd.Timestamp("2026-03-15 12:00:00")
    fore_times = pd.date_range(origin_dt + pd.Timedelta(hours=1), periods=168, freq="h")
    act_times = pd.date_range(origin_dt - pd.Timedelta(hours=23), periods=24, freq="h")

    pred_rows = []
    dash_rows = []
    for p_idx, prov in enumerate(PROVINCES):
        for h_i, dt in enumerate(act_times):
            act_rec: dict = {
                "Datetime": dt,
                "Province": prov,
                "PM25": 25.0 + p_idx + 0.2 * h_i,
                "predicted": 25.0 + p_idx + 0.2 * h_i,
                "is_predicted": False,
            }
            if with_prob_pred:
                act_rec.update(
                    {
                        "pm25_p50": np.nan,
                        "ci50_lower": np.nan,
                        "ci50_upper": np.nan,
                        "ci90_lower": np.nan,
                        "ci90_upper": np.nan,
                        "prob_gt_37_5": np.nan,
                        "prob_gt_75_0": np.nan,
                    }
                )
            dash_rows.append(act_rec)
        for f_i, dt in enumerate(fore_times):
            p50 = 20.0 + p_idx * 1.5 + 3.0 * np.sin(f_i / 6.0)
            rec: dict = {
                "Province": prov,
                "Datetime": dt,
                "Predicted_PM25": p50,
            }
            dash_rec: dict = {
                "Datetime": dt,
                "Province": prov,
                "PM25": np.nan,
                "predicted": p50,
                "is_predicted": True,
            }
            if with_prob_pred:
                prob_fields = {
                    "pm25_p50": p50,
                    "ci50_lower": max(0.0, p50 - 4.0),
                    "ci50_upper": p50 + 5.0,
                    "ci90_lower": max(0.0, p50 - 9.0),
                    "ci90_upper": p50 + 12.0,
                    "prob_gt_37_5": 0.25,
                    "prob_gt_75_0": 0.05,
                }
                rec.update(prob_fields)
                dash_rec.update(prob_fields)
            pred_rows.append(rec)
            dash_rows.append(dash_rec)

    pd.DataFrame(pred_rows).to_csv(pred_path, index=False)
    pd.DataFrame(dash_rows).to_csv(dashboard_path, index=False)

    shap_rows = []
    for p_idx, prov in enumerate(PROVINCES):
        base_val = 20.0 + p_idx * 1.2
        shap_vals = [0.05 if f_idx == 0 else 0.01 for f_idx in range(len(DIRECT_FEATURES))]
        pred_pm25 = base_val + float(sum(shap_vals))
        for f_idx, feat in enumerate(DIRECT_FEATURES):
            f_val = (
                24.0 + p_idx
                if (feat == "diurnal_baseline_pm25" or feat.startswith("origin_pm25"))
                else float(f_idx)
            )
            shap_rows.append(
                {
                    "Province": prov,
                    "target_datetime": origin_dt + pd.Timedelta(hours=6),
                    "feature_name": feat,
                    "shap_value": shap_vals[f_idx],
                    "feature_value": f_val,
                    "base_value": base_val,
                    "predicted_pm25": pred_pm25,
                }
            )
    pd.DataFrame(shap_rows).to_csv(shap_path, index=False)

    hist_rows = []
    for p_idx, prov in enumerate(PROVINCES):
        for h_idx, h in enumerate(HISTORY_HORIZONS):
            p50 = 22.0 + p_idx + h_idx * 1.2
            h_rec: dict = {
                "origin_datetime": origin_dt,
                "target_datetime": origin_dt + pd.Timedelta(hours=h),
                "Province": prov,
                "horizon_h": h,
                "predicted_pm25": p50,
                "openmeteo_aq_pred": 21.0 + h_idx if h <= 72 else np.nan,
                "persistence_pred": 28.0 + p_idx,
            }
            if with_prob_hist:
                h_rec.update(
                    {
                        "horizon_bucket": get_horizon_bucket(int(h)),
                        "pm25_p50": p50,
                        "ci50_lower": max(0.0, p50 - 3.0),
                        "ci50_upper": p50 + 4.0,
                        "ci90_lower": max(0.0, p50 - 8.0),
                        "ci90_upper": p50 + 11.0,
                        "alpha_lo_used": 0.05,
                        "alpha_hi_used": 0.05,
                        "sigma_used": 1.15,
                    }
                )
            hist_rows.append(h_rec)
    pd.DataFrame(hist_rows).to_csv(history_path, index=False)

    if with_aci:
        DelayedFeedbackACI.from_calibration(None).save(aci_path)

    return {
        "pred_path": pred_path,
        "shap_path": shap_path,
        "history_path": history_path,
        "dashboard_path": dashboard_path,
        "aci_state_path": aci_path,
    }


def _run_cli(paths: dict[str, Path], include_aci: bool = True) -> int:
    argv = [
        "--pred-path",
        str(paths["pred_path"]),
        "--shap-path",
        str(paths["shap_path"]),
        "--history-path",
        str(paths["history_path"]),
        "--dashboard-path",
        str(paths["dashboard_path"]),
    ]
    if include_aci:
        argv.extend(["--aci-state-path", str(paths["aci_state_path"])])
    return sanity_check.main(argv)


def test_sanity_check_v3_probabilistic_and_aci_passes(tmp_path: Path) -> None:
    paths = _create_valid_v3_sanity_bundle(tmp_path / "v3_valid")
    assert run_sanity_checks(**paths) is True
    assert _run_cli(paths, include_aci=True) == 0


def test_sanity_check_legacy_files_without_prob_or_aci_passes(tmp_path: Path) -> None:
    paths = _create_valid_v3_sanity_bundle(
        tmp_path / "legacy_valid",
        with_prob_pred=False,
        with_prob_hist=False,
        with_aci=False,
    )
    assert run_sanity_checks(
        pred_path=paths["pred_path"],
        shap_path=paths["shap_path"],
        history_path=paths["history_path"],
        dashboard_path=paths["dashboard_path"],
    ) is True
    assert _run_cli(paths, include_aci=False) == 0


def test_sanity_check_fails_on_incomplete_or_negative_predictions_7d(tmp_path: Path) -> None:
    # 1. Partial probabilistic schema (missing one required column)
    p_incomplete = _create_valid_v3_sanity_bundle(tmp_path / "missing_col")
    df_inc = pd.read_csv(p_incomplete["pred_path"]).drop(columns=["prob_gt_75_0"])
    df_inc.to_csv(p_incomplete["pred_path"], index=False)
    assert run_sanity_checks(**p_incomplete) is False

    # 2. NaN in ci90_upper
    p_nan = _create_valid_v3_sanity_bundle(tmp_path / "nan_upper")
    df_nan = pd.read_csv(p_nan["pred_path"])
    df_nan.loc[0, "ci90_upper"] = np.nan
    df_nan.to_csv(p_nan["pred_path"], index=False)
    assert run_sanity_checks(**p_nan) is False

    # 3. Negative ci90_lower
    p_neg = _create_valid_v3_sanity_bundle(tmp_path / "neg_lower")
    df_neg = pd.read_csv(p_neg["pred_path"])
    df_neg.loc[0, "ci90_lower"] = -0.2
    df_neg.to_csv(p_neg["pred_path"], index=False)
    assert run_sanity_checks(**p_neg) is False


def test_sanity_check_fails_on_crossed_bands_or_invalid_probs_7d(tmp_path: Path) -> None:
    # 1. Crossed quantile band (ci50_upper > ci90_upper)
    p_cross = _create_valid_v3_sanity_bundle(tmp_path / "crossed")
    df_cr = pd.read_csv(p_cross["pred_path"])
    df_cr.loc[0, "ci50_upper"] = float(df_cr.loc[0, "ci90_upper"]) + 2.0
    df_cr.to_csv(p_cross["pred_path"], index=False)
    assert run_sanity_checks(**p_cross) is False

    # 2. Impossible probability ordering (prob_gt_75_0 > prob_gt_37_5)
    p_prob = _create_valid_v3_sanity_bundle(tmp_path / "prob_order")
    df_pr = pd.read_csv(p_prob["pred_path"])
    df_pr.loc[0, "prob_gt_75_0"] = 0.80
    df_pr.loc[0, "prob_gt_37_5"] = 0.20
    df_pr.to_csv(p_prob["pred_path"], index=False)
    assert run_sanity_checks(**p_prob) is False

    # 3. Probability out of [0, 1]
    p_oob = _create_valid_v3_sanity_bundle(tmp_path / "prob_oob")
    df_oob = pd.read_csv(p_oob["pred_path"])
    df_oob.loc[0, "prob_gt_37_5"] = 1.05
    df_oob.to_csv(p_oob["pred_path"], index=False)
    assert run_sanity_checks(**p_oob) is False


def test_sanity_check_fails_on_invalid_probabilistic_history(tmp_path: Path) -> None:
    # 1. Non-positive sigma_used
    p_sig = _create_valid_v3_sanity_bundle(tmp_path / "bad_sigma")
    df_sig = pd.read_csv(p_sig["history_path"])
    df_sig.loc[0, "sigma_used"] = 0.0
    df_sig.to_csv(p_sig["history_path"], index=False)
    assert run_sanity_checks(**p_sig) is False

    # 2. Invalid alpha_hi_used >= 0.5
    p_alpha = _create_valid_v3_sanity_bundle(tmp_path / "bad_alpha")
    df_alp = pd.read_csv(p_alpha["history_path"])
    df_alp.loc[0, "alpha_hi_used"] = 0.60
    df_alp.to_csv(p_alpha["history_path"], index=False)
    assert run_sanity_checks(**p_alpha) is False

    # 3. Crossed bands on latest origin
    p_hist_cross = _create_valid_v3_sanity_bundle(tmp_path / "hist_cross")
    df_hc = pd.read_csv(p_hist_cross["history_path"])
    df_hc.loc[0, "ci90_lower"] = float(df_hc.loc[0, "pm25_p50"]) + 5.0
    df_hc.to_csv(p_hist_cross["history_path"], index=False)
    assert run_sanity_checks(**p_hist_cross) is False


def test_sanity_check_fails_on_corrupted_aci_state(tmp_path: Path) -> None:
    # 1. Missing province
    p_prov = _create_valid_v3_sanity_bundle(tmp_path / "aci_missing_prov")
    state_p = json.loads(p_prov["aci_state_path"].read_text(encoding="utf-8"))
    state_p["provinces"].pop("Chiang Mai")
    p_prov["aci_state_path"].write_text(json.dumps(state_p), encoding="utf-8")
    assert run_sanity_checks(**p_prov) is False

    # 2. alpha_lo out of bounds (> alpha_max)
    p_alpha = _create_valid_v3_sanity_bundle(tmp_path / "aci_bad_alpha")
    state_a = json.loads(p_alpha["aci_state_path"].read_text(encoding="utf-8"))
    state_a["provinces"]["Chiang Mai"]["h1_6"]["alpha_lo"] = 0.49
    p_alpha["aci_state_path"].write_text(json.dumps(state_a), encoding="utf-8")
    assert run_sanity_checks(**p_alpha) is False

    # 3. Non-positive EMA residual
    p_ema = _create_valid_v3_sanity_bundle(tmp_path / "aci_bad_ema")
    state_e = json.loads(p_ema["aci_state_path"].read_text(encoding="utf-8"))
    state_e["provinces"]["Chiang Mai"]["h1_6"]["rolling_abs_residual_ema"] = 0.0
    p_ema["aci_state_path"].write_text(json.dumps(state_e), encoding="utf-8")
    assert run_sanity_checks(**p_ema) is False

    # 4. Missing file when explicitly passed via aci_state_path
    p_missing = _create_valid_v3_sanity_bundle(tmp_path / "aci_missing_file", with_aci=False)
    assert run_sanity_checks(**p_missing) is False


def test_daily_fetch_workflow_enforces_causal_order() -> None:
    """Lock causal & commit-before-notify workflow order in daily_fetch.yml."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "daily_fetch.yml"
    assert wf_path.exists()
    content = wf_path.read_text(encoding="utf-8")

    assert "fetch_forecast.py" not in content, "Retired fetch_forecast.py must not be in daily_fetch.yml"
    assert "requirements-pipeline.txt" in content, "daily_fetch.yml must install lean requirements-pipeline.txt"
    assert "concurrency:" in content, "daily_fetch.yml must define a concurrency group"
    assert "git pull --rebase --autostash" in content, "daily_fetch.yml must rebase before push"
    assert "continue-on-error: true" in content, "notify step must not abort after commit/push"
    assert "17 10 * * *" in content, "daily_fetch.yml cron must run at 17:17 ICT (10:17 UTC)"
    assert "force_notify" in content, "daily_fetch.yml must expose workflow_dispatch force_notify input"
    assert "predictions/.notify_state.json" in content, "daily_fetch.yml must cache notify dedup state"
    assert "actions/checkout@v7" in content, "daily_fetch.yml must use Node 24 actions/checkout@v7"
    assert "actions/setup-python@v7" in content, "daily_fetch.yml must use Node 24 actions/setup-python@v7"
    assert "if: failure()" in content, "daily_fetch.yml must define an if: failure() admin alert step"

    ordered_commands = [
        "python app/fetch_daily.py",
        "python app/evaluate_daily.py",
        "python app/predict.py",
        "python app/sanity_check.py --check-freshness --require-probabilistic",
        "git add data/processed/ predictions/",
        "git push",
        "actions/cache/restore@v6",
        "python app/notify.py --daily-summary",
        "actions/cache/save@v6",
        "python app/notify.py --failure-alert --channel telegram",
    ]
    positions = [content.find(cmd) for cmd in ordered_commands]
    for cmd, pos in zip(ordered_commands, positions):
        assert pos != -1, f"Missing workflow command {cmd!r} in daily_fetch.yml"
    assert positions == sorted(positions), (
        f"Workflow causal order violated: {list(zip(ordered_commands, positions))}"
    )


def test_sanity_check_freshness_gate_pass_and_fail(tmp_path: Path) -> None:
    paths = _create_valid_v3_sanity_bundle(tmp_path / "freshness_bundle")
    # Origin & latest actual are at 2026-03-15 12:00:00
    fresh_now = pd.Timestamp("2026-03-15 18:00:00")
    stale_now = pd.Timestamp("2026-03-18 06:00:00")

    assert (
        run_sanity_checks(
            **paths,
            check_freshness=True,
            max_age_hours=36.0,
            now_th=fresh_now,
        )
        is True
    )
    assert (
        run_sanity_checks(
            **paths,
            check_freshness=True,
            max_age_hours=36.0,
            now_th=stale_now,
        )
        is False
    )


def test_sanity_check_require_probabilistic_dashboard_metrics_and_corrupt_aci(
    tmp_path: Path,
) -> None:
    # 1. Legacy bundle without probabilistic columns fails when require_probabilistic=True
    p_leg = _create_valid_v3_sanity_bundle(
        tmp_path / "req_prob_legacy",
        with_prob_pred=False,
        with_prob_hist=False,
        with_aci=False,
    )
    assert (
        run_sanity_checks(
            pred_path=p_leg["pred_path"],
            shap_path=p_leg["shap_path"],
            history_path=p_leg["history_path"],
            dashboard_path=p_leg["dashboard_path"],
            require_probabilistic=True,
        )
        is False
    )

    # 2. Corrupt JSON in aci_state.json fails cleanly (no unhandled JSONDecodeError)
    p_corrupt = _create_valid_v3_sanity_bundle(tmp_path / "corrupt_aci")
    p_corrupt["aci_state_path"].write_text("{not valid json", encoding="utf-8")
    assert run_sanity_checks(**p_corrupt) is False

    # 3. dashboard_data.csv with non-null pm25_p50 on actual row fails
    p_dash_act = _create_valid_v3_sanity_bundle(tmp_path / "dash_act_leak")
    df_da = pd.read_csv(p_dash_act["dashboard_path"])
    act_idx = df_da.index[df_da["is_predicted"] == False][0]
    df_da.loc[act_idx, "pm25_p50"] = 25.0
    df_da.to_csv(p_dash_act["dashboard_path"], index=False)
    assert run_sanity_checks(**p_dash_act) is False

    # 4. dashboard_data.csv with crossed forecast band fails
    p_dash_cross = _create_valid_v3_sanity_bundle(tmp_path / "dash_fore_cross")
    df_dc = pd.read_csv(p_dash_cross["dashboard_path"])
    fore_idx = df_dc.index[df_dc["is_predicted"] == True][0]
    df_dc.loc[fore_idx, "ci50_upper"] = float(df_dc.loc[fore_idx, "ci90_upper"]) + 3.0
    df_dc.to_csv(p_dash_cross["dashboard_path"], index=False)
    assert run_sanity_checks(**p_dash_cross) is False

    # 5. model_metrics.csv valid vs invalid PICP (> 1.0)
    p_met = _create_valid_v3_sanity_bundle(tmp_path / "metrics_check")
    metrics_path = tmp_path / "metrics_check" / "model_metrics.csv"
    pd.DataFrame(
        [
            {
                "date": "2026-03-15",
                "horizon_h": 24,
                "n_samples": 8,
                "mae_xgb": 3.5,
                "rmse_xgb": 4.8,
                "bias_xgb": -0.2,
                "picp_90": 0.90,
                "picp_50": 0.50,
                "mpiw_90": 18.0,
                "winkler_90": 24.0,
            }
        ]
    ).to_csv(metrics_path, index=False)
    assert run_sanity_checks(**p_met, metrics_path=metrics_path) is True

    bad_met = pd.read_csv(metrics_path)
    bad_met.loc[0, "picp_90"] = 1.25
    bad_met.to_csv(metrics_path, index=False)
    assert run_sanity_checks(**p_met, metrics_path=metrics_path) is False


def test_sanity_check_firms_status_soft_warn_and_strict_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _create_valid_v3_sanity_bundle(tmp_path / "firms_status_bundle")
    status_path = tmp_path / "firms_status_bundle" / "firms_status.json"

    # 1. ok and fallback_ok pass both normal & strict modes
    for good_status, src in (("ok", "VIIRS_NOAA20_NRT"), ("fallback_ok", "VIIRS_NOAA21_NRT")):
        status_path.write_text(
            json.dumps({"schema_version": 1, "status": good_status, "source": src, "rows": 42}),
            encoding="utf-8",
        )
        assert run_sanity_checks(**paths, firms_status_path=status_path) is True
        assert run_sanity_checks(**paths, firms_status_path=status_path, strict_firms=True) is True

    # 2. error passes with soft warning when strict_firms=False, fails when strict_firms=True
    status_path.write_text(
        json.dumps({"schema_version": 1, "status": "error", "source": None, "rows": 0, "error": "timeout"}),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert run_sanity_checks(**paths, firms_status_path=status_path, strict_firms=False) is True
    assert "[WARN] firms_status: error" in capsys.readouterr().out
    assert run_sanity_checks(**paths, firms_status_path=status_path, strict_firms=True) is False

    # 3. Corrupt JSON always fails regardless of strict_firms
    status_path.write_text("{bad json", encoding="utf-8")
    assert run_sanity_checks(**paths, firms_status_path=status_path, strict_firms=False) is False
    assert run_sanity_checks(**paths, firms_status_path=status_path, strict_firms=True) is False


def test_sanity_check_thai_obs_status_soft_warn_and_strict_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _create_valid_v3_sanity_bundle(tmp_path / "thai_status_bundle")
    status_path = tmp_path / "thai_status_bundle" / "thai_obs_status.json"

    # 1. ok and partial pass both normal and strict modes
    for good_status in ("ok", "partial"):
        status_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": good_status,
                    "air4thai": {"status": "ok", "stations_fresh": 21},
                    "gistda": {"status": "ok" if good_status == "ok" else "error", "provinces_matched": 8},
                }
            ),
            encoding="utf-8",
        )
        assert run_sanity_checks(**paths, thai_obs_status_path=status_path) is True
        assert (
            run_sanity_checks(**paths, thai_obs_status_path=status_path, strict_thai_obs=True)
            is True
        )

    # 2. error passes with soft warning when strict_thai_obs=False, fails when strict_thai_obs=True
    status_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "error",
                "air4thai": {"status": "error", "error": "timeout"},
                "gistda": {"status": "error", "error": "http 503"},
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        run_sanity_checks(**paths, thai_obs_status_path=status_path, strict_thai_obs=False) is True
    )
    assert "[WARN] thai_obs_status: error" in capsys.readouterr().out
    assert (
        run_sanity_checks(**paths, thai_obs_status_path=status_path, strict_thai_obs=True) is False
    )

    # 3. Corrupt JSON always fails regardless of strict_thai_obs
    status_path.write_text("{corrupt", encoding="utf-8")
    assert (
        run_sanity_checks(**paths, thai_obs_status_path=status_path, strict_thai_obs=False)
        is False
    )
    assert (
        run_sanity_checks(**paths, thai_obs_status_path=status_path, strict_thai_obs=True) is False
    )


