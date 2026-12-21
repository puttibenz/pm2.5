"""Offline unit tests for Phase 2 direct_residual bundle loading, feature parity, and predict.py pipeline."""

from __future__ import annotations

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

from app.config import (  # noqa: E402
    HISTORY_HORIZONS,
    IS_HAZE_MONTHS,
    MODEL_HAZE_MONTHS,
    PROVINCE_LABELS,
    PROVINCE_MEAN_MAP,
    PROVINCES,
)
from app.evaluate_daily import evaluate_predictions  # noqa: E402
from app.predict import (  # noqa: E402
    HISTORY_COLUMNS,
    LEGACY_HISTORY_COLUMNS,
    SHAP_COLUMNS,
    compute_shap_values,
    load_artifacts,
    load_data,
    run_direct_predict,
    run_predict,
    run_recursive_predict,
    save_prediction_history,
    save_predictions,
)
from app.sanity_check import run_sanity_checks  # noqa: E402
from src.modeling.conformal import (  # noqa: E402
    PROBABILISTIC_PRED_COLS,
    DelayedFeedbackACI,
)
from src.preprocessing.build_features import (  # noqa: E402
    ALL_FEATURES,
    DIRECT_FEATURES,
    HORIZON_BUCKETS,
    build_direct_horizon_features,
    build_direct_matrix_from_arrays,
    build_features_batch,
    build_features_single_row,
    get_horizon_bucket,
    load_feature_list,
    load_model_bundle,
    prepare_direct_feature_arrays,
)


def _make_weather_rows(
    provinces: list[str],
    dates: pd.DatetimeIndex,
    include_pm25: bool,
    pm25_cutoff: pd.Timestamp | None = None,
    aq_cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    rows: list[dict] = []
    for p_idx, prov in enumerate(provinces):
        for j, dt in enumerate(dates):
            diurnal = np.sin(2 * np.pi * (dt.hour - 6) / 24.0)
            row: dict = {
                "Datetime": dt,
                "Province": prov,
                "temperature_2m": 26.0 + 6.0 * diurnal + 0.3 * p_idx,
                "relative_humidity_2m": 58.0 - 15.0 * diurnal,
                "precipitation": 0.2 if (j % 29 == 0) else 0.0,
                "surface_pressure": 1011.0 + 1.5 * np.cos(j / 12.0),
                "wind_speed_10m": 4.5 + 1.8 * np.sin(j / 7.0),
                "wind_direction_10m": float((j * 25 + p_idx * 15) % 360),
            }
            if include_pm25:
                if aq_cutoff is not None and dt > aq_cutoff:
                    continue
                if pm25_cutoff is not None and dt >= pm25_cutoff:
                    # Open-Meteo AQ forecast in raw CSV before load_data clears future PM25
                    row["PM25"] = 28.0 + 8.0 * np.cos(j / 6.0) + p_idx
                else:
                    row["PM25"] = 34.0 + 11.0 * np.sin(j / 5.0) + p_idx * 1.2
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def synthetic_pipeline_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Build synthetic raw/processed inputs in tmp_path and run the Phase 2 predict pipeline once."""
    root = tmp_path_factory.mktemp("predict_pipeline")
    data_dir = root / "data"
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    # Origin actuals up to 2026-03-15 11:00; forecast starts at now_th = 12:00 (horizon 1..168)
    now_th = pd.Timestamp("2026-03-15 12:00:00")
    origin_dt = now_th - pd.Timedelta(hours=1)
    hist_start = now_th - pd.Timedelta(days=9)
    aq_end = origin_dt + pd.Timedelta(hours=72)
    fore_end = origin_dt + pd.Timedelta(hours=168)

    hist_dates = pd.date_range(hist_start, aq_end, freq="h")
    fore_dates = pd.date_range(now_th, fore_end, freq="h")

    hist_df = _make_weather_rows(
        PROVINCES,
        hist_dates,
        include_pm25=True,
        pm25_cutoff=now_th,
        aq_cutoff=aq_end,
    )
    fore_df = _make_weather_rows(PROVINCES, fore_dates, include_pm25=False)

    hist_df.to_csv(raw_dir / "openmeteo_all_provinces.csv", index=False)
    fore_df.to_csv(raw_dir / "openmeteo_forecast_7d.csv", index=False)

    fire_days = pd.date_range(hist_start.normalize(), now_th.normalize(), freq="D")
    firms_rows = []
    for d_idx, d in enumerate(fire_days):
        for p_idx, prov in enumerate(PROVINCES):
            cnt = float(2 + (d_idx + p_idx) % 4)
            firms_rows.append(
                {
                    "date": d,
                    "Province": prov,
                    "hotspot_count": cnt,
                    "frp_sum": cnt * 12.5,
                    "frp_mean": 12.5,
                }
            )
    pd.DataFrame(firms_rows).to_csv(proc_dir / "firms_daily_by_province.csv", index=False)

    bundle, feature_list = load_artifacts()
    df_loaded = load_data(data_dir=data_dir, now_th=now_th)
    results, df_final = run_predict(df_loaded, bundle, feature_list)

    return {
        "root": root,
        "now_th": now_th,
        "origin_dt": origin_dt,
        "bundle": bundle,
        "feature_list": feature_list,
        "df_loaded": df_loaded,
        "results": results,
        "df_final": df_final,
    }


def test_load_model_bundle_and_artifact_size_gate() -> None:
    artifacts_dir = REPO_ROOT / "artifacts"
    manifest_path = artifacts_dir / "model_manifest.json"
    feature_path = artifacts_dir / "feature_list.json"
    assert manifest_path.exists()
    assert feature_path.exists()

    # Promotion gate: total serialized artifacts/ footprint must stay <= 15 MiB
    total_bytes = sum(p.stat().st_size for p in artifacts_dir.rglob("*") if p.is_file())
    assert total_bytes <= 15 * 1024 * 1024

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["model_type"] == "direct_residual"
    assert manifest["artifact_size_bytes"] == total_bytes

    bundle = load_model_bundle()
    art_bundle, art_features = load_artifacts()
    feature_list = load_feature_list()

    assert len(feature_list) == 59
    assert feature_list == DIRECT_FEATURES
    assert art_features == DIRECT_FEATURES
    assert bundle["model_type"] == "direct_residual"
    assert art_bundle["model_type"] == "direct_residual"
    assert bundle["horizon_buckets"] == HORIZON_BUCKETS

    expected_buckets = {name for name, _, _ in HORIZON_BUCKETS}
    assert set(bundle["models"].keys()) == expected_buckets
    for b_name, model in bundle["models"].items():
        assert model.n_features_in_ == 59, f"Unexpected n_features_in_ for {b_name}"

    # Phase 2 probabilistic bundle: multi-quantile .ubj models + conformal calibration
    assert bundle["quantiles"] == [0.05, 0.25, 0.5, 0.75, 0.95]
    assert set(bundle["quantile_models"].keys()) == expected_buckets
    X_probe = np.zeros((2, 59), dtype=np.float32)
    for b_name, q_model in bundle["quantile_models"].items():
        assert q_model.n_features_in_ == 59, f"Unexpected quantile n_features_in_ for {b_name}"
        q_out = np.asarray(q_model.predict(X_probe))
        assert q_out.shape == (2, 5), f"Unexpected quantile prediction shape for {b_name}"

    cal = bundle["calibration"]
    assert isinstance(cal, dict)
    assert set(["buckets", "volatility", "aci"]).issubset(cal.keys())
    assert set(cal["buckets"].keys()) == expected_buckets
    for b_name in expected_buckets:
        b_cal = cal["buckets"][b_name]
        assert len(b_cal["scores_90_hi_grid"]) == 1001
        assert len(b_cal["scores_90_lo_grid"]) == 1001
        assert b_cal["n_cal"] > 0

    # Backward-compatible explicit single-model override via load_artifacts(model_path=...)
    single_model, single_feats = load_artifacts(
        model_path=artifacts_dir / "models" / "xgb_h1_6.ubj",
        feature_path=feature_path,
    )
    assert isinstance(single_model, XGBRegressor)
    assert single_feats == DIRECT_FEATURES


def test_load_model_bundle_v2_manifest_backward_compatible(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    X = rng.standard_normal((24, 59)).astype(np.float32)
    y = rng.normal(0.0, 1.0, size=24).astype(np.float32)
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)

    tiny = XGBRegressor(n_estimators=4, max_depth=2, objective="reg:absoluteerror")
    tiny.fit(X, y)
    tiny.save_model(str(models_dir / "xgb_h1_6.ubj"))
    (tmp_path / "feature_list.json").write_text(json.dumps(DIRECT_FEATURES), encoding="utf-8")
    (tmp_path / "model_manifest.json").write_text(
        json.dumps(
            {
                "model_type": "direct_residual",
                "feature_list_path": "feature_list.json",
                "horizon_buckets": [{"name": "h1_6", "min_h": 1, "max_h": 6}],
                "models": {"h1_6": "models/xgb_h1_6.ubj"},
            }
        ),
        encoding="utf-8",
    )

    bundle = load_model_bundle(tmp_path)
    assert bundle["model_type"] == "direct_residual"
    assert bundle["quantiles"] == []
    assert bundle["quantile_models"] == {}
    assert bundle["calibration"] is None


def test_build_features_single_row_parity_with_batch() -> None:
    assert MODEL_HAZE_MONTHS == [3, 4]
    assert 2 in IS_HAZE_MONTHS and 2 not in MODEL_HAZE_MONTHS

    # Span Feb 25 -> Mar 6 so both non-MODEL_HAZE month (2) and MODEL_HAZE month (3) appear
    dates = pd.date_range("2026-02-25 00:00:00", periods=220, freq="h")
    df_synth = _make_weather_rows(["Chiang Mai", "Chiang Rai"], dates, include_pm25=True)
    df_synth["hotspot_count"] = np.arange(len(df_synth), dtype=float) % 5.0
    df_synth["frp_sum"] = df_synth["hotspot_count"] * 9.5
    df_synth["frp_mean"] = np.where(df_synth["hotspot_count"] > 0, 9.5, 0.0)

    feature_list = list(ALL_FEATURES)

    # Compare batch (with split history/target) against single_row across multiple provinces & timestamps
    split_idx = 180
    cutoff_dt = dates[split_idx]
    history_df = df_synth[df_synth["Datetime"] < cutoff_dt].copy()
    target_df = df_synth[df_synth["Datetime"] >= cutoff_dt].copy()

    batch_out = build_features_batch(
        target_df,
        history_df=history_df,
        province_mean_map=PROVINCE_MEAN_MAP,
        province_labels=PROVINCE_LABELS,
    )

    for prov in ["Chiang Mai", "Chiang Rai"]:
        df_prov = (
            df_synth[df_synth["Province"] == prov]
            .sort_values("Datetime")
            .reset_index(drop=True)
        )
        batch_prov = (
            batch_out[batch_out["Province"] == prov]
            .sort_values("Datetime")
            .reset_index(drop=True)
        )

        # Edge cases with little/no history must stay finite without crashing
        for edge_idx in (0, 1, 2):
            X_edge = build_features_single_row(df_prov, edge_idx, feature_list)
            assert list(X_edge.columns) == feature_list
            assert X_edge.shape == (1, 69)
            assert np.isfinite(X_edge.to_numpy(dtype=float)).all()
            if edge_idx <= 1:
                assert X_edge.iloc[0]["pm25_roll_std_3h"] == pytest.approx(0.0)

        # Check all 40 target rows (covering Feb 28 & Mar 1..6) for exact numerical parity
        for j in range(len(batch_prov)):
            idx = split_idx + j
            X_single = build_features_single_row(df_prov, idx, feature_list)
            X_batch_row = batch_prov.iloc[[j]][feature_list].astype(float)

            assert np.allclose(
                X_single.to_numpy(dtype=float),
                X_batch_row.to_numpy(dtype=float),
                rtol=1e-7,
                atol=1e-9,
            ), f"Parity mismatch for {prov} at idx={idx}"

            dt = pd.Timestamp(df_prov.at[idx, "Datetime"])
            expected_haze = 1.0 if dt.month in MODEL_HAZE_MONTHS else 0.0
            assert X_single.iloc[0]["is_haze_season"] == expected_haze
            assert X_single.iloc[0]["day_sin"] == pytest.approx(
                np.sin(2 * np.pi * dt.day / 365), abs=1e-12
            )
            assert X_single.iloc[0]["day_cos"] == pytest.approx(
                np.cos(2 * np.pi * dt.day / 365), abs=1e-12
            )

            # Verify ddof=1 explicitly on pm25_roll_std_3h (distinct from ddof=0)
            prev3 = df_prov["PM25"].iloc[idx - 3 : idx].to_numpy(dtype=float)
            assert X_single.iloc[0]["pm25_roll_std_3h"] == pytest.approx(
                float(np.std(prev3, ddof=1)), rel=1e-9, abs=1e-9
            )
            assert not np.isclose(
                X_single.iloc[0]["pm25_roll_std_3h"],
                float(np.std(prev3, ddof=0)),
                atol=1e-6,
            )


def test_direct_horizon_features_parity_and_leakage_safety() -> None:
    dates = pd.date_range("2026-02-20 00:00:00", periods=400, freq="h")
    provs = ["Chiang Mai", "Chiang Rai"]
    df_synth = _make_weather_rows(provs, dates, include_pm25=True)
    df_synth["hotspot_count"] = np.arange(len(df_synth), dtype=float) % 6.0
    df_synth["frp_sum"] = df_synth["hotspot_count"] * 10.0
    df_synth["frp_mean"] = np.where(df_synth["hotspot_count"] > 0, 10.0, 0.0)

    origin_idx = 200
    origin_dt = dates[origin_idx]
    t0_date = origin_dt.normalize()
    horizons = np.arange(1, 169, dtype=int)

    prep = prepare_direct_feature_arrays(df_synth, provinces=provs)
    X_vec, _, _, db_vec = build_direct_matrix_from_arrays(
        prep,
        np.array([origin_idx], dtype=int),
        horizons,
        feature_list=DIRECT_FEATURES,
        use_proxy_for_future_day=True,
        dtype=float,
    )

    for p_i, prov in enumerate(sorted(provs)):
        df_p = df_synth[df_synth["Province"] == prov].sort_values("Datetime").reset_index(drop=True)
        df_p["date"] = df_p["Datetime"].dt.normalize()
        recent_mask = (df_p["date"] >= t0_date - pd.Timedelta(days=3)) & (df_p["date"] <= t0_date)
        proxy_vals = df_p.loc[recent_mask, ["hotspot_count", "frp_sum", "frp_mean"]].mean()

        df_sim = df_p.copy()
        fut_day = df_sim["date"] > t0_date
        for col in ["hotspot_count", "frp_sum", "frp_mean"]:
            df_sim.loc[fut_day, col] = float(proxy_vals[col])

        X_single = build_direct_horizon_features(
            df_sim,
            origin_idx,
            horizons=horizons,
            feature_list=DIRECT_FEATURES,
        )
        sl = slice(p_i * len(horizons), (p_i + 1) * len(horizons))
        assert np.allclose(X_vec[sl], X_single.to_numpy(dtype=float), rtol=1e-7, atol=1e-7)
        assert np.allclose(db_vec[sl], X_single["diurnal_baseline_pm25"].to_numpy(dtype=float))

        # Strict zero future-PM25 leakage: overwriting future PM25 must produce identical features
        df_poison = df_sim.copy()
        df_poison.loc[df_poison["Datetime"] > origin_dt, "PM25"] = 9999.0
        X_poison = build_direct_horizon_features(
            df_poison,
            origin_idx,
            horizons=horizons,
            feature_list=DIRECT_FEATURES,
        )
        assert np.array_equal(X_single.to_numpy(dtype=float), X_poison.to_numpy(dtype=float))


def test_direct_predict_produces_finite_positive_values_and_parity(
    synthetic_pipeline_bundle: dict,
) -> None:
    bundle = synthetic_pipeline_bundle["bundle"]
    feature_list = synthetic_pipeline_bundle["feature_list"]
    df_loaded = synthetic_pipeline_bundle["df_loaded"]
    results = synthetic_pipeline_bundle["results"]
    df_final = synthetic_pipeline_bundle["df_final"]

    assert list(results.columns) == ["Province", "Datetime", "Predicted_PM25", *PROBABILISTIC_PRED_COLS]
    assert set(results["Province"].unique()) == set(PROVINCES)
    assert len(results) == 8 * 168

    preds = results["Predicted_PM25"].to_numpy(dtype=float)
    assert np.isfinite(preds).all()
    assert (preds > 0.0).all()
    assert results["Predicted_PM25"].nunique() > 10

    # Probabilistic bands: finite, non-negative, strictly monotonic, and valid exceedance probs
    for col in PROBABILISTIC_PRED_COLS:
        col_vals = results[col].to_numpy(dtype=float)
        assert np.isfinite(col_vals).all(), f"Non-finite values in {col}"

    assert (results["ci90_lower"] >= 0.0).all()
    assert (results["ci90_lower"] <= results["ci50_lower"] + 1e-9).all()
    assert (results["ci50_lower"] <= results["pm25_p50"] + 1e-9).all()
    assert (results["pm25_p50"] <= results["ci50_upper"] + 1e-9).all()
    assert (results["ci50_upper"] <= results["ci90_upper"] + 1e-9).all()
    assert ((results["prob_gt_37_5"] >= 0.05) & (results["prob_gt_37_5"] <= 0.95)).all()
    assert ((results["prob_gt_75_0"] >= 0.05) & (results["prob_gt_75_0"] <= 0.95)).all()
    assert (results["prob_gt_75_0"] <= results["prob_gt_37_5"] + 1e-9).all()

    fore_mask = df_final["is_predicted"] == True  # noqa: E712
    assert fore_mask.sum() == 8 * 168
    assert df_final.loc[fore_mask, "PM25"].notna().all()
    assert df_final["openmeteo_aq_pred"].notna().any()

    # Verify direct call parity with run_direct_predict and per-bucket prediction formula
    results_direct, _ = run_direct_predict(df_loaded, bundle, feature_list)
    assert np.allclose(
        results["Predicted_PM25"].to_numpy(dtype=float),
        results_direct["Predicted_PM25"].to_numpy(dtype=float),
    )

    # Legacy v2 bundle fallback (without quantile_models/calibration) keeps exact 3 columns & point parity
    v2_bundle = {
        "model_type": bundle["model_type"],
        "models": bundle["models"],
        "horizon_buckets": bundle["horizon_buckets"],
        "feature_list": bundle["feature_list"],
    }
    res_v2, _ = run_direct_predict(df_loaded, v2_bundle, feature_list)
    assert list(res_v2.columns) == ["Province", "Datetime", "Predicted_PM25"]
    assert np.allclose(
        res_v2["Predicted_PM25"].to_numpy(dtype=float),
        results["Predicted_PM25"].to_numpy(dtype=float),
    )

    cm = df_loaded[df_loaded["Province"] == "Chiang Mai"].sort_values("Datetime").reset_index(drop=True)
    origin_idx = int(cm[cm["PM25"].notna()].index.max())
    horizons = np.arange(1, len(cm) - origin_idx, dtype=int)
    X_cm = build_direct_horizon_features(cm, origin_idx, horizons=horizons, feature_list=feature_list)
    expected_cm = np.empty(len(horizons), dtype=float)
    for idx_h, h in enumerate(horizons):
        b_name = get_horizon_bucket(int(h), bundle["horizon_buckets"])
        res_hat = float(bundle["models"][b_name].predict(X_cm.iloc[[idx_h]])[0])
        expected_cm[idx_h] = max(0.0, float(X_cm["diurnal_baseline_pm25"].iloc[idx_h] + res_hat))

    cm_actual_preds = results.loc[results["Province"] == "Chiang Mai", "Predicted_PM25"].to_numpy(dtype=float)
    assert np.allclose(cm_actual_preds, expected_cm, rtol=1e-6, atol=1e-6)


def test_recursive_predict_backward_compatibility_with_single_model() -> None:
    dates = pd.date_range("2026-03-01 00:00:00", periods=100, freq="h")
    df_all = _make_weather_rows(PROVINCES, dates, include_pm25=True)
    df_all["hotspot_count"] = 1.0
    df_all["frp_sum"] = 5.0
    df_all["frp_mean"] = 5.0

    # Train a lightweight single recursive XGBRegressor on ALL_FEATURES
    feat_df = build_features_batch(
        df_all[df_all["Datetime"] < dates[80]],
        province_mean_map=PROVINCE_MEAN_MAP,
        province_labels=PROVINCE_LABELS,
    ).dropna(subset=ALL_FEATURES)
    tiny_model = XGBRegressor(n_estimators=10, max_depth=3, random_state=42)
    tiny_model.fit(feat_df[ALL_FEATURES], feat_df["PM25"])

    df_in = df_all.copy()
    df_in.loc[df_in["Datetime"] >= dates[80], "PM25"] = np.nan
    res_rec, df_rec = run_recursive_predict(df_in, tiny_model, list(ALL_FEATURES))
    assert len(res_rec) == 8 * 20
    assert np.isfinite(res_rec["Predicted_PM25"]).all()
    assert (res_rec["Predicted_PM25"] >= 0.0).all()
    assert (df_rec["is_predicted"] == True).sum() == 8 * 20  # noqa: E712


def test_save_predictions_does_not_mutate_df_final(
    synthetic_pipeline_bundle: dict, tmp_path: Path
) -> None:
    results = synthetic_pipeline_bundle["results"]
    df_final = synthetic_pipeline_bundle["df_final"].copy()
    feature_list = synthetic_pipeline_bundle["feature_list"]

    pm25_before = df_final["PM25"].copy()
    pred_out = tmp_path / "predictions_7d.csv"
    dash_out = tmp_path / "dashboard_data.csv"

    save_predictions(
        results,
        df_final,
        feature_list,
        out_path=pred_out,
        dashboard_path=dash_out,
    )

    # Caller's df_final must remain completely unmutated
    assert df_final["PM25"].equals(pm25_before)
    assert df_final.loc[df_final["is_predicted"] == True, "PM25"].notna().all()  # noqa: E712

    # Saved dashboard_data.csv masks forecast PM25 to NaN while retaining predicted column
    assert pred_out.exists()
    assert dash_out.exists()
    saved_pred = pd.read_csv(pred_out)
    assert len(saved_pred) == len(results)

    saved_dash = pd.read_csv(dash_out)
    saved_fore = saved_dash[saved_dash["is_predicted"] == True]  # noqa: E712
    saved_act = saved_dash[saved_dash["is_predicted"] == False]  # noqa: E712
    assert saved_fore["PM25"].isna().all()
    assert saved_fore["predicted"].notna().all()
    assert saved_act["PM25"].notna().all()
    assert set(DIRECT_FEATURES).issubset(saved_dash.columns)
    assert set(PROBABILISTIC_PRED_COLS).issubset(saved_dash.columns)
    assert saved_fore[PROBABILISTIC_PRED_COLS].notna().all().all()
    assert saved_act[PROBABILISTIC_PRED_COLS].isna().all().all()
    assert list(saved_pred.columns) == ["Province", "Datetime", "Predicted_PM25", *PROBABILISTIC_PRED_COLS]


def test_compute_shap_values_pre_nan_peak_and_additivity(
    synthetic_pipeline_bundle: dict, tmp_path: Path
) -> None:
    bundle = synthetic_pipeline_bundle["bundle"]
    df_final = synthetic_pipeline_bundle["df_final"]
    feature_list = synthetic_pipeline_bundle["feature_list"]

    shap_out = tmp_path / "shap_latest.csv"
    shap_df = compute_shap_values(bundle, df_final, feature_list, out_path=shap_out)

    assert shap_df is not None
    assert shap_out.exists()
    assert list(shap_df.columns) == SHAP_COLUMNS
    assert len(shap_df) == 8 * len(DIRECT_FEATURES)  # 472 rows

    for prov in PROVINCES:
        ps = shap_df[shap_df["Province"] == prov]
        assert len(ps) == 59
        assert list(ps["feature_name"]) == feature_list

        # Must select exact 24h peak target_datetime
        prov_df = (
            df_final[df_final["Province"] == prov]
            .sort_values("Datetime")
            .reset_index(drop=True)
        )
        fore_24 = prov_df[prov_df["is_predicted"] == True].head(24)  # noqa: E712
        expected_peak_dt = pd.Timestamp(
            fore_24.loc[fore_24["predicted"].idxmax(), "Datetime"]
        )
        assert pd.Timestamp(ps["target_datetime"].iloc[0]) == expected_peak_dt

        bv = float(ps["base_value"].iloc[0])
        pred_pm25 = float(ps["predicted_pm25"].iloc[0])
        assert 0.0 <= bv <= 500.0
        assert bv + float(ps["shap_value"].sum()) == pytest.approx(pred_pm25, abs=1e-2)

        origin_val = float(
            ps.loc[ps["feature_name"] == "origin_pm25", "feature_value"].iloc[0]
        )
        diurnal_val = float(
            ps.loc[ps["feature_name"] == "diurnal_baseline_pm25", "feature_value"].iloc[0]
        )
        assert origin_val > 0.0
        assert diurnal_val > 0.0


def test_save_prediction_history_long_format_and_idempotency(
    synthetic_pipeline_bundle: dict, tmp_path: Path
) -> None:
    df_final = synthetic_pipeline_bundle["df_final"]
    origin_dt = synthetic_pipeline_bundle["origin_dt"]
    history_path = tmp_path / "predictions_history.csv"

    hist_df = save_prediction_history(df_final, history_path=history_path)
    assert history_path.exists()
    assert list(hist_df.columns) == HISTORY_COLUMNS
    assert len(hist_df) == 8 * len(HISTORY_HORIZONS)
    assert sorted(hist_df["horizon_h"].unique().tolist()) == sorted(HISTORY_HORIZONS)
    assert (pd.to_datetime(hist_df["origin_datetime"]) == origin_dt).all()

    # Open-Meteo AQ is present up to 72h and NaN beyond 72h (120h, 168h)
    within_72 = hist_df[hist_df["horizon_h"] <= 72]
    past_72 = hist_df[hist_df["horizon_h"] > 72]
    assert within_72["openmeteo_aq_pred"].notna().all()
    assert past_72["openmeteo_aq_pred"].isna().all()

    # Distinct horizon predictions per province & valid persistence baseline
    for prov in PROVINCES:
        p_hist = hist_df[hist_df["Province"] == prov]
        assert p_hist["predicted_pm25"].nunique() > 1
        origin_actual = float(
            df_final.loc[
                (df_final["Province"] == prov)
                & (df_final["Datetime"] == origin_dt),
                "PM25",
            ].iloc[0]
        )
        assert np.allclose(p_hist["persistence_pred"].to_numpy(), origin_actual)

    # Second run must deduplicate idempotently and retain valid probabilistic history columns
    assert (hist_df["sigma_used"] > 0.0).all()
    assert ((hist_df["alpha_lo_used"] > 0.0) & (hist_df["alpha_lo_used"] < 0.5)).all()
    hist_df_2 = save_prediction_history(df_final, history_path=history_path)
    assert len(hist_df_2) == len(hist_df)

    # Legacy 7-column predictions_history.csv backfill must preserve older rows without dropping them
    backfill_hist = tmp_path / "legacy_backfill_history.csv"
    legacy_seed = pd.DataFrame(
        [
            {
                "origin_datetime": origin_dt - pd.Timedelta(days=1),
                "target_datetime": origin_dt - pd.Timedelta(days=1) + pd.Timedelta(hours=24),
                "Province": "Chiang Mai",
                "horizon_h": 24,
                "predicted_pm25": 31.5,
                "openmeteo_aq_pred": 30.0,
                "persistence_pred": 29.0,
            }
        ],
        columns=LEGACY_HISTORY_COLUMNS,
    )
    legacy_seed.to_csv(backfill_hist, index=False)
    merged_hist = save_prediction_history(df_final, history_path=backfill_hist)
    assert len(merged_hist) == len(hist_df) + 1
    assert list(merged_hist.columns) == HISTORY_COLUMNS
    older_rows = merged_hist[pd.to_datetime(merged_hist["origin_datetime"]) < origin_dt]
    assert len(older_rows) == 1
    assert older_rows.iloc[0]["predicted_pm25"] == pytest.approx(31.5)
    assert pd.isna(older_rows.iloc[0]["pm25_p50"])

    # Full end-to-end artifacts pass app/sanity_check.py
    pred_out = tmp_path / "e2e_predictions_7d.csv"
    dash_out = tmp_path / "e2e_dashboard_data.csv"
    shap_out = tmp_path / "e2e_shap_latest.csv"
    compute_shap_values(
        synthetic_pipeline_bundle["bundle"],
        df_final,
        synthetic_pipeline_bundle["feature_list"],
        out_path=shap_out,
    )
    save_predictions(
        synthetic_pipeline_bundle["results"],
        df_final,
        synthetic_pipeline_bundle["feature_list"],
        out_path=pred_out,
        dashboard_path=dash_out,
    )
    assert run_sanity_checks(
        pred_path=pred_out,
        shap_path=shap_out,
        history_path=history_path,
        dashboard_path=dash_out,
    ) is True


def test_causal_e2e_evaluate_then_predict_then_sanity_check(
    synthetic_pipeline_bundle: dict, tmp_path: Path
) -> None:
    bundle = synthetic_pipeline_bundle["bundle"]
    feature_list = synthetic_pipeline_bundle["feature_list"]
    df_loaded = synthetic_pipeline_bundle["df_loaded"]
    origin_dt = synthetic_pipeline_bundle["origin_dt"]

    aci_path = tmp_path / "aci_state.json"
    hist_path = tmp_path / "predictions_history.csv"
    raw_day2_path = tmp_path / "openmeteo_all_provinces.csv"
    metrics_path = tmp_path / "model_metrics.csv"

    # Day 1: clean ACI state -> predict -> save 16-col history
    DelayedFeedbackACI.from_calibration(bundle["calibration"]).save(aci_path)
    _, df_day1 = run_predict(df_loaded, bundle, feature_list, aci_state_path=aci_path)
    save_prediction_history(df_day1, history_path=hist_path)

    # Day 2 (cutoff +24h): provide extreme realized PM2.5 spike so h <= 24 matures as upper misses
    cutoff_day2 = origin_dt + pd.Timedelta(hours=25)
    matured_targets = [origin_dt + pd.Timedelta(hours=h) for h in (1, 6, 12, 24)]
    raw_rows = [
        {"Datetime": dt, "Province": prov, "PM25": 250.0}
        for prov in PROVINCES
        for dt in matured_targets
    ]
    # Also add an immature future row at +48h (>= cutoff_day2) that MUST be ignored
    raw_rows.append(
        {"Datetime": origin_dt + pd.Timedelta(hours=48), "Province": "Chiang Mai", "PM25": 999.0}
    )
    pd.DataFrame(raw_rows).to_csv(raw_day2_path, index=False)

    met_df = evaluate_predictions(
        history_path=hist_path,
        raw_data_path=raw_day2_path,
        metrics_path=metrics_path,
        aci_state_path=aci_path,
        now_th=cutoff_day2,
    )
    assert sorted(met_df["horizon_h"].tolist()) == [1, 6, 12, 24]
    assert met_df["picp_90"].notna().all()
    assert met_df["winkler_90"].notna().all()

    aci_after = json.loads(aci_path.read_text(encoding="utf-8"))
    assert aci_after["provinces"]["Chiang Mai"]["h1_6"]["n_updates"] > 0
    assert aci_after["provinces"]["Chiang Mai"]["h7_24"]["n_updates"] > 0
    assert aci_after["provinces"]["Chiang Mai"]["h25_48"]["n_updates"] == 0
    adapted_alpha_hi = aci_after["provinces"]["Chiang Mai"]["h7_24"]["alpha_hi"]
    assert adapted_alpha_hi < 0.05

    # Day 2: re-run predict reading adapted aci_state.json -> verify alpha_hi_used propagated & sanity passes
    res_day2, df_day2 = run_predict(df_loaded, bundle, feature_list, aci_state_path=aci_path)
    cm_h724 = df_day2[
        (df_day2["Province"] == "Chiang Mai")
        & (df_day2["is_predicted"] == True)  # noqa: E712
        & (df_day2["horizon_bucket"] == "h7_24")
    ]
    assert np.allclose(cm_h724["alpha_hi_used"].to_numpy(dtype=float), adapted_alpha_hi)

    pred_out = tmp_path / "day2_pred.csv"
    dash_out = tmp_path / "day2_dash.csv"
    shap_out = tmp_path / "day2_shap.csv"
    save_predictions(res_day2, df_day2, feature_list, out_path=pred_out, dashboard_path=dash_out)
    compute_shap_values(bundle, df_day2, feature_list, out_path=shap_out)
    assert run_sanity_checks(
        pred_path=pred_out,
        shap_path=shap_out,
        history_path=hist_path,
        dashboard_path=dash_out,
        aci_state_path=aci_path,
    ) is True


def test_load_data_hotspot_proxy_3day_causal_future_only(tmp_path: Path) -> None:
    """Hotspot proxy uses exact 4-calendar-day trailing window [latest-3d, latest] <= now_th and fills future rows ONLY."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    now_th = pd.Timestamp("2026-03-15 12:00:00")
    # 6 days before -> 2 days after now_th
    dates = pd.date_range("2026-03-10 00:00:00", "2026-03-17 23:00:00", freq="h")
    meteo_df = _make_weather_rows(PROVINCES, dates, include_pm25=True, pm25_cutoff=now_th)
    meteo_df.to_csv(raw_dir / "openmeteo_all_provinces.csv", index=False)

    # Provide FIRMS for Chiang Mai:
    # - Mar 10: 100 (outside 4-calendar-day window)
    # - Mar 11: MISSING (historical gap -> must stay 0.0, NOT be backfilled with proxy!)
    # - Mar 12: 50, Mar 13: 3, Mar 14: 6, Mar 15: 9 -> exact 4-day trailing mean = (50+3+6+9)/4 = 17.0
    # - Mar 16: 9999 (future date > now_th -> MUST be ignored for causality!)
    firms_rows = []
    cm_counts = {
        "2026-03-10": 100.0,
        "2026-03-12": 50.0,
        "2026-03-13": 3.0,
        "2026-03-14": 6.0,
        "2026-03-15": 9.0,
        "2026-03-16": 9999.0,
    }
    for d_str, cnt in cm_counts.items():
        firms_rows.append(
            {
                "date": d_str,
                "Province": "Chiang Mai",
                "hotspot_count": cnt,
                "frp_sum": cnt * 10.0,
                "frp_mean": 10.0,
            }
        )
    pd.DataFrame(firms_rows).to_csv(proc_dir / "firms_daily_by_province.csv", index=False)

    df_loaded = load_data(data_dir=tmp_path, now_th=now_th)
    cm = df_loaded[df_loaded["Province"] == "Chiang Mai"]

    # Historical FIRMS gap on Mar 11 must remain 0.0 (not overwritten by future proxy)
    mar11_vals = cm.loc[cm["Datetime"].dt.normalize() == pd.Timestamp("2026-03-11"), "hotspot_count"]
    assert (mar11_vals == 0.0).all()

    # Future rows on Mar 16 & Mar 17 must get exact 4-day proxy = 17.0 (ignoring Mar 10=100 & Mar 16=9999)
    fut_vals = cm.loc[cm["Datetime"] >= pd.Timestamp("2026-03-16 00:00:00"), "hotspot_count"]
    assert not fut_vals.empty
    assert np.allclose(fut_vals.to_numpy(dtype=float), 17.0)


def test_load_data_ignores_premature_today_zero_firms_before_1500(tmp_path: Path) -> None:
    """All-zero today FIRMS row before 15:00 ICT must fall back to trailing 4-day proxy; after 15:00 ICT it is kept."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    dates = pd.date_range("2026-03-10 00:00:00", "2026-03-17 23:00:00", freq="h")
    firms_rows = []
    cm_counts = {
        "2026-03-11": 10.0,
        "2026-03-12": 20.0,
        "2026-03-13": 30.0,
        "2026-03-14": 40.0,
        "2026-03-15": 0.0,  # premature zero across all provinces
    }
    for d_str, cnt in cm_counts.items():
        for prov in PROVINCES:
            firms_rows.append(
                {
                    "date": d_str,
                    "Province": prov,
                    "hotspot_count": cnt if prov == "Chiang Mai" else 0.0,
                    "frp_sum": cnt * 10.0 if prov == "Chiang Mai" else 0.0,
                    "frp_mean": 10.0 if (prov == "Chiang Mai" and cnt > 0) else 0.0,
                }
            )
    pd.DataFrame(firms_rows).to_csv(proc_dir / "firms_daily_by_province.csv", index=False)

    # 1. Morning run (06:00 ICT < 15:00): ignores Mar 15=0.0 -> proxy = mean(10,20,30,40) = 25.0
    now_morning = pd.Timestamp("2026-03-15 06:00:00")
    meteo_m = _make_weather_rows(PROVINCES, dates, include_pm25=True, pm25_cutoff=now_morning)
    meteo_m.to_csv(raw_dir / "openmeteo_all_provinces.csv", index=False)
    loaded_m = load_data(data_dir=tmp_path, now_th=now_morning)
    cm_m = loaded_m[loaded_m["Province"] == "Chiang Mai"]
    today_fut_m = cm_m.loc[
        (cm_m["Datetime"] >= now_morning) & (cm_m["Datetime"].dt.normalize() == pd.Timestamp("2026-03-15")),
        "hotspot_count",
    ]
    next_days_m = cm_m.loc[cm_m["Datetime"] >= pd.Timestamp("2026-03-16 00:00:00"), "hotspot_count"]
    assert np.allclose(today_fut_m.to_numpy(dtype=float), 25.0)
    assert np.allclose(next_days_m.to_numpy(dtype=float), 25.0)

    # 2. Afternoon run (16:00 ICT >= 15:00): keeps Mar 15=0.0 -> future proxy = mean(20,30,40,0) = 22.5
    now_afternoon = pd.Timestamp("2026-03-15 16:00:00")
    meteo_a = _make_weather_rows(PROVINCES, dates, include_pm25=True, pm25_cutoff=now_afternoon)
    meteo_a.to_csv(raw_dir / "openmeteo_all_provinces.csv", index=False)
    loaded_a = load_data(data_dir=tmp_path, now_th=now_afternoon)
    cm_a = loaded_a[loaded_a["Province"] == "Chiang Mai"]
    today_fut_a = cm_a.loc[
        (cm_a["Datetime"] >= now_afternoon) & (cm_a["Datetime"].dt.normalize() == pd.Timestamp("2026-03-15")),
        "hotspot_count",
    ]
    next_days_a = cm_a.loc[cm_a["Datetime"] >= pd.Timestamp("2026-03-16 00:00:00"), "hotspot_count"]
    assert np.allclose(today_fut_a.to_numpy(dtype=float), 0.0)
    assert np.allclose(next_days_a.to_numpy(dtype=float), 22.5)


def test_load_model_bundle_skip_quantiles() -> None:
    bundle_lite = load_model_bundle(REPO_ROOT / "artifacts", load_quantiles=False)
    assert len(bundle_lite["models"]) == 5
    assert bundle_lite["quantile_models"] == {}
    assert bundle_lite["quantiles"] == [0.05, 0.25, 0.5, 0.75, 0.95]
    assert isinstance(bundle_lite["calibration"], dict)
    assert len(bundle_lite["manifest"].get("quantile_models", {})) == 5


def test_train_xgboost_save_promoted_artifacts_ubj_preserves_v3_manifest(tmp_path: Path) -> None:
    from src.modeling.train_xgboost import save_promoted_artifacts

    art_dir = tmp_path / "artifacts"
    models_dir = art_dir / "models"
    models_dir.mkdir(parents=True)

    # Seed existing v3 artifacts + a stale legacy .json point model
    stale_json = models_dir / "xgb_h1_6.json"
    stale_json.write_text("{}", encoding="utf-8")
    q_file = models_dir / "xgb_q_h1_6.ubj"
    q_file.write_bytes(b"mock-ubj-quantile-bytes")
    cal_file = art_dir / "conformal_calibration.json"
    cal_file.write_text('{"schema_version": 3}\n', encoding="utf-8")

    (art_dir / "model_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 3,
                "model_type": "direct_residual",
                "architecture": "direct_multi_horizon_residual_xgboost_cqr_aci",
                "quantiles": [0.05, 0.25, 0.5, 0.75, 0.95],
                "quantile_models": {"h1_6": "models/xgb_q_h1_6.ubj"},
                "calibration_path": "conformal_calibration.json",
            }
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(42)
    X = rng.standard_normal((24, 59)).astype(np.float32)
    y = rng.normal(0.0, 1.0, size=24).astype(np.float32)
    tiny = XGBRegressor(n_estimators=4, max_depth=2, objective="reg:absoluteerror")
    tiny.fit(X, y)

    manifest = save_promoted_artifacts(
        "direct_residual",
        {"h1_6": tiny},
        list(DIRECT_FEATURES),
        art_dir,
    )
    assert not stale_json.exists()
    assert (models_dir / "xgb_h1_6.ubj").exists()
    assert q_file.exists()
    assert cal_file.exists()
    assert manifest["schema_version"] == 3
    assert manifest["quantile_models"] == {"h1_6": "models/xgb_q_h1_6.ubj"}
    assert manifest["calibration_path"] == "conformal_calibration.json"
    assert manifest["models"]["h1_6"].endswith("xgb_h1_6.ubj")
    total_bytes = sum(p.stat().st_size for p in art_dir.rglob("*") if p.is_file())
    assert manifest["artifact_size_bytes"] == total_bytes


def test_direct_predict_caps_horizon_at_168h_when_buffer_exceeds_7d() -> None:
    """Even with 192h of future weather buffer rows, run_direct_predict outputs strictly 168h."""
    bundle = load_model_bundle(REPO_ROOT / "artifacts")
    feature_list = bundle["feature_list"]

    now_th = pd.Timestamp("2026-03-15 06:00:00")
    dates = pd.date_range("2026-03-08 06:00:00", periods=168 + 192, freq="h")
    df_synth = _make_weather_rows(PROVINCES, dates, include_pm25=True, pm25_cutoff=now_th)
    df_synth.loc[df_synth["Datetime"] >= now_th, "PM25"] = np.nan
    df_synth["hotspot_count"] = 2.0
    df_synth["frp_sum"] = 20.0
    df_synth["frp_mean"] = 10.0

    results, df_final = run_direct_predict(df_synth, bundle, feature_list)
    assert len(results) == len(PROVINCES) * 168
    origin_dt = now_th - pd.Timedelta(hours=1)
    max_h = (pd.to_datetime(results["Datetime"]) - origin_dt).dt.total_seconds().max() / 3600.0
    assert max_h == pytest.approx(168.0)

    # Zero trailing unpredicted NaN rows in df_final
    assert df_final["is_predicted"].sum() == len(PROVINCES) * 168
    assert df_final["PM25"].notna().all()
    assert df_final["Datetime"].max() == origin_dt + pd.Timedelta(hours=168)

