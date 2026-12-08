"""Offline unit tests for native XGBoost model loading, feature parity, and predict.py pipeline."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shap

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import (  # noqa: E402
    HISTORY_HORIZONS,
    IS_HAZE_MONTHS,
    MODEL_HAZE_MONTHS,
    MODEL_PATH_REL,
    PROVINCE_LABELS,
    PROVINCE_MEAN_MAP,
    PROVINCES,
)
from app.predict import (  # noqa: E402
    HISTORY_COLUMNS,
    SHAP_COLUMNS,
    compute_shap_values,
    load_artifacts,
    load_data,
    run_recursive_predict,
    save_prediction_history,
    save_predictions,
)
from app.sanity_check import run_sanity_checks  # noqa: E402
from src.preprocessing.build_features import (  # noqa: E402
    ALL_FEATURES,
    build_features_batch,
    build_features_single_row,
    load_feature_list,
    load_native_model,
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
    """Build synthetic raw/processed inputs in tmp_path and run the predict pipeline once."""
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

    model, feature_list = load_artifacts()
    df_loaded = load_data(data_dir=data_dir, now_th=now_th)
    results, df_final = run_recursive_predict(df_loaded, model, feature_list)

    return {
        "root": root,
        "now_th": now_th,
        "origin_dt": origin_dt,
        "model": model,
        "feature_list": feature_list,
        "df_loaded": df_loaded,
        "results": results,
        "df_final": df_final,
    }


def test_load_native_model_and_feature_list() -> None:
    model_path = REPO_ROOT / MODEL_PATH_REL
    assert model_path.exists()

    raw_json = json.loads(model_path.read_text(encoding="utf-8"))
    raw_base_score = raw_json["learner"]["learner_model_param"]["base_score"]
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(raw_base_score))
    assert match is not None
    parsed_base_score = float(match.group(0))
    assert parsed_base_score == pytest.approx(21.587774, abs=0.01)

    model = load_native_model()
    feature_list = load_feature_list()
    art_model, art_features = load_artifacts()

    assert len(feature_list) == 69
    assert feature_list == ALL_FEATURES
    assert art_features == feature_list
    assert model.n_features_in_ == 69
    assert art_model.n_features_in_ == 69

    explainer = shap.TreeExplainer(model)
    ev = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    assert ev == pytest.approx(21.587774, abs=0.05)


def test_build_features_single_row_parity_with_batch() -> None:
    assert MODEL_HAZE_MONTHS == [3, 4]
    assert 2 in IS_HAZE_MONTHS and 2 not in MODEL_HAZE_MONTHS

    # Span Feb 25 -> Mar 6 so both non-MODEL_HAZE month (2) and MODEL_HAZE month (3) appear
    dates = pd.date_range("2026-02-25 00:00:00", periods=220, freq="h")
    df_synth = _make_weather_rows(["Chiang Mai", "Chiang Rai"], dates, include_pm25=True)
    df_synth["hotspot_count"] = np.arange(len(df_synth), dtype=float) % 5.0
    df_synth["frp_sum"] = df_synth["hotspot_count"] * 9.5
    df_synth["frp_mean"] = np.where(df_synth["hotspot_count"] > 0, 9.5, 0.0)

    feature_list = load_feature_list()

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


def test_recursive_predict_produces_finite_positive_values(
    synthetic_pipeline_bundle: dict,
) -> None:
    results = synthetic_pipeline_bundle["results"]
    df_final = synthetic_pipeline_bundle["df_final"]

    assert list(results.columns) == ["Province", "Datetime", "Predicted_PM25"]
    assert set(results["Province"].unique()) == set(PROVINCES)
    assert len(results) == 8 * 168

    preds = results["Predicted_PM25"].to_numpy(dtype=float)
    assert np.isfinite(preds).all()
    assert (preds > 0.0).all()
    assert results["Predicted_PM25"].nunique() > 10

    fore_mask = df_final["is_predicted"] == True  # noqa: E712
    assert fore_mask.sum() == 8 * 168
    assert df_final.loc[fore_mask, "PM25"].notna().all()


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


def test_compute_shap_values_pre_nan_peak_and_additivity(
    synthetic_pipeline_bundle: dict, tmp_path: Path
) -> None:
    model = synthetic_pipeline_bundle["model"]
    df_final = synthetic_pipeline_bundle["df_final"]
    feature_list = synthetic_pipeline_bundle["feature_list"]

    shap_out = tmp_path / "shap_latest.csv"
    shap_df = compute_shap_values(model, df_final, feature_list, out_path=shap_out)

    assert shap_df is not None
    assert shap_out.exists()
    assert list(shap_df.columns) == SHAP_COLUMNS
    assert len(shap_df) == 8 * 69  # 552 rows

    for prov in PROVINCES:
        ps = shap_df[shap_df["Province"] == prov]
        assert len(ps) == 69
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
        assert bv > 15.0
        assert bv + float(ps["shap_value"].sum()) == pytest.approx(pred_pm25, abs=1e-2)

        lag_vals = ps.loc[
            ps["feature_name"].str.startswith("pm25_lag_"), "feature_value"
        ].to_numpy(dtype=float)
        roll_vals = ps.loc[
            ps["feature_name"].str.startswith("pm25_roll_"), "feature_value"
        ].to_numpy(dtype=float)
        assert (lag_vals != 0.0).all()
        assert (roll_vals != 0.0).all()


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

    # Second run must deduplicate idempotently
    hist_df_2 = save_prediction_history(df_final, history_path=history_path)
    assert len(hist_df_2) == len(hist_df)

    # Full end-to-end artifacts pass app/sanity_check.py
    pred_out = tmp_path / "e2e_predictions_7d.csv"
    dash_out = tmp_path / "e2e_dashboard_data.csv"
    shap_out = tmp_path / "e2e_shap_latest.csv"
    compute_shap_values(
        synthetic_pipeline_bundle["model"],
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
