"""Offline unit tests for geospatial artifacts, FIRMS aggregation, and sanity_check.py."""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import sanity_check  # noqa: E402
from app.config import GEOJSON_PATH_REL, PROVINCE_COORDS, PROVINCES  # noqa: E402
from app.fetch_daily import aggregate_firms_daily  # noqa: E402
from app.sanity_check import run_sanity_checks  # noqa: E402
from src.preprocessing.build_features import ALL_FEATURES, DIRECT_FEATURES  # noqa: E402


def test_northern_8_provinces_geojson_integrity_and_centroids() -> None:
    geojson_path = REPO_ROOT / GEOJSON_PATH_REL
    assert geojson_path.exists()

    gdf = gpd.read_file(geojson_path)
    assert gdf.crs is not None
    assert gdf.crs.to_string() == "EPSG:4326"
    assert len(gdf) == 8
    assert sorted(gdf["Province"].tolist()) == sorted(PROVINCES)
    assert {"Province", "GID_1", "geometry"}.issubset(gdf.columns)
    assert bool(gdf.geometry.is_valid.all())

    test_points = [
        {"expected": prov, "lat": coords["lat"], "lon": coords["lon"]}
        for prov, coords in PROVINCE_COORDS.items()
    ] + [
        {"expected": None, "lat": 13.7563, "lon": 100.5018},  # Bangkok
        {"expected": None, "lat": 17.9757, "lon": 102.6331},  # Vientiane
    ]
    pts_gdf = gpd.GeoDataFrame(
        test_points,
        geometry=[Point(p["lon"], p["lat"]) for p in test_points],
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts_gdf, gdf[["Province", "geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]

    centroid_rows = joined.iloc[:8]
    assert (centroid_rows["Province"] == centroid_rows["expected"]).all()

    outside_rows = joined.iloc[8:]
    assert outside_rows["Province"].isna().all()


def test_aggregate_firms_daily_matching_outside_and_empty() -> None:
    # 1. Matching + outside points + gap day
    sample = pd.DataFrame(
        [
            {
                "acq_date": "2026-03-15",
                "latitude": PROVINCE_COORDS["Chiang Mai"]["lat"],
                "longitude": PROVINCE_COORDS["Chiang Mai"]["lon"],
                "frp": 10.0,
            },
            {
                "acq_date": "2026-03-15",
                "latitude": PROVINCE_COORDS["Chiang Mai"]["lat"],
                "longitude": PROVINCE_COORDS["Chiang Mai"]["lon"],
                "frp": 20.0,
            },
            {
                "acq_date": "2026-03-17",
                "latitude": PROVINCE_COORDS["Nan"]["lat"],
                "longitude": PROVINCE_COORDS["Nan"]["lon"],
                "frp": 5.0,
            },
            # Outside point (Bangkok) must be ignored
            {
                "acq_date": "2026-03-15",
                "latitude": 13.7563,
                "longitude": 100.5018,
                "frp": 999.0,
            },
        ]
    )
    daily = aggregate_firms_daily(sample)
    assert list(daily.columns) == [
        "date",
        "Province",
        "hotspot_count",
        "frp_sum",
        "frp_mean",
    ]
    assert len(daily) == 3 * 8  # 3 calendar days x 8 provinces

    cm_day1 = daily[
        (daily["Province"] == "Chiang Mai") & (daily["date"] == pd.Timestamp("2026-03-15"))
    ].iloc[0]
    assert cm_day1["hotspot_count"] == pytest.approx(2.0)
    assert cm_day1["frp_sum"] == pytest.approx(30.0)
    assert cm_day1["frp_mean"] == pytest.approx(15.0)

    nan_day3 = daily[
        (daily["Province"] == "Nan") & (daily["date"] == pd.Timestamp("2026-03-17"))
    ].iloc[0]
    assert nan_day3["hotspot_count"] == pytest.approx(1.0)
    assert nan_day3["frp_sum"] == pytest.approx(5.0)

    # Gap day (2026-03-16) must be zero-filled
    gap_rows = daily[daily["date"] == pd.Timestamp("2026-03-16")]
    assert len(gap_rows) == 8
    assert (gap_rows[["hotspot_count", "frp_sum", "frp_mean"]] == 0.0).all().all()

    # 2. Empty DataFrames (bare & schema-only)
    empty_bare = aggregate_firms_daily(pd.DataFrame())
    assert empty_bare.shape == (8, 5)
    assert sorted(empty_bare["Province"].tolist()) == sorted(PROVINCES)
    assert empty_bare["date"].notna().all()
    assert (empty_bare[["hotspot_count", "frp_sum", "frp_mean"]] == 0.0).all().all()

    empty_schema = aggregate_firms_daily(
        pd.DataFrame(columns=["acq_date", "latitude", "longitude", "frp", "confidence", "type"])
    )
    assert empty_schema.shape == (8, 5)
    assert (empty_schema[["hotspot_count", "frp_sum", "frp_mean"]] == 0.0).all().all()

    # 3. Non-empty DataFrame with all outside points
    all_outside = pd.DataFrame(
        [
            {"acq_date": "2026-03-15", "latitude": 13.7563, "longitude": 100.5018, "frp": 50.0},
            {"acq_date": "2026-03-16", "latitude": 17.9757, "longitude": 102.6331, "frp": 70.0},
        ]
    )
    outside_daily = aggregate_firms_daily(all_outside)
    assert outside_daily.shape == (16, 5)
    assert (outside_daily[["hotspot_count", "frp_sum", "frp_mean"]] == 0.0).all().all()


def test_aggregate_firms_daily_drops_incomplete_today_zeros_before_1500() -> None:
    morning_now = pd.Timestamp("2026-03-15 06:23:00")
    afternoon_now = pd.Timestamp("2026-03-15 15:30:00")

    # (a) Empty raw FIRMS before 15:00 ICT -> empty result (no premature today=0.0 row)
    empty_morning = aggregate_firms_daily(
        pd.DataFrame(), now_th=morning_now, drop_incomplete_today_zeros=True
    )
    assert empty_morning.empty
    assert list(empty_morning.columns) == ["date", "Province", "hotspot_count", "frp_sum", "frp_mean"]

    # (b) Outside-province point on today before 15:00 ICT -> drops today, keeps earlier day
    outside_today = pd.DataFrame(
        [
            {
                "acq_date": "2026-03-14",
                "latitude": PROVINCE_COORDS["Chiang Mai"]["lat"],
                "longitude": PROVINCE_COORDS["Chiang Mai"]["lon"],
                "frp": 12.0,
            },
            {
                "acq_date": "2026-03-15",
                "latitude": 13.7563,  # Bangkok (outside 8 provinces)
                "longitude": 100.5018,
                "frp": 88.0,
            },
        ]
    )
    dropped = aggregate_firms_daily(
        outside_today, now_th=morning_now, drop_incomplete_today_zeros=True
    )
    assert set(dropped["date"]) == {pd.Timestamp("2026-03-14")}

    # (c) Same outside-only today input at 15:30 ICT -> keeps today=0.0 rows
    kept_afternoon = aggregate_firms_daily(
        outside_today, now_th=afternoon_now, drop_incomplete_today_zeros=True
    )
    assert set(kept_afternoon["date"]) == {
        pd.Timestamp("2026-03-14"),
        pd.Timestamp("2026-03-15"),
    }
    assert (
        kept_afternoon.loc[kept_afternoon["date"] == pd.Timestamp("2026-03-15"), "hotspot_count"] == 0.0
    ).all()

    # (d) Real inside-province hotspot on today before 15:00 ICT -> retains today rows
    inside_today = pd.DataFrame(
        [
            {
                "acq_date": "2026-03-15",
                "latitude": PROVINCE_COORDS["Chiang Mai"]["lat"],
                "longitude": PROVINCE_COORDS["Chiang Mai"]["lon"],
                "frp": 15.0,
            }
        ]
    )
    kept_real = aggregate_firms_daily(
        inside_today, now_th=morning_now, drop_incomplete_today_zeros=True
    )
    assert set(kept_real["date"]) == {pd.Timestamp("2026-03-15")}
    cm_row = kept_real[kept_real["Province"] == "Chiang Mai"].iloc[0]
    assert cm_row["hotspot_count"] == pytest.approx(1.0)


def _create_valid_sanity_bundle(
    base_dir: Path,
    *,
    legacy_69: bool = False,
) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    pred_path = base_dir / "predictions_7d.csv"
    shap_path = base_dir / "shap_latest.csv"
    history_path = base_dir / "predictions_history.csv"
    dashboard_path = base_dir / "dashboard_data.csv"

    origin_dt = pd.Timestamp("2026-03-15 12:00:00")
    fore_times = pd.date_range(origin_dt + pd.Timedelta(hours=1), periods=168, freq="h")
    act_times = pd.date_range(origin_dt - pd.Timedelta(hours=23), periods=24, freq="h")

    # 1. predictions_7d.csv & dashboard_data.csv
    pred_rows = []
    dash_rows = []
    for p_idx, prov in enumerate(PROVINCES):
        for h_i, dt in enumerate(act_times):
            dash_rows.append(
                {
                    "Datetime": dt,
                    "Province": prov,
                    "PM25": 25.0 + p_idx + 0.2 * h_i,
                    "predicted": 25.0 + p_idx + 0.2 * h_i,
                    "is_predicted": False,
                }
            )
        for f_i, dt in enumerate(fore_times):
            val = 20.0 + p_idx * 1.5 + 3.0 * np.sin(f_i / 6.0)
            pred_rows.append(
                {
                    "Province": prov,
                    "Datetime": dt,
                    "Predicted_PM25": val,
                }
            )
            dash_rows.append(
                {
                    "Datetime": dt,
                    "Province": prov,
                    "PM25": np.nan,
                    "predicted": val,
                    "is_predicted": True,
                }
            )

    pd.DataFrame(pred_rows).to_csv(pred_path, index=False)
    pd.DataFrame(dash_rows).to_csv(dashboard_path, index=False)

    # 2. shap_latest.csv (8 * 59 = 472 rows by default; optional legacy 8 * 69 = 552)
    features = ALL_FEATURES if legacy_69 else DIRECT_FEATURES
    shap_rows = []
    for p_idx, prov in enumerate(PROVINCES):
        base_val = 20.0 + p_idx * 1.2
        shap_vals = [0.05 if f_idx == 0 else 0.01 for f_idx in range(len(features))]
        pred_pm25 = base_val + float(sum(shap_vals))
        for f_idx, feat in enumerate(features):
            if legacy_69:
                f_val = 24.0 + p_idx if feat.startswith(("pm25_lag_", "pm25_roll_")) else float(f_idx)
            else:
                if feat == "diurnal_baseline_pm25" or feat.startswith("origin_pm25"):
                    f_val = 24.0 + p_idx
                else:
                    f_val = float(f_idx)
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

    # 3. predictions_history.csv
    horizons = [1, 6, 12, 24, 48, 72, 120]
    hist_rows = []
    for p_idx, prov in enumerate(PROVINCES):
        for h_idx, h in enumerate(horizons):
            hist_rows.append(
                {
                    "origin_datetime": origin_dt,
                    "target_datetime": origin_dt + pd.Timedelta(hours=h),
                    "Province": prov,
                    "horizon_h": h,
                    "predicted_pm25": 22.0 + p_idx + h_idx * 1.2,
                    "openmeteo_aq_pred": 21.0 + h_idx if h <= 72 else np.nan,
                    "persistence_pred": 28.0 + p_idx,
                }
            )
    pd.DataFrame(hist_rows).to_csv(history_path, index=False)

    return {
        "pred_path": pred_path,
        "shap_path": shap_path,
        "history_path": history_path,
        "dashboard_path": dashboard_path,
    }


def _run_cli(paths: dict[str, Path]) -> int:
    return sanity_check.main(
        [
            "--pred-path",
            str(paths["pred_path"]),
            "--shap-path",
            str(paths["shap_path"]),
            "--history-path",
            str(paths["history_path"]),
            "--dashboard-path",
            str(paths["dashboard_path"]),
        ]
    )


def test_sanity_check_passes_valid_outputs(tmp_path: Path) -> None:
    paths = _create_valid_sanity_bundle(tmp_path / "valid")
    assert run_sanity_checks(**paths) is True
    assert _run_cli(paths) == 0

    # Legacy 69-feature bundle also passes when manifest/feature_list count is 69
    paths_leg = _create_valid_sanity_bundle(tmp_path / "valid_legacy", legacy_69=True)
    assert run_sanity_checks(**paths_leg, expected_n_features=69) is True
    # But fails against active 59-feature manifest
    assert run_sanity_checks(**paths_leg) is False


def test_sanity_check_fails_on_all_zero_collapse(tmp_path: Path) -> None:
    paths = _create_valid_sanity_bundle(tmp_path / "zero_collapse")
    df = pd.read_csv(paths["pred_path"])
    df["Predicted_PM25"] = 0.0
    df.to_csv(paths["pred_path"], index=False)

    assert run_sanity_checks(**paths) is False
    assert _run_cli(paths) == 1

    # Single-province collapse with recent actual > 2.0 also fails
    paths_single = _create_valid_sanity_bundle(tmp_path / "single_zero")
    df_s = pd.read_csv(paths_single["pred_path"])
    df_s.loc[df_s["Province"] == "Chiang Mai", "Predicted_PM25"] = 0.0
    df_s.to_csv(paths_single["pred_path"], index=False)
    assert run_sanity_checks(**paths_single) is False
    assert _run_cli(paths_single) == 1


def test_sanity_check_fails_on_nan_predictions(tmp_path: Path) -> None:
    paths = _create_valid_sanity_bundle(tmp_path / "nan_pred")
    df = pd.read_csv(paths["pred_path"])
    df.loc[0, "Predicted_PM25"] = np.nan
    df.to_csv(paths["pred_path"], index=False)

    assert run_sanity_checks(**paths) is False
    assert _run_cli(paths) == 1


def test_sanity_check_fails_on_invalid_base_value(tmp_path: Path) -> None:
    # Negative base_value fails
    paths_neg = _create_valid_sanity_bundle(tmp_path / "neg_base")
    df_neg = pd.read_csv(paths_neg["shap_path"])
    df_neg["base_value"] = -1.5
    df_neg.to_csv(paths_neg["shap_path"], index=False)
    assert run_sanity_checks(**paths_neg) is False
    assert _run_cli(paths_neg) == 1

    # Out-of-bounds high base_value (> 500.0) fails
    paths_high = _create_valid_sanity_bundle(tmp_path / "high_base")
    df_high = pd.read_csv(paths_high["shap_path"])
    df_high["base_value"] = 550.0
    df_high.to_csv(paths_high["shap_path"], index=False)
    assert run_sanity_checks(**paths_high) is False
    assert _run_cli(paths_high) == 1


def test_sanity_check_enforces_treeshap_additivity(tmp_path: Path) -> None:
    # 1. Broken additivity for positive prediction (|base + sum(shap) - pred| > 0.5)
    paths_bad = _create_valid_sanity_bundle(tmp_path / "bad_additivity")
    df = pd.read_csv(paths_bad["shap_path"])
    df.loc[df["Province"] == "Chiang Mai", "predicted_pm25"] = 99.0
    df.to_csv(paths_bad["shap_path"], index=False)
    assert run_sanity_checks(**paths_bad) is False
    assert _run_cli(paths_bad) == 1

    # 2. Clipped 0.0 prediction where base + sum(shap) <= 0.5 passes
    paths_clip_ok = _create_valid_sanity_bundle(tmp_path / "clip_ok")
    df_ok = pd.read_csv(paths_clip_ok["shap_path"])
    cm_mask = df_ok["Province"] == "Chiang Mai"
    df_ok.loc[cm_mask, "base_value"] = 2.0
    df_ok.loc[cm_mask, "shap_value"] = -3.0 / len(DIRECT_FEATURES)
    df_ok.loc[cm_mask, "predicted_pm25"] = 0.0
    df_ok.to_csv(paths_clip_ok["shap_path"], index=False)
    assert run_sanity_checks(**paths_clip_ok) is True

    # 3. Clipped 0.0 prediction where base + sum(shap) > 0.5 fails
    paths_clip_bad = _create_valid_sanity_bundle(tmp_path / "clip_bad")
    df_cb = pd.read_csv(paths_clip_bad["shap_path"])
    cm_mask_cb = df_cb["Province"] == "Chiang Mai"
    df_cb.loc[cm_mask_cb, "predicted_pm25"] = 0.0
    df_cb.to_csv(paths_clip_bad["shap_path"], index=False)
    assert run_sanity_checks(**paths_clip_bad) is False
    assert _run_cli(paths_clip_bad) == 1


def test_sanity_check_fails_on_zero_origin_or_lag_features(tmp_path: Path) -> None:
    # 1. Zeroed origin_pm25* fails
    paths_origin = _create_valid_sanity_bundle(tmp_path / "zero_origin")
    df_o = pd.read_csv(paths_origin["shap_path"])
    mask_o = (df_o["Province"] == "Chiang Mai") & df_o["feature_name"].str.startswith("origin_pm25")
    df_o.loc[mask_o, "feature_value"] = 0.0
    df_o.to_csv(paths_origin["shap_path"], index=False)
    assert run_sanity_checks(**paths_origin) is False
    assert _run_cli(paths_origin) == 1

    # 2. Zeroed diurnal_baseline_pm25 fails
    paths_diurnal = _create_valid_sanity_bundle(tmp_path / "zero_diurnal")
    df_d = pd.read_csv(paths_diurnal["shap_path"])
    mask_d = (df_d["Province"] == "Chiang Mai") & (df_d["feature_name"] == "diurnal_baseline_pm25")
    df_d.loc[mask_d, "feature_value"] = 0.0
    df_d.to_csv(paths_diurnal["shap_path"], index=False)
    assert run_sanity_checks(**paths_diurnal) is False
    assert _run_cli(paths_diurnal) == 1

    # 3. Legacy zeroed pm25_lag_* fails
    paths_leg = _create_valid_sanity_bundle(tmp_path / "zero_lags", legacy_69=True)
    df_l = pd.read_csv(paths_leg["shap_path"])
    mask_l = (df_l["Province"] == "Chiang Mai") & df_l["feature_name"].str.startswith("pm25_lag_")
    df_l.loc[mask_l, "feature_value"] = 0.0
    df_l.to_csv(paths_leg["shap_path"], index=False)
    assert run_sanity_checks(**paths_leg, expected_n_features=69) is False


def test_sanity_check_fails_on_missing_or_invalid_predictions_history(
    tmp_path: Path,
) -> None:
    # 1. Missing file
    paths_missing = _create_valid_sanity_bundle(tmp_path / "hist_missing")
    paths_missing["history_path"].unlink()
    assert run_sanity_checks(**paths_missing) is False
    assert _run_cli(paths_missing) == 1

    # 2. Header-only (empty) history
    paths_empty = _create_valid_sanity_bundle(tmp_path / "hist_empty")
    pd.DataFrame(columns=sanity_check.REQUIRED_HISTORY_COLS).to_csv(
        paths_empty["history_path"], index=False
    )
    assert run_sanity_checks(**paths_empty) is False
    assert _run_cli(paths_empty) == 1

    # 3. Constant predicted_pm25 across horizons
    paths_const = _create_valid_sanity_bundle(tmp_path / "hist_const")
    df_c = pd.read_csv(paths_const["history_path"])
    df_c.loc[df_c["Province"] == "Chiang Mai", "predicted_pm25"] = 25.0
    df_c.to_csv(paths_const["history_path"], index=False)
    assert run_sanity_checks(**paths_const) is False
    assert _run_cli(paths_const) == 1

    # 4. Fewer than 4 distinct horizons
    paths_few = _create_valid_sanity_bundle(tmp_path / "hist_few")
    df_f = pd.read_csv(paths_few["history_path"])
    df_f = df_f[df_f["horizon_h"].isin([1, 24])]
    df_f.to_csv(paths_few["history_path"], index=False)
    assert run_sanity_checks(**paths_few) is False
    assert _run_cli(paths_few) == 1
