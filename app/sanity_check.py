"""Post-prediction sanity checks for the PM2.5 forecasting pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.config import HISTORY_HORIZONS, PROVINCES, TIMEZONE
except ImportError:  # pragma: no cover - fallback when app/ is directly on sys.path
    from config import HISTORY_HORIZONS, PROVINCES, TIMEZONE

from src.modeling.conformal import PROBABILISTIC_PRED_COLS  # noqa: E402
from src.preprocessing.build_features import HORIZON_BUCKETS  # noqa: E402

DEFAULT_PRED_PATH = REPO_ROOT / "predictions" / "predictions_7d.csv"
DEFAULT_SHAP_PATH = REPO_ROOT / "data" / "processed" / "shap_latest.csv"
DEFAULT_HISTORY_PATH = REPO_ROOT / "predictions" / "predictions_history.csv"
DEFAULT_DASHBOARD_PATH = REPO_ROOT / "data" / "processed" / "dashboard_data.csv"
DEFAULT_METRICS_PATH = REPO_ROOT / "predictions" / "model_metrics.csv"
DEFAULT_FEATURE_LIST_PATH = REPO_ROOT / "artifacts" / "feature_list.json"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "artifacts" / "model_manifest.json"
DEFAULT_ACI_STATE_PATH = REPO_ROOT / "predictions" / "aci_state.json"
DEFAULT_FIRMS_STATUS_PATH = REPO_ROOT / "data" / "processed" / "firms_status.json"
DEFAULT_THAI_OBS_STATUS_PATH = REPO_ROOT / "data" / "processed" / "thai_obs_status.json"
DEFAULT_THAI_OBS_PATH = REPO_ROOT / "data" / "processed" / "thai_observations.csv"
DEFAULT_AIR4THAI_STATIONS_PATH = REPO_ROOT / "data" / "processed" / "air4thai_stations_latest.csv"
DEFAULT_THAI_VAL_METRICS_PATH = REPO_ROOT / "predictions" / "thai_validation_metrics.csv"

MIN_PRED_ROWS_PER_PROVINCE = 144
REQUIRED_METRICS_COLS = [
    "date",
    "horizon_h",
    "n_samples",
    "mae_xgb",
    "rmse_xgb",
    "bias_xgb",
]

MONOTONIC_BAND_COLS: tuple[str, ...] = (
    "ci90_lower",
    "ci50_lower",
    "pm25_p50",
    "ci50_upper",
    "ci90_upper",
)


def _resolve_feature_path_from_manifest(manifest_path: Path) -> Path | None:
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    raw_feat = manifest.get("feature_list_path")
    if not raw_feat:
        return None
    p = Path(raw_feat)
    if p.is_absolute():
        return p if p.exists() else None
    candidates = [
        manifest_path.parent / p,
        REPO_ROOT / p,
        manifest_path.parent / p.name,
    ]
    if p.parts and p.parts[0] == "artifacts":
        candidates.append(manifest_path.parent / Path(*p.parts[1:]))
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _resolve_expected_n_features(
    feature_list_path: Path | None = None,
    manifest_path: Path | None = None,
) -> int:
    """Resolve active feature count dynamically from artifacts/model_manifest.json or feature_list.json."""
    target_feat_path: Path | None = None
    if feature_list_path is not None and feature_list_path.exists():
        target_feat_path = feature_list_path
    else:
        m_path = manifest_path if manifest_path is not None else DEFAULT_MANIFEST_PATH
        target_feat_path = _resolve_feature_path_from_manifest(m_path)
        if target_feat_path is None and DEFAULT_FEATURE_LIST_PATH.exists():
            target_feat_path = DEFAULT_FEATURE_LIST_PATH

    if target_feat_path is not None and target_feat_path.exists():
        try:
            feats = json.loads(target_feat_path.read_text(encoding="utf-8"))
            if isinstance(feats, list) and len(feats) > 0:
                return len(feats)
        except Exception:
            pass

    return 59


EXPECTED_N_FEATURES = _resolve_expected_n_features()
EXPECTED_SHAP_ROWS = len(PROVINCES) * EXPECTED_N_FEATURES
REQUIRED_PRED_COLS = ["Province", "Datetime", "Predicted_PM25"]
REQUIRED_SHAP_COLS = [
    "Province",
    "target_datetime",
    "feature_name",
    "shap_value",
    "feature_value",
    "base_value",
    "predicted_pm25",
]
REQUIRED_HISTORY_COLS = [
    "origin_datetime",
    "target_datetime",
    "Province",
    "horizon_h",
    "predicted_pm25",
    "openmeteo_aq_pred",
    "persistence_pred",
]
REQUIRED_DASHBOARD_COLS = ["Datetime", "Province", "PM25", "is_predicted"]


def _resolve_now_bangkok_naive(
    now_th: pd.Timestamp | datetime | str | None = None,
) -> pd.Timestamp:
    if now_th is None:
        return pd.Timestamp(datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None))
    ts = pd.Timestamp(now_th)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(ZoneInfo(TIMEZONE)).tz_localize(None)
    return ts


def _to_bangkok_naive_series(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(ZoneInfo(TIMEZONE)).dt.tz_localize(None)
    return dt


def _is_false_mask(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series == False  # noqa: E712
    return series.astype(str).str.strip().str.lower().isin({"false", "0", "0.0"})


def _get_recent_actual_flags(
    dashboard_path: Path,
    errors: list[str],
    *,
    require_probabilistic: bool = False,
) -> tuple[dict[str, bool], pd.Timestamp | None, str | None]:
    recent_gt2: dict[str, bool] = {}
    if not dashboard_path.exists():
        errors.append(f"dashboard_data.csv not found: {dashboard_path}")
        return recent_gt2, None, None

    try:
        dash_df = pd.read_csv(dashboard_path)
    except Exception as exc:
        errors.append(f"Failed to read dashboard_data.csv ({dashboard_path}): {exc}")
        return recent_gt2, None, None

    missing_cols = [c for c in REQUIRED_DASHBOARD_COLS if c not in dash_df.columns]
    if missing_cols:
        errors.append(f"dashboard_data.csv missing required columns: {missing_cols}")
        return recent_gt2, None, None

    dash_df["Datetime"] = _to_bangkok_naive_series(dash_df["Datetime"])
    dash_df["PM25"] = pd.to_numeric(dash_df["PM25"], errors="coerce")

    present_provs = set(dash_df["Province"].dropna().unique())
    missing_provs = [p for p in PROVINCES if p not in present_provs]
    if missing_provs:
        errors.append(f"dashboard_data.csv missing provinces: {missing_provs}")

    is_actual = _is_false_mask(dash_df["is_predicted"])
    actual_df = dash_df[is_actual & dash_df["PM25"].notna() & dash_df["Datetime"].notna()]
    latest_actual_dt: pd.Timestamp | None = (
        pd.Timestamp(actual_df["Datetime"].max()) if not actual_df.empty else None
    )

    for prov in PROVINCES:
        prov_act = actual_df[actual_df["Province"] == prov].sort_values("Datetime")
        if prov_act.empty:
            recent_gt2[prov] = False
        else:
            recent_mean = float(prov_act["PM25"].tail(24).mean())
            recent_gt2[prov] = recent_mean > 2.0

    # Validate probabilistic contract on dashboard_data.csv when present or required
    present_prob = [c for c in PROBABILISTIC_PRED_COLS if c in dash_df.columns]
    dash_prob_tag = ""
    if require_probabilistic and not present_prob:
        errors.append(
            f"dashboard_data.csv missing required probabilistic columns: {list(PROBABILISTIC_PRED_COLS)}"
        )
    elif present_prob:
        missing_prob = [c for c in PROBABILISTIC_PRED_COLS if c not in dash_df.columns]
        if missing_prob:
            errors.append(f"dashboard_data.csv missing probabilistic columns: {missing_prob}")
        else:
            act_rows = dash_df[is_actual]
            if not act_rows.empty:
                non_null_act = [
                    c for c in PROBABILISTIC_PRED_COLS if act_rows[c].notna().any()
                ]
                if non_null_act:
                    errors.append(
                        f"dashboard_data.csv historical actual rows must have NaN for probabilistic columns, "
                        f"found non-null in: {non_null_act}"
                    )

            fore_rows = dash_df[~is_actual]
            if not fore_rows.empty:
                bands_ok = _validate_monotonic_bands(
                    fore_rows, "dashboard_data.csv (forecast rows)", errors
                )
                p37 = pd.to_numeric(fore_rows["prob_gt_37_5"], errors="coerce").to_numpy(dtype=float)
                p75 = pd.to_numeric(fore_rows["prob_gt_75_0"], errors="coerce").to_numpy(dtype=float)
                for pname, parr in (("prob_gt_37_5", p37), ("prob_gt_75_0", p75)):
                    if not np.isfinite(parr).all():
                        errors.append(f"dashboard_data.csv column '{pname}' has non-finite values on forecast rows")
                    elif ((parr < 0.05 - 1e-9) | (parr > 0.95 + 1e-9)).any():
                        errors.append(
                            f"dashboard_data.csv column '{pname}' has values outside [0.05, 0.95] on forecast rows"
                        )
                if np.isfinite(p37).all() and np.isfinite(p75).all() and (p75 > p37 + 1e-9).any():
                    errors.append("dashboard_data.csv violated prob_gt_75_0 <= prob_gt_37_5 on forecast rows")
                if bands_ok:
                    dash_prob_tag = ", probabilistic=v3"

    summary = (
        f"dashboard_data: {len(dash_df)} rows, latest_actual={latest_actual_dt}{dash_prob_tag}"
    )
    return recent_gt2, latest_actual_dt, summary


def _validate_monotonic_bands(
    df: pd.DataFrame,
    file_label: str,
    errors: list[str],
    *,
    tol: float = 1e-9,
) -> bool:
    """Verify finiteness, non-negativity, and monotonic nesting of the 5 calibrated bands."""
    arrays: dict[str, np.ndarray] = {}
    ok = True
    for col in MONOTONIC_BAND_COLS:
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            n_bad = int((~np.isfinite(arr)).sum())
            errors.append(f"{file_label} column '{col}' has {n_bad} non-finite values")
            ok = False
        arrays[col] = arr
    if not ok:
        return False

    if (arrays["ci90_lower"] < 0.0).any():
        n_neg = int((arrays["ci90_lower"] < 0.0).sum())
        errors.append(
            f"{file_label} has {n_neg} negative ci90_lower values (min={arrays['ci90_lower'].min():.4f})"
        )
        ok = False

    for lo_col, hi_col in zip(MONOTONIC_BAND_COLS[:-1], MONOTONIC_BAND_COLS[1:]):
        crossed = arrays[lo_col] > arrays[hi_col] + tol
        if crossed.any():
            n_cross = int(crossed.sum())
            errors.append(
                f"{file_label} violated monotonicity ({lo_col} > {hi_col}) on {n_cross} row(s)"
            )
            ok = False
    return ok


def _check_predictions_7d(
    pred_path: Path,
    recent_gt2: dict[str, bool],
    errors: list[str],
    *,
    require_probabilistic: bool = False,
    check_freshness: bool = False,
    now_ts: pd.Timestamp | None = None,
) -> str | None:
    if not pred_path.exists():
        errors.append(f"predictions_7d.csv not found: {pred_path}")
        return None

    try:
        pred_df = pd.read_csv(pred_path)
    except Exception as exc:
        errors.append(f"Failed to read predictions_7d.csv ({pred_path}): {exc}")
        return None

    missing_cols = [c for c in REQUIRED_PRED_COLS if c not in pred_df.columns]
    if missing_cols:
        errors.append(f"predictions_7d.csv missing required columns: {missing_cols}")
        return None

    if pred_df.empty:
        errors.append("predictions_7d.csv is empty (0 rows)")
        return None

    present_provs = set(pred_df["Province"].dropna().unique())
    missing_provs = [p for p in PROVINCES if p not in present_provs]
    if missing_provs:
        errors.append(f"predictions_7d.csv missing provinces: {missing_provs}")

    for prov in PROVINCES:
        if prov not in present_provs:
            continue
        cnt = int((pred_df["Province"] == prov).sum())
        if cnt < MIN_PRED_ROWS_PER_PROVINCE:
            errors.append(
                f"predictions_7d.csv has only {cnt} rows for {prov} "
                f"(expected >= {MIN_PRED_ROWS_PER_PROVINCE})"
            )
        elif cnt < 168:
            print(f"  [WARN] predictions_7d.csv has {cnt} rows (< 168h full 7d) for {prov}")

    if check_freshness and now_ts is not None:
        pred_dt = _to_bangkok_naive_series(pred_df["Datetime"])
        next_24h = pred_df[(pred_dt > now_ts) & (pred_dt <= now_ts + pd.Timedelta(hours=24))]
        if next_24h.empty:
            errors.append(
                f"predictions_7d.csv has no forecast rows in the next 24h after {now_ts}"
            )

    vals = pd.to_numeric(pred_df["Predicted_PM25"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        n_bad = int((~np.isfinite(vals)).sum())
        errors.append(f"predictions_7d.csv has {n_bad} non-finite Predicted_PM25 values")
        return None

    if (vals < 0.0).any():
        n_neg = int((vals < 0.0).sum())
        errors.append(
            f"predictions_7d.csv has {n_neg} negative Predicted_PM25 values (min={vals.min():.4f})"
        )

    overall_mean = float(vals.mean())
    if overall_mean <= 1.0:
        errors.append(
            f"predictions_7d.csv overall mean {overall_mean:.4f} <= 1.0 (possible collapse)"
        )

    if pred_df["Predicted_PM25"].nunique(dropna=True) <= 1:
        errors.append("predictions_7d.csv Predicted_PM25 values are all identical")

    for prov in PROVINCES:
        if prov not in present_provs:
            continue
        if recent_gt2.get(prov, False):
            prov_vals = pd.to_numeric(
                pred_df.loc[pred_df["Province"] == prov, "Predicted_PM25"],
                errors="coerce",
            ).to_numpy(dtype=float)
            if len(prov_vals) > 0 and float(np.max(prov_vals)) <= 0.0:
                errors.append(
                    f"predictions_7d.csv collapsed to all 0.0 for {prov} despite recent actual PM2.5 > 2.0"
                )

    prob_suffix = ""
    present_prob = [c for c in PROBABILISTIC_PRED_COLS if c in pred_df.columns]
    if require_probabilistic and not present_prob:
        errors.append(
            f"predictions_7d.csv missing required probabilistic columns: {list(PROBABILISTIC_PRED_COLS)}"
        )
    elif present_prob:
        missing_prob = [c for c in PROBABILISTIC_PRED_COLS if c not in pred_df.columns]
        if missing_prob:
            errors.append(f"predictions_7d.csv missing probabilistic columns: {missing_prob}")
        else:
            bands_ok = _validate_monotonic_bands(pred_df, "predictions_7d.csv", errors)
            p37 = pd.to_numeric(pred_df["prob_gt_37_5"], errors="coerce").to_numpy(dtype=float)
            p75 = pd.to_numeric(pred_df["prob_gt_75_0"], errors="coerce").to_numpy(dtype=float)
            for pname, parr in (("prob_gt_37_5", p37), ("prob_gt_75_0", p75)):
                if not np.isfinite(parr).all():
                    errors.append(f"predictions_7d.csv column '{pname}' has non-finite values")
                elif ((parr < 0.0) | (parr > 1.0)).any():
                    errors.append(f"predictions_7d.csv column '{pname}' has values outside [0.0, 1.0]")
            if np.isfinite(p37).all() and np.isfinite(p75).all() and (p75 > p37 + 1e-9).any():
                errors.append("predictions_7d.csv violated prob_gt_75_0 <= prob_gt_37_5")
            if bands_ok:
                prob_suffix = ", probabilistic=v3"

    return f"predictions_7d: {len(pred_df)} rows, mean={overall_mean:.2f}{prob_suffix}"


def _check_shap_latest(
    shap_path: Path,
    recent_gt2: dict[str, bool],
    errors: list[str],
    expected_n_features: int | None = None,
) -> str | None:
    if not shap_path.exists():
        errors.append(f"shap_latest.csv not found: {shap_path}")
        return None

    try:
        shap_df = pd.read_csv(shap_path)
    except Exception as exc:
        errors.append(f"Failed to read shap_latest.csv ({shap_path}): {exc}")
        return None

    missing_cols = [c for c in REQUIRED_SHAP_COLS if c not in shap_df.columns]
    if missing_cols:
        errors.append(f"shap_latest.csv missing required columns: {missing_cols}")
        return None

    n_features = (
        int(expected_n_features)
        if expected_n_features is not None
        else _resolve_expected_n_features()
    )
    expected_rows = len(PROVINCES) * n_features

    if len(shap_df) != expected_rows:
        errors.append(
            f"shap_latest.csv has {len(shap_df)} rows (expected {expected_rows} = {len(PROVINCES)} * {n_features})"
        )

    present_provs = set(shap_df["Province"].dropna().unique())
    missing_provs = [p for p in PROVINCES if p not in present_provs]
    if missing_provs:
        errors.append(f"shap_latest.csv missing provinces: {missing_provs}")

    for prov in PROVINCES:
        if prov in present_provs:
            cnt = int((shap_df["Province"] == prov).sum())
            if cnt != n_features:
                errors.append(
                    f"shap_latest.csv has {cnt} rows for {prov} (expected {n_features})"
                )

    if shap_df["target_datetime"].isna().any():
        n_null = int(shap_df["target_datetime"].isna().sum())
        errors.append(f"shap_latest.csv has {n_null} null target_datetime entries")
    else:
        parsed_dt = pd.to_datetime(shap_df["target_datetime"], errors="coerce")
        if parsed_dt.isna().any():
            n_bad_dt = int(parsed_dt.isna().sum())
            errors.append(f"shap_latest.csv has {n_bad_dt} unparseable target_datetime entries")

    for num_col in ("shap_value", "feature_value", "base_value", "predicted_pm25"):
        arr = pd.to_numeric(shap_df[num_col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            n_bad = int((~np.isfinite(arr)).sum())
            errors.append(f"shap_latest.csv column '{num_col}' has {n_bad} non-finite values")

    pred_vals = pd.to_numeric(shap_df["predicted_pm25"], errors="coerce").to_numpy(dtype=float)
    valid_preds = pred_vals[np.isfinite(pred_vals)]
    if len(valid_preds) > 0 and (valid_preds < 0.0).any():
        errors.append(
            f"shap_latest.csv has negative predicted_pm25 values (min={valid_preds.min():.4f})"
        )

    base_vals = pd.to_numeric(shap_df["base_value"], errors="coerce").to_numpy(dtype=float)
    valid_bv = base_vals[np.isfinite(base_vals)]
    if len(valid_bv) == 0 or not ((valid_bv >= 0.0) & (valid_bv <= 500.0)).all():
        bv_desc = f"[{valid_bv.min():.4f}, {valid_bv.max():.4f}]" if len(valid_bv) else "empty"
        errors.append(
            f"shap_latest.csv base_value out of expected range [0.0, 500.0]: {bv_desc}"
        )

    max_additivity_diff = 0.0
    for prov in PROVINCES:
        if prov not in present_provs:
            continue
        ps = shap_df[shap_df["Province"] == prov]
        if ps.empty:
            continue

        # TreeSHAP additivity per province
        bv_s = pd.to_numeric(ps["base_value"], errors="coerce")
        pred_s = pd.to_numeric(ps["predicted_pm25"], errors="coerce")
        sv_s = pd.to_numeric(ps["shap_value"], errors="coerce")
        if bv_s.notna().all() and pred_s.notna().all() and sv_s.notna().all():
            bv = float(bv_s.iloc[0])
            pred_pm25 = float(pred_s.iloc[0])
            shap_sum = float(sv_s.sum())
            recon = bv + shap_sum
            if pred_pm25 > 0.0:
                diff = abs(recon - pred_pm25)
                max_additivity_diff = max(max_additivity_diff, diff)
                if diff > 0.5:
                    errors.append(
                        f"shap_latest.csv failed TreeSHAP additivity for {prov}: "
                        f"base_value({bv:.3f}) + sum(shap)({shap_sum:.3f}) = {recon:.3f} "
                        f"vs predicted_pm25={pred_pm25:.3f} (diff={diff:.3f} > 0.5)"
                    )
            else:
                if recon > 0.5:
                    errors.append(
                        f"shap_latest.csv failed TreeSHAP additivity for clipped {prov}: "
                        f"base_value({bv:.3f}) + sum(shap)({shap_sum:.3f}) = {recon:.3f} > 0.5 "
                        f"when predicted_pm25={pred_pm25:.3f}"
                    )

        # PM2.5 lag/origin/baseline non-zero gate
        if recent_gt2.get(prov, False):
            feat_names = ps["feature_name"].astype(str)
            origin_vals = pd.to_numeric(
                ps.loc[feat_names.str.startswith("origin_pm25"), "feature_value"],
                errors="coerce",
            ).to_numpy(dtype=float)
            diurnal_vals = pd.to_numeric(
                ps.loc[feat_names == "diurnal_baseline_pm25", "feature_value"],
                errors="coerce",
            ).to_numpy(dtype=float)
            lag_vals = pd.to_numeric(
                ps.loc[feat_names.str.startswith("pm25_lag_"), "feature_value"],
                errors="coerce",
            ).to_numpy(dtype=float)
            roll_vals = pd.to_numeric(
                ps.loc[feat_names.str.startswith("pm25_roll_"), "feature_value"],
                errors="coerce",
            ).to_numpy(dtype=float)

            has_direct_feats = len(origin_vals) > 0 or len(diurnal_vals) > 0
            has_legacy_feats = len(lag_vals) > 0 or len(roll_vals) > 0

            if has_direct_feats:
                if len(origin_vals) == 0 or not (np.nan_to_num(origin_vals, nan=0.0) != 0.0).any():
                    errors.append(
                        f"shap_latest.csv origin_pm25* feature_values are all 0.0 for {prov} despite recent actuals > 2.0"
                    )
                if len(diurnal_vals) == 0 or not (np.nan_to_num(diurnal_vals, nan=0.0) != 0.0).any():
                    errors.append(
                        f"shap_latest.csv diurnal_baseline_pm25 feature_value is 0.0 for {prov} despite recent actuals > 2.0"
                    )
            elif has_legacy_feats:
                if len(lag_vals) == 0 or not (np.nan_to_num(lag_vals, nan=0.0) != 0.0).any():
                    errors.append(
                        f"shap_latest.csv pm25_lag_* feature_values are all 0.0 for {prov} despite recent actuals > 2.0"
                    )
                if len(roll_vals) == 0 or not (np.nan_to_num(roll_vals, nan=0.0) != 0.0).any():
                    errors.append(
                        f"shap_latest.csv pm25_roll_* feature_values are all 0.0 for {prov} despite recent actuals > 2.0"
                    )
            else:
                errors.append(
                    f"shap_latest.csv missing PM2.5 lag/origin/baseline features for {prov}"
                )

    bv_min = float(valid_bv.min()) if len(valid_bv) else float("nan")
    bv_max = float(valid_bv.max()) if len(valid_bv) else float("nan")
    return (
        f"shap_latest: {len(shap_df)} rows ({len(PROVINCES)}x{n_features}), "
        f"base_value=[{bv_min:.3f}, {bv_max:.3f}], max_shap_diff={max_additivity_diff:.2e}"
    )


def _check_predictions_history(
    history_path: Path,
    errors: list[str],
    *,
    require_probabilistic: bool = False,
    check_freshness: bool = False,
    max_age_hours: float = 36.0,
    now_ts: pd.Timestamp | None = None,
) -> str | None:
    if not history_path.exists():
        errors.append(f"predictions_history.csv not found: {history_path}")
        return None

    try:
        hist_df = pd.read_csv(history_path)
    except Exception as exc:
        errors.append(f"Failed to read predictions_history.csv ({history_path}): {exc}")
        return None

    missing_cols = [c for c in REQUIRED_HISTORY_COLS if c not in hist_df.columns]
    if missing_cols:
        errors.append(f"predictions_history.csv missing required columns: {missing_cols}")
        return None

    if hist_df.empty:
        errors.append("predictions_history.csv is empty (0 rows)")
        return None

    hist_df["origin_datetime"] = _to_bangkok_naive_series(hist_df["origin_datetime"])
    hist_df["target_datetime"] = _to_bangkok_naive_series(hist_df["target_datetime"])
    hist_df["horizon_h"] = pd.to_numeric(hist_df["horizon_h"], errors="coerce")
    hist_df["predicted_pm25"] = pd.to_numeric(hist_df["predicted_pm25"], errors="coerce")

    if hist_df["origin_datetime"].isna().any() or hist_df["target_datetime"].isna().any():
        errors.append("predictions_history.csv has invalid/null origin_datetime or target_datetime")
        return None

    preds = hist_df["predicted_pm25"].to_numpy(dtype=float)
    if not np.isfinite(preds).all() or (preds < 0.0).any():
        errors.append("predictions_history.csv contains non-finite or negative predicted_pm25")

    latest_origin = hist_df["origin_datetime"].max()
    latest = hist_df[hist_df["origin_datetime"] == latest_origin]
    if latest.empty:
        errors.append("predictions_history.csv latest origin slice is empty")
        return None

    if check_freshness and now_ts is not None:
        age_hours = (now_ts - latest_origin).total_seconds() / 3600.0
        if age_hours > float(max_age_hours):
            errors.append(
                f"predictions_history.csv latest origin ({latest_origin}) is stale "
                f"({age_hours:.1f}h > {float(max_age_hours):.1f}h)"
            )

    n_horizons = int(latest["horizon_h"].nunique(dropna=True))
    if n_horizons < 4:
        errors.append(
            f"predictions_history.csv latest origin ({latest_origin}) has only {n_horizons} distinct horizon_h values (expected >= 4)"
        )
    if require_probabilistic:
        present_h = {int(h) for h in latest["horizon_h"].dropna().unique()}
        missing_h = [h for h in HISTORY_HORIZONS if h not in present_h]
        if missing_h:
            errors.append(
                f"predictions_history.csv latest origin ({latest_origin}) missing expected horizons: {missing_h}"
            )

    if latest["predicted_pm25"].nunique(dropna=True) <= 1:
        errors.append(
            f"predictions_history.csv latest origin ({latest_origin}) has identical predicted_pm25 values across all rows"
        )
    else:
        collapsed_provs = [
            prov
            for prov, grp in latest.groupby("Province")
            if len(grp) >= 2 and grp["predicted_pm25"].nunique(dropna=True) <= 1
        ]
        if collapsed_provs:
            errors.append(
                f"predictions_history.csv latest origin ({latest_origin}) has identical predicted_pm25 across horizons for: {collapsed_provs}"
            )

    hist_prob_num_cols = [*MONOTONIC_BAND_COLS, "alpha_lo_used", "alpha_hi_used", "sigma_used"]
    present_hist_prob = [c for c in hist_prob_num_cols if c in latest.columns]
    has_prob_values = bool(present_hist_prob and latest[present_hist_prob].notna().any().any())
    if require_probabilistic and not has_prob_values:
        errors.append(
            f"predictions_history.csv latest origin ({latest_origin}) missing required probabilistic band values"
        )
    elif has_prob_values:
        req_hist_prob = ["horizon_bucket", *hist_prob_num_cols]
        missing_hp = [c for c in req_hist_prob if c not in latest.columns]
        if missing_hp:
            errors.append(
                f"predictions_history.csv latest origin ({latest_origin}) missing probabilistic columns: {missing_hp}"
            )
        else:
            if latest["horizon_bucket"].isna().any() or (latest["horizon_bucket"].astype(str).str.strip() == "").any():
                errors.append(
                    f"predictions_history.csv latest origin ({latest_origin}) has empty/null horizon_bucket"
                )
            _validate_monotonic_bands(
                latest, f"predictions_history.csv latest origin ({latest_origin})", errors
            )
            for a_col in ("alpha_lo_used", "alpha_hi_used"):
                a_arr = pd.to_numeric(latest[a_col], errors="coerce").to_numpy(dtype=float)
                if not np.isfinite(a_arr).all() or ((a_arr <= 0.0) | (a_arr >= 0.5)).any():
                    errors.append(
                        f"predictions_history.csv latest origin ({latest_origin}) has invalid '{a_col}' outside (0, 0.5)"
                    )
            sig_arr = pd.to_numeric(latest["sigma_used"], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(sig_arr).all() or (sig_arr <= 0.0).any():
                errors.append(
                    f"predictions_history.csv latest origin ({latest_origin}) has non-positive or non-finite 'sigma_used'"
                )

    return (
        f"predictions_history: {len(hist_df)} rows, latest_origin={latest_origin}, "
        f"horizons={n_horizons}"
    )


def _check_model_metrics(
    metrics_path: Path,
    errors: list[str],
) -> str | None:
    if not metrics_path.exists() or metrics_path.stat().st_size == 0:
        return None

    try:
        m_df = pd.read_csv(metrics_path)
    except Exception as exc:
        errors.append(f"Failed to read model_metrics.csv ({metrics_path}): {exc}")
        return None

    if m_df.empty:
        return None

    missing_cols = [c for c in REQUIRED_METRICS_COLS if c not in m_df.columns]
    if missing_cols:
        errors.append(f"model_metrics.csv missing required columns: {missing_cols}")
        return None

    n_arr = pd.to_numeric(m_df["n_samples"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(n_arr).all() or (n_arr < 1.0).any():
        errors.append("model_metrics.csv has invalid or non-positive n_samples")

    for col in ("mae_xgb", "rmse_xgb"):
        arr = pd.to_numeric(m_df[col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(arr).all() or (arr < 0.0).any():
            errors.append(f"model_metrics.csv has non-finite or negative '{col}'")

    bias_arr = pd.to_numeric(m_df["bias_xgb"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(bias_arr).all():
        errors.append("model_metrics.csv has non-finite 'bias_xgb'")

    for picp_col in ("picp_90", "picp_50"):
        if picp_col in m_df.columns:
            raw_non_null = m_df[picp_col].dropna()
            if not raw_non_null.empty:
                p_arr = pd.to_numeric(raw_non_null, errors="coerce").to_numpy(dtype=float)
                if not np.isfinite(p_arr).all() or ((p_arr < 0.0) | (p_arr > 1.0)).any():
                    errors.append(
                        f"model_metrics.csv column '{picp_col}' has values outside [0.0, 1.0]"
                    )

    for nonneg_col in ("mpiw_90", "winkler_90"):
        if nonneg_col in m_df.columns:
            raw_non_null = m_df[nonneg_col].dropna()
            if not raw_non_null.empty:
                v_arr = pd.to_numeric(raw_non_null, errors="coerce").to_numpy(dtype=float)
                if not np.isfinite(v_arr).all() or (v_arr < 0.0).any():
                    errors.append(
                        f"model_metrics.csv column '{nonneg_col}' has non-finite or negative values"
                    )

    return f"model_metrics: {len(m_df)} rows"


def _check_aci_state(
    aci_path: Path,
    errors: list[str],
    *,
    require_exists: bool = False,
) -> str | None:
    if not aci_path.exists():
        if require_exists:
            errors.append(f"aci_state.json not found: {aci_path}")
        return None

    try:
        state = json.loads(aci_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Failed to read aci_state.json ({aci_path}): {exc}")
        return None

    if not isinstance(state, dict) or not isinstance(state.get("provinces"), dict):
        errors.append(f"aci_state.json ({aci_path}) missing dict 'provinces'")
        return None

    try:
        alpha_min = float(state["alpha_min"])
        alpha_max = float(state["alpha_max"])
    except (KeyError, TypeError, ValueError):
        errors.append(f"aci_state.json ({aci_path}) missing valid alpha_min/alpha_max")
        return None

    if not (np.isfinite(alpha_min) and np.isfinite(alpha_max) and 0.0 < alpha_min < alpha_max < 0.5):
        errors.append(
            f"aci_state.json ({aci_path}) invalid alpha bounds: alpha_min={alpha_min}, alpha_max={alpha_max}"
        )
        return None

    provs_map = state["provinces"]
    bucket_names = [b_name for b_name, _, _ in HORIZON_BUCKETS]
    total_updates = 0
    checked_states = 0

    for prov in PROVINCES:
        b_map = provs_map.get(prov)
        if not isinstance(b_map, dict):
            errors.append(f"aci_state.json missing province '{prov}'")
            continue
        for b_name in bucket_names:
            entry = b_map.get(b_name)
            if not isinstance(entry, dict):
                errors.append(f"aci_state.json missing bucket '{b_name}' for '{prov}'")
                continue
            checked_states += 1

            for a_key in ("alpha_lo", "alpha_hi"):
                try:
                    a_val = float(entry[a_key])
                except (KeyError, TypeError, ValueError):
                    errors.append(f"aci_state.json invalid {a_key} for {prov}/{b_name}")
                    continue
                if not np.isfinite(a_val) or not (alpha_min - 1e-9 <= a_val <= alpha_max + 1e-9):
                    errors.append(
                        f"aci_state.json {prov}/{b_name} {a_key}={a_val} outside [{alpha_min}, {alpha_max}]"
                    )

            try:
                v_ema = float(entry["rolling_abs_residual_ema"])
            except (KeyError, TypeError, ValueError):
                errors.append(f"aci_state.json invalid rolling_abs_residual_ema for {prov}/{b_name}")
            else:
                if not np.isfinite(v_ema) or v_ema <= 0.0:
                    errors.append(
                        f"aci_state.json {prov}/{b_name} rolling_abs_residual_ema={v_ema} <= 0"
                    )

            n_upd = entry.get("n_updates")
            if isinstance(n_upd, bool) or not isinstance(n_upd, int) or n_upd < 0:
                errors.append(f"aci_state.json {prov}/{b_name} invalid n_updates={n_upd!r}")
            else:
                total_updates += n_upd

            r_picp = entry.get("rolling_picp_90")
            if r_picp is not None:
                try:
                    picp_val = float(r_picp)
                except (TypeError, ValueError):
                    errors.append(f"aci_state.json invalid rolling_picp_90 for {prov}/{b_name}")
                else:
                    if not np.isfinite(picp_val) or not (0.0 <= picp_val <= 1.0):
                        errors.append(
                            f"aci_state.json {prov}/{b_name} rolling_picp_90={picp_val} outside [0, 1]"
                        )

    return f"aci_state: {checked_states} states (total_updates={total_updates})"


def _check_firms_status(
    status_path: Path,
    errors: list[str],
    *,
    strict_firms: bool = False,
) -> str | None:
    if not status_path.exists():
        if strict_firms:
            errors.append(f"firms_status.json not found: {status_path}")
        return None

    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Failed to parse firms_status.json ({status_path}): {exc}")
        return None

    if not isinstance(payload, dict):
        errors.append("firms_status.json root must be a JSON object")
        return None

    status = payload.get("status")
    if status not in {"ok", "fallback_ok", "error"}:
        errors.append(
            f"firms_status.json invalid status={status!r} (expected ok/fallback_ok/error)"
        )
        return None

    src = payload.get("source") or "none"
    rows = payload.get("rows", 0)
    err_txt = payload.get("error")
    if status == "error":
        if strict_firms:
            errors.append(f"firms_status.json reports FIRMS failure: {err_txt}")
        else:
            print(f"  [WARN] firms_status: error ({err_txt})")
        return "firms_status: error (soft-warn)"

    return f"firms_status: {status} (source={src}, rows={rows})"


def _check_thai_obs_status(
    status_path: Path,
    errors: list[str],
    *,
    strict_thai_obs: bool = False,
) -> str | None:
    if not status_path.exists():
        if strict_thai_obs:
            errors.append(f"thai_obs_status.json not found: {status_path}")
        return None

    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Failed to parse thai_obs_status.json ({status_path}): {exc}")
        return None

    if not isinstance(payload, dict):
        errors.append("thai_obs_status.json root must be a JSON object")
        return None

    status = payload.get("status")
    if status not in {"ok", "partial", "error"}:
        errors.append(
            f"thai_obs_status.json invalid status={status!r} (expected ok/partial/error)"
        )
        return None

    raw_air = payload.get("air4thai")
    raw_gis = payload.get("gistda")
    air_info: dict[str, object] = raw_air if isinstance(raw_air, dict) else {}
    gis_info: dict[str, object] = raw_gis if isinstance(raw_gis, dict) else {}
    air_st = air_info.get("status", "unknown")
    gis_st = gis_info.get("status", "unknown")

    if status == "error":
        msg = (
            f"air4thai={air_info.get('error') or air_st}, "
            f"gistda={gis_info.get('error') or gis_st}"
        )
        if strict_thai_obs:
            errors.append(f"thai_obs_status.json reports total failure: {msg}")
        else:
            print(f"  [WARN] thai_obs_status: error ({msg})")
        return "thai_obs_status: error (soft-warn)"

    if status == "partial":
        print(f"  [WARN] thai_obs_status: partial (air4thai={air_st}, gistda={gis_st})")
        return f"thai_obs_status: partial (air4thai={air_st}, gistda={gis_st})"

    return (
        f"thai_obs_status: ok (air4thai_fresh={air_info.get('stations_fresh', 0)}, "
        f"gistda_provs={gis_info.get('provinces_matched', 0)})"
    )


def _check_thai_obs_csvs(
    obs_path: Path,
    stations_path: Path,
    val_metrics_path: Path,
    errors: list[str],
) -> str | None:
    checked_parts: list[str] = []
    if obs_path.exists() and obs_path.stat().st_size > 0:
        try:
            obs_df = pd.read_csv(obs_path)
        except Exception as exc:
            errors.append(f"Failed to read thai_observations.csv ({obs_path}): {exc}")
        else:
            req = {"obs_date", "Province"}
            if not req.issubset(obs_df.columns):
                errors.append(
                    f"thai_observations.csv missing required columns: {sorted(req - set(obs_df.columns))}"
                )
            else:
                for col in (
                    "air4thai_primary_pm25",
                    "air4thai_median_pm25",
                    "air4thai_max_pm25",
                    "gistda_pm25_1h",
                    "gistda_pm25_24h",
                ):
                    if col in obs_df.columns:
                        vals = pd.to_numeric(obs_df[col], errors="coerce").dropna()
                        if not vals.empty and ((~np.isfinite(vals)).any() or (vals < 0.0).any()):
                            errors.append(
                                f"thai_observations.csv has negative or non-finite values in {col}"
                            )
                checked_parts.append(f"obs={len(obs_df)}")

    if stations_path.exists() and stations_path.stat().st_size > 0:
        try:
            stn_df = pd.read_csv(stations_path)
        except Exception as exc:
            errors.append(f"Failed to read air4thai_stations_latest.csv ({stations_path}): {exc}")
        else:
            req_stn = {"Province", "station_id", "is_fresh", "pm25_24h"}
            if not req_stn.issubset(stn_df.columns):
                errors.append(
                    f"air4thai_stations_latest.csv missing columns: {sorted(req_stn - set(stn_df.columns))}"
                )
            else:
                vals = pd.to_numeric(stn_df["pm25_24h"], errors="coerce").dropna()
                if not vals.empty and ((~np.isfinite(vals)).any() or (vals < 0.0).any()):
                    errors.append("air4thai_stations_latest.csv has negative/non-finite pm25_24h")
                checked_parts.append(f"stations={len(stn_df)}")

    if val_metrics_path.exists() and val_metrics_path.stat().st_size > 0:
        try:
            val_df = pd.read_csv(val_metrics_path)
        except Exception as exc:
            errors.append(
                f"Failed to read thai_validation_metrics.csv ({val_metrics_path}): {exc}"
            )
        else:
            req_val = {"obs_date", "Province"}
            if not req_val.issubset(val_df.columns):
                errors.append(
                    f"thai_validation_metrics.csv missing columns: {sorted(req_val - set(val_df.columns))}"
                )
            else:
                for col in (
                    "abs_err_xgb_vs_air4thai_primary",
                    "abs_err_cams_vs_air4thai_primary",
                    "abs_err_xgb_vs_gistda_24h",
                ):
                    if col in val_df.columns:
                        vals = pd.to_numeric(val_df[col], errors="coerce").dropna()
                        if not vals.empty and ((~np.isfinite(vals)).any() or (vals < 0.0).any()):
                            errors.append(
                                f"thai_validation_metrics.csv has invalid values in {col}"
                            )
                checked_parts.append(f"val_rows={len(val_df)}")

    return f"thai_obs_csvs: {', '.join(checked_parts)}" if checked_parts else None


def run_sanity_checks(
    pred_path: Path | str | None = None,
    shap_path: Path | str | None = None,
    history_path: Path | str | None = None,
    dashboard_path: Path | str | None = None,
    *,
    expected_n_features: int | None = None,
    feature_list_path: Path | str | None = None,
    manifest_path: Path | str | None = None,
    aci_state_path: Path | str | None = None,
    metrics_path: Path | str | None = None,
    firms_status_path: Path | str | None = None,
    thai_obs_status_path: Path | str | None = None,
    check_freshness: bool = False,
    max_age_hours: float = 36.0,
    require_probabilistic: bool = False,
    strict_firms: bool = False,
    strict_thai_obs: bool = False,
    now_th: pd.Timestamp | datetime | str | None = None,
) -> bool:
    """
    Validate predictions_7d.csv, shap_latest.csv, predictions_history.csv, dashboard_data.csv,
    model_metrics.csv (when present), predictions/aci_state.json, and firms_status.json (when present).
    Returns True if all checks pass, False otherwise (printing diagnostics).
    """
    pred_p = Path(pred_path) if pred_path is not None else DEFAULT_PRED_PATH
    shap_p = Path(shap_path) if shap_path is not None else DEFAULT_SHAP_PATH
    history_p = Path(history_path) if history_path is not None else DEFAULT_HISTORY_PATH
    dashboard_p = (
        Path(dashboard_path) if dashboard_path is not None else DEFAULT_DASHBOARD_PATH
    )
    now_ts = _resolve_now_bangkok_naive(now_th) if check_freshness else None

    n_features = (
        int(expected_n_features)
        if expected_n_features is not None
        else _resolve_expected_n_features(
            Path(feature_list_path) if feature_list_path is not None else None,
            Path(manifest_path) if manifest_path is not None else None,
        )
    )

    errors: list[str] = []
    recent_gt2, latest_actual_dt, dash_summary = _get_recent_actual_flags(
        dashboard_p,
        errors,
        require_probabilistic=require_probabilistic,
    )
    if check_freshness and now_ts is not None:
        if latest_actual_dt is None:
            errors.append("dashboard_data.csv has no valid actual timestamps for freshness check")
        else:
            act_age_h = (now_ts - latest_actual_dt).total_seconds() / 3600.0
            if act_age_h > float(max_age_hours):
                errors.append(
                    f"dashboard_data.csv latest actual ({latest_actual_dt}) is stale "
                    f"({act_age_h:.1f}h > {float(max_age_hours):.1f}h)"
                )

    pred_summary = _check_predictions_7d(
        pred_p,
        recent_gt2,
        errors,
        require_probabilistic=require_probabilistic,
        check_freshness=check_freshness,
        now_ts=now_ts,
    )
    shap_summary = _check_shap_latest(
        shap_p,
        recent_gt2,
        errors,
        expected_n_features=n_features,
    )
    hist_summary = _check_predictions_history(
        history_p,
        errors,
        require_probabilistic=require_probabilistic,
        check_freshness=check_freshness,
        max_age_hours=max_age_hours,
        now_ts=now_ts,
    )

    metrics_summary: str | None = None
    if metrics_path is not None:
        metrics_summary = _check_model_metrics(Path(metrics_path), errors)
    elif pred_path is None and history_path is None and DEFAULT_METRICS_PATH.exists():
        metrics_summary = _check_model_metrics(DEFAULT_METRICS_PATH, errors)

    aci_summary: str | None = None
    if aci_state_path is not None:
        aci_summary = _check_aci_state(Path(aci_state_path), errors, require_exists=True)
    elif require_probabilistic:
        aci_summary = _check_aci_state(DEFAULT_ACI_STATE_PATH, errors, require_exists=True)
    elif pred_path is None and history_path is None and DEFAULT_ACI_STATE_PATH.exists():
        aci_summary = _check_aci_state(DEFAULT_ACI_STATE_PATH, errors, require_exists=False)

    firms_summary: str | None = None
    if firms_status_path is not None:
        firms_summary = _check_firms_status(
            Path(firms_status_path), errors, strict_firms=strict_firms
        )
    elif strict_firms:
        firms_summary = _check_firms_status(
            DEFAULT_FIRMS_STATUS_PATH, errors, strict_firms=True
        )
    elif (
        pred_path is None
        and history_path is None
        and dashboard_path is None
        and DEFAULT_FIRMS_STATUS_PATH.exists()
    ):
        firms_summary = _check_firms_status(
            DEFAULT_FIRMS_STATUS_PATH, errors, strict_firms=False
        )

    thai_status_summary: str | None = None
    if thai_obs_status_path is not None:
        thai_status_summary = _check_thai_obs_status(
            Path(thai_obs_status_path), errors, strict_thai_obs=strict_thai_obs
        )
    elif strict_thai_obs:
        thai_status_summary = _check_thai_obs_status(
            DEFAULT_THAI_OBS_STATUS_PATH, errors, strict_thai_obs=True
        )
    elif (
        pred_path is None
        and history_path is None
        and dashboard_path is None
        and DEFAULT_THAI_OBS_STATUS_PATH.exists()
    ):
        thai_status_summary = _check_thai_obs_status(
            DEFAULT_THAI_OBS_STATUS_PATH, errors, strict_thai_obs=False
        )

    thai_csv_summary: str | None = None
    if pred_path is None and history_path is None and dashboard_path is None:
        thai_csv_summary = _check_thai_obs_csvs(
            DEFAULT_THAI_OBS_PATH,
            DEFAULT_AIR4THAI_STATIONS_PATH,
            DEFAULT_THAI_VAL_METRICS_PATH,
            errors,
        )

    if errors:
        print(f"Sanity check FAILED ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  [FAIL] {err}")
        return False

    print("Sanity check PASSED:")
    for item in (
        dash_summary,
        pred_summary,
        shap_summary,
        hist_summary,
        metrics_summary,
        aci_summary,
        firms_summary,
        thai_status_summary,
        thai_csv_summary,
    ):
        if item:
            print(f"  [PASS] {item}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run post-prediction sanity checks on PM2.5 pipeline outputs."
    )
    parser.add_argument("--pred-path", type=Path, default=None)
    parser.add_argument("--shap-path", type=Path, default=None)
    parser.add_argument("--history-path", type=Path, default=None)
    parser.add_argument("--dashboard-path", type=Path, default=None)
    parser.add_argument("--metrics-path", type=Path, default=None)
    parser.add_argument("--feature-list-path", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--aci-state-path", type=Path, default=None)
    parser.add_argument("--firms-status-path", type=Path, default=None)
    parser.add_argument("--thai-obs-status-path", type=Path, default=None)
    parser.add_argument(
        "--check-freshness",
        action="store_true",
        help="Fail if latest actual/origin lags current Bangkok time beyond --max-age-hours.",
    )
    parser.add_argument(
        "--max-age-hours",
        type=float,
        default=36.0,
        help="Maximum allowed age in hours when --check-freshness is enabled (default: 36).",
    )
    parser.add_argument(
        "--require-probabilistic",
        action="store_true",
        help="Fail if v3 probabilistic columns, horizons, or aci_state.json are missing.",
    )
    parser.add_argument(
        "--strict-firms",
        action="store_true",
        help="Fail if firms_status.json is missing or reports status='error'.",
    )
    parser.add_argument(
        "--strict-thai-obs",
        action="store_true",
        help="Fail if thai_obs_status.json is missing or reports status='error'.",
    )
    args = parser.parse_args(argv)

    passed = run_sanity_checks(
        pred_path=args.pred_path,
        shap_path=args.shap_path,
        history_path=args.history_path,
        dashboard_path=args.dashboard_path,
        metrics_path=args.metrics_path,
        feature_list_path=args.feature_list_path,
        manifest_path=args.manifest_path,
        aci_state_path=args.aci_state_path,
        firms_status_path=args.firms_status_path,
        thai_obs_status_path=args.thai_obs_status_path,
        check_freshness=args.check_freshness,
        max_age_hours=args.max_age_hours,
        require_probabilistic=args.require_probabilistic,
        strict_firms=args.strict_firms,
        strict_thai_obs=args.strict_thai_obs,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
