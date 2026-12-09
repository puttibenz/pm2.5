"""Post-prediction sanity checks for the PM2.5 forecasting pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.config import PROVINCES
except ImportError:  # pragma: no cover - fallback when app/ is directly on sys.path
    from config import PROVINCES

DEFAULT_PRED_PATH = REPO_ROOT / "predictions" / "predictions_7d.csv"
DEFAULT_SHAP_PATH = REPO_ROOT / "data" / "processed" / "shap_latest.csv"
DEFAULT_HISTORY_PATH = REPO_ROOT / "predictions" / "predictions_history.csv"
DEFAULT_DASHBOARD_PATH = REPO_ROOT / "data" / "processed" / "dashboard_data.csv"
DEFAULT_FEATURE_LIST_PATH = REPO_ROOT / "artifacts" / "feature_list.json"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "artifacts" / "model_manifest.json"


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


def _is_false_mask(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series == False  # noqa: E712
    return series.astype(str).str.strip().str.lower().isin({"false", "0", "0.0"})


def _get_recent_actual_flags(
    dashboard_path: Path,
    errors: list[str],
) -> dict[str, bool]:
    recent_gt2: dict[str, bool] = {}
    if not dashboard_path.exists():
        errors.append(f"dashboard_data.csv not found: {dashboard_path}")
        return recent_gt2

    try:
        dash_df = pd.read_csv(dashboard_path)
    except Exception as exc:
        errors.append(f"Failed to read dashboard_data.csv ({dashboard_path}): {exc}")
        return recent_gt2

    missing_cols = [c for c in REQUIRED_DASHBOARD_COLS if c not in dash_df.columns]
    if missing_cols:
        errors.append(f"dashboard_data.csv missing required columns: {missing_cols}")
        return recent_gt2

    dash_df["Datetime"] = pd.to_datetime(dash_df["Datetime"], errors="coerce")
    dash_df["PM25"] = pd.to_numeric(dash_df["PM25"], errors="coerce")

    actual_df = dash_df[_is_false_mask(dash_df["is_predicted"]) & dash_df["PM25"].notna()]
    for prov in PROVINCES:
        prov_act = actual_df[actual_df["Province"] == prov].sort_values("Datetime")
        if prov_act.empty:
            recent_gt2[prov] = False
        else:
            recent_mean = float(prov_act["PM25"].tail(24).mean())
            recent_gt2[prov] = recent_mean > 2.0

    return recent_gt2


def _check_predictions_7d(
    pred_path: Path,
    recent_gt2: dict[str, bool],
    errors: list[str],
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
        if cnt < 100:
            errors.append(
                f"predictions_7d.csv has only {cnt} rows for {prov} (expected >= 100)"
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

    return f"predictions_7d: {len(pred_df)} rows, mean={overall_mean:.2f}"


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

    hist_df["origin_datetime"] = pd.to_datetime(hist_df["origin_datetime"], errors="coerce")
    hist_df["target_datetime"] = pd.to_datetime(hist_df["target_datetime"], errors="coerce")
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

    n_horizons = int(latest["horizon_h"].nunique(dropna=True))
    if n_horizons < 4:
        errors.append(
            f"predictions_history.csv latest origin ({latest_origin}) has only {n_horizons} distinct horizon_h values (expected >= 4)"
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

    return (
        f"predictions_history: {len(hist_df)} rows, latest_origin={latest_origin}, "
        f"horizons={n_horizons}"
    )


def run_sanity_checks(
    pred_path: Path | str | None = None,
    shap_path: Path | str | None = None,
    history_path: Path | str | None = None,
    dashboard_path: Path | str | None = None,
    *,
    expected_n_features: int | None = None,
    feature_list_path: Path | str | None = None,
    manifest_path: Path | str | None = None,
) -> bool:
    """
    Validate predictions_7d.csv, shap_latest.csv, predictions_history.csv, and dashboard_data.csv.
    Returns True if all checks pass, False otherwise (printing diagnostics).
    """
    pred_p = Path(pred_path) if pred_path is not None else DEFAULT_PRED_PATH
    shap_p = Path(shap_path) if shap_path is not None else DEFAULT_SHAP_PATH
    history_p = Path(history_path) if history_path is not None else DEFAULT_HISTORY_PATH
    dashboard_p = (
        Path(dashboard_path) if dashboard_path is not None else DEFAULT_DASHBOARD_PATH
    )

    n_features = (
        int(expected_n_features)
        if expected_n_features is not None
        else _resolve_expected_n_features(
            Path(feature_list_path) if feature_list_path is not None else None,
            Path(manifest_path) if manifest_path is not None else None,
        )
    )

    errors: list[str] = []
    recent_gt2 = _get_recent_actual_flags(dashboard_p, errors)
    pred_summary = _check_predictions_7d(pred_p, recent_gt2, errors)
    shap_summary = _check_shap_latest(
        shap_p,
        recent_gt2,
        errors,
        expected_n_features=n_features,
    )
    hist_summary = _check_predictions_history(history_p, errors)

    if errors:
        print(f"Sanity check FAILED ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  [FAIL] {err}")
        return False

    print("Sanity check PASSED:")
    for item in (pred_summary, shap_summary, hist_summary):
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
    parser.add_argument("--feature-list-path", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    args = parser.parse_args(argv)

    passed = run_sanity_checks(
        pred_path=args.pred_path,
        shap_path=args.shap_path,
        history_path=args.history_path,
        dashboard_path=args.dashboard_path,
        feature_list_path=args.feature_list_path,
        manifest_path=args.manifest_path,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
