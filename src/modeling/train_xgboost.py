"""Train and benchmark Phase 2 PM2.5 XGBoost models across all 8 northern Thai provinces.

Supports four CLI modes:
  - ``--mode recursive``: Candidate A — 8-province 1-step recursive model
  - ``--mode residual_recursive``: Candidate B — 8-province 1-step residual
    (PM2.5(t) - PM2.5(t - 24h)) recursive model
  - ``--mode direct_residual``: Candidate C — 5 horizon-bucket direct residual models
    predicting PM2.5(t0 + h) - diurnal_baseline(t0, h)
  - ``--mode benchmark [--promote]``: Train all 3 candidates strictly on Train/Val
    (zero test leakage), evaluate fairly on the 2025 rolling-origin backtest
    (358 origins x 8 provinces = 2,864 trajectories), enforce the Promotion Gate
    (beat Diurnal Persistence MAE on Day 1, Day 3, and Day 7 AND keep artifacts <= 15 MB),
    and optionally promote the winner to ``artifacts/`` and update ``backtest_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import PROVINCE_LABELS, PROVINCE_MEAN_MAP, PROVINCES  # noqa: E402
from src.modeling.evaluate import (  # noqa: E402
    DEFAULT_OUTPUT_JSON,
    TEST_START,
    TRAIN_END,
    VAL_END,
    evaluate_direct_2025,
    evaluate_direct_one_step,
    evaluate_one_step,
    evaluate_recursive_2025,
)
from src.preprocessing.build_features import (  # noqa: E402
    ALL_FEATURES,
    DIRECT_FEATURES,
    HORIZON_BUCKETS,
    TARGET,
    build_direct_matrix_from_arrays,
    build_features_batch,
    prepare_direct_feature_arrays,
    resolve_merged_dataset_path,
)

DEFAULT_DATA_PATH = resolve_merged_dataset_path(REPO_ROOT)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts"
MAX_ARTIFACT_BYTES = 15 * 1024 * 1024  # 15 MiB promotion gate

DIRECT_TRAIN_HORIZONS: dict[str, np.ndarray] = {
    "h1_6": np.array([1, 2, 3, 4, 5, 6], dtype=int),
    "h7_24": np.array([7, 9, 11, 13, 15, 17, 19, 21, 23, 24], dtype=int),
    "h25_48": np.arange(25, 49, 2, dtype=int),
    "h49_72": np.arange(49, 73, 2, dtype=int),
    "h73_168": np.arange(73, 169, 4, dtype=int),
}


def _resolve_path(path: Path | str) -> Path:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        candidate = REPO_ROOT / p
        if candidate.exists():
            return candidate
    return p


def _resolve_output_dir(output_dir: Path | str) -> Path:
    p = Path(output_dir)
    if not p.is_absolute():
        return REPO_ROOT / p
    return p


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute clipped (>= 0) regression metrics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_clipped = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    mae = float(mean_absolute_error(y_true_arr, y_pred_clipped))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_clipped)))
    r2 = float(r2_score(y_true_arr, y_pred_clipped))
    mape = float(np.mean(np.abs((y_true_arr - y_pred_clipped) / (y_true_arr + 1e-8))) * 100.0)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "n_samples": int(len(y_true_arr)),
    }


def load_and_split_data(
    data_path: Path,
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load merged hourly dataset and split temporally into train, val, and test."""
    df = pd.read_csv(data_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["date"] = df["Datetime"].dt.normalize()
    df = df.sort_values(["Province", "Datetime"]).reset_index(drop=True)

    df_train_raw = df[df["Datetime"] <= train_end].copy()
    df_val_raw = df[(df["Datetime"] > train_end) & (df["Datetime"] <= val_end)].copy()
    df_test_raw = df[df["Datetime"] > val_end].copy()
    return df, df_train_raw, df_val_raw, df_test_raw


def fit_encoders(df_train_raw: pd.DataFrame) -> tuple[dict[str, float], LabelEncoder]:
    """Fit province LabelEncoder and target mean encoding strictly on the train split."""
    le = LabelEncoder()
    le.fit(df_train_raw["Province"])
    province_mean_map: dict[str, float] = (
        df_train_raw.groupby("Province")[TARGET].mean().astype(float).to_dict()
    )

    fitted_labels = {prov: int(le.transform([prov])[0]) for prov in sorted(le.classes_)}
    labels_match = fitted_labels == PROVINCE_LABELS
    means_match = set(province_mean_map.keys()) == set(PROVINCE_MEAN_MAP.keys()) and all(
        np.isclose(province_mean_map[p], PROVINCE_MEAN_MAP[p], rtol=1e-12, atol=1e-12)
        for p in province_mean_map
    )
    print(f"  Encoder consistency with app.config -> labels={labels_match}, target_means={means_match}")
    if not (labels_match and means_match):
        print("  WARN: Fitted encoders differ from app.config constants (dataset may have changed).")

    return province_mean_map, le


def _build_1step_features(
    df_train_raw: pd.DataFrame,
    df_val_raw: pd.DataFrame,
    province_mean_map: Mapping[str, float],
    le: LabelEncoder,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_train_feat = build_features_batch(
        df_train_raw,
        history_df=None,
        province_mean_map=province_mean_map,
        province_labels=le,
    ).dropna(subset=ALL_FEATURES).reset_index(drop=True)

    df_val_feat = build_features_batch(
        df_val_raw,
        history_df=df_train_raw,
        province_mean_map=province_mean_map,
        province_labels=le,
    ).dropna(subset=ALL_FEATURES).reset_index(drop=True)
    return df_train_feat, df_val_feat


def train_recursive_candidate(
    df_train_feat: pd.DataFrame,
    df_val_feat: pd.DataFrame,
    *,
    is_residual: bool = False,
) -> tuple[XGBRegressor, dict[str, Any]]:
    """Train Candidate A (recursive) or Candidate B (residual_recursive) strictly on Train/Val."""
    X_train = df_train_feat[ALL_FEATURES]
    X_val = df_val_feat[ALL_FEATURES]
    if is_residual:
        y_train = df_train_feat[TARGET] - df_train_feat["pm25_lag_24h"]
        y_val = df_val_feat[TARGET] - df_val_feat["pm25_lag_24h"]
    else:
        y_train = df_train_feat[TARGET]
        y_val = df_val_feat[TARGET]

    model = XGBRegressor(
        n_estimators=1000,
        max_depth=6,
        min_child_weight=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        colsample_bylevel=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        gamma=0.1,
        early_stopping_rounds=50,
        eval_metric="mae",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    t0 = time.time()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )
    elapsed = time.time() - t0
    info = {
        "best_iteration": int(model.best_iteration),
        "best_val_mae": float(model.best_score),
        "train_seconds": round(elapsed, 2),
    }
    return model, info


def train_direct_residual_candidate(
    prep: Mapping[str, Any],
    province_mean_map: Mapping[str, float],
    le: LabelEncoder,
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
) -> tuple[dict[str, XGBRegressor], dict[str, Any]]:
    """Train Candidate C: 5 horizon-bucket Direct Residual models strictly on Train/Val."""
    dt_index: pd.DatetimeIndex = prep["dt_index"]
    dt_to_pos = pd.Series(np.arange(len(dt_index)), index=dt_index)
    province_labels = {prov: int(le.transform([prov])[0]) for prov in le.classes_}

    # Strictly non-overlapping temporal boundaries:
    # - Train origins end at train_end - 168h so t0 + h <= train_end (zero Val/Test leakage)
    # - Val origins span [train_end + 1h .. val_end - 168h] so t0 + h <= val_end (zero Test leakage)
    tr_start = pd.Timestamp(dt_index[168])
    tr_last_orig = pd.Timestamp(train_end) - pd.Timedelta(hours=168)
    va_start = (pd.Timestamp(train_end) + pd.Timedelta(hours=1)).floor("D")
    if va_start <= pd.Timestamp(train_end):
        va_start += pd.Timedelta(days=1)
    va_last_orig = (pd.Timestamp(val_end) - pd.Timedelta(hours=168)).floor("D")

    tr_origins = pd.date_range(start=tr_start, end=tr_last_orig, freq="6h")
    va_origins = pd.date_range(start=va_start, end=va_last_orig, freq="D")
    tr_pos = dt_to_pos.loc[tr_origins].to_numpy(dtype=int)
    va_pos = dt_to_pos.loc[va_origins].to_numpy(dtype=int)

    models: dict[str, XGBRegressor] = {}
    bucket_info: dict[str, Any] = {}
    t_all = time.time()

    for b_name, h_lo, h_hi in HORIZON_BUCKETS:
        t_b = time.time()
        h_tr = DIRECT_TRAIN_HORIZONS[b_name]
        h_va = np.arange(h_lo, h_hi + 1, dtype=int)

        X_tr, y_tr, _, _ = build_direct_matrix_from_arrays(
            prep,
            tr_pos,
            h_tr,
            province_mean_map=province_mean_map,
            province_labels=province_labels,
            feature_list=DIRECT_FEATURES,
            use_proxy_for_future_day=True,
            dtype=np.float32,
        )
        X_va, y_va, yt_va, db_va = build_direct_matrix_from_arrays(
            prep,
            va_pos,
            h_va,
            province_mean_map=province_mean_map,
            province_labels=province_labels,
            feature_list=DIRECT_FEATURES,
            use_proxy_for_future_day=True,
            dtype=np.float32,
        )

        model = XGBRegressor(
            objective="reg:absoluteerror",
            eval_metric="mae",
            n_estimators=500,
            max_depth=5,
            min_child_weight=25,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            colsample_bylevel=0.8,
            reg_alpha=0.5,
            reg_lambda=5.0,
            early_stopping_rounds=40,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )
        pred_va = np.clip(db_va + model.predict(X_va), 0.0, None)
        val_mae = float(mean_absolute_error(yt_va, pred_va))
        val_rmse = float(np.sqrt(mean_squared_error(yt_va, pred_va)))
        val_diurnal_mae = float(mean_absolute_error(yt_va, db_va))

        models[b_name] = model
        bucket_info[b_name] = {
            "horizons": [int(h_lo), int(h_hi)],
            "n_train_rows": int(len(X_tr)),
            "n_val_rows": int(len(X_va)),
            "best_iteration": int(model.best_iteration),
            "val_mae": val_mae,
            "val_rmse": val_rmse,
            "val_diurnal_mae": val_diurnal_mae,
            "train_seconds": round(time.time() - t_b, 2),
        }
        print(
            f"  [{b_name:7s}] h={h_lo:3d}..{h_hi:3d} | iter={model.best_iteration:3d} | "
            f"Val MAE={val_mae:.3f} (Diurnal {val_diurnal_mae:.3f}) | "
            f"RMSE={val_rmse:.3f} | {bucket_info[b_name]['train_seconds']:.1f}s"
        )

    summary = {
        "n_train_origins": int(len(tr_origins)),
        "n_val_origins": int(len(va_origins)),
        "total_train_seconds": round(time.time() - t_all, 2),
        "buckets": bucket_info,
    }
    return models, summary


def _measure_artifact_bytes(models_payload: Mapping[str, XGBRegressor], feature_list: list[str]) -> int:
    """Measure serialized JSON footprint in bytes using a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        total = 0
        feat_p = tmp / "feature_list.json"
        feat_p.write_text(
            json.dumps(feature_list, indent=2, ensure_ascii=False),
            encoding="utf-8",
            newline="\n",
        )
        total += feat_p.stat().st_size
        for name, model in models_payload.items():
            m_p = tmp / f"xgb_{name}.ubj"
            model.save_model(str(m_p))
            total += m_p.stat().st_size
        return total


def save_promoted_artifacts(
    model_type: str,
    models_payload: Mapping[str, XGBRegressor],
    feature_list: list[str],
    output_dir: Path,
    *,
    clean_stale: bool = True,
) -> dict[str, Any]:
    """Save winning point model(s) in compact .ubj format while preserving v3 probabilistic artifacts."""
    resolved_dir = _resolve_output_dir(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    is_default_artifacts = resolved_dir.resolve() == DEFAULT_OUTPUT_DIR.resolve()
    prefix = "artifacts/" if is_default_artifacts else ""

    manifest_path = resolved_dir / "model_manifest.json"
    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            loaded_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_m, dict):
                existing_manifest = loaded_m
        except Exception:
            existing_manifest = {}

    # Clean stale legacy JSON point artifacts only (never delete v3 xgb_q_*.ubj or calibration)
    if clean_stale:
        stale_single = resolved_dir / "xgb_pm25.json"
        stale_models_dir = resolved_dir / "models"
        if model_type == "direct_residual":
            if stale_single.exists():
                stale_single.unlink()
            if stale_models_dir.exists():
                for stale_json in stale_models_dir.glob("xgb_*.json"):
                    stale_json.unlink()
        else:
            if stale_models_dir.exists():
                shutil.rmtree(stale_models_dir)

    feature_path = resolved_dir / "feature_list.json"
    with open(feature_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(list(feature_list), f, indent=2, ensure_ascii=False)

    models_rel: dict[str, str] = {}
    if model_type == "direct_residual":
        models_dir = resolved_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        for b_name, model in models_payload.items():
            file_name = f"xgb_{b_name}.ubj"
            m_path = models_dir / file_name
            model.save_model(str(m_path))
            models_rel[b_name] = f"{prefix}models/{file_name}"
        architecture = "direct_multi_horizon_residual_xgboost"
        buckets_meta = [
            {"name": name, "min_h": int(lo), "max_h": int(hi)}
            for name, lo, hi in HORIZON_BUCKETS
        ]
    else:
        single_model = next(iter(models_payload.values()))
        m_path = resolved_dir / "xgb_pm25.ubj"
        single_model.save_model(str(m_path))
        models_rel["default"] = f"{prefix}xgb_pm25.ubj"
        architecture = (
            "residual_recursive_1step_xgboost"
            if model_type == "residual_recursive"
            else "recursive_1step_xgboost"
        )
        buckets_meta = []

    manifest: dict[str, Any] = {
        "model_type": model_type,
        "architecture": architecture,
        "feature_list_path": f"{prefix}feature_list.json",
        "horizon_buckets": buckets_meta,
        "models": models_rel,
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_size_bytes": 0,
    }

    # Preserve existing v3 probabilistic manifest fields when updating direct_residual point models
    if model_type == "direct_residual" and (
        int(existing_manifest.get("schema_version", 0) or 0) >= 3
        or existing_manifest.get("quantile_models")
    ):
        preserved: dict[str, Any] = {
            "schema_version": int(existing_manifest.get("schema_version", 3)),
            "model_type": model_type,
            "architecture": existing_manifest.get(
                "architecture", "direct_multi_horizon_residual_xgboost_cqr_aci"
            ),
            "feature_list_path": f"{prefix}feature_list.json",
            "horizon_buckets": buckets_meta,
            "models": models_rel,
        }
        for v3_key in ("quantiles", "quantile_models", "calibration_path"):
            if v3_key in existing_manifest:
                preserved[v3_key] = existing_manifest[v3_key]
        preserved["promoted_at_utc"] = manifest["promoted_at_utc"]
        preserved["artifact_size_bytes"] = 0
        manifest = preserved

    # Two-pass write so artifact_size_bytes matches exact on-disk total size including manifest
    for _ in range(3):
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        total_bytes = sum(p.stat().st_size for p in resolved_dir.rglob("*") if p.is_file())
        if manifest["artifact_size_bytes"] == total_bytes:
            break
        manifest["artifact_size_bytes"] = int(total_bytes)

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    final_total = sum(p.stat().st_size for p in resolved_dir.rglob("*") if p.is_file())
    if final_total != manifest["artifact_size_bytes"]:
        manifest["artifact_size_bytes"] = int(final_total)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    if manifest["artifact_size_bytes"] > MAX_ARTIFACT_BYTES:
        raise RuntimeError(
            f"Artifact size {manifest['artifact_size_bytes']:,} bytes exceeds "
            f"promotion limit {MAX_ARTIFACT_BYTES:,} bytes."
        )

    return manifest


def _check_promotion_gate(
    backtest_2025: Mapping[str, Any],
    artifact_bytes: int,
) -> tuple[bool, dict[str, Any]]:
    """Verify candidate beats Diurnal Persistence MAE on Day 1, Day 3, and Day 7 and <= 15 MB."""
    checks: dict[str, dict[str, Any]] = {}
    all_days_beat = True
    maes: list[float] = []
    for day_key in ("day_1", "day_3", "day_7"):
        cand_mae = float(backtest_2025[day_key]["xgboost"]["window"]["mae"])
        diur_mae = float(backtest_2025[day_key]["diurnal_persistence"]["window"]["mae"])
        beats = cand_mae < diur_mae
        if not beats:
            all_days_beat = False
        maes.append(cand_mae)
        checks[day_key] = {
            "candidate_mae": cand_mae,
            "diurnal_mae": diur_mae,
            "mae_improvement": round(diur_mae - cand_mae, 4),
            "beats_diurnal": beats,
        }
    size_ok = artifact_bytes <= MAX_ARTIFACT_BYTES
    passed = all_days_beat and size_ok
    return passed, {
        "passed": passed,
        "all_days_beat_diurnal": all_days_beat,
        "size_ok": size_ok,
        "artifact_size_bytes": int(artifact_bytes),
        "artifact_size_mb": round(artifact_bytes / (1024 * 1024), 3),
        "mean_day1_day3_day7_mae": float(np.mean(maes)),
        "per_horizon": checks,
    }


def _extract_candidate_summary(backtest_2025: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for day_key in ("day_1", "day_3", "day_7"):
        out[day_key] = {
            "window_hours": backtest_2025[day_key]["window_hours"],
            "exact_horizon_h": backtest_2025[day_key]["exact_horizon_h"],
            "window": backtest_2025[day_key]["xgboost"]["window"],
            "exact_h": backtest_2025[day_key]["xgboost"]["exact_h"],
        }
    return out


def run_benchmark(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    metrics_json: Path = DEFAULT_OUTPUT_JSON,
    promote: bool = False,
) -> dict[str, Any]:
    """Train Candidates A, B, and C on Train/Val, evaluate on 2025 backtest, and optionally promote."""
    resolved_data = _resolve_path(data_path)
    resolved_out_dir = _resolve_output_dir(output_dir)
    resolved_metrics_json = Path(metrics_json)
    if not resolved_metrics_json.is_absolute():
        resolved_metrics_json = REPO_ROOT / resolved_metrics_json

    print("=" * 72)
    print("  Phase 2 Model Benchmark: Candidates A vs B vs C (All 8 Provinces)")
    print("=" * 72)

    print(f"\n[1] Loading & splitting dataset from {resolved_data}...")
    df, df_train_raw, df_val_raw, df_test_raw = load_and_split_data(resolved_data)
    print(f"  Train raw : {len(df_train_raw):,} rows (<= {TRAIN_END})")
    print(f"  Val raw   : {len(df_val_raw):,} rows (<= {VAL_END})")
    print(f"  Test raw  : {len(df_test_raw):,} rows (> {VAL_END})")

    print("\n[2] Fitting encoders on Train split only...")
    province_mean_map, le = fit_encoders(df_train_raw)

    print("\n[3] Training Candidate A (8-Province 1-Step Recursive)...")
    df_tr_feat, df_va_feat = _build_1step_features(df_train_raw, df_val_raw, province_mean_map, le)
    model_a, train_info_a = train_recursive_candidate(df_tr_feat, df_va_feat, is_residual=False)
    print(f"  Candidate A best_iter={train_info_a['best_iteration']}, val_mae={train_info_a['best_val_mae']:.4f}")
    bt_a, bt_meta_a = evaluate_recursive_2025(df, model_a, ALL_FEATURES, is_residual=False)
    bytes_a = _measure_artifact_bytes({"default": model_a}, ALL_FEATURES)
    gate_a, gate_info_a = _check_promotion_gate(bt_a, bytes_a)

    print("\n[4] Training Candidate B (8-Province Residual PM25(t)-PM25(t-24h) Recursive)...")
    model_b, train_info_b = train_recursive_candidate(df_tr_feat, df_va_feat, is_residual=True)
    print(f"  Candidate B best_iter={train_info_b['best_iteration']}, val_mae={train_info_b['best_val_mae']:.4f}")
    bt_b, bt_meta_b = evaluate_recursive_2025(df, model_b, ALL_FEATURES, is_residual=True)
    bytes_b = _measure_artifact_bytes({"default": model_b}, ALL_FEATURES)
    gate_b, gate_info_b = _check_promotion_gate(bt_b, bytes_b)

    print("\n[5] Training Candidate C (5-Bucket Direct Multi-Horizon Residual)...")
    prep = prepare_direct_feature_arrays(df)
    models_c, train_info_c = train_direct_residual_candidate(prep, province_mean_map, le)
    bt_c, bt_meta_c = evaluate_direct_2025(df, models_c, HORIZON_BUCKETS, DIRECT_FEATURES, prep=prep)
    bytes_c = _measure_artifact_bytes(models_c, DIRECT_FEATURES)
    gate_c, gate_info_c = _check_promotion_gate(bt_c, bytes_c)

    candidates = [
        ("recursive", "Candidate A (8-Prov Recursive)", {"default": model_a}, ALL_FEATURES, bt_a, bt_meta_a, train_info_a, gate_a, gate_info_a),
        ("residual_recursive", "Candidate B (8-Prov Residual Recursive)", {"default": model_b}, ALL_FEATURES, bt_b, bt_meta_b, train_info_b, gate_b, gate_info_b),
        ("direct_residual", "Candidate C (5-Bucket Direct Residual)", models_c, DIRECT_FEATURES, bt_c, bt_meta_c, train_info_c, gate_c, gate_info_c),
    ]

    print("\n" + "=" * 72)
    print("  2025 Rolling-Origin Backtest Comparison (358 origins x 8 = 2,864 traj)")
    print("=" * 72)
    print("| Candidate | Day 1 MAE (RMSE / R²) | Day 3 MAE (RMSE / R²) | Day 7 MAE (RMSE / R²) | Size (MB) | Gate |")
    print("|---|---:|---:|---:|---:|:---:|")
    for name, label in [("persistence", "Persistence"), ("diurnal_persistence", "Diurnal Persistence")]:
        d1 = bt_c["day_1"][name]["window"]
        d3 = bt_c["day_3"][name]["window"]
        d7 = bt_c["day_7"][name]["window"]
        print(
            f"| {label} | {d1['mae']:.3f} ({d1['rmse']:.3f} / {d1['r2']:.4f}) | "
            f"{d3['mae']:.3f} ({d3['rmse']:.3f} / {d3['r2']:.4f}) | "
            f"{d7['mae']:.3f} ({d7['rmse']:.3f} / {d7['r2']:.4f}) | - | - |"
        )
    for _, label, _, _, bt_res, _, _, passed, g_info in candidates:
        d1 = bt_res["day_1"]["xgboost"]["window"]
        d3 = bt_res["day_3"]["xgboost"]["window"]
        d7 = bt_res["day_7"]["xgboost"]["window"]
        print(
            f"| {label} | {d1['mae']:.3f} ({d1['rmse']:.3f} / {d1['r2']:.4f}) | "
            f"{d3['mae']:.3f} ({d3['rmse']:.3f} / {d3['r2']:.4f}) | "
            f"{d7['mae']:.3f} ({d7['rmse']:.3f} / {d7['r2']:.4f}) | "
            f"{g_info['artifact_size_mb']:.2f} | {'PASS' if passed else 'FAIL'} |"
        )

    passing = [c for c in candidates if c[7]]
    if not passing:
        raise RuntimeError("No candidate passed the Promotion Gate (beat Diurnal on Day 1/3/7 and <= 15 MB)!")

    winner = min(passing, key=lambda c: c[8]["mean_day1_day3_day7_mae"])
    w_type, w_label, w_models, w_feats, w_bt, w_bt_meta, _, _, w_gate_info = winner
    print(f"\n  WINNER: {w_label} (mean Day1/3/7 MAE={w_gate_info['mean_day1_day3_day7_mae']:.3f})")

    manifest: dict[str, Any] | None = None
    if promote:
        print(f"\n[6] Promoting winner '{w_type}' to {resolved_out_dir}...")
        manifest = save_promoted_artifacts(
            w_type, w_models, w_feats, resolved_out_dir, clean_stale=True
        )
        print(
            f"  Promoted manifest -> {resolved_out_dir / 'model_manifest.json'} "
            f"(total size: {manifest['artifact_size_bytes']:,} bytes = "
            f"{manifest['artifact_size_bytes'] / (1024 * 1024):.2f} MB)"
        )

        # Compute 1-step metrics for winner + baselines + phase2_benchmark in backtest_metrics.json
        if w_type == "direct_residual":
            one_step_metrics = evaluate_direct_one_step(
                df, w_models, HORIZON_BUCKETS, w_feats, prep=prep
            )
        else:
            one_step_metrics = evaluate_one_step(
                df, next(iter(w_models.values())), w_feats, is_residual=(w_type == "residual_recursive")
            )

        baselines_summary = {}
        for b_key in ("persistence", "diurnal_persistence"):
            baselines_summary[b_key] = {
                day_key: {
                    "window_hours": bt_c[day_key]["window_hours"],
                    "exact_horizon_h": bt_c[day_key]["exact_horizon_h"],
                    "window": bt_c[day_key][b_key]["window"],
                    "exact_h": bt_c[day_key][b_key]["exact_h"],
                }
                for day_key in ("day_1", "day_3", "day_7")
            }

        metrics_payload: dict[str, Any] = {
            "metadata": {
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_type": manifest["model_type"],
                "architecture": manifest["architecture"],
                "manifest_path": "artifacts/model_manifest.json",
                "feature_list_path": manifest["feature_list_path"],
                "n_features": int(len(w_feats)),
                "horizon_buckets": manifest["horizon_buckets"],
                "models": manifest["models"],
                "artifact_size_bytes": int(manifest["artifact_size_bytes"]),
                "data_path": "data/processed/openmeteo_firms_merged.csv.gz",
                "train_end": TRAIN_END,
                "val_end": VAL_END,
                "provinces": sorted(PROVINCES),
                "recursive_backtest": w_bt_meta,
            },
            "one_step": one_step_metrics,
            "recursive_2025": w_bt,
            "phase2_benchmark": {
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "test_start": TEST_START,
                "n_origins": int(w_bt_meta["n_origins"]),
                "n_provinces": int(w_bt_meta["n_provinces"]),
                "n_trajectories": int(w_bt_meta["n_trajectories"]),
                "baselines": baselines_summary,
                "candidate_a_recursive": {
                    "model_type": "recursive",
                    "training": train_info_a,
                    "promotion_gate": gate_info_a,
                    "backtest_2025": _extract_candidate_summary(bt_a),
                },
                "candidate_b_residual_recursive": {
                    "model_type": "residual_recursive",
                    "training": train_info_b,
                    "promotion_gate": gate_info_b,
                    "backtest_2025": _extract_candidate_summary(bt_b),
                },
                "candidate_c_direct_residual": {
                    "model_type": "direct_residual",
                    "training": train_info_c,
                    "promotion_gate": gate_info_c,
                    "backtest_2025": _extract_candidate_summary(bt_c),
                },
                "winner": {
                    "model_type": w_type,
                    "architecture": manifest["architecture"],
                    "promotion_gate_passed": True,
                    "selection_criterion": "lowest mean Day 1 / Day 3 / Day 7 window MAE among gate-passing candidates",
                    "mean_day1_day3_day7_mae": w_gate_info["mean_day1_day3_day7_mae"],
                    "artifact_size_bytes": int(manifest["artifact_size_bytes"]),
                },
            },
        }
        resolved_metrics_json.parent.mkdir(parents=True, exist_ok=True)
        resolved_metrics_json.write_text(
            json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"  Saved refreshed metrics -> {resolved_metrics_json}")

    return {
        "winner_model_type": w_type,
        "manifest": manifest,
        "gates": {
            "recursive": gate_info_a,
            "residual_recursive": gate_info_b,
            "direct_residual": gate_info_c,
        },
    }


def train_xgboost(
    mode: str = "direct_residual",
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
    metrics_json: Path = DEFAULT_OUTPUT_JSON,
    promote: bool = False,
) -> dict[str, Any]:
    """Run training for a specific mode or full Phase 2 benchmark."""
    if mode == "benchmark":
        return run_benchmark(
            data_path=data_path,
            output_dir=output_dir,
            metrics_json=metrics_json,
            promote=promote,
        )

    resolved_data = _resolve_path(data_path)
    resolved_out_dir = _resolve_output_dir(output_dir)
    df, df_train_raw, df_val_raw, _ = load_and_split_data(
        resolved_data, train_end=train_end, val_end=val_end
    )
    province_mean_map, le = fit_encoders(df_train_raw)

    if mode in {"recursive", "residual_recursive"}:
        is_res = mode == "residual_recursive"
        df_tr_feat, df_va_feat = _build_1step_features(
            df_train_raw, df_val_raw, province_mean_map, le
        )
        model, info = train_recursive_candidate(df_tr_feat, df_va_feat, is_residual=is_res)
        manifest = save_promoted_artifacts(
            mode, {"default": model}, ALL_FEATURES, resolved_out_dir, clean_stale=False
        )
        return {"model_type": mode, "training": info, "manifest": manifest}

    if mode == "direct_residual":
        prep = prepare_direct_feature_arrays(df)
        models, info = train_direct_residual_candidate(
            prep, province_mean_map, le, train_end=train_end, val_end=val_end
        )
        manifest = save_promoted_artifacts(
            "direct_residual", models, DIRECT_FEATURES, resolved_out_dir, clean_stale=False
        )
        return {"model_type": "direct_residual", "training": info, "manifest": manifest}

    raise ValueError(f"Unsupported mode: {mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or benchmark XGBoost PM2.5 models.")
    parser.add_argument(
        "--mode",
        choices=["recursive", "residual_recursive", "direct_residual", "benchmark"],
        default="direct_residual",
        help="Training/benchmark mode.",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="When --mode benchmark, promote the winning model to --output-dir and update backtest_metrics.json.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to merged Open-Meteo + FIRMS CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where model artifacts and model_manifest.json will be saved.",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Path to output backtest_metrics.json (used with --mode benchmark --promote).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_xgboost(
        mode=args.mode,
        data_path=args.data_path,
        output_dir=args.output_dir,
        metrics_json=args.metrics_json,
        promote=args.promote,
    )


if __name__ == "__main__":
    main()
