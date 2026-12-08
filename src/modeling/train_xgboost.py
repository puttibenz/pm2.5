"""Train the XGBoost PM2.5 forecasting model across all 8 northern Thai provinces.

Synced with ``notebooks/modeling.ipynb`` and ``src/preprocessing/build_features.py``:
- Reads ``data/processed/openmeteo_firms_merged.csv`` and splits temporally
  (Train <= 2024-06-30 23:00, Val <= 2024-12-31 23:00, Test 2025).
- Fits province target/label encodings on the training split only and verifies
  consistency with ``app.config``.
- Builds the 69 features per province via ``build_features_batch()`` (fixing the
  notebook's early-return bug so all 8 provinces are included in training).
- Saves the native XGBoost JSON model (``xgb_pm25.json``) and ordered feature
  list (``feature_list.json``) to ``--output-dir`` (default ``artifacts/``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import PROVINCE_LABELS, PROVINCE_MEAN_MAP  # noqa: E402
from src.preprocessing.build_features import (  # noqa: E402
    ALL_FEATURES,
    TARGET,
    build_features_batch,
)

TRAIN_END = "2024-06-30 23:00:00"
VAL_END = "2024-12-31 23:00:00"
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "processed" / "openmeteo_firms_merged.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts"


def _resolve_path(path: Path | str) -> Path:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        candidate = REPO_ROOT / p
        if candidate.exists():
            return candidate
    return p


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute clipped (>= 0) regression metrics matching notebooks/modeling.ipynb."""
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load merged hourly dataset and split temporally into train, val, and test."""
    df = pd.read_csv(data_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values(["Province", "Datetime"]).reset_index(drop=True)

    df_train_raw = df[df["Datetime"] <= train_end].copy()
    df_val_raw = df[(df["Datetime"] > train_end) & (df["Datetime"] <= val_end)].copy()
    df_test_raw = df[df["Datetime"] > val_end].copy()
    return df_train_raw, df_val_raw, df_test_raw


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


def train_xgboost(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
) -> dict[str, Any]:
    """Run end-to-end feature construction, XGBoost training, evaluation, and artifact export."""
    resolved_data_path = _resolve_path(data_path)
    resolved_output_dir = Path(output_dir)
    if not resolved_output_dir.is_absolute():
        resolved_output_dir = REPO_ROOT / resolved_output_dir

    print("=" * 64)
    print("  XGBoost PM2.5 Training Pipeline (All 8 Northern Provinces)")
    print("=" * 64)

    print(f"\n[1] Loading & splitting raw data from {resolved_data_path}...")
    df_train_raw, df_val_raw, df_test_raw = load_and_split_data(
        resolved_data_path, train_end=train_end, val_end=val_end
    )
    print(f"  Train raw : {len(df_train_raw):,} rows")
    print(f"  Val raw   : {len(df_val_raw):,} rows")
    print(f"  Test raw  : {len(df_test_raw):,} rows")

    print("\n[2] Fitting encoders on train split only...")
    province_mean_map, le = fit_encoders(df_train_raw)

    print("\n[3] Building 69 features per split via build_features_batch()...")
    df_train_feat = build_features_batch(
        df_train_raw,
        history_df=None,
        province_mean_map=province_mean_map,
        province_labels=le,
    )
    df_val_feat = build_features_batch(
        df_val_raw,
        history_df=df_train_raw,
        province_mean_map=province_mean_map,
        province_labels=le,
    )
    history_for_test = pd.concat([df_train_raw, df_val_raw], ignore_index=True)
    df_test_feat = build_features_batch(
        df_test_raw,
        history_df=history_for_test,
        province_mean_map=province_mean_map,
        province_labels=le,
    )

    df_train_feat = df_train_feat.dropna(subset=ALL_FEATURES).reset_index(drop=True)
    df_val_feat = df_val_feat.dropna(subset=ALL_FEATURES).reset_index(drop=True)
    df_test_feat = df_test_feat.dropna(subset=ALL_FEATURES).reset_index(drop=True)

    X_train, y_train = df_train_feat[ALL_FEATURES], df_train_feat[TARGET]
    X_val, y_val = df_val_feat[ALL_FEATURES], df_val_feat[TARGET]
    X_test, y_test = df_test_feat[ALL_FEATURES], df_test_feat[TARGET]

    print(f"  Train : {X_train.shape} ({df_train_feat['Province'].nunique()} provinces)")
    print(f"  Val   : {X_val.shape} ({df_val_feat['Province'].nunique()} provinces)")
    print(f"  Test  : {X_test.shape} ({df_test_feat['Province'].nunique()} provinces)")

    print("\n[4] Training XGBRegressor...")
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
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=100,
    )
    print(f"  Best iteration: {model.best_iteration} (best val MAE: {model.best_score:.4f})")

    print("\n[5] Evaluating 1-step (teacher-forced) performance...")
    pred_train = np.clip(model.predict(X_train), 0.0, None)
    pred_val = np.clip(model.predict(X_val), 0.0, None)
    pred_test = np.clip(model.predict(X_test), 0.0, None)

    metrics_train = compute_metrics(y_train, pred_train)
    metrics_val = compute_metrics(y_val, pred_val)
    metrics_test = compute_metrics(y_test, pred_test)

    cm_mask = df_test_feat["Province"] == "Chiang Mai"
    metrics_test_cm = compute_metrics(y_test[cm_mask], pred_test[cm_mask.to_numpy()])

    for label, m in [
        ("Train (All 8)", metrics_train),
        ("Validation (All 8)", metrics_val),
        ("Test 2025 (All 8)", metrics_test),
        ("Test 2025 (Chiang Mai)", metrics_test_cm),
    ]:
        print(
            f"  [{label}] n={m['n_samples']:,} | "
            f"MAE={m['mae']:.3f} | RMSE={m['rmse']:.3f} | "
            f"R2={m['r2']:.4f} | MAPE={m['mape']:.2f}%"
        )

    print(f"\n[6] Saving native artifacts to {resolved_output_dir}...")
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    model_path = resolved_output_dir / "xgb_pm25.json"
    feature_path = resolved_output_dir / "feature_list.json"

    model.save_model(str(model_path))
    with open(feature_path, "w", encoding="utf-8") as f:
        json.dump(ALL_FEATURES, f, indent=2, ensure_ascii=False)

    print(f"  Saved model        -> {model_path}")
    print(f"  Saved feature list -> {feature_path} ({len(ALL_FEATURES)} features)")

    return {
        "best_iteration": int(model.best_iteration),
        "best_val_mae": float(model.best_score),
        "metrics": {
            "train": metrics_train,
            "validation": metrics_val,
            "test": metrics_test,
            "test_chiang_mai": metrics_test_cm,
        },
        "model_path": str(model_path),
        "feature_list_path": str(feature_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost PM2.5 forecasting model.")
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
        help="Directory where xgb_pm25.json and feature_list.json will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_xgboost(data_path=args.data_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
