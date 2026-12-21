"""7-day PM2.5 forecasting, pre-NaN 24h-peak TreeSHAP computation, and forecast history persistence."""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping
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

from src.modeling.conformal import (
    DEFAULT_ALPHA_MIN,
    DEFAULT_ALPHA_TARGET,
    DEFAULT_EPS_V,
    DEFAULT_FIRE_CLIP_MAX,
    DEFAULT_SIGMA_MAX,
    DEFAULT_SIGMA_MIN,
    DEFAULT_W_VOL,
    PROBABILISTIC_HISTORY_COLS,
    PROBABILISTIC_PRED_COLS,
    DelayedFeedbackACI,
    compute_exceedance_prob,
    compute_fire_intensity,
    compute_local_sigma,
    construct_conformal_bands,
    rearrange_quantiles,
)
from src.preprocessing.build_features import (
    DIRECT_FEATURES,
    HORIZON_BUCKETS,
    build_direct_horizon_features,
    build_features_single_row,
    get_horizon_bucket,
    load_feature_list,
    load_model_bundle,
    load_native_model,
)

# ── Config ────────────────────────────────────────────────────

DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_ACI_STATE_PATH = OUTPUT_DIR / "aci_state.json"

SHAP_COLUMNS = [
    "Province",
    "target_datetime",
    "feature_name",
    "shap_value",
    "feature_value",
    "base_value",
    "predicted_pm25",
]

LEGACY_HISTORY_COLUMNS = [
    "origin_datetime",
    "target_datetime",
    "Province",
    "horizon_h",
    "predicted_pm25",
    "openmeteo_aq_pred",
    "persistence_pred",
]
HISTORY_COLUMNS = LEGACY_HISTORY_COLUMNS + list(PROBABILISTIC_HISTORY_COLS)


def _now_bangkok_naive() -> pd.Timestamp:
    """Return current Asia/Bangkok wall-clock time as a naive Timestamp."""
    return pd.Timestamp(datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None))


def _to_bangkok_naive_series(series: pd.Series) -> pd.Series:
    """Parse datetime series and normalize any tz-aware values to naive Asia/Bangkok time."""
    dt = pd.to_datetime(series, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(ZoneInfo(TIMEZONE)).dt.tz_localize(None)
    return dt


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write DataFrame to CSV via a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            df.to_csv(tmp, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _is_bundle(model_or_bundle: Any) -> bool:
    return isinstance(model_or_bundle, Mapping) and "models" in model_or_bundle


def _normalize_buckets(raw_buckets: Any) -> list[tuple[str, int, int]]:
    if not raw_buckets:
        return list(HORIZON_BUCKETS)
    normalized: list[tuple[str, int, int]] = []
    for item in raw_buckets:
        if isinstance(item, Mapping):
            normalized.append((str(item["name"]), int(item["min_h"]), int(item["max_h"])))
        else:
            name, lo, hi = item
            normalized.append((str(name), int(lo), int(hi)))
    return normalized


def _resolve_horizon_bucket(
    horizon_h: int,
    horizon_buckets: list[tuple[str, int, int]],
) -> str:
    try:
        return get_horizon_bucket(horizon_h, horizon_buckets)
    except ValueError:
        ordered = sorted(horizon_buckets, key=lambda b: (b[1], b[2]))
        if int(horizon_h) < ordered[0][1]:
            return ordered[0][0]
        return ordered[-1][0]


def load_artifacts(
    model_path: Path | str | None = None,
    feature_path: Path | str | None = None,
    artifacts_dir: Path | str | None = None,
):
    """
    Load promoted model bundle (or explicit single-model override) and ordered feature list.

    By default returns ``(bundle, feature_list)`` via ``load_model_bundle()``.
    When ``model_path`` points to a single native XGBoost JSON file, returns
    ``(XGBRegressor, feature_list)`` for backward compatibility.
    """
    if artifacts_dir is not None and model_path is None:
        bundle = dict(load_model_bundle(artifacts_dir))
        if feature_path is not None:
            feature_list = load_feature_list(feature_path)
            bundle["feature_list"] = feature_list
        else:
            feature_list = list(bundle["feature_list"])
        return bundle, feature_list

    if model_path is not None:
        mp = Path(model_path)
        if not mp.is_absolute() and not mp.exists() and (REPO_ROOT / mp).exists():
            mp = REPO_ROOT / mp
        if mp.is_dir() or mp.name == "model_manifest.json":
            target_dir = mp if mp.is_dir() else mp.parent
            bundle = dict(load_model_bundle(target_dir))
            if feature_path is not None:
                feature_list = load_feature_list(feature_path)
                bundle["feature_list"] = feature_list
            else:
                feature_list = list(bundle["feature_list"])
            return bundle, feature_list

        model = load_native_model(mp)
        feature_list = load_feature_list(feature_path)
        return model, feature_list

    bundle = dict(load_model_bundle())
    if feature_path is not None:
        feature_list = load_feature_list(feature_path)
        bundle["feature_list"] = feature_list
    else:
        feature_list = list(bundle["feature_list"])
    return bundle, feature_list


def load_data(
    data_dir: Path | str | None = None,
    now_th: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    โหลดข้อมูลอดีต + ข้อมูลพยากรณ์อากาศ 7 วัน
    """
    base_data_dir = Path(data_dir) if data_dir is not None else DATA_DIR

    if now_th is None:
        now_bkk = _now_bangkok_naive()
        cutoff = now_bkk - pd.Timedelta(days=10)
        now_th = now_bkk.floor("h")
    else:
        now_th = pd.Timestamp(now_th)
        if now_th.tzinfo is not None:
            now_th = now_th.tz_convert(ZoneInfo(TIMEZONE)).tz_localize(None)
        now_th = now_th.floor("h")
        cutoff = now_th - pd.Timedelta(days=10)

    # 1. โหลดข้อมูลอดีต + พยากรณ์อากาศจาก openmeteo_all_provinces.csv (8 วันล่วงหน้า)
    meteo_path = base_data_dir / "raw" / "openmeteo_all_provinces.csv"
    if not meteo_path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ {meteo_path.name}")

    hist_df = pd.read_csv(meteo_path)
    hist_df["Datetime"] = _to_bangkok_naive_series(hist_df["Datetime"])
    hist_df = hist_df.dropna(subset=["Datetime"]).copy()
    # เอาแค่ 10 วันล่าสุดเพื่อทำ Lag/Rolling
    hist_df = hist_df[hist_df["Datetime"] >= cutoff].copy()

    # เก็บค่า Open-Meteo AQ forecast ในอนาคตไว้เปรียบเทียบก่อนเคลียร์ PM2.5 เพื่อทำนาย
    hist_df["openmeteo_aq_pred"] = hist_df["PM25"]
    hist_df.loc[hist_df["Datetime"] >= now_th, "PM25"] = np.nan

    # 2. โหลดข้อมูลพยากรณ์อากาศเสริม (optional — รองรับ test fixtures เดิม โดยไม่เตือนเมื่อไม่มี)
    forecast_path = base_data_dir / "raw" / "openmeteo_forecast_7d.csv"
    if forecast_path.exists():
        forecast_df = pd.read_csv(forecast_path)
        forecast_df["Datetime"] = _to_bangkok_naive_series(forecast_df["Datetime"])
        forecast_df = forecast_df.dropna(subset=["Datetime"]).copy()
        print(f"  Loaded optional forecast supplement: {len(forecast_df)} rows")
    else:
        forecast_df = pd.DataFrame(columns=hist_df.columns)

    # 3. โหลด Hotspot (Strict causality: ไม่ใช้ข้อมูลวันที่หลัง now_th)
    hotspot_path = base_data_dir / "processed" / "firms_daily_by_province.csv"
    if hotspot_path.exists():
        hotspot = pd.read_csv(hotspot_path)
        hotspot["date"] = _to_bangkok_naive_series(hotspot["date"]).dt.normalize()
        hotspot = hotspot.dropna(subset=["date"]).copy()
        hotspot = hotspot[hotspot["date"] <= now_th.normalize()].copy()
        hotspot = (
            hotspot.drop_duplicates(subset=["date", "Province"], keep="last")
            .sort_values(["date", "Province"])
            .reset_index(drop=True)
        )
        # Double-layer Day-D guard: before 15:00 ICT (VIIRS afternoon overpass ~13:30 + latency),
        # ignore an incomplete all-zero row for today so today's remaining hours and the 4-day proxy
        # inherit recent observed burning activity instead of being diluted by premature 0.0.
        if not hotspot.empty and now_th.hour < 15:
            today_date = now_th.normalize()
            today_mask = hotspot["date"] == today_date
            if today_mask.any():
                today_counts = pd.to_numeric(
                    hotspot.loc[today_mask, "hotspot_count"], errors="coerce"
                ).fillna(0.0)
                if (today_counts <= 0.0).all():
                    print(
                        f"  INFO: Ignoring incomplete all-zero FIRMS row for {today_date.date()} "
                        f"(now_th={now_th.strftime('%H:%M')} < 15:00 ICT); using trailing 4-day proxy."
                    )
                    hotspot = hotspot[~today_mask].copy()
    else:
        hotspot = pd.DataFrame(
            columns=["date", "Province", "hotspot_count", "frp_sum", "frp_mean"]
        )

    # สำหรับ Forecast อนาคต: ใช้ค่าเฉลี่ย 4 วันปฏิทินล่าสุด [latest-3d, latest] ตรงกับ rolling(4) ใน build_features.py
    if not hotspot.empty:
        latest_hs_date = hotspot["date"].max()
        recent_hotspot = hotspot[
            hotspot["date"] >= latest_hs_date - pd.Timedelta(days=3)
        ]
        hotspot_proxy = (
            recent_hotspot.groupby("Province")[["hotspot_count", "frp_sum", "frp_mean"]]
            .mean()
            .reset_index()
        )
    else:
        hotspot_proxy = pd.DataFrame(
            columns=["Province", "hotspot_count", "frp_sum", "frp_mean"]
        )

    # เตรียม Dataframe หลัก: รวม Historical + Forecast supplement (ถ้ามี)
    if not forecast_df.empty:
        full_meteo = pd.concat([hist_df, forecast_df], ignore_index=True).drop_duplicates(
            ["Datetime", "Province"], keep="first"
        )
    else:
        full_meteo = hist_df.drop_duplicates(["Datetime", "Province"], keep="last").copy()
    full_meteo = full_meteo.sort_values(["Province", "Datetime"]).reset_index(drop=True)

    full_meteo["date"] = full_meteo["Datetime"].dt.normalize()
    df = full_meteo.merge(hotspot, on=["date", "Province"], how="left")

    # เติม Hotspot Proxy เฉพาะแถวอนาคต (>= now_th) เท่านั้น ไม่ย้อนกลับไปเติมช่องว่างในอดีต
    future_mask = df["Datetime"] >= now_th
    for prov in PROVINCES:
        mask = (df["Province"] == prov) & future_mask & (df["hotspot_count"].isna())
        prov_proxy = hotspot_proxy[hotspot_proxy["Province"] == prov]
        if not prov_proxy.empty:
            df.loc[mask, "hotspot_count"] = prov_proxy["hotspot_count"].values[0]
            df.loc[mask, "frp_sum"] = prov_proxy["frp_sum"].values[0]
            df.loc[mask, "frp_mean"] = prov_proxy["frp_mean"].values[0]

    df[["hotspot_count", "frp_sum", "frp_mean"]] = df[
        ["hotspot_count", "frp_sum", "frp_mean"]
    ].fillna(0.0)
    return df


def run_recursive_predict(df: pd.DataFrame, model, feature_list: list[str]):
    """
    ทำนายทีละชั่วโมงแบบ Recursive สำหรับทุกจังหวัด (รองรับทั้ง single XGBRegressor และ recursive/residual_recursive bundle)
    """
    if _is_bundle(model):
        model_type = str(model.get("model_type", "recursive"))
        if model_type == "direct_residual":
            raise ValueError(
                "run_recursive_predict does not support 'direct_residual' bundles; "
                "use run_direct_predict() or run_predict()."
            )
        is_residual = model_type == "residual_recursive"
        est = next(iter(model["models"].values()))
    else:
        is_residual = False
        est = model

    results_list = []
    df_final_list = []

    for prov in PROVINCES:
        print(f"  Predicting for {prov}...")
        p = df[df["Province"] == prov].copy().sort_values("Datetime").reset_index(drop=True)
        if p.empty:
            continue

        for col in feature_list:
            if col in p.columns and pd.api.types.is_integer_dtype(p[col]):
                p[col] = p[col].astype(float)

        p["is_predicted"] = False
        p["predicted"] = p["PM25"].astype(float)

        # หาจุดเริ่มต้นของ Forecast
        actual_indices = p[p["PM25"].notna()].index
        if len(actual_indices) == 0:
            last_actual_idx = -1
        else:
            last_actual_idx = int(actual_indices.max())

        for i in range(last_actual_idx + 1, len(p)):
            # 1. สร้าง Features
            X = build_features_single_row(p, i, feature_list)

            # 2. Predict (Raw data, no scaler)
            raw_pred = float(est.predict(X)[0])
            if is_residual:
                lag24 = float(p.at[i - 24, "PM25"]) if i >= 24 and pd.notna(p.at[i - 24, "PM25"]) else 0.0
                raw_pred = lag24 + raw_pred
            pred = max(0.0, raw_pred)  # ป้องกันค่าติดลบ

            # 3. อัปเดตค่าเพื่อใช้ใน Loop ถัดไป
            p.at[i, "PM25"] = pred
            p.at[i, "predicted"] = pred
            p.at[i, "is_predicted"] = True

            # อัปเดต Features อื่นๆ ลงใน p สำหรับ SHAP และ Loop ถัดไป
            for col in X.columns:
                p.at[i, col] = float(X.iloc[0][col])

            results_list.append({
                "Province": prov,
                "Datetime": p.at[i, "Datetime"],
                "Predicted_PM25": pred,
            })
        df_final_list.append(p)

    results_df = pd.DataFrame(results_list, columns=["Province", "Datetime", "Predicted_PM25"])
    df_final = pd.concat(df_final_list, ignore_index=True) if df_final_list else pd.DataFrame()
    return results_df, df_final


def _resolve_aci_state(
    aci_state: DelayedFeedbackACI | Mapping[str, Any] | None,
    aci_state_path: Path | str | None,
    calibration: Mapping[str, Any],
) -> DelayedFeedbackACI:
    """Resolve active 40-state DelayedFeedbackACI instance from memory, file, or calibration."""
    if isinstance(aci_state, DelayedFeedbackACI):
        return aci_state
    if isinstance(aci_state, Mapping):
        return DelayedFeedbackACI(dict(aci_state))
    target_path = Path(aci_state_path) if aci_state_path is not None else DEFAULT_ACI_STATE_PATH
    return DelayedFeedbackACI.load(target_path, calibration=calibration)


def run_direct_predict(
    df: pd.DataFrame,
    bundle: Mapping[str, Any],
    feature_list: list[str] | None = None,
    *,
    aci_state: DelayedFeedbackACI | Mapping[str, Any] | None = None,
    aci_state_path: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    ทำนายแบบ Direct Multi-Horizon Residual สำหรับทุกจังหวัด (พร้อมแถบ CQR + ACI เมื่อมี quantile bundle)
    """
    if not _is_bundle(bundle):
        raise ValueError("run_direct_predict expects a model bundle dict with 'models'.")

    cols = list(feature_list) if feature_list is not None else list(bundle.get("feature_list", DIRECT_FEATURES))
    models = bundle["models"]
    horizon_buckets = _normalize_buckets(bundle.get("horizon_buckets"))

    q_models = bundle.get("quantile_models") or {}
    cal = bundle.get("calibration")
    has_prob = bool(q_models) and isinstance(cal, Mapping) and bool(cal.get("buckets"))
    manifest = bundle.get("manifest") if isinstance(bundle.get("manifest"), Mapping) else {}
    if manifest is not None and manifest.get("quantile_models") and not has_prob:
        raise ValueError(
            "Probabilistic quantile models are declared in model_manifest.json, "
            "but quantile_models or conformal calibration artifacts were not loaded."
        )

    resolved_aci: DelayedFeedbackACI | None = None
    vol_cfg: Mapping[str, Any] = {}
    aci_cfg: Mapping[str, Any] = {}
    cal_buckets: Mapping[str, Any] = {}
    if has_prob and isinstance(cal, Mapping):
        resolved_aci = _resolve_aci_state(aci_state, aci_state_path, cal)
        vol_cfg = cal.get("volatility", {})
        aci_cfg = cal.get("aci", {})
        cal_buckets = cal.get("buckets", {})

    results_list = []
    df_final_list = []

    for prov in PROVINCES:
        print(f"  Predicting (direct_residual) for {prov}...")
        p = df[df["Province"] == prov].copy().sort_values("Datetime").reset_index(drop=True)
        if p.empty:
            continue

        for col in cols:
            if col in p.columns and pd.api.types.is_integer_dtype(p[col]):
                p[col] = p[col].astype(float)

        p["is_predicted"] = False
        p["predicted"] = p["PM25"].astype(float)
        if has_prob:
            for prob_col in (
                *PROBABILISTIC_PRED_COLS,
                "horizon_bucket",
                "alpha_lo_used",
                "alpha_hi_used",
                "sigma_used",
            ):
                p[prob_col] = np.nan

        actual_indices = p[p["PM25"].notna()].index
        if len(actual_indices) == 0:
            print(f"  WARN: No actual PM2.5 observations for {prov}; skipping direct forecast.")
            df_final_list.append(p)
            continue

        last_actual_idx = int(actual_indices.max())
        raw_future_indices = np.arange(last_actual_idx + 1, len(p), dtype=int)
        if len(raw_future_indices) == 0:
            df_final_list.append(p)
            continue

        # Cap direct forecasts strictly to max_horizon_h (168h) so 8-day weather buffer rows
        # never extrapolate beyond the h73_168 training boundary or leave trailing NaN rows.
        max_horizon_h = max(int(h_hi) for _, _, h_hi in horizon_buckets)
        origin_dt = pd.Timestamp(p.at[last_actual_idx, "Datetime"])
        raw_dt_horizons = np.round(
            (pd.to_datetime(p.loc[raw_future_indices, "Datetime"]) - origin_dt)
            .dt.total_seconds()
            .to_numpy(dtype=float)
            / 3600.0
        ).astype(int)
        raw_pos_horizons = raw_future_indices - last_actual_idx
        if (raw_dt_horizons >= 1).all():
            keep_fut_mask = (raw_dt_horizons >= 1) & (raw_dt_horizons <= max_horizon_h)
        else:
            keep_fut_mask = raw_pos_horizons <= max_horizon_h
        kept_future_indices = raw_future_indices[keep_fut_mask]
        if len(kept_future_indices) < len(raw_future_indices):
            keep_all_indices = np.concatenate(
                [np.arange(0, last_actual_idx + 1, dtype=int), kept_future_indices]
            )
            p = p.iloc[keep_all_indices].reset_index(drop=True)
        future_indices = np.arange(last_actual_idx + 1, len(p), dtype=int)
        if len(future_indices) == 0:
            df_final_list.append(p)
            continue

        horizons_pos = future_indices - last_actual_idx
        X_prov = build_direct_horizon_features(
            p,
            last_actual_idx,
            horizons=horizons_pos,
            feature_list=cols,
        )

        dt_horizons = np.round(
            (pd.to_datetime(p.loc[future_indices, "Datetime"]) - origin_dt)
            .dt.total_seconds()
            .to_numpy(dtype=float)
            / 3600.0
        ).astype(int)
        if not np.array_equal(dt_horizons, horizons_pos) and (dt_horizons >= 1).all():
            h_vals = dt_horizons
            if "horizon_h" in X_prov.columns:
                X_prov["horizon_h"] = h_vals.astype(float)
            if "horizon_days" in X_prov.columns:
                X_prov["horizon_days"] = h_vals.astype(float) / 24.0
        else:
            h_vals = horizons_pos

        diurnal_base = X_prov["diurnal_baseline_pm25"].to_numpy(dtype=float)
        n_fut = len(future_indices)
        preds = np.empty(n_fut, dtype=float)
        bucket_arr = np.array(
            [_resolve_horizon_bucket(int(h), horizon_buckets) for h in h_vals],
            dtype=object,
        )

        if has_prob:
            p50_arr = np.full(n_fut, np.nan, dtype=float)
            c50_lo_arr = np.full(n_fut, np.nan, dtype=float)
            c50_hi_arr = np.full(n_fut, np.nan, dtype=float)
            c90_lo_arr = np.full(n_fut, np.nan, dtype=float)
            c90_hi_arr = np.full(n_fut, np.nan, dtype=float)
            p37_arr = np.full(n_fut, np.nan, dtype=float)
            p75_arr = np.full(n_fut, np.nan, dtype=float)
            a_lo_arr = np.full(n_fut, np.nan, dtype=float)
            a_hi_arr = np.full(n_fut, np.nan, dtype=float)
            sig_arr = np.full(n_fut, np.nan, dtype=float)

            hs_72h = (
                float(X_prov["origin_hotspot_roll_sum_72h"].iloc[0])
                if "origin_hotspot_roll_sum_72h" in X_prov.columns
                else 0.0
            )
            frp_72h = (
                float(X_prov["origin_frp_roll_sum_72h"].iloc[0])
                if "origin_frp_roll_sum_72h" in X_prov.columns
                else 0.0
            )
            s_hs_cal = float(vol_cfg.get("s_hs_cal", 1.0))
            s_frp_cal = float(vol_cfg.get("s_frp_cal", 1.0))
            fire_clip = float(vol_cfg.get("fire_clip_max", DEFAULT_FIRE_CLIP_MAX))
            fire_i = float(
                compute_fire_intensity(hs_72h, frp_72h, s_hs_cal, s_frp_cal, clip_max=fire_clip)
            )
            alpha_target = float(cal.get("alpha_target", DEFAULT_ALPHA_TARGET)) if cal is not None else DEFAULT_ALPHA_TARGET
            alpha_min = float(aci_cfg.get("alpha_min", DEFAULT_ALPHA_MIN))
            w_vol = float(vol_cfg.get("w_vol", DEFAULT_W_VOL))
            eps_v = float(vol_cfg.get("eps_v", DEFAULT_EPS_V))
            sig_min = float(vol_cfg.get("sigma_min", DEFAULT_SIGMA_MIN))
            sig_max = float(vol_cfg.get("sigma_max", DEFAULT_SIGMA_MAX))

        ordered_buckets = list(dict.fromkeys([b[0] for b in horizon_buckets] + bucket_arr.tolist()))
        for b_name in ordered_buckets:
            mask = bucket_arr == b_name
            if not mask.any():
                continue

            res_pred = np.asarray(models[b_name].predict(X_prov.iloc[mask]), dtype=float)
            preds[mask] = np.clip(diurnal_base[mask] + res_pred, 0.0, None)

            if has_prob and resolved_aci is not None:
                if b_name not in q_models or b_name not in cal_buckets:
                    raise KeyError(
                        f"Missing probabilistic artifact for bucket {b_name!r} "
                        f"(quantile_model={b_name in q_models}, calibration={b_name in cal_buckets})"
                    )
                q_res = np.asarray(q_models[b_name].predict(X_prov.iloc[mask]), dtype=float)
                q_rearr = rearrange_quantiles(diurnal_base[mask, None] + q_res)
                st = resolved_aci.get_state(prov, b_name)
                alpha_lo = float(st["alpha_lo"])
                alpha_hi = float(st["alpha_hi"])
                v_ema = float(st["rolling_abs_residual_ema"])
                v_cal = float(
                    vol_cfg.get("v_cal_by_province_bucket", {})
                    .get(prov, {})
                    .get(b_name, v_ema)
                )
                lam_b = float(vol_cfg.get("lambda_by_bucket", {}).get(b_name, 0.0))
                sigma_val = float(
                    compute_local_sigma(
                        v_ema,
                        v_cal,
                        fire_i,
                        lam_b,
                        w_vol=w_vol,
                        eps_v=eps_v,
                        sigma_min=sig_min,
                        sigma_max=sig_max,
                    )
                )
                bands = construct_conformal_bands(
                    q_rearr,
                    cal_buckets[b_name],
                    sigma=sigma_val,
                    alpha_lo=alpha_lo,
                    alpha_hi=alpha_hi,
                    alpha_target=alpha_target,
                    alpha_min=alpha_min,
                )
                bands_mat = np.column_stack(
                    [
                        bands["ci90_lower"],
                        bands["ci50_lower"],
                        bands["pm25_p50"],
                        bands["ci50_upper"],
                        bands["ci90_upper"],
                    ]
                )
                p50_arr[mask] = bands["pm25_p50"]
                c50_lo_arr[mask] = bands["ci50_lower"]
                c50_hi_arr[mask] = bands["ci50_upper"]
                c90_lo_arr[mask] = bands["ci90_lower"]
                c90_hi_arr[mask] = bands["ci90_upper"]
                p37_arr[mask] = compute_exceedance_prob(bands_mat, 37.5)
                p75_arr[mask] = compute_exceedance_prob(bands_mat, 75.0)
                a_lo_arr[mask] = alpha_lo
                a_hi_arr[mask] = alpha_hi
                sig_arr[mask] = sigma_val

        p.loc[future_indices, "PM25"] = preds
        p.loc[future_indices, "predicted"] = preds
        p.loc[future_indices, "is_predicted"] = True

        if has_prob:
            p.loc[future_indices, "pm25_p50"] = p50_arr
            p.loc[future_indices, "ci50_lower"] = c50_lo_arr
            p.loc[future_indices, "ci50_upper"] = c50_hi_arr
            p.loc[future_indices, "ci90_lower"] = c90_lo_arr
            p.loc[future_indices, "ci90_upper"] = c90_hi_arr
            p.loc[future_indices, "prob_gt_37_5"] = p37_arr
            p.loc[future_indices, "prob_gt_75_0"] = p75_arr
            p["horizon_bucket"] = p["horizon_bucket"].astype(object)
            p.loc[future_indices, "horizon_bucket"] = bucket_arr
            p.loc[future_indices, "alpha_lo_used"] = a_lo_arr
            p.loc[future_indices, "alpha_hi_used"] = a_hi_arr
            p.loc[future_indices, "sigma_used"] = sig_arr

        for col in X_prov.columns:
            if col not in p.columns:
                p[col] = np.nan
            elif pd.api.types.is_integer_dtype(p[col]):
                p[col] = p[col].astype(float)
            p.loc[future_indices, col] = X_prov[col].to_numpy(dtype=float)

        for local_i, row_idx in enumerate(future_indices):
            rec: dict[str, Any] = {
                "Province": prov,
                "Datetime": p.at[int(row_idx), "Datetime"],
                "Predicted_PM25": float(preds[local_i]),
            }
            if has_prob:
                rec.update(
                    {
                        "pm25_p50": float(p50_arr[local_i]),
                        "ci50_lower": float(c50_lo_arr[local_i]),
                        "ci50_upper": float(c50_hi_arr[local_i]),
                        "ci90_lower": float(c90_lo_arr[local_i]),
                        "ci90_upper": float(c90_hi_arr[local_i]),
                        "prob_gt_37_5": float(p37_arr[local_i]),
                        "prob_gt_75_0": float(p75_arr[local_i]),
                    }
                )
            results_list.append(rec)
        df_final_list.append(p)

    pred_cols = ["Province", "Datetime", "Predicted_PM25"]
    if has_prob:
        pred_cols = pred_cols + list(PROBABILISTIC_PRED_COLS)
    results_df = pd.DataFrame(results_list, columns=pred_cols)
    df_final = pd.concat(df_final_list, ignore_index=True) if df_final_list else pd.DataFrame()
    return results_df, df_final


def run_predict(
    df: pd.DataFrame,
    model_or_bundle: Any,
    feature_list: list[str] | None = None,
    *,
    aci_state: DelayedFeedbackACI | Mapping[str, Any] | None = None,
    aci_state_path: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dispatch forecast generation to direct_residual or recursive predictor."""
    if _is_bundle(model_or_bundle):
        cols = (
            list(feature_list)
            if feature_list is not None
            else list(model_or_bundle.get("feature_list", []))
        )
        model_type = str(model_or_bundle.get("model_type", "recursive"))
        if model_type == "direct_residual":
            return run_direct_predict(
                df,
                model_or_bundle,
                cols,
                aci_state=aci_state,
                aci_state_path=aci_state_path,
            )
        if model_type in {"recursive", "residual_recursive"}:
            return run_recursive_predict(df, model_or_bundle, cols)
        raise ValueError(f"Unsupported model_type in bundle: {model_type}")

    cols = list(feature_list) if feature_list is not None else load_feature_list()
    return run_recursive_predict(df, model_or_bundle, cols)


def save_predictions(
    results: pd.DataFrame,
    df_final: pd.DataFrame,
    feature_list: list[str],
    out_path: Path | str | None = None,
    dashboard_path: Path | str | None = None,
):
    df_out = df_final.copy()

    # บันทึกเป็น CSV สำหรับแสดงผลพยากรณ์ 7 วัน (atomic)
    pred_out_path = Path(out_path) if out_path is not None else OUTPUT_DIR / "predictions_7d.csv"
    _atomic_write_csv(results, pred_out_path)
    print(f"  Saved → {pred_out_path}")

    # บันทึกไฟล์สำหรับ Dashboard (รวมประวัติย้อนหลัง + พยากรณ์)
    dash_out_path = (
        Path(dashboard_path)
        if dashboard_path is not None
        else DATA_DIR / "processed" / "dashboard_data.csv"
    )

    if df_out.empty:
        _atomic_write_csv(df_out, dash_out_path)
        print(f"  Saved → {dash_out_path} (0 rows)")
        return

    # แยก Predicted ออกจาก PM25 จริง
    if not results.empty:
        results_map = results.set_index(["Province", "Datetime"])["Predicted_PM25"].to_dict()
        df_out["predicted"] = [
            results_map.get((prov, dt), pm25)
            for prov, dt, pm25 in zip(df_out["Province"], df_out["Datetime"], df_out["PM25"])
        ]

    # สำหรับแถวที่เป็นพยากรณ์ ให้ PM25 เป็น NaN (เพื่อให้กราฟ Actual ตัดจบที่ปัจจุบัน)
    forecast_mask = df_out["is_predicted"] == True
    df_out.loc[forecast_mask, "PM25"] = np.nan

    # Sync probabilistic columns from results if present and force NaN on historical actual rows
    for pcol in PROBABILISTIC_PRED_COLS:
        if pcol in results.columns and pcol not in df_out.columns and not results.empty:
            p_map = results.set_index(["Province", "Datetime"])[pcol].to_dict()
            df_out[pcol] = [
                p_map.get((prov, dt), np.nan)
                for prov, dt in zip(df_out["Province"], df_out["Datetime"])
            ]
    present_prob_cols = [c for c in PROBABILISTIC_PRED_COLS if c in df_out.columns]
    if present_prob_cols:
        df_out.loc[~forecast_mask, present_prob_cols] = np.nan

    # กรองคอลัมน์ที่จำเป็นสำหรับ Dashboard และ SHAP
    base_cols = [
        "Datetime", "Province", "PM25", "predicted", "is_predicted",
        *present_prob_cols,
        "temperature_2m", "relative_humidity_2m", "precipitation",
        "surface_pressure", "wind_speed_10m", "wind_direction_10m",
        "hotspot_count", "frp_sum", "frp_mean",
    ]
    save_cols = list(dict.fromkeys(base_cols + list(feature_list)))
    save_cols = [c for c in save_cols if c in df_out.columns]

    # กรองเอาแค่ 14 วัน (ย้อนหลัง 7 + พยากรณ์ 7)
    max_dt = df_out["Datetime"].max()
    cutoff = max_dt - timedelta(days=14)
    dashboard_df = df_out[df_out["Datetime"] >= cutoff].copy()

    _atomic_write_csv(dashboard_df[save_cols], dash_out_path)
    print(f"  Saved → {dash_out_path} ({len(dashboard_df)} rows)")


def compute_shap_values(
    model_or_bundle: Any,
    df_final: pd.DataFrame,
    feature_list: list[str] | None = None,
    out_path: Path | str | None = None,
) -> pd.DataFrame | None:
    """
    Precompute SHAP values for the 24h Peak forecast row of each province.
    Supports both direct_residual bundle dicts and single recursive/residual_recursive models.
    Saves to data/processed/shap_latest.csv
    """
    try:
        import shap
    except ImportError:
        print("  WARN: Library 'shap' not found. Skipping precompute.")
        return None

    if _is_bundle(model_or_bundle):
        model_type = str(model_or_bundle.get("model_type", "direct_residual"))
        models = model_or_bundle["models"]
        horizon_buckets = _normalize_buckets(model_or_bundle.get("horizon_buckets"))
        cols = (
            list(feature_list)
            if feature_list is not None
            else list(model_or_bundle.get("feature_list", DIRECT_FEATURES))
        )
    else:
        model_type = "recursive"
        models = {"default": model_or_bundle}
        horizon_buckets = list(HORIZON_BUCKETS)
        cols = list(feature_list) if feature_list is not None else load_feature_list()

    print("\nPrecomputing SHAP values...")
    explainers: dict[str, Any] = {}
    shap_records = []

    for prov in PROVINCES:
        p = df_final[df_final["Province"] == prov].sort_values("Datetime").reset_index(drop=True)
        if p.empty:
            continue

        fore_24 = p[p["is_predicted"] == True].head(24)
        if not fore_24.empty and fore_24["predicted"].notna().any():
            peak_idx = int(fore_24["predicted"].idxmax())
        else:
            peak_idx = len(p) - 1

        target_dt = p.at[peak_idx, "Datetime"]
        pred_raw = p.at[peak_idx, "predicted"]

        if model_type == "direct_residual":
            actual_mask = (p["is_predicted"] == False) & p["PM25"].notna()
            if not actual_mask.any():
                print(f"  WARN: No observed actual PM2.5 rows for {prov}; skipping SHAP.")
                continue
            origin_idx = int(p[actual_mask].index.max())
            horizon_pos = int(peak_idx - origin_idx)
            if horizon_pos < 1:
                print(f"  WARN: No forecast peak row after origin for {prov}; skipping SHAP.")
                continue

            X = build_direct_horizon_features(
                p,
                origin_idx,
                horizons=[horizon_pos],
                feature_list=cols,
            )
            origin_dt = pd.Timestamp(p.at[origin_idx, "Datetime"])
            dt_h = int(round((pd.Timestamp(target_dt) - origin_dt).total_seconds() / 3600.0))
            if dt_h >= 1 and dt_h != horizon_pos:
                if "horizon_h" in X.columns:
                    X["horizon_h"] = float(dt_h)
                if "horizon_days" in X.columns:
                    X["horizon_days"] = float(dt_h) / 24.0
                horizon_h = dt_h
            else:
                horizon_h = horizon_pos

            bucket_name = _resolve_horizon_bucket(horizon_h, horizon_buckets)
            bucket_model = models[bucket_name]
            if bucket_name not in explainers:
                explainers[bucket_name] = shap.TreeExplainer(bucket_model)
            explainer = explainers[bucket_name]

            # Must compute shap_values(X) BEFORE reading explainer.expected_value so TreeExplainer
            # refreshes expected_value to the exact XGBoost pred_contribs bias term.
            shap_values = explainer.shap_values(X)
            expected_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
            sv = np.asarray(shap_values).reshape(-1)

            diurnal_base = float(X["diurnal_baseline_pm25"].iloc[0])
            base_value = diurnal_base + expected_val
            pred_val = (
                float(pred_raw)
                if pd.notna(pred_raw)
                else max(0.0, float(diurnal_base + bucket_model.predict(X)[0]))
            )
        else:
            est = next(iter(models.values()))
            if "default" not in explainers:
                explainers["default"] = shap.TreeExplainer(est)
            explainer = explainers["default"]

            X = build_features_single_row(p, peak_idx, cols)
            # Call shap_values(X) before reading expected_value for exact TreeSHAP additivity.
            shap_values = explainer.shap_values(X)
            expected_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
            sv = np.asarray(shap_values).reshape(-1)

            if model_type == "residual_recursive":
                lag24 = float(X["pm25_lag_24h"].iloc[0]) if "pm25_lag_24h" in X.columns else 0.0
                base_value = lag24 + expected_val
                pred_val = (
                    float(pred_raw)
                    if pd.notna(pred_raw)
                    else max(0.0, float(lag24 + est.predict(X)[0]))
                )
            else:
                base_value = expected_val
                pred_val = (
                    float(pred_raw)
                    if pd.notna(pred_raw)
                    else max(0.0, float(est.predict(X)[0]))
                )

        for i, feat in enumerate(cols):
            shap_records.append({
                "Province": prov,
                "target_datetime": target_dt,
                "feature_name": feat,
                "shap_value": float(sv[i]),
                "feature_value": float(X.iloc[0, i]),
                "base_value": base_value,
                "predicted_pm25": pred_val,
            })

    shap_df = pd.DataFrame(shap_records, columns=SHAP_COLUMNS)
    target_path = (
        Path(out_path)
        if out_path is not None
        else DATA_DIR / "processed" / "shap_latest.csv"
    )
    _atomic_write_csv(shap_df, target_path)
    print(f"  Saved SHAP → {target_path}")
    return shap_df


def _opt_float(val: Any) -> float:
    return float(val) if pd.notna(val) else np.nan


def save_prediction_history(
    df_final: pd.DataFrame,
    history_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Append/upsert multi-horizon forecast history in long format to predictions_history.csv.
    """
    target_path = (
        Path(history_path)
        if history_path is not None
        else OUTPUT_DIR / "predictions_history.csv"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    horizon_set = set(HISTORY_HORIZONS)
    records = []

    for prov in PROVINCES:
        p = df_final[df_final["Province"] == prov].sort_values("Datetime").reset_index(drop=True)
        if p.empty:
            continue

        actual_mask = (p["is_predicted"] == False) & p["PM25"].notna()
        if not actual_mask.any():
            continue

        origin_idx = int(p[actual_mask].index.max())
        origin_dt = pd.Timestamp(p.at[origin_idx, "Datetime"])
        persistence_pred = float(p.at[origin_idx, "PM25"])

        fore_rows = p[p["is_predicted"] == True]
        for _, row in fore_rows.iterrows():
            target_dt = pd.Timestamp(row["Datetime"])
            horizon_h = int(round((target_dt - origin_dt).total_seconds() / 3600))
            if horizon_h not in horizon_set:
                continue

            pred_val = row.get("predicted", np.nan)
            if pd.isna(pred_val):
                continue

            hb_raw = row.get("horizon_bucket", np.nan)
            horizon_bucket = str(hb_raw) if pd.notna(hb_raw) else np.nan

            records.append({
                "origin_datetime": origin_dt,
                "target_datetime": target_dt,
                "Province": prov,
                "horizon_h": horizon_h,
                "predicted_pm25": float(pred_val),
                "openmeteo_aq_pred": _opt_float(row.get("openmeteo_aq_pred", np.nan)),
                "persistence_pred": persistence_pred,
                "horizon_bucket": horizon_bucket,
                "pm25_p50": _opt_float(row.get("pm25_p50", np.nan)),
                "ci50_lower": _opt_float(row.get("ci50_lower", np.nan)),
                "ci50_upper": _opt_float(row.get("ci50_upper", np.nan)),
                "ci90_lower": _opt_float(row.get("ci90_lower", np.nan)),
                "ci90_upper": _opt_float(row.get("ci90_upper", np.nan)),
                "alpha_lo_used": _opt_float(row.get("alpha_lo_used", np.nan)),
                "alpha_hi_used": _opt_float(row.get("alpha_hi_used", np.nan)),
                "sigma_used": _opt_float(row.get("sigma_used", np.nan)),
            })

    new_df = pd.DataFrame(records, columns=HISTORY_COLUMNS)

    if target_path.exists() and target_path.stat().st_size > 0:
        existing = pd.read_csv(target_path)
        if not existing.empty and set(LEGACY_HISTORY_COLUMNS).issubset(existing.columns):
            for col in HISTORY_COLUMNS:
                if col not in existing.columns:
                    existing[col] = np.nan
            existing = existing[HISTORY_COLUMNS].copy()
            existing["origin_datetime"] = pd.to_datetime(existing["origin_datetime"])
            existing["target_datetime"] = pd.to_datetime(existing["target_datetime"])
            if new_df.empty:
                combined = existing
            else:
                new_df["origin_datetime"] = pd.to_datetime(new_df["origin_datetime"])
                new_df["target_datetime"] = pd.to_datetime(new_df["target_datetime"])
                combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df
    else:
        combined = new_df

    if not combined.empty:
        combined["horizon_h"] = combined["horizon_h"].astype(int)
        combined = (
            combined.drop_duplicates(
                subset=["origin_datetime", "target_datetime", "Province"],
                keep="last",
            )
            .sort_values(["origin_datetime", "Province", "horizon_h"])
            .reset_index(drop=True)
        )

    _atomic_write_csv(combined[HISTORY_COLUMNS], target_path)
    print(f"  Saved history → {target_path} ({len(combined)} rows)")
    return combined


if __name__ == "__main__":
    now_log = datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%d %H:%M")
    print(f"\n[{now_log}] Running predict pipeline...")

    bundle_or_model, feature_list = load_artifacts()
    df = load_data()

    model_type = (
        bundle_or_model.get("model_type", "recursive")
        if _is_bundle(bundle_or_model)
        else "recursive"
    )
    print(f"\nStarting Prediction (7 Days, model_type={model_type})...")
    results, df_final = run_predict(df, bundle_or_model, feature_list)

    compute_shap_values(bundle_or_model, df_final, feature_list)
    save_predictions(results, df_final, feature_list)
    save_prediction_history(df_final)

    # Preview
    print("\nPreview Prediction (Chiang Mai):")
    print(results[results["Province"] == "Chiang Mai"].head(10))
    print("\nDone.")
