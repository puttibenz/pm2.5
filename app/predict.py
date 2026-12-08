# Pipeline: Load Data → Recursive Feature Engineering → Load Model → Predict 7 Days → Save
# ═══════════════════════════════════════════════════════════════

from __future__ import annotations

import sys
from datetime import datetime, timedelta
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

from src.preprocessing.build_features import (
    build_features_single_row,
    load_feature_list,
    load_native_model,
)

# ── Config ────────────────────────────────────────────────────

DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHAP_COLUMNS = [
    "Province",
    "target_datetime",
    "feature_name",
    "shap_value",
    "feature_value",
    "base_value",
    "predicted_pm25",
]

HISTORY_COLUMNS = [
    "origin_datetime",
    "target_datetime",
    "Province",
    "horizon_h",
    "predicted_pm25",
    "openmeteo_aq_pred",
    "persistence_pred",
]


def _now_bangkok_naive() -> pd.Timestamp:
    """Return current Asia/Bangkok wall-clock time as a naive Timestamp."""
    return pd.Timestamp(datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None))


def load_artifacts(
    model_path: Path | str | None = None,
    feature_path: Path | str | None = None,
):
    model = load_native_model(model_path)
    feature_list = load_feature_list(feature_path)
    return model, feature_list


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

    # 1. โหลดข้อมูลอดีต (Meteo + PM2.5)
    meteo_path = base_data_dir / "raw" / "openmeteo_all_provinces.csv"
    if not meteo_path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ {meteo_path.name}")

    hist_df = pd.read_csv(meteo_path, parse_dates=["Datetime"])
    # เอาแค่ 10 วันล่าสุดเพื่อทำ Lag/Rolling
    hist_df = hist_df[hist_df["Datetime"] >= cutoff].copy()

    # เก็บค่า Open-Meteo AQ forecast ในอนาคตไว้เปรียบเทียบก่อนเคลียร์ PM2.5 เพื่อทำนายแบบ Recursive
    hist_df["openmeteo_aq_pred"] = hist_df["PM25"]
    hist_df.loc[hist_df["Datetime"] >= now_th, "PM25"] = np.nan

    # 2. โหลดข้อมูลพยากรณ์อากาศ (ที่สร้างใหม่)
    forecast_path = base_data_dir / "raw" / "openmeteo_forecast_7d.csv"
    if forecast_path.exists():
        forecast_df = pd.read_csv(forecast_path, parse_dates=["Datetime"])
        print(f"  Loaded forecast: {len(forecast_df)} rows")
    else:
        print("  WARN: ไม่พบ openmeteo_forecast_7d.csv — จะใช้ข้อมูลจาก fetch_daily (3 วัน) แทน")
        forecast_df = hist_df[
            hist_df["Datetime"] > hist_df["Datetime"].max() - pd.Timedelta(hours=1)
        ].copy()

    # 3. โหลด Hotspot
    hotspot_path = base_data_dir / "processed" / "firms_daily_by_province.csv"
    if hotspot_path.exists():
        hotspot = pd.read_csv(hotspot_path, parse_dates=["date"])
    else:
        hotspot = pd.DataFrame(
            columns=["date", "Province", "hotspot_count", "frp_sum", "frp_mean"]
        )

    # สำหรับ Forecast เราจะสมมติ Hotspot = ค่าเฉลี่ย 3 วันล่าสุด
    if not hotspot.empty:
        recent_hotspot = hotspot[
            hotspot["date"] >= hotspot["date"].max() - pd.Timedelta(days=3)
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

    # เตรียม Dataframe หลัก: รวม Historical + Forecast
    full_meteo = pd.concat([hist_df, forecast_df], ignore_index=True).drop_duplicates(
        ["Datetime", "Province"]
    )
    full_meteo = full_meteo.sort_values(["Province", "Datetime"]).reset_index(drop=True)

    full_meteo["date"] = full_meteo["Datetime"].dt.normalize()
    df = full_meteo.merge(hotspot, on=["date", "Province"], how="left")

    # เติม Hotspot อนาคตด้วย Proxy
    for prov in PROVINCES:
        mask = (df["Province"] == prov) & (df["hotspot_count"].isna())
        prov_proxy = hotspot_proxy[hotspot_proxy["Province"] == prov]
        if not prov_proxy.empty:
            df.loc[mask, "hotspot_count"] = prov_proxy["hotspot_count"].values[0]
            df.loc[mask, "frp_sum"] = prov_proxy["frp_sum"].values[0]
            df.loc[mask, "frp_mean"] = prov_proxy["frp_mean"].values[0]

    df[["hotspot_count", "frp_sum", "frp_mean"]] = df[
        ["hotspot_count", "frp_sum", "frp_mean"]
    ].fillna(0)
    return df


def run_recursive_predict(df: pd.DataFrame, model, feature_list: list[str]):
    """
    ทำนายทีละชั่วโมงแบบ Recursive สำหรับทุกจังหวัด
    """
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
            pred = model.predict(X)[0]
            pred = max(0.0, float(pred))  # ป้องกันค่าติดลบ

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


def save_predictions(
    results: pd.DataFrame,
    df_final: pd.DataFrame,
    feature_list: list[str],
    out_path: Path | str | None = None,
    dashboard_path: Path | str | None = None,
):
    df_out = df_final.copy()

    # บันทึกเป็น CSV สำหรับแสดงผลพยากรณ์ 7 วัน
    pred_out_path = Path(out_path) if out_path is not None else OUTPUT_DIR / "predictions_7d.csv"
    pred_out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(pred_out_path, index=False)
    print(f"  Saved → {pred_out_path}")

    # บันทึกไฟล์สำหรับ Dashboard (รวมประวัติย้อนหลัง + พยากรณ์)
    dash_out_path = (
        Path(dashboard_path)
        if dashboard_path is not None
        else DATA_DIR / "processed" / "dashboard_data.csv"
    )
    dash_out_path.parent.mkdir(parents=True, exist_ok=True)

    if df_out.empty:
        df_out.to_csv(dash_out_path, index=False)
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

    # กรองคอลัมน์ที่จำเป็นสำหรับ Dashboard และ SHAP
    base_cols = [
        "Datetime", "Province", "PM25", "predicted", "is_predicted",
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

    dashboard_df[save_cols].to_csv(dash_out_path, index=False)
    print(f"  Saved → {dash_out_path} ({len(dashboard_df)} rows)")


def compute_shap_values(
    model,
    df_final: pd.DataFrame,
    feature_list: list[str],
    out_path: Path | str | None = None,
) -> pd.DataFrame | None:
    """
    Precompute SHAP values for the 24h Peak forecast row of each province.
    Saves to data/processed/shap_latest.csv
    """
    try:
        import shap
    except ImportError:
        print("  WARN: Library 'shap' not found. Skipping precompute.")
        return None

    print("\nPrecomputing SHAP values...")
    explainer = shap.TreeExplainer(model)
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

        # Build features for the 24h peak row using build_features_single_row
        X = build_features_single_row(p, peak_idx, feature_list)

        # คำนวณ SHAP (extract scalar safely for shap 0.51 + numpy 2.x)
        shap_values = explainer.shap_values(X)
        base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        sv = np.asarray(shap_values).reshape(-1)

        target_dt = p.at[peak_idx, "Datetime"]
        pred_raw = p.at[peak_idx, "predicted"]
        pred_val = (
            float(pred_raw)
            if pd.notna(pred_raw)
            else max(0.0, float(model.predict(X)[0]))
        )

        for i, feat in enumerate(feature_list):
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
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shap_df.to_csv(target_path, index=False)
    print(f"  Saved SHAP → {target_path}")
    return shap_df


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

            aq_val = row.get("openmeteo_aq_pred", np.nan)
            openmeteo_aq_pred = float(aq_val) if pd.notna(aq_val) else np.nan

            records.append({
                "origin_datetime": origin_dt,
                "target_datetime": target_dt,
                "Province": prov,
                "horizon_h": horizon_h,
                "predicted_pm25": float(pred_val),
                "openmeteo_aq_pred": openmeteo_aq_pred,
                "persistence_pred": persistence_pred,
            })

    new_df = pd.DataFrame(records, columns=HISTORY_COLUMNS)

    if target_path.exists() and target_path.stat().st_size > 0:
        existing = pd.read_csv(target_path)
        if not existing.empty and set(HISTORY_COLUMNS).issubset(existing.columns):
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

    combined[HISTORY_COLUMNS].to_csv(target_path, index=False)
    print(f"  Saved history → {target_path} ({len(combined)} rows)")
    return combined


if __name__ == "__main__":
    now_log = datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%d %H:%M")
    print(f"\n[{now_log}] Running recursive predict pipeline...")

    model, feature_list = load_artifacts()
    df = load_data()

    print("\nStarting Recursive Prediction (7 Days)...")
    results, df_final = run_recursive_predict(df, model, feature_list)

    compute_shap_values(model, df_final, feature_list)
    save_predictions(results, df_final, feature_list)
    save_prediction_history(df_final)

    # Preview
    print("\nPreview Prediction (Chiang Mai):")
    print(results[results["Province"] == "Chiang Mai"].head(10))
    print("\nDone.")
