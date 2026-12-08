"""Streamlit Dashboard — PM2.5 Early Warning System, Northern Thailand"""

import json
import os
import sys
from pathlib import Path

# เพิ่ม root และ app directory เข้า path เพื่อให้ import ได้ทุกสภาพแวดล้อม
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error

from components import (
    PROVINCE_COORDS,
    clean_html,
    get_shap_summary_html,
    plot_7day_forecast,
    plot_feature_importance,
    plot_hotspot_priority_map,
    plot_shap_waterfall,
    pm25_level_info,
    render_alert_section,
    render_province_overview,
)
from src.preprocessing.build_features import (
    build_features_single_row,
    load_feature_list,
    load_native_model,
)

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PM2.5 Early Warning — ภาคเหนือ",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent.parent

# ─── Session State ───────────────────────────────────────────────────────────
if "selected_province" not in st.session_state:
    st.session_state["selected_province"] = "Chiang Mai"

# ─── CSS Overrides ────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Prompt:wght@300;400;500;600;700;800&display=swap');
    
    /* Apply Font Globally */
    html, body, [data-testid="stAppViewContainer"], .stApp, .stMarkdown, p, h1, h2, h3, h4, h5, h6 {
        font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif !important;
    }
    
    /* Modern Scrollbars */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(241, 245, 249, 0.5);
        border-radius: 9999px;
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(148, 163, 184, 0.4);
        border-radius: 9999px;
        border: 2px solid transparent;
        background-clip: padding-box;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(100, 116, 139, 0.6);
        border: 2px solid transparent;
        background-clip: padding-box;
    }
    
    /* Clean custom sidebar style */
    [data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.8) !important;
        border-right: 1px solid rgba(226, 232, 240, 0.8) !important;
        backdrop-filter: blur(10px);
    }
    
    /* Elegant tabs override */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px !important;
        border-bottom: 2px solid rgba(226, 232, 240, 0.8) !important;
        background-color: transparent !important;
        padding-top: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif !important;
        font-size: 15px !important;
        font-weight: 600 !important;
        color: #64748b !important;
        background-color: transparent !important;
        border-radius: 10px 10px 0px 0px !important;
        padding: 12px 20px !important;
        border: none !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        margin-bottom: -2px !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #0f62fe !important;
        background-color: rgba(15, 98, 254, 0.04) !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #0f62fe !important;
        background-color: rgba(15, 98, 254, 0.02) !important;
        border-bottom: 3px solid #0f62fe !important;
    }
    
    /* Calendar scroll list */
    .cal-grid {
        display: flex;
        overflow-x: auto;
        gap: 16px;
        padding: 8px 4px 16px 4px;
        scroll-behavior: smooth;
    }
    .cal-item {
        min-width: 125px;
        flex: 0 0 auto;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .cal-item:hover {
        transform: translateY(-6px);
        box-shadow: 0 12px 24px -8px rgba(15, 98, 254, 0.15) !important;
        border-color: rgba(15, 98, 254, 0.3) !important;
    }
    
    /* Premium Cards base style */
    .premium-card {
        background: #ffffff;
        border: 1px solid rgba(226, 232, 240, 0.8);
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: 0 4px 20px -2px rgba(148, 163, 184, 0.06), 0 2px 8px -1px rgba(148, 163, 184, 0.03);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        min-height: 145px;
        position: relative;
        overflow: hidden;
    }
    .premium-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 16px 36px -6px rgba(15, 98, 254, 0.12), 0 4px 12px -2px rgba(15, 98, 254, 0.05);
        border-color: rgba(15, 98, 254, 0.2);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Data Loading (Cached) ────────────────────────────────────────────────────

@st.cache_resource(show_spinner="⚙️ กำลังโหลดโมเดล...")
def load_model_artifacts():
    try:
        model = load_native_model(ROOT / "artifacts" / "xgb_pm25.json")
        feature_names = load_feature_list(ROOT / "artifacts" / "feature_list.json")
        return model, feature_names
    except Exception as e:
        st.error(f"❌ ไม่สามารถโหลด Model Artifacts ได้: {e}")
        st.stop()


@st.cache_data(show_spinner="📂 กำลังโหลดข้อมูล...", ttl=3600)
def load_dashboard_data() -> pd.DataFrame:
    """
    อ่าน dashboard_data.csv ที่ predict.py สร้างไว้แล้ว
    """
    path = ROOT / "data" / "processed" / "dashboard_data.csv"
    if not path.exists():
        st.error(
            "⚠️ ยังไม่มีไฟล์ `dashboard_data.csv`\n\n"
            "รัน `python app/predict.py` ก่อนเพื่อสร้างข้อมูลพยากรณ์"
        )
        st.stop()
    return pd.read_csv(path, parse_dates=["Datetime"])


@st.cache_data(show_spinner="🛰️ กำลังโหลดข้อมูล FIRMS...", ttl=3600)
def load_firms_data() -> pd.DataFrame:
    path = ROOT / "data" / "processed" / "firms_recent_hotspots.csv"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=["acq_date", "latitude", "longitude", "frp"])
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["acq_date", "latitude", "longitude", "frp"])
    if df.empty:
        return pd.DataFrame(columns=["acq_date", "latitude", "longitude", "frp"])
    df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
    return df


@st.cache_data(show_spinner="🧠 กำลังโหลด SHAP values...", ttl=3600)
def load_shap_data() -> pd.DataFrame | None:
    path = ROOT / "data" / "processed" / "shap_latest.csv"
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


@st.cache_data(show_spinner="📊 กำลังโหลดผลประเมินรายวัน...", ttl=1800)
def load_model_metrics() -> pd.DataFrame:
    path = ROOT / "predictions" / "model_metrics.csv"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    required = {"date", "horizon_h", "n_samples", "mae_xgb", "rmse_xgb"}
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame()
    df = df.copy()
    df["date"] = df["date"].astype(str)
    for col in (
        "horizon_h",
        "n_samples",
        "mae_xgb",
        "rmse_xgb",
        "bias_xgb",
        "mae_persistence",
        "rmse_persistence",
        "mae_openmeteo",
        "rmse_openmeteo",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df = df[df["horizon_h"].notna() & df["n_samples"].notna()].copy()
    df["horizon_h"] = df["horizon_h"].astype(int)
    df["n_samples"] = df["n_samples"].astype(int)
    return df


@st.cache_data(show_spinner="📜 กำลังโหลดประวัติพยากรณ์...", ttl=1800)
def load_predictions_history() -> pd.DataFrame:
    path = ROOT / "predictions" / "predictions_history.csv"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    required = {"origin_datetime", "target_datetime", "Province", "horizon_h", "predicted_pm25"}
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame()
    df = df.copy()
    df["origin_datetime"] = pd.to_datetime(df["origin_datetime"], errors="coerce")
    df["target_datetime"] = pd.to_datetime(df["target_datetime"], errors="coerce")
    df["horizon_h"] = pd.to_numeric(df["horizon_h"], errors="coerce")
    df["predicted_pm25"] = pd.to_numeric(df["predicted_pm25"], errors="coerce")
    for col in ("openmeteo_aq_pred", "persistence_pred"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df = df[
        df["target_datetime"].notna()
        & df["horizon_h"].notna()
        & df["predicted_pm25"].notna()
    ].copy()
    df["horizon_h"] = df["horizon_h"].astype(int)
    return df


@st.cache_data(show_spinner="🧪 กำลังโหลดผล Backtest...", ttl=3600)
def load_backtest_metrics() -> dict | None:
    path = ROOT / "data" / "processed" / "backtest_metrics.json"
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ─── Performance & Evaluation Helpers ──────────────────────────────────────────

def _weighted_mean(df: pd.DataFrame, val_col: str, w_col: str = "n_samples") -> float | None:
    if df.empty or val_col not in df.columns or w_col not in df.columns:
        return None
    valid = df[df[val_col].notna() & df[w_col].notna() & (df[w_col] > 0)]
    if valid.empty:
        return None
    return float((valid[val_col] * valid[w_col]).sum() / valid[w_col].sum())


def _weighted_rmse(df: pd.DataFrame, val_col: str, w_col: str = "n_samples") -> float | None:
    if df.empty or val_col not in df.columns or w_col not in df.columns:
        return None
    valid = df[df[val_col].notna() & df[w_col].notna() & (df[w_col] > 0)]
    if valid.empty:
        return None
    return float(np.sqrt(((valid[val_col] ** 2) * valid[w_col]).sum() / valid[w_col].sum()))


def _compute_live_metrics_from_joined(joined: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "date", "horizon_h", "n_samples",
        "mae_xgb", "rmse_xgb", "bias_xgb",
        "mae_persistence", "rmse_persistence",
        "mae_openmeteo", "rmse_openmeteo",
    ]
    if joined.empty:
        return pd.DataFrame(columns=cols)

    df = joined.copy()
    df["date"] = df["target_datetime"].dt.strftime("%Y-%m-%d")
    records = []
    for (date_str, horizon_h), grp in df.groupby(["date", "horizon_h"], sort=True):
        y_true = grp["PM25"].to_numpy(dtype=float)
        y_pred = grp["predicted_pm25"].to_numpy(dtype=float)
        mae_xgb = float(mean_absolute_error(y_true, y_pred))
        rmse_xgb = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        bias_xgb = float((y_pred - y_true).mean())

        valid_p = grp[grp["persistence_pred"].notna()]
        mae_p = float(mean_absolute_error(valid_p["PM25"], valid_p["persistence_pred"])) if not valid_p.empty else np.nan
        rmse_p = float(np.sqrt(mean_squared_error(valid_p["PM25"], valid_p["persistence_pred"]))) if not valid_p.empty else np.nan

        valid_om = grp[grp["openmeteo_aq_pred"].notna()]
        mae_om = float(mean_absolute_error(valid_om["PM25"], valid_om["openmeteo_aq_pred"])) if not valid_om.empty else np.nan
        rmse_om = float(np.sqrt(mean_squared_error(valid_om["PM25"], valid_om["openmeteo_aq_pred"]))) if not valid_om.empty else np.nan

        records.append({
            "date": str(date_str),
            "horizon_h": int(horizon_h),
            "n_samples": int(len(grp)),
            "mae_xgb": mae_xgb,
            "rmse_xgb": rmse_xgb,
            "bias_xgb": bias_xgb,
            "mae_persistence": mae_p,
            "rmse_persistence": rmse_p,
            "mae_openmeteo": mae_om,
            "rmse_openmeteo": rmse_om,
        })
    return pd.DataFrame(records, columns=cols).sort_values(["date", "horizon_h"]).reset_index(drop=True)


def _metric_val(d: dict | None, *keys: str) -> float | None:
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d and d[k] is not None:
            try:
                return float(d[k])
            except (TypeError, ValueError):
                return None
    return None


def _build_backtest_recursive_df(backtest: dict) -> pd.DataFrame:
    rec = backtest.get("recursive_2025")
    if not isinstance(rec, dict):
        return pd.DataFrame()

    day_labels = {
        "day_1": "Day 1",
        "day_3": "Day 3",
        "day_7": "Day 7",
    }
    method_labels = {
        "xgboost": "XGBoost (Recursive)",
        "persistence": "Persistence",
        "diurnal_persistence": "Diurnal Persistence",
    }

    rows = []
    for day_key, day_title in day_labels.items():
        block = rec.get(day_key)
        if not isinstance(block, dict):
            continue
        window_hours = block.get("window_hours", "")
        exact_h = block.get("exact_horizon_h", "")
        n_samples = block.get("n_samples", np.nan)
        horizon_label = f"{day_title} ({window_hours}h)" if window_hours else day_title

        for m_key, m_label in method_labels.items():
            m_data = block.get(m_key)
            if not isinstance(m_data, dict):
                continue
            win = m_data.get("window", m_data) if isinstance(m_data.get("window", m_data), dict) else {}
            ex = m_data.get("exact_h", {}) if isinstance(m_data.get("exact_h"), dict) else {}
            rows.append({
                "Horizon": horizon_label,
                "Method": m_label,
                "Window MAE": _metric_val(win, "mae", "MAE"),
                "Window RMSE": _metric_val(win, "rmse", "RMSE"),
                "Window R²": _metric_val(win, "r2", "R2"),
                "Exact Horizon": f"{exact_h}h" if exact_h != "" else "-",
                "Exact MAE": _metric_val(ex, "mae", "MAE"),
                "Exact RMSE": _metric_val(ex, "rmse", "RMSE"),
                "Exact R²": _metric_val(ex, "r2", "R2"),
                "Samples": int(n_samples) if pd.notna(n_samples) else np.nan,
            })
    return pd.DataFrame(rows)


def _build_backtest_onestep_df(backtest: dict) -> pd.DataFrame:
    one_step = backtest.get("one_step")
    if not isinstance(one_step, dict):
        return pd.DataFrame()

    scope_labels = {
        "all_8_provinces": "All 8 Provinces",
        "chiang_mai": "Chiang Mai",
    }
    split_labels = {
        "train": "Train",
        "validation": "Validation",
        "test": "Test 2025",
    }

    rows = []
    for scope_key, scope_name in scope_labels.items():
        scope_data = one_step.get(scope_key)
        if not isinstance(scope_data, dict):
            continue
        for split_key, split_name in split_labels.items():
            metrics = scope_data.get(split_key)
            if not isinstance(metrics, dict):
                continue
            rows.append({
                "Dataset": scope_name,
                "Split": split_name,
                "MAE": _metric_val(metrics, "mae", "MAE"),
                "RMSE": _metric_val(metrics, "rmse", "RMSE"),
                "R²": _metric_val(metrics, "r2", "R2"),
                "MAPE (%)": _metric_val(metrics, "mape", "MAPE"),
                "Samples": metrics.get("n_samples", np.nan),
            })
    return pd.DataFrame(rows)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
all_data = load_dashboard_data()

with st.sidebar:
    st.title("🌫️ PM2.5 Early Warning")
    st.caption("ระบบเตือนภัยล่วงหน้าฝุ่น PM2.5 ภาคเหนือ")
    st.divider()

    province = st.selectbox(
        "📍 เลือกจังหวัด",
        sorted(PROVINCE_COORDS.keys()),
        index=sorted(PROVINCE_COORDS.keys()).index(st.session_state["selected_province"]),
        key="province_selector"
    )
    if province != st.session_state["selected_province"]:
        st.session_state["selected_province"] = province
        st.rerun()

    st.divider()
    st.markdown("**📡 แหล่งข้อมูล**")
    st.caption("🛰️ ดาวเทียม: NASA FIRMS VIIRS")
    st.caption("🌤️ สภาพอากาศ: Open-Meteo API")
    st.caption("🤖 โมเดล: XGBoost (69 features)")
    st.divider()

    last_update = all_data['Datetime'].max()
    st.caption(f"อัปเดตล่าสุด: {last_update.strftime('%d %b %Y %H:%M')} ICT")

# ─── Main Content ─────────────────────────────────────────────────────────────
prov_data = all_data[all_data["Province"] == province].sort_values("Datetime").reset_index(drop=True)
firms = load_firms_data()
now = pd.Timestamp.now(tz='Asia/Bangkok').tz_localize(None).floor('h')

is_actual_row = prov_data["is_predicted"].astype(str).str.strip().str.lower().isin(["false", "0"])
actual_data = prov_data[is_actual_row & prov_data["PM25"].notna()]
latest = actual_data.iloc[-1] if not actual_data.empty else prov_data.iloc[0]
fore_period = prov_data[(~is_actual_row) & prov_data["predicted"].notna()].head(168)

pm25_now = float(latest["PM25"]) if pd.notna(latest["PM25"]) else 0.0
pm25_pred_max = float(fore_period["predicted"].max()) if not fore_period.empty else pm25_now
pm25_trend = (
    float(fore_period["predicted"].mean() - actual_data.tail(168)["PM25"].mean())
    if not fore_period.empty and not actual_data.empty
    else 0.0
)
wind_deg = float(latest["wind_direction_10m"]) if "wind_direction_10m" in latest and pd.notna(latest["wind_direction_10m"]) else 0.0
temp_now = float(latest["temperature_2m"]) if "temperature_2m" in latest and pd.notna(latest["temperature_2m"]) else 0.0
rh_now = float(latest["relative_humidity_2m"]) if "relative_humidity_2m" in latest and pd.notna(latest["relative_humidity_2m"]) else 0.0

st.markdown(
    clean_html(f"""
    <div style="background: linear-gradient(135deg, #0f62fe 0%, #1d4ed8 50%, #1e40af 100%);
                padding: 30px 35px;
                border-radius: 20px;
                box-shadow: 0 10px 30px -10px rgba(15, 98, 254, 0.25);
                margin-bottom: 28px;
                color: #ffffff;
                position: relative;
                overflow: hidden;">
        <!-- Decorative subtle background glow -->
        <div style="position: absolute; top: -50%; right: -15%; width: 260px; height: 260px; 
                    background: rgba(255, 255, 255, 0.12); border-radius: 50%; filter: blur(45px); pointer-events: none;"></div>
        
        <div style="display: flex; align-items: center; gap: 20px;">
            <div style="font-size: 42px; background: rgba(255, 255, 255, 0.15); width: 76px; height: 76px; 
                        display: flex; align-items: center; justify-content: center; border-radius: 16px; 
                        backdrop-filter: blur(8px); border: 1px solid rgba(255, 255, 255, 0.25); box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.15);">
                🌫️
            </div>
            <div>
                <h1 style="margin: 0; font-size: 26px; font-weight: 800; letter-spacing: -0.5px; font-family: 'Prompt', sans-serif; color: #ffffff; line-height: 1.2;">
                    ระบบเตือนภัยล่วงหน้า PM2.5 — จังหวัด{province}
                </h1>
                <p style="margin: 8px 0 0 0; font-size: 14px; opacity: 0.9; font-weight: 500; font-family: 'Prompt', sans-serif;">
                    ข้อมูล ณ เวลา: <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; background: rgba(255,255,255,0.15); padding: 2px 8px; border-radius: 6px; margin-right: 4px;">{latest['Datetime'].strftime('%d %b %Y %H:%M')}</span> ICT | ระบบประมวลผลสภาพอากาศอัจฉริยะ 8 จังหวัดภาคเหนือ
                </p>
            </div>
        </div>
    </div>
    """),
    unsafe_allow_html=True
)

k1, k2, k3, k4 = st.columns(4)
prev_24h_data = actual_data[actual_data["Datetime"] <= latest["Datetime"] - pd.Timedelta(days=1)] if not actual_data.empty else actual_data
prev_24h = prev_24h_data.iloc[-1] if not prev_24h_data.empty else latest
recent_firms = (
    firms[firms["acq_date"] >= firms["acq_date"].max() - pd.Timedelta(days=1)]
    if not firms.empty and firms["acq_date"].notna().any()
    else firms
)
info_now = pm25_level_info(pm25_now)
info_fore = pm25_level_info(pm25_pred_max)

prev_pm25 = float(prev_24h["PM25"]) if pd.notna(prev_24h["PM25"]) else pm25_now
diff_24h = pm25_now - prev_pm25
diff_color = "#ef4444" if diff_24h > 0 else "#10b981"
diff_text = f"{diff_24h:+.1f} จาก 24h ก่อน"

with k1:
    st.markdown(
        clean_html(f"""
        <div class="premium-card" style="border-left: 5px solid {info_now['color']};">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 13px; font-weight: 700; color: #64748b; font-family: 'Prompt', sans-serif;">PM2.5 ปัจจุบัน</span>
            <span style="font-size: 20px; background: {info_now['color']}15; padding: 4px 8px; border-radius: 8px; line-height: 1;">{info_now['emoji']}</span>
          </div>
          <div style="margin-top: 12px;">
            <span style="font-size: 28px; font-weight: 800; color: #1e293b; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{pm25_now:.1f}</span>
            <span style="font-size: 13px; font-weight: 600; color: #64748b; font-family: 'Prompt', sans-serif; margin-left: 4px;">µg/m³</span>
          </div>
          <div style="font-size: 12px; font-weight: 700; color: {diff_color}; margin-top: 10px; display: flex; align-items: center; gap: 4px; font-family: 'Prompt', sans-serif;">
            <span>{diff_text}</span>
          </div>
        </div>
        """),
        unsafe_allow_html=True
    )

with k2:
    st.markdown(
        clean_html(f"""
        <div class="premium-card" style="border-left: 5px solid {info_fore['color']};">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 13px; font-weight: 700; color: #64748b; font-family: 'Prompt', sans-serif;">สูงสุดพยากรณ์ 7 วัน</span>
            <span style="font-size: 20px; background: {info_fore['color']}15; padding: 4px 8px; border-radius: 8px; line-height: 1;">{info_fore['emoji']}</span>
          </div>
          <div style="margin-top: 12px;">
            <span style="font-size: 28px; font-weight: 800; color: #1e293b; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{pm25_pred_max:.1f}</span>
            <span style="font-size: 13px; font-weight: 600; color: #64748b; font-family: 'Prompt', sans-serif; margin-left: 4px;">µg/m³</span>
          </div>
          <div style="font-size: 11px; font-weight: 700; color: {info_fore['color']}; background: {info_fore['color']}12; padding: 2px 8px; border-radius: 6px; display: inline-block; margin-top: 8px; font-family: 'Prompt', sans-serif;">
            {info_fore['label']}
          </div>
        </div>
        """),
        unsafe_allow_html=True
    )

with k3:
    st.markdown(
        clean_html(f"""
        <div class="premium-card" style="border-left: 5px solid #ff7043;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 13px; font-weight: 700; color: #64748b; font-family: 'Prompt', sans-serif;">จุดความร้อน (24h ล่าสุด)</span>
            <span style="font-size: 20px; background: #ff704315; padding: 4px 8px; border-radius: 8px; line-height: 1;">🔥</span>
          </div>
          <div style="margin-top: 12px;">
            <span style="font-size: 28px; font-weight: 800; color: #1e293b; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{len(recent_firms):,}</span>
            <span style="font-size: 13px; font-weight: 600; color: #64748b; font-family: 'Prompt', sans-serif; margin-left: 4px;">จุด</span>
          </div>
          <div style="font-size: 12px; font-weight: 600; color: #475569; margin-top: 10px; font-family: 'Prompt', sans-serif;">
            FRP รวม <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: #ff7043;">{recent_firms['frp'].sum() if not recent_firms.empty else 0:.0f}</span> MW
          </div>
        </div>
        """),
        unsafe_allow_html=True
    )

with k4:
    st.markdown(
        clean_html(f"""
        <div class="premium-card" style="border-left: 5px solid #0f62fe;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 13px; font-weight: 700; color: #64748b; font-family: 'Prompt', sans-serif;">อุณหภูมิ / ความชื้น</span>
            <span style="font-size: 20px; background: #0f62fe15; padding: 4px 8px; border-radius: 8px; line-height: 1;">🌡️</span>
          </div>
          <div style="margin-top: 12px;">
            <span style="font-size: 28px; font-weight: 800; color: #1e293b; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{temp_now:.1f}</span>
            <span style="font-size: 13px; font-weight: 600; color: #64748b; font-family: 'Prompt', sans-serif; margin-left: 4px;">°C</span>
          </div>
          <div style="font-size: 12px; font-weight: 600; color: #475569; margin-top: 10px; font-family: 'Prompt', sans-serif;">
            ความชื้น <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: #0f62fe;">{rh_now:.0f}%</span>
          </div>
        </div>
        """),
        unsafe_allow_html=True
    )

st.divider()

tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊  ภาพรวม 8 จังหวัด", "🔮  พยากรณ์ 7 วัน", "🚨  ระบบแจ้งเตือน", "🗺️  แผนที่จุดเสี่ยง", "🧠  อธิบายโมเดล (SHAP)", "📈  Model Performance"
])

with tab0:
    render_province_overview(all_data, now)

with tab1:
    st.plotly_chart(plot_7day_forecast(prov_data, province, now=now), use_container_width=True)
    st.subheader("📋 สรุปพยากรณ์รายวัน (7 วันข้างหน้า)")
    if not fore_period.empty:
        daily_rows = fore_period.copy()
        daily_rows["date_obj"] = daily_rows["Datetime"].dt.date
        daily_tbl = daily_rows.groupby("date_obj")["predicted"].agg(["mean", "max", "min"]).reset_index()
        daily_tbl["วันที่"] = pd.to_datetime(daily_tbl["date_obj"]).dt.strftime("%d %b %Y")
        daily_tbl["ระดับ"] = daily_tbl["max"].apply(lambda x: f"{pm25_level_info(x)['emoji']} {pm25_level_info(x)['label']}")
        st.dataframe(daily_tbl[["วันที่", "mean", "max", "min", "ระดับ"]].round(1), use_container_width=True, hide_index=True)

with tab2:
    render_alert_section(pm25_pred_max, province, pm25_trend)
    st.divider()
    st.subheader("📅 ปฏิทินความเสี่ยง (7 วันข้างหน้า)")
    if not fore_period.empty:
        daily_cal = fore_period.copy()
        daily_cal["date"] = daily_cal["Datetime"].dt.date
        daily_max = daily_cal.groupby("date")["predicted"].max().reset_index()
        st.markdown('<div class="cal-grid">', unsafe_allow_html=True)
        for _, row in daily_max.iterrows():
            info = pm25_level_info(row["predicted"])
            st.markdown(clean_html(f"""
                <div class="cal-item" style="background: rgba(255, 255, 255, 0.85);
                             border: 1px solid rgba(226, 232, 240, 0.8);
                             border-top: 4px solid {info['color']};
                             text-align: center;
                             padding: 16px 12px;
                             border-radius: 16px;
                             box-shadow: 0 4px 12px -2px rgba(148, 163, 184, 0.05);
                             min-width: 120px;
                             backdrop-filter: blur(8px);
                             font-family: 'Prompt', sans-serif;">
                  <div style="font-size: 28px; margin-bottom: 8px; line-height: 1;">{info["emoji"]}</div>
                  <div style="font-size: 11px; font-weight: 700; color: #64748b; text-transform: uppercase; font-family: 'Prompt', sans-serif; letter-spacing: 0.5px;">{row["date"].strftime("%d %b")}</div>
                  <div style="font-weight: 800; color: #1e293b; font-size: 20px; margin: 6px 0; font-family: 'Plus Jakarta Sans', sans-serif;">{row["predicted"]:.0f}</div>
                  <div style="font-size: 10px; font-weight: 800; color: {info['color']}; background: {info['color']}12; padding: 3px 8px; border-radius: 6px; display: inline-block; font-family: 'Prompt', sans-serif; border: 1px solid {info['color']}20;">
                    {info["label"]}
                  </div>
                </div>
                """), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

with tab3:
    col_map, col_ctrl = st.columns([3, 1])
    with col_ctrl:
        st.subheader("⚙️ ตั้งค่า")
        days_back = st.slider("ย้อนหลัง (วัน)", 1, 90, 30)
        top_n = st.slider("Top N จุดสำคัญ", 5, 50, 20)
        wind_override = st.number_input("ทิศทางลม (องศา)", 0.0, 360.0, float(wind_deg), step=5.0)
    with col_map:
        recent_firms_tab = (
            firms[firms["acq_date"] >= firms["acq_date"].max() - pd.Timedelta(days=days_back)]
            if not firms.empty and firms["acq_date"].notna().any()
            else firms
        )
        st.plotly_chart(plot_hotspot_priority_map(recent_firms_tab, province, wind_override, top_n), use_container_width=True)

with tab4:
    st.subheader("🧠 อธิบายการตัดสินใจของโมเดล (SHAP)")
    model, feature_names = load_model_artifacts()
    shap_df = load_shap_data()

    explained_dt = None
    pm25_latest_pred = None
    if shap_df is not None and not shap_df.empty and "Province" in shap_df.columns:
        prov_shap = shap_df[shap_df["Province"] == province]
        if not prov_shap.empty:
            if "target_datetime" in prov_shap.columns and prov_shap["target_datetime"].notna().any():
                parsed_dt = pd.to_datetime(prov_shap["target_datetime"].dropna().iloc[0], errors="coerce")
                if pd.notna(parsed_dt):
                    explained_dt = pd.Timestamp(parsed_dt)
            if "predicted_pm25" in prov_shap.columns and prov_shap["predicted_pm25"].notna().any():
                pred_num = pd.to_numeric(prov_shap["predicted_pm25"], errors="coerce").dropna()
                if not pred_num.empty:
                    pm25_latest_pred = float(pred_num.iloc[0])

    fore_24h = fore_period.head(24)
    target_idx = None
    if explained_dt is not None and not prov_data.empty:
        dt_matches = prov_data.index[prov_data["Datetime"] == explained_dt]
        if len(dt_matches) > 0:
            target_idx = int(dt_matches[-1])

    if target_idx is None:
        if not fore_24h.empty and fore_24h["predicted"].notna().any():
            target_idx = int(fore_24h["predicted"].idxmax())
            if explained_dt is None:
                explained_dt = pd.Timestamp(prov_data.loc[target_idx, "Datetime"])
        elif not prov_data.empty:
            target_idx = len(prov_data) - 1
            if explained_dt is None:
                explained_dt = pd.Timestamp(prov_data.loc[target_idx, "Datetime"])

    if pm25_latest_pred is None:
        if target_idx is not None and not prov_data.empty:
            val = prov_data.loc[target_idx, "predicted"]
            if pd.isna(val):
                val = prov_data.loc[target_idx, "PM25"]
            pm25_latest_pred = float(val) if pd.notna(val) else 0.0
        else:
            pm25_latest_pred = 0.0

    if explained_dt is not None:
        st.caption(
            f"🎯 อธิบายช่วงพยากรณ์สูงสุดใน 24 ชม. ข้างหน้า: "
            f"**{explained_dt.strftime('%d %b %Y %H:%M')} ICT** "
            f"(ค่าพยากรณ์ {pm25_latest_pred:.1f} µg/m³)"
        )

    if target_idx is not None and not prov_data.empty:
        p_for_feat = prov_data.copy()
        if "predicted" in p_for_feat.columns:
            p_for_feat["PM25"] = p_for_feat["PM25"].fillna(p_for_feat["predicted"])
        X_latest_full = build_features_single_row(p_for_feat, target_idx, feature_names)
    else:
        X_latest_full = pd.DataFrame(0.0, index=[0], columns=feature_names)

    summary_html = get_shap_summary_html(
        model,
        X_latest_full,
        feature_names,
        pm25_latest_pred,
        precomputed_shap=shap_df,
        province=province,
        target_datetime=explained_dt,
    )
    if summary_html:
        st.markdown(
            f"<div style='background:#e3f2fd;border-left:4px solid #42a5f5;padding:14px;border-radius:8px;margin-bottom:16px;color:#1565c0'>{summary_html}</div>",
            unsafe_allow_html=True,
        )
    c1, c2 = st.columns(2)
    with c1:
        wf_fig = plot_shap_waterfall(
            model,
            X_latest_full,
            feature_names,
            precomputed_shap=shap_df,
            province=province,
            target_datetime=explained_dt,
        )
        if wf_fig:
            st.plotly_chart(wf_fig, use_container_width=True)
        else:
            st.warning("ไม่สามารถแสดง SHAP Waterfall ได้")
    with c2:
        st.plotly_chart(plot_feature_importance(model, feature_names), use_container_width=True)

with tab5:
    st.subheader("📈 การติดตามความแม่นยำของโมเดล (Live Evaluation & Backtest)")
    try:
        metrics_df = load_model_metrics()
        hist_df = load_predictions_history()

        actual_all = all_data.copy()
        actual_mask = actual_all["is_predicted"].astype(str).str.strip().str.lower().isin(["false", "0"])
        actual_all["PM25"] = pd.to_numeric(actual_all["PM25"], errors="coerce")
        actual_all = (
            actual_all[actual_mask & actual_all["PM25"].notna()][["Province", "Datetime", "PM25"]]
            .drop_duplicates(subset=["Province", "Datetime"], keep="last")
        )

        live_joined = pd.DataFrame()
        if not hist_df.empty and not actual_all.empty:
            live_joined = hist_df.merge(
                actual_all,
                left_on=["Province", "target_datetime"],
                right_on=["Province", "Datetime"],
                how="inner",
            )

        live_eval_from_hist = _compute_live_metrics_from_joined(live_joined)
        if not metrics_df.empty and not live_eval_from_hist.empty:
            eval_df = (
                pd.concat([metrics_df, live_eval_from_hist], ignore_index=True)
                .drop_duplicates(subset=["date", "horizon_h"], keep="last")
                .sort_values(["date", "horizon_h"])
                .reset_index(drop=True)
            )
        elif not metrics_df.empty:
            eval_df = metrics_df.sort_values(["date", "horizon_h"]).reset_index(drop=True)
        else:
            eval_df = live_eval_from_hist

        st.markdown("### 📡 Live Forecast Evaluation")
        if eval_df.empty:
            st.info(
                "⏳ ระบบเพิ่งอัปเกรดเป็น long-format multi-horizon — "
                "Metrics แบบ Live จะเริ่มแสดงหลังครบรอบการพยากรณ์และตรวจวัดจริง 24 ชม."
            )
            if not hist_df.empty:
                latest_origin = hist_df["origin_datetime"].max()
                origin_txt = latest_origin.strftime("%d %b %Y %H:%M ICT") if pd.notna(latest_origin) else "-"
                st.caption(
                    f"บันทึกการพยากรณ์ล่วงหน้าแล้ว {len(hist_df):,} แถว "
                    f"(Origin ล่าสุด: {origin_txt}) รอค่าตรวจวัดจริงเพื่อคำนวณผลประเมิน"
                )
        else:
            focus_h = 24 if (eval_df["horizon_h"] == 24).any() else int(eval_df["horizon_h"].min())
            focus_df = eval_df[eval_df["horizon_h"] == focus_h]

            mae_xgb_h = _weighted_mean(focus_df, "mae_xgb")
            rmse_xgb_h = _weighted_rmse(focus_df, "rmse_xgb")
            mae_pers_h = _weighted_mean(focus_df, "mae_persistence")
            mae_om_h = _weighted_mean(focus_df, "mae_openmeteo")
            total_samples = int(eval_df["n_samples"].sum())
            focus_samples = int(focus_df["n_samples"].sum())

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                f"MAE ({focus_h}h XGBoost)",
                f"{mae_xgb_h:.2f} µg/m³" if mae_xgb_h is not None else "N/A",
            )
            m2.metric(
                f"RMSE ({focus_h}h XGBoost)",
                f"{rmse_xgb_h:.2f} µg/m³" if rmse_xgb_h is not None else "N/A",
            )
            if mae_pers_h is not None and mae_xgb_h is not None:
                m3.metric(
                    f"vs Persistence ({focus_h}h)",
                    f"{mae_pers_h:.2f} µg/m³",
                    delta=f"{mae_xgb_h - mae_pers_h:+.2f} MAE",
                    delta_color="inverse",
                )
            else:
                m3.metric(f"vs Persistence ({focus_h}h)", "N/A")

            if mae_om_h is not None and mae_xgb_h is not None:
                m4.metric(
                    f"vs Open-Meteo AQ ({focus_h}h)",
                    f"{mae_om_h:.2f} µg/m³",
                    delta=f"{mae_xgb_h - mae_om_h:+.2f} MAE",
                    delta_color="inverse",
                )
            else:
                m4.metric(f"vs Open-Meteo AQ ({focus_h}h)", "N/A")

            m5.metric("Total Samples", f"{total_samples:,}", delta=f"{focus_h}h: {focus_samples:,}")

            # Grouped bar chart across horizon_h
            horizon_rows = []
            for h, h_grp in eval_df.groupby("horizon_h", sort=True):
                horizon_rows.append({
                    "horizon_h": int(h),
                    "horizon_label": f"{int(h)}h",
                    "mae_xgb": _weighted_mean(h_grp, "mae_xgb"),
                    "mae_persistence": _weighted_mean(h_grp, "mae_persistence"),
                    "mae_openmeteo": _weighted_mean(h_grp, "mae_openmeteo"),
                    "rmse_xgb": _weighted_rmse(h_grp, "rmse_xgb"),
                    "rmse_persistence": _weighted_rmse(h_grp, "rmse_persistence"),
                    "rmse_openmeteo": _weighted_rmse(h_grp, "rmse_openmeteo"),
                })
            horizon_summary = pd.DataFrame(horizon_rows).sort_values("horizon_h")

            col_mae, col_rmse = st.columns(2)
            with col_mae:
                fig_mae_h = go.Figure()
                fig_mae_h.add_trace(go.Bar(
                    name="XGBoost",
                    x=horizon_summary["horizon_label"],
                    y=horizon_summary["mae_xgb"],
                    marker_color="#0f62fe",
                ))
                if horizon_summary["mae_persistence"].notna().any():
                    fig_mae_h.add_trace(go.Bar(
                        name="Persistence",
                        x=horizon_summary["horizon_label"],
                        y=horizon_summary["mae_persistence"],
                        marker_color="#94a3b8",
                    ))
                if horizon_summary["mae_openmeteo"].notna().any():
                    fig_mae_h.add_trace(go.Bar(
                        name="Open-Meteo AQ",
                        x=horizon_summary["horizon_label"],
                        y=horizon_summary["mae_openmeteo"],
                        marker_color="#ff7043",
                    ))
                fig_mae_h.update_layout(
                    title="เปรียบเทียบ MAE ตาม Horizon",
                    barmode="group",
                    xaxis_title="Forecast Horizon",
                    yaxis_title="MAE (µg/m³)",
                    height=380,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", y=1.12),
                )
                st.plotly_chart(fig_mae_h, use_container_width=True)

            with col_rmse:
                fig_rmse_h = go.Figure()
                fig_rmse_h.add_trace(go.Bar(
                    name="XGBoost",
                    x=horizon_summary["horizon_label"],
                    y=horizon_summary["rmse_xgb"],
                    marker_color="#0f62fe",
                ))
                if horizon_summary["rmse_persistence"].notna().any():
                    fig_rmse_h.add_trace(go.Bar(
                        name="Persistence",
                        x=horizon_summary["horizon_label"],
                        y=horizon_summary["rmse_persistence"],
                        marker_color="#94a3b8",
                    ))
                if horizon_summary["rmse_openmeteo"].notna().any():
                    fig_rmse_h.add_trace(go.Bar(
                        name="Open-Meteo AQ",
                        x=horizon_summary["horizon_label"],
                        y=horizon_summary["rmse_openmeteo"],
                        marker_color="#ff7043",
                    ))
                fig_rmse_h.update_layout(
                    title="เปรียบเทียบ RMSE ตาม Horizon",
                    barmode="group",
                    xaxis_title="Forecast Horizon",
                    yaxis_title="RMSE (µg/m³)",
                    height=380,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", y=1.12),
                )
                st.plotly_chart(fig_rmse_h, use_container_width=True)

            # Daily MAE trend chart
            avail_horizons = sorted(eval_df["horizon_h"].unique().tolist())
            default_idx = avail_horizons.index(focus_h) if focus_h in avail_horizons else 0
            selected_trend_h = st.selectbox(
                "เลือก Horizon สำหรับแนวโน้ม MAE รายวัน",
                avail_horizons,
                index=default_idx,
                format_func=lambda h: f"{h} ชั่วโมง ({h}h)",
                key="perf_trend_horizon",
            )
            trend_df = eval_df[eval_df["horizon_h"] == selected_trend_h].sort_values("date")
            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(
                x=trend_df["date"], y=trend_df["mae_xgb"],
                name="XGBoost", mode="lines+markers",
                line=dict(color="#0f62fe", width=2.5),
            ))
            if trend_df["mae_persistence"].notna().any():
                fig_trend.add_trace(go.Scatter(
                    x=trend_df["date"], y=trend_df["mae_persistence"],
                    name="Persistence", mode="lines+markers",
                    line=dict(color="#94a3b8", width=2, dash="dash"),
                ))
            if trend_df["mae_openmeteo"].notna().any():
                fig_trend.add_trace(go.Scatter(
                    x=trend_df["date"], y=trend_df["mae_openmeteo"],
                    name="Open-Meteo AQ", mode="lines+markers",
                    line=dict(color="#ff7043", width=2, dash="dot"),
                ))
            fig_trend.update_layout(
                title=f"แนวโน้ม MAE รายวัน (Horizon {selected_trend_h}h)",
                xaxis_title="วันที่",
                yaxis_title="MAE (µg/m³)",
                height=360,
                hovermode="x unified",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_trend, use_container_width=True)

            # Per-province error breakdown
            st.markdown("#### 🗺️ ความคลาดเคลื่อนรายจังหวัด (Live Overlap)")
            if not live_joined.empty:
                prov_records = []
                for prov_name, grp in live_joined.groupby("Province", sort=True):
                    y_t = grp["PM25"].to_numpy(dtype=float)
                    y_p = grp["predicted_pm25"].to_numpy(dtype=float)
                    valid_pers = grp[grp["persistence_pred"].notna()]
                    pers_mae = (
                        float(mean_absolute_error(valid_pers["PM25"], valid_pers["persistence_pred"]))
                        if not valid_pers.empty
                        else np.nan
                    )
                    prov_records.append({
                        "Province": prov_name,
                        "Samples": int(len(grp)),
                        "MAE (XGBoost)": float(mean_absolute_error(y_t, y_p)),
                        "RMSE (XGBoost)": float(np.sqrt(mean_squared_error(y_t, y_p))),
                        "Bias (Pred - Actual)": float((y_p - y_t).mean()),
                        "MAE (Persistence)": pers_mae,
                    })
                prov_df = pd.DataFrame(prov_records).sort_values("MAE (XGBoost)", ascending=False)
                c_pbar, c_ptbl = st.columns([1.2, 1])
                with c_pbar:
                    fig_prov = px.bar(
                        prov_df.sort_values("MAE (XGBoost)"),
                        x="MAE (XGBoost)",
                        y="Province",
                        orientation="h",
                        color="MAE (XGBoost)",
                        color_continuous_scale=["#93c5fd", "#0f62fe"],
                        title="MAE รายจังหวัด (ทุก Horizon รวม)",
                    )
                    fig_prov.update_layout(
                        height=360,
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        showlegend=False,
                        coloraxis_showscale=False,
                    )
                    st.plotly_chart(fig_prov, use_container_width=True)
                with c_ptbl:
                    st.dataframe(prov_df.round(2), use_container_width=True, hide_index=True)
            else:
                st.caption("ยังไม่พบช่วงเวลาซ้อนทับระหว่าง `predictions_history.csv` และ `dashboard_data.csv` สำหรับจำแนกรายจังหวัด")

        st.divider()
        st.markdown("### 🧪 Offline 2025 Recursive Backtest Benchmark")
        backtest_metrics = load_backtest_metrics()
        if backtest_metrics is None:
            st.info(
                "ℹ️ ยังไม่มีไฟล์ผล Backtest ออฟไลน์ (`data/processed/backtest_metrics.json`) — "
                "สามารถสร้างได้ด้วย `python src/modeling/evaluate.py`"
            )
        else:
            rec_df = _build_backtest_recursive_df(backtest_metrics)
            if not rec_df.empty:
                c_bt_chart, c_bt_tbl = st.columns([1, 1.35])
                with c_bt_chart:
                    fig_bt = px.bar(
                        rec_df,
                        x="Horizon",
                        y="Window MAE",
                        color="Method",
                        barmode="group",
                        color_discrete_map={
                            "XGBoost (Recursive)": "#0f62fe",
                            "Persistence": "#94a3b8",
                            "Diurnal Persistence": "#ff7043",
                        },
                        title="Recursive Backtest 2025 — Window MAE",
                    )
                    fig_bt.update_layout(
                        height=360,
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        legend=dict(orientation="h", y=1.15),
                    )
                    st.plotly_chart(fig_bt, use_container_width=True)
                with c_bt_tbl:
                    st.dataframe(rec_df.round(3), use_container_width=True, hide_index=True)

            one_step_df = _build_backtest_onestep_df(backtest_metrics)
            if not one_step_df.empty:
                with st.expander("📊 1-Step Teacher-Forced Evaluation (Train / Val / Test 2025)", expanded=False):
                    st.dataframe(one_step_df.round(4), use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"เกิดข้อผิดพลาดในการโหลดข้อมูลประสิทธิภาพโมเดล: {e}")
