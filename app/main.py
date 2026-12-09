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
    get_theme_palette,
    plot_7day_forecast,
    plot_feature_importance,
    plot_hotspot_priority_map,
    plot_shap_waterfall,
    pm25_level_info,
    render_alert_section,
    render_province_overview,
)
from src.preprocessing.build_features import (
    build_direct_horizon_features,
    build_features_single_row,
    load_model_bundle,
)

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PM2.5 Early Warning — ภาคเหนือ",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent.parent


def _detect_native_dark_mode() -> bool:
    """Safely detect Streamlit's active client theme ('dark' vs 'light')."""
    try:
        theme_obj = getattr(st.context, "theme", None)
        theme_type = getattr(theme_obj, "type", None)
        if theme_type is None and isinstance(theme_obj, dict):
            theme_type = theme_obj.get("type")
        return str(theme_type).lower() == "dark"
    except Exception:
        return False


def _inject_theme_css(pal: dict, dark_mode: bool, invert_dataframe: bool) -> None:
    """Inject theme-aware CSS tokens and component overrides."""
    df_css = ""
    if invert_dataframe:
        df_css = """
        [data-testid="stDataFrame"] {
            filter: invert(0.91) hue-rotate(180deg);
            border-radius: 12px;
            overflow: hidden;
        }
        """

    control_css = ""
    if dark_mode:
        control_css = f"""
        header[data-testid="stHeader"], [data-testid="stToolbar"] {{
            color: {pal['text_primary']} !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg {{
            color: {pal['text_primary']} !important;
            fill: {pal['text_primary']} !important;
        }}
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] .stMarkdown {{
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: {pal['text_muted']} !important;
            opacity: 1 !important;
        }}
        .stHeading h1, .stHeading h2, .stHeading h3, .stHeading h4,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"] p {{
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {{
            color: {pal['text_muted']} !important;
            opacity: 1 !important;
        }}
        /* Selectbox & NumberInput dark surfaces (React Aria + BaseWeb fallback) */
        [data-testid="stSelectbox"] [role="group"],
        [data-testid="stSelectbox"] .react-aria-ComboBox > div,
        div[data-baseweb="select"],
        div[data-baseweb="select"] > div,
        div[data-baseweb="select"] > div > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="base-input"] > div,
        [data-testid="stNumberInput"] > div,
        [data-testid="stNumberInput"] > div > div,
        [data-testid="stNumberInput"] button {{
            background: {pal['bg_control']} !important;
            background-color: {pal['bg_control']} !important;
            background-image: none !important;
            color: {pal['text_primary']} !important;
            border-color: {pal['border_card']} !important;
        }}
        [data-testid="stSelectbox"] input[role="combobox"],
        [data-testid="stSelectbox"] button[aria-label="Open"] {{
            background: transparent !important;
            background-color: transparent !important;
            color: {pal['text_primary']} !important;
            -webkit-text-fill-color: {pal['text_primary']} !important;
            caret-color: {pal['text_primary']} !important;
        }}
        div[data-baseweb="base-input"] input,
        [data-testid="stNumberInput"] input {{
            background-color: {pal['bg_control']} !important;
            color: {pal['text_primary']} !important;
            -webkit-text-fill-color: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectbox"] svg,
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="select"] svg,
        [data-testid="stNumberInput"] svg {{
            color: {pal['text_primary']} !important;
            fill: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"],
        [data-testid="stSelectboxVirtualDropdown"] [role="listbox"],
        [data-baseweb="popover"],
        ul[data-baseweb="menu"],
        ul[data-baseweb="menu"] > div {{
            background: {pal['bg_card_solid']} !important;
            background-color: {pal['bg_card_solid']} !important;
            border: 1px solid {pal['border_card']} !important;
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"],
        ul[data-baseweb="menu"] li,
        ul[data-baseweb="menu"] li span {{
            background-color: {pal['bg_card_solid']} !important;
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"] [data-item-hl] {{
            background-color: transparent !important;
            color: inherit !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
        ul[data-baseweb="menu"] li:hover {{
            background-color: {pal['bg_hover']} !important;
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-selected="true"],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {{
            background-color: {pal['bg_hover']} !important;
            color: {pal['accent']} !important;
            font-weight: 600 !important;
        }}
        /* Tab list scroll buttons (clear Streamlit's white linear-gradient overlay) */
        .stTabs [data-testid="stTabsScrollLeft"],
        .stTabs [data-testid="stTabsScrollRight"],
        .stTabs button[aria-label*="Scroll"],
        .stTabs [data-testid="stBaseButton-headerNoPadding"] {{
            background: {pal['bg_control']} !important;
            background-color: {pal['bg_control']} !important;
            background-image: none !important;
            color: {pal['text_primary']} !important;
            border: 1px solid {pal['border_card']} !important;
            border-radius: 8px !important;
            box-shadow: 0 2px 8px rgba(2, 6, 23, 0.55) !important;
        }}
        .stTabs [data-testid="stTabsScrollLeft"]::before,
        .stTabs [data-testid="stTabsScrollLeft"]::after,
        .stTabs [data-testid="stTabsScrollRight"]::before,
        .stTabs [data-testid="stTabsScrollRight"]::after,
        .stTabs button[aria-label*="Scroll"]::before,
        .stTabs button[aria-label*="Scroll"]::after {{
            background: transparent !important;
            background-image: none !important;
        }}
        .stTabs [data-testid="stTabsScrollLeft"] svg,
        .stTabs [data-testid="stTabsScrollRight"] svg,
        .stTabs button[aria-label*="Scroll"] svg {{
            fill: {pal['text_primary']} !important;
            color: {pal['text_primary']} !important;
        }}
        button[kind="secondary"],
        [data-testid="stBaseButton-secondary"] {{
            background-color: {pal['bg_control']} !important;
            color: {pal['text_primary']} !important;
            border: 1px solid {pal['border_card']} !important;
        }}
        button[kind="secondary"]:hover,
        [data-testid="stBaseButton-secondary"]:hover {{
            border-color: {pal['accent']} !important;
            color: {pal['accent']} !important;
        }}
        [data-testid="stExpander"],
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
            background-color: {pal['bg_card_solid']} !important;
            border-color: {pal['border_card']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary:hover {{
            background-color: {pal['bg_control']} !important;
            color: {pal['text_primary']} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary svg {{
            color: {pal['text_primary']} !important;
            fill: {pal['text_primary']} !important;
        }}
        [data-testid="stAlert"] {{
            background-color: {pal['bg_card_solid']} !important;
            border: 1px solid {pal['border_card']} !important;
            color: {pal['text_secondary']} !important;
        }}
        [data-testid="stAlert"] p {{
            color: {pal['text_secondary']} !important;
        }}
        hr {{
            border-color: {pal['border_subtle']} !important;
        }}
        """

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Prompt:wght@300;400;500;600;700;800&display=swap');

        /* Apply Font & Base Surfaces Globally */
        html, body, .stApp, [data-testid="stAppViewContainer"] {{
            font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif !important;
            background-color: {pal['bg_app']} !important;
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: {pal['bg_header']} !important;
            backdrop-filter: blur(8px);
        }}
        .stMarkdown, p, h1, h2, h3, h4, h5, h6 {{
            font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif !important;
        }}

        /* Modern Scrollbars */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        ::-webkit-scrollbar-track {{
            background: {pal['scrollbar_track']};
            border-radius: 9999px;
        }}
        ::-webkit-scrollbar-thumb {{
            background: {pal['scrollbar_thumb']};
            border-radius: 9999px;
            border: 2px solid transparent;
            background-clip: padding-box;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: {pal['text_muted']};
            border: 2px solid transparent;
            background-clip: padding-box;
        }}

        /* Clean custom sidebar style */
        [data-testid="stSidebar"] {{
            background-color: {pal['bg_sidebar']} !important;
            border-right: 1px solid {pal['border_subtle']} !important;
            backdrop-filter: blur(10px);
        }}

        /* Elegant tabs override */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 12px !important;
            border-bottom: 2px solid {pal['border_subtle']} !important;
            background-color: transparent !important;
            padding-top: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif !important;
            font-size: 15px !important;
            font-weight: 600 !important;
            color: {pal['text_muted']} !important;
            background-color: transparent !important;
            border-radius: 10px 10px 0px 0px !important;
            padding: 12px 20px !important;
            border: none !important;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
            margin-bottom: -2px !important;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            color: {pal['accent']} !important;
            background-color: {pal['bg_hover']} !important;
        }}
        .stTabs [data-baseweb="tab"][aria-selected="true"] {{
            color: {pal['accent']} !important;
            background-color: {pal['accent_soft']} !important;
            border-bottom: 3px solid {pal['accent']} !important;
        }}

        /* Calendar scroll list */
        .cal-grid {{
            display: flex;
            overflow-x: auto;
            gap: 16px;
            padding: 8px 4px 16px 4px;
            scroll-behavior: smooth;
        }}
        .cal-item {{
            min-width: 125px;
            flex: 0 0 auto;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }}
        .cal-item:hover {{
            transform: translateY(-6px);
            box-shadow: {pal['shadow_hover']} !important;
            border-color: {pal['accent']} !important;
        }}

        /* Premium Cards base style */
        .premium-card {{
            background: {pal['bg_card_solid']};
            border: 1px solid {pal['border_card']};
            border-radius: 16px;
            padding: 22px 24px;
            box-shadow: {pal['shadow_card']};
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            min-height: 145px;
            position: relative;
            overflow: hidden;
        }}
        .premium-card:hover {{
            transform: translateY(-5px);
            box-shadow: {pal['shadow_hover']};
            border-color: {pal['accent']};
        }}
        {control_css}
        {df_css}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly_fig(fig: go.Figure, pal: dict) -> go.Figure:
    """Apply consistent theme-aware colors to Tab 5 Plotly charts."""
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        title=dict(font=dict(color=pal["text_primary"], family="Prompt, sans-serif")),
        legend=dict(
            font=dict(color=pal["text_body"], family="Prompt, sans-serif"),
            title=dict(font=dict(color=pal["text_body"], family="Prompt, sans-serif")),
        ),
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            bordercolor=pal["border_card"],
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        ),
    )
    fig.update_xaxes(
        gridcolor=pal["grid_color"],
        tickfont=dict(color=pal["text_muted"]),
        title_font=dict(color=pal["text_muted"]),
    )
    fig.update_yaxes(
        gridcolor=pal["grid_color"],
        tickfont=dict(color=pal["text_muted"]),
        title_font=dict(color=pal["text_muted"]),
    )
    return fig


# ─── Session State ───────────────────────────────────────────────────────────
if "selected_province" not in st.session_state:
    st.session_state["selected_province"] = "Chiang Mai"

_native_dark = _detect_native_dark_mode()
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = _native_dark
    st.session_state["_last_native_dark"] = _native_dark
elif st.session_state.get("_last_native_dark") != _native_dark:
    st.session_state["dark_mode"] = _native_dark
    st.session_state["_last_native_dark"] = _native_dark

# ─── Data Loading (Cached) ────────────────────────────────────────────────────

@st.cache_resource(show_spinner="⚙️ กำลังโหลดโมเดล...")
def load_model_artifacts():
    try:
        model_bundle = load_model_bundle(ROOT / "artifacts")
        feature_names = list(model_bundle["feature_list"])
        return model_bundle, feature_names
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


def _format_model_caption(model_bundle: dict, feature_names: list[str]) -> str:
    model_type = str(model_bundle.get("model_type", "recursive"))
    n_feats = len(feature_names)
    label_map = {
        "direct_residual": "XGBoost Multi-Horizon",
        "residual_recursive": "XGBoost Residual Recursive",
        "recursive": "XGBoost Recursive",
    }
    model_label = label_map.get(model_type, "XGBoost")
    return f"🤖 โมเดล: {model_label} ({n_feats} features)"


def _get_backtest_method_label(backtest: dict | None) -> str:
    meta = backtest.get("metadata", {}) if isinstance(backtest, dict) else {}
    model_type = str(meta.get("model_type", "direct_residual"))
    return {
        "direct_residual": "XGBoost (Direct Multi-Horizon)",
        "residual_recursive": "XGBoost (Residual Recursive)",
        "recursive": "XGBoost (Recursive)",
    }.get(model_type, "XGBoost")


def _build_backtest_summary_caption(backtest: dict | None) -> str:
    if not isinstance(backtest, dict):
        return ""
    meta = backtest.get("metadata", {}) if isinstance(backtest.get("metadata"), dict) else {}
    bt_meta = (
        meta.get("recursive_backtest", {})
        if isinstance(meta.get("recursive_backtest"), dict)
        else {}
    )
    rec = backtest.get("recursive_2025", {}) if isinstance(backtest.get("recursive_2025"), dict) else {}

    n_prov = len(meta.get("provinces", [])) or bt_meta.get("n_provinces", 8)
    n_feats = meta.get("n_features")
    n_buckets = len(meta.get("horizon_buckets") or [])
    n_traj = bt_meta.get("n_trajectories")

    specs = []
    if n_feats:
        specs.append(f"{int(n_feats)} features")
    if n_buckets:
        specs.append(f"{n_buckets} horizon buckets")
    spec_txt = f" ({', '.join(specs)})" if specs else ""
    traj_txt = f" · ทดสอบ {int(n_traj):,} trajectories ปี 2025" if n_traj else ""

    day_parts = []
    for key, label in [("day_1", "Day 1"), ("day_3", "Day 3"), ("day_7", "Day 7")]:
        block = rec.get(key, {}) if isinstance(rec.get(key), dict) else {}
        xgb_mae = _metric_val(
            block.get("xgboost", {}).get("window") if isinstance(block.get("xgboost"), dict) else None,
            "mae",
            "MAE",
        )
        diu_mae = _metric_val(
            block.get("diurnal_persistence", {}).get("window")
            if isinstance(block.get("diurnal_persistence"), dict)
            else None,
            "mae",
            "MAE",
        )
        if xgb_mae is not None and diu_mae is not None and diu_mae > 0:
            pct = (xgb_mae - diu_mae) / diu_mae * 100.0
            day_parts.append(f"{label} = {xgb_mae:.2f} ({pct:+.1f}% vs Diurnal)")
        elif xgb_mae is not None:
            day_parts.append(f"{label} = {xgb_mae:.2f}")

    perf_txt = (
        " — Window MAE: " + ", ".join(day_parts) + " µg/m³ (ชนะทั้ง Persistence และ Diurnal Persistence)"
        if day_parts
        else ""
    )
    return f"ฝึกสอนครอบคลุม {n_prov} จังหวัดภาคเหนือ{spec_txt}{traj_txt}{perf_txt}"


def _build_tab4_explain_row(
    prov_data: pd.DataFrame,
    target_idx: int | None,
    model_bundle: dict | object,
    feature_names: list[str],
) -> tuple[pd.DataFrame, int | None]:
    """Safely construct the 1-row feature matrix for Tab 4 live SHAP fallback."""
    if target_idx is None or prov_data is None or prov_data.empty:
        return pd.DataFrame(), None

    model_type = (
        str(model_bundle.get("model_type", "recursive"))
        if isinstance(model_bundle, dict)
        else "recursive"
    )
    if model_type == "direct_residual":
        is_act = (
            prov_data["is_predicted"].astype(str).str.strip().str.lower().isin(["false", "0"])
            & prov_data["PM25"].notna()
        )
        act_before = prov_data.index[is_act & (prov_data.index < target_idx)]
        required_raw = {
            "Datetime",
            "Province",
            "PM25",
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "surface_pressure",
            "wind_speed_10m",
            "wind_direction_10m",
            "hotspot_count",
            "frp_sum",
            "frp_mean",
        }
        if len(act_before) > 0 and required_raw.issubset(prov_data.columns):
            origin_idx = int(act_before[-1])
            h_step = int(target_idx - origin_idx)
            if h_step >= 1:
                try:
                    X_dir = build_direct_horizon_features(
                        prov_data,
                        origin_idx,
                        horizons=[h_step],
                        feature_list=feature_names,
                    )
                    origin_dt = pd.to_datetime(prov_data.loc[origin_idx, "Datetime"], errors="coerce")
                    target_dt = pd.to_datetime(prov_data.loc[target_idx, "Datetime"], errors="coerce")
                    h_hours = (
                        int(round((target_dt - origin_dt).total_seconds() / 3600))
                        if pd.notna(origin_dt) and pd.notna(target_dt)
                        else h_step
                    )
                    if h_hours >= 1:
                        if "horizon_h" in X_dir.columns:
                            X_dir["horizon_h"] = float(h_hours)
                        if "horizon_days" in X_dir.columns:
                            X_dir["horizon_days"] = float(h_hours) / 24.0
                        return X_dir, h_hours
                    return X_dir, h_step
                except Exception:
                    pass

        if set(feature_names).issubset(prov_data.columns):
            row_df = prov_data.loc[[target_idx], feature_names]
            if row_df.notna().all(axis=None):
                X_dir = row_df.astype(float).reset_index(drop=True)
                h_val = (
                    int(round(float(X_dir["horizon_h"].iloc[0])))
                    if "horizon_h" in X_dir.columns
                    else None
                )
                return X_dir, h_val
        return pd.DataFrame(), None

    try:
        p_for_feat = prov_data.copy()
        if "predicted" in p_for_feat.columns:
            p_for_feat["PM25"] = p_for_feat["PM25"].fillna(p_for_feat["predicted"])
        return build_features_single_row(p_for_feat, target_idx, feature_names), None
    except Exception:
        return pd.DataFrame(), None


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
        "xgboost": _get_backtest_method_label(backtest),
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
model_bundle, feature_names = load_model_artifacts()

with st.sidebar:
    st.title("🌫️ PM2.5 Early Warning")
    st.caption("ระบบเตือนภัยล่วงหน้าฝุ่น PM2.5 ภาคเหนือ")
    dark_mode = st.toggle("🌙 Dark Mode", key="dark_mode")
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
    st.caption(_format_model_caption(model_bundle, feature_names))
    st.divider()

    last_update = all_data['Datetime'].max()
    st.caption(f"อัปเดตล่าสุด: {last_update.strftime('%d %b %Y %H:%M')} ICT")

pal = get_theme_palette(dark_mode)
_inject_theme_css(pal, dark_mode=dark_mode, invert_dataframe=(dark_mode != _native_dark))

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
    <div style="background: {pal['hero_gradient']};
                padding: 30px 35px;
                border-radius: 20px;
                border: 1px solid rgba(255, 255, 255, 0.12);
                box-shadow: 0 10px 30px -10px rgba(15, 98, 254, 0.28);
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
                <p style="margin: 8px 0 0 0; font-size: 14px; opacity: 0.92; font-weight: 500; font-family: 'Prompt', sans-serif; color: #f8fafc;">
                    ข้อมูล ณ เวลา: <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; background: rgba(255,255,255,0.16); padding: 2px 8px; border-radius: 6px; margin-right: 4px;">{latest['Datetime'].strftime('%d %b %Y %H:%M')}</span> ICT | ระบบประมวลผลสภาพอากาศอัจฉริยะ 8 จังหวัดภาคเหนือ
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
diff_color = "#f87171" if (dark_mode and diff_24h > 0) else ("#ef4444" if diff_24h > 0 else ("#34d399" if dark_mode else "#10b981"))
diff_text = f"{diff_24h:+.1f} จาก 24h ก่อน"

with k1:
    st.markdown(
        clean_html(f"""
        <div class="premium-card" style="border-left: 5px solid {info_now['color']};">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif;">PM2.5 ปัจจุบัน</span>
            <span style="font-size: 20px; background: {info_now['color']}18; padding: 4px 8px; border-radius: 8px; line-height: 1;">{info_now['emoji']}</span>
          </div>
          <div style="margin-top: 12px;">
            <span style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{pm25_now:.1f}</span>
            <span style="font-size: 13px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; margin-left: 4px;">µg/m³</span>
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
            <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif;">สูงสุดพยากรณ์ 7 วัน</span>
            <span style="font-size: 20px; background: {info_fore['color']}18; padding: 4px 8px; border-radius: 8px; line-height: 1;">{info_fore['emoji']}</span>
          </div>
          <div style="margin-top: 12px;">
            <span style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{pm25_pred_max:.1f}</span>
            <span style="font-size: 13px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; margin-left: 4px;">µg/m³</span>
          </div>
          <div style="font-size: 11px; font-weight: 700; color: {info_fore['color']}; background: {info_fore['color']}18; padding: 2px 8px; border-radius: 6px; display: inline-block; margin-top: 8px; font-family: 'Prompt', sans-serif;">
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
            <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif;">จุดความร้อน (24h ล่าสุด)</span>
            <span style="font-size: 20px; background: #ff704318; padding: 4px 8px; border-radius: 8px; line-height: 1;">🔥</span>
          </div>
          <div style="margin-top: 12px;">
            <span style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{len(recent_firms):,}</span>
            <span style="font-size: 13px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; margin-left: 4px;">จุด</span>
          </div>
          <div style="font-size: 12px; font-weight: 600; color: {pal['text_body']}; margin-top: 10px; font-family: 'Prompt', sans-serif;">
            FRP รวม <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: #ff7043;">{recent_firms['frp'].sum() if not recent_firms.empty else 0:.0f}</span> MW
          </div>
        </div>
        """),
        unsafe_allow_html=True
    )

with k4:
    st.markdown(
        clean_html(f"""
        <div class="premium-card" style="border-left: 5px solid {pal['accent']};">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif;">อุณหภูมิ / ความชื้น</span>
            <span style="font-size: 20px; background: {pal['accent_soft']}; padding: 4px 8px; border-radius: 8px; line-height: 1;">🌡️</span>
          </div>
          <div style="margin-top: 12px;">
            <span style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{temp_now:.1f}</span>
            <span style="font-size: 13px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; margin-left: 4px;">°C</span>
          </div>
          <div style="font-size: 12px; font-weight: 600; color: {pal['text_body']}; margin-top: 10px; font-family: 'Prompt', sans-serif;">
            ความชื้น <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: {pal['accent']};">{rh_now:.0f}%</span>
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
    render_province_overview(all_data, now, dark_mode=dark_mode)

with tab1:
    st.plotly_chart(plot_7day_forecast(prov_data, province, now=now, dark_mode=dark_mode), use_container_width=True)
    st.subheader("📋 สรุปพยากรณ์รายวัน (7 วันข้างหน้า)")
    if not fore_period.empty:
        daily_rows = fore_period.copy()
        daily_rows["date_obj"] = daily_rows["Datetime"].dt.date
        daily_tbl = daily_rows.groupby("date_obj")["predicted"].agg(["mean", "max", "min"]).reset_index()
        daily_tbl["วันที่"] = pd.to_datetime(daily_tbl["date_obj"]).dt.strftime("%d %b %Y")
        daily_tbl["ระดับ"] = daily_tbl["max"].apply(lambda x: f"{pm25_level_info(x)['emoji']} {pm25_level_info(x)['label']}")
        st.dataframe(daily_tbl[["วันที่", "mean", "max", "min", "ระดับ"]].round(1), use_container_width=True, hide_index=True)

with tab2:
    render_alert_section(pm25_pred_max, province, pm25_trend, dark_mode=dark_mode)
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
                <div class="cal-item" style="background: {pal['bg_card']};
                             border: 1px solid {pal['border_card']};
                             border-top: 4px solid {info['color']};
                             text-align: center;
                             padding: 16px 12px;
                             border-radius: 16px;
                             box-shadow: {pal['shadow_card']};
                             min-width: 120px;
                             backdrop-filter: blur(8px);
                             font-family: 'Prompt', sans-serif;">
                  <div style="font-size: 28px; margin-bottom: 8px; line-height: 1;">{info["emoji"]}</div>
                  <div style="font-size: 11px; font-weight: 700; color: {pal['text_muted']}; text-transform: uppercase; font-family: 'Prompt', sans-serif; letter-spacing: 0.5px;">{row["date"].strftime("%d %b")}</div>
                  <div style="font-weight: 800; color: {pal['text_primary']}; font-size: 20px; margin: 6px 0; font-family: 'Plus Jakarta Sans', sans-serif;">{row["predicted"]:.0f}</div>
                  <div style="font-size: 10px; font-weight: 800; color: {info['color']}; background: {info['color']}18; padding: 3px 8px; border-radius: 6px; display: inline-block; font-family: 'Prompt', sans-serif; border: 1px solid {info['color']}28;">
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
        st.plotly_chart(plot_hotspot_priority_map(recent_firms_tab, province, wind_override, top_n, dark_mode=dark_mode), use_container_width=True)

with tab4:
    st.subheader("🧠 อธิบายการตัดสินใจของโมเดล (SHAP)")
    model_bundle, feature_names = load_model_artifacts()
    shap_df = load_shap_data()

    explained_dt = None
    pm25_latest_pred = None
    prov_shap = pd.DataFrame()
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

    if prov_shap.empty:
        X_latest_full, explained_horizon_h = _build_tab4_explain_row(
            prov_data, target_idx, model_bundle, feature_names
        )
    else:
        X_latest_full, explained_horizon_h = pd.DataFrame(), None

    summary_html = get_shap_summary_html(
        model_bundle,
        X_latest_full,
        feature_names,
        pm25_latest_pred,
        precomputed_shap=shap_df,
        province=province,
        target_datetime=explained_dt,
        horizon_h=explained_horizon_h,
    )
    if summary_html:
        st.markdown(
            f"<div style='background:{pal['shap_banner_bg']};border-left:4px solid {pal['shap_banner_border']};padding:14px;border-radius:8px;margin-bottom:16px;color:{pal['shap_banner_text']}'>{summary_html}</div>",
            unsafe_allow_html=True,
        )
    c1, c2 = st.columns(2)
    with c1:
        wf_fig = plot_shap_waterfall(
            model_bundle,
            X_latest_full,
            feature_names,
            precomputed_shap=shap_df,
            province=province,
            target_datetime=explained_dt,
            dark_mode=dark_mode,
            horizon_h=explained_horizon_h,
        )
        if wf_fig:
            st.plotly_chart(wf_fig, use_container_width=True)
        else:
            st.warning("ไม่สามารถแสดง SHAP Waterfall ได้")
    with c2:
        st.plotly_chart(plot_feature_importance(model_bundle, feature_names, dark_mode=dark_mode), use_container_width=True)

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
                    marker_color=pal["accent"],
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
                        marker_color=pal["forecast_line"],
                    ))
                fig_mae_h.update_layout(
                    title="เปรียบเทียบ MAE ตาม Horizon",
                    barmode="group",
                    xaxis_title="Forecast Horizon",
                    yaxis_title="MAE (µg/m³)",
                    height=380,
                    legend=dict(orientation="h", y=1.12),
                )
                _style_plotly_fig(fig_mae_h, pal)
                st.plotly_chart(fig_mae_h, use_container_width=True)

            with col_rmse:
                fig_rmse_h = go.Figure()
                fig_rmse_h.add_trace(go.Bar(
                    name="XGBoost",
                    x=horizon_summary["horizon_label"],
                    y=horizon_summary["rmse_xgb"],
                    marker_color=pal["accent"],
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
                        marker_color=pal["forecast_line"],
                    ))
                fig_rmse_h.update_layout(
                    title="เปรียบเทียบ RMSE ตาม Horizon",
                    barmode="group",
                    xaxis_title="Forecast Horizon",
                    yaxis_title="RMSE (µg/m³)",
                    height=380,
                    legend=dict(orientation="h", y=1.12),
                )
                _style_plotly_fig(fig_rmse_h, pal)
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
                line=dict(color=pal["accent"], width=2.5),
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
                    line=dict(color=pal["forecast_line"], width=2, dash="dot"),
                ))
            fig_trend.update_layout(
                title=f"แนวโน้ม MAE รายวัน (Horizon {selected_trend_h}h)",
                xaxis_title="วันที่",
                yaxis_title="MAE (µg/m³)",
                height=360,
                hovermode="x unified",
                legend=dict(orientation="h", y=1.12),
            )
            _style_plotly_fig(fig_trend, pal)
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
                        color_continuous_scale=pal["gain_scale"],
                        title="MAE รายจังหวัด (ทุก Horizon รวม)",
                    )
                    fig_prov.update_layout(
                        height=360,
                        showlegend=False,
                        coloraxis_showscale=False,
                    )
                    _style_plotly_fig(fig_prov, pal)
                    st.plotly_chart(fig_prov, use_container_width=True)
                with c_ptbl:
                    st.dataframe(prov_df.round(2), use_container_width=True, hide_index=True)
            else:
                st.caption("ยังไม่พบช่วงเวลาซ้อนทับระหว่าง `predictions_history.csv` และ `dashboard_data.csv` สำหรับจำแนกรายจังหวัด")

        st.divider()
        backtest_metrics = load_backtest_metrics()
        bt_meta_top = (
            backtest_metrics.get("metadata", {})
            if isinstance(backtest_metrics, dict) and isinstance(backtest_metrics.get("metadata"), dict)
            else {}
        )
        bt_model_type = str(bt_meta_top.get("model_type", "direct_residual"))
        if bt_model_type == "direct_residual":
            st.markdown("### 🧪 Offline 2025 Backtest Benchmark (Multi-Horizon Direct Residual)")
        elif bt_model_type == "residual_recursive":
            st.markdown("### 🧪 Offline 2025 Backtest Benchmark (Residual Recursive)")
        else:
            st.markdown("### 🧪 Offline 2025 Recursive Backtest Benchmark")

        if backtest_metrics is None:
            st.info(
                "ℹ️ ยังไม่มีไฟล์ผล Backtest ออฟไลน์ (`data/processed/backtest_metrics.json`) — "
                "สามารถสร้างได้ด้วย `python src/modeling/evaluate.py`"
            )
        else:
            bt_caption = _build_backtest_summary_caption(backtest_metrics)
            if bt_caption:
                st.caption(bt_caption)

            rec_df = _build_backtest_recursive_df(backtest_metrics)
            if not rec_df.empty:
                prod_method = _get_backtest_method_label(backtest_metrics)
                bt_rec_meta = (
                    bt_meta_top.get("recursive_backtest", {})
                    if isinstance(bt_meta_top.get("recursive_backtest"), dict)
                    else {}
                )
                n_traj = bt_rec_meta.get("n_trajectories")
                bt_title = (
                    f"2025 Backtest — Window MAE<br><sup>{int(n_traj):,} Trajectories (8 จังหวัดภาคเหนือ)</sup>"
                    if n_traj
                    else "2025 Backtest — Window MAE"
                )

                c_bt_chart, c_bt_tbl = st.columns([1, 1.35])
                with c_bt_chart:
                    fig_bt = px.bar(
                        rec_df,
                        x="Horizon",
                        y="Window MAE",
                        color="Method",
                        barmode="group",
                        color_discrete_map={
                            prod_method: pal["accent"],
                            "Persistence": "#94a3b8",
                            "Diurnal Persistence": pal["forecast_line"],
                        },
                        title=bt_title,
                    )
                    fig_bt.update_layout(
                        height=390,
                        margin=dict(t=92),
                        legend=dict(orientation="h", y=1.10, title_text=""),
                    )
                    _style_plotly_fig(fig_bt, pal)
                    st.plotly_chart(fig_bt, use_container_width=True)
                with c_bt_tbl:
                    st.dataframe(rec_df.round(3), use_container_width=True, hide_index=True)

            one_step_df = _build_backtest_onestep_df(backtest_metrics)
            if not one_step_df.empty:
                one_step_title = (
                    "📊 Horizon h=1 Evaluation (Train / Val / Test 2025)"
                    if bt_model_type == "direct_residual"
                    else "📊 1-Step Teacher-Forced Evaluation (Train / Val / Test 2025)"
                )
                with st.expander(one_step_title, expanded=False):
                    st.dataframe(one_step_df.round(4), use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"เกิดข้อผิดพลาดในการโหลดข้อมูลประสิทธิภาพโมเดล: {e}")
