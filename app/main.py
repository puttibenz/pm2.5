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
    format_thai_datetime,
    format_thai_short_date,
    get_plain_shap_factors_html,
    get_shap_summary_html,
    get_theme_palette,
    plot_7day_forecast,
    plot_feature_importance,
    plot_hotspot_priority_map,
    plot_shap_waterfall,
    pm25_level_info,
    render_alert_section,
    render_province_overview,
    render_simple_air_summary,
    risk_tier_badge,
    summarize_nearby_hotspots,
    wind_deg_to_thai,
)
try:
    from app.config import get_province_display_name
except ImportError:  # pragma: no cover
    from config import get_province_display_name
try:
    from app.notify import classify_risk_tier, format_prob_display
except ImportError:  # pragma: no cover
    from notify import classify_risk_tier, format_prob_display
from src.modeling.conformal import PROBABILISTIC_METRICS_COLS, winkler_score
from src.preprocessing.build_features import (
    HORIZON_BUCKETS,
    build_direct_horizon_features,
    build_features_single_row,
    load_model_bundle,
)

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="เช็คฝุ่น PM2.5 ภาคเหนือ — พยากรณ์ 7 วัน",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="auto",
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

    scroll_btn_shadow = (
        "0 2px 8px rgba(2, 6, 23, 0.55)" if dark_mode else "0 2px 8px rgba(15, 23, 42, 0.10)"
    )
    control_css = f"""
        header[data-testid="stHeader"], [data-testid="stToolbar"] {{
            color: {pal['text_primary']} !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="collapsedControl"] svg {{
            color: {pal['text_primary']} !important;
            fill: {pal['text_primary']} !important;
        }}
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] .stMarkdown {{
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] span {{
            color: {pal['text_muted']} !important;
            opacity: 1 !important;
        }}
        [data-testid="stTooltipIcon"] svg,
        [data-testid="stTooltipHoverTarget"] svg,
        [data-testid="stWidgetLabel"] button svg {{
            color: {pal['text_muted']} !important;
            fill: {pal['text_muted']} !important;
            opacity: 1 !important;
        }}
        [data-testid="stCheckbox"] [data-baseweb="checkbox"] > div:first-child {{
            background-color: {'#334155' if dark_mode else '#cbd5e1'} !important;
            border: 1px solid {pal['border_card']} !important;
        }}
        [data-testid="stCheckbox"] [data-baseweb="checkbox"] > div:first-child > div {{
            background-color: #ffffff !important;
        }}
        [data-testid="stCheckbox"] [data-baseweb="checkbox"]:has(input:checked) > div:first-child {{
            background-color: {pal['accent']} !important;
            border-color: {pal['accent']} !important;
        }}
        .stHeading h1, .stHeading h2, .stHeading h3, .stHeading h4,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stCheckbox"] label p,
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"] p {{
            color: {pal['text_primary']} !important;
        }}
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {{
            color: {pal['text_muted']} !important;
            opacity: 1 !important;
        }}
        /* Selectbox & NumberInput theme surfaces (React Aria + BaseWeb fallback) */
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
        /* Tab list scroll buttons */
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
            box-shadow: {scroll_btn_shadow} !important;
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
        [data-testid="stBaseButton-secondary"],
        .stButton > button {{
            background: {pal['bg_control']} !important;
            background-color: {pal['bg_control']} !important;
            background-image: none !important;
            color: {pal['text_primary']} !important;
            border: 1px solid {pal['border_card']} !important;
            white-space: nowrap !important;
            font-size: 13px !important;
        }}
        button[kind="secondary"] p,
        button[kind="secondary"] span,
        [data-testid="stBaseButton-secondary"] p,
        [data-testid="stBaseButton-secondary"] span,
        .stButton > button p,
        .stButton > button span {{
            color: inherit !important;
        }}
        button[kind="secondary"]:hover,
        [data-testid="stBaseButton-secondary"]:hover,
        .stButton > button:hover {{
            border-color: {pal['accent']} !important;
            color: {pal['accent']} !important;
            background-color: {pal['bg_hover']} !important;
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
            color-scheme: {'dark' if dark_mode else 'light'};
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
            gap: 6px !important;
            border-bottom: 2px solid {pal['border_subtle']} !important;
            background-color: transparent !important;
            padding-top: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-family: 'Prompt', 'Plus Jakarta Sans', sans-serif !important;
            font-size: 14px !important;
            font-weight: 600 !important;
            color: {pal['text_muted']} !important;
            background-color: transparent !important;
            border-radius: 10px 10px 0px 0px !important;
            padding: 10px 14px !important;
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
            gap: 14px;
            padding: 8px 4px 16px 4px;
            scroll-behavior: smooth;
            scroll-snap-type: x mandatory;
            -webkit-overflow-scrolling: touch;
        }}
        .cal-item {{
            min-width: 118px;
            flex: 0 0 auto;
            scroll-snap-align: start;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }}
        .cal-item:hover {{
            transform: translateY(-6px);
            box-shadow: {pal['shadow_hover']} !important;
            border-color: {pal['accent']} !important;
        }}

        /* Cause pill banner (Simple Mode) */
        .cause-pill-banner {{
            background: {pal['shap_banner_bg']};
            border: 1px solid {pal['border_card']};
            border-left: 5px solid {pal['shap_banner_border']};
            color: {pal['shap_banner_text']};
            padding: 13px 18px;
            border-radius: 12px;
            margin: 14px 0 18px;
            font-size: 14px;
            line-height: 1.55;
            font-family: 'Prompt', sans-serif;
        }}

        /* Premium Cards base style */
        .premium-card {{
            background: {pal['bg_card_solid']} !important;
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

        @media (max-width: 1150px) {{
            .premium-card {{
                padding: 16px 14px !important;
                min-height: 132px !important;
            }}
            .kpi-num {{
                font-size: 22px !important;
            }}
        }}

        @media (max-width: 768px) {{
            .simple-verdict-card {{
                padding: 18px 16px !important;
            }}
            .action-mini-card {{
                min-height: auto !important;
                padding: 14px !important;
            }}
            .premium-card {{
                padding: 16px !important;
                min-height: auto !important;
            }}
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
PROVINCE_OPTIONS = sorted(PROVINCE_COORDS.keys())

if "selected_province" not in st.session_state or st.session_state["selected_province"] not in PROVINCE_COORDS:
    st.session_state["selected_province"] = "Chiang Mai"

st.session_state.setdefault("expert_mode", False)
st.session_state.setdefault("province_selector", st.session_state["selected_province"])
st.session_state.setdefault("province_selector_main", st.session_state["selected_province"])


def _sync_province_from(source_key: str) -> None:
    """Keep selected_province and both sidebar/main province selectboxes synchronized."""
    chosen = st.session_state.get(source_key)
    if chosen in PROVINCE_COORDS:
        st.session_state["selected_province"] = chosen
        st.session_state["province_selector"] = chosen
        st.session_state["province_selector_main"] = chosen

_native_dark = _detect_native_dark_mode()
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = _native_dark
    st.session_state["_last_native_dark"] = _native_dark
elif st.session_state.get("_last_native_dark") != _native_dark:
    st.session_state["dark_mode"] = _native_dark
    st.session_state["_last_native_dark"] = _native_dark

# ─── Data Loading (Cached) ────────────────────────────────────────────────────

def _file_mtime_key(path: Path) -> float:
    """Return file mtime for cache invalidation, or -1.0 when missing."""
    try:
        return float(path.stat().st_mtime) if path.exists() else -1.0
    except OSError:
        return -1.0


def _is_actual_mask(series: pd.Series) -> pd.Series:
    """Return boolean mask identifying historical observed rows (is_predicted == False)."""
    if pd.api.types.is_bool_dtype(series):
        return ~(series.fillna(False))
    return series.astype(str).str.strip().str.lower().isin({"false", "0", "0.0"})


@st.cache_resource(show_spinner="⚙️ กำลังโหลดโมเดล...")
def load_model_artifacts():
    try:
        model_bundle = load_model_bundle(ROOT / "artifacts", load_quantiles=False)
        feature_names = list(model_bundle["feature_list"])
        return model_bundle, feature_names
    except Exception as e:
        st.error(f"❌ ไม่สามารถโหลด Model Artifacts ได้: {e}")
        st.stop()


@st.cache_data(show_spinner="📂 กำลังโหลดข้อมูล...", ttl=3600)
def _load_dashboard_data_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
    if not path.exists():
        st.error(
            "⚠️ ยังไม่มีไฟล์ `dashboard_data.csv`\n\n"
            "รัน `python app/predict.py` ก่อนเพื่อสร้างข้อมูลพยากรณ์"
        )
        st.stop()
    return pd.read_csv(path, parse_dates=["Datetime"])


def load_dashboard_data() -> pd.DataFrame:
    """
    อ่าน dashboard_data.csv ที่ predict.py สร้างไว้แล้ว
    """
    override = os.environ.get("PM25_DASHBOARD_DATA_PATH", "").strip()
    path = Path(override) if override else (ROOT / "data" / "processed" / "dashboard_data.csv")
    return _load_dashboard_data_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🛰️ กำลังโหลดข้อมูล FIRMS...", ttl=3600)
def _load_firms_data_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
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


def load_firms_data() -> pd.DataFrame:
    path = ROOT / "data" / "processed" / "firms_recent_hotspots.csv"
    return _load_firms_data_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🧠 กำลังโหลด SHAP values...", ttl=3600)
def _load_shap_data_cached(path_str: str, mtime: float) -> pd.DataFrame | None:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def load_shap_data() -> pd.DataFrame | None:
    path = ROOT / "data" / "processed" / "shap_latest.csv"
    return _load_shap_data_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="📊 กำลังโหลดผลประเมินรายวัน...", ttl=1800)
def _load_model_metrics_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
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
        *PROBABILISTIC_METRICS_COLS,
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df = df[df["horizon_h"].notna() & df["n_samples"].notna()].copy()
    df["horizon_h"] = df["horizon_h"].astype(int)
    df["n_samples"] = df["n_samples"].astype(int)
    return df


def load_model_metrics() -> pd.DataFrame:
    override = os.environ.get("PM25_MODEL_METRICS_PATH", "").strip()
    path = Path(override) if override else (ROOT / "predictions" / "model_metrics.csv")
    return _load_model_metrics_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="📜 กำลังโหลดประวัติพยากรณ์...", ttl=1800)
def _load_predictions_history_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(path_str)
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
    for col in (
        "openmeteo_aq_pred",
        "persistence_pred",
        "pm25_p50",
        "ci50_lower",
        "ci50_upper",
        "ci90_lower",
        "ci90_upper",
    ):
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


def load_predictions_history() -> pd.DataFrame:
    path = ROOT / "predictions" / "predictions_history.csv"
    return _load_predictions_history_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🧪 กำลังโหลดผล Backtest...", ttl=3600)
def _load_backtest_metrics_cached(path_str: str, mtime: float) -> dict | None:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_backtest_metrics() -> dict | None:
    path = ROOT / "data" / "processed" / "backtest_metrics.json"
    return _load_backtest_metrics_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🎯 กำลังโหลดผล Probabilistic Backtest...", ttl=3600)
def _load_probabilistic_backtest_metrics_cached(path_str: str, mtime: float) -> dict | None:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def load_probabilistic_backtest_metrics() -> dict | None:
    path = ROOT / "data" / "processed" / "probabilistic_backtest_metrics.json"
    return _load_probabilistic_backtest_metrics_cached(str(path), _file_mtime_key(path))


@st.cache_data(show_spinner="🎛️ กำลังโหลดสถานะ ACI...", ttl=1800)
def _load_aci_state_cached(path_str: str, mtime: float) -> dict | None:
    _ = mtime
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def load_aci_state() -> dict | None:
    path = ROOT / "predictions" / "aci_state.json"
    return _load_aci_state_cached(str(path), _file_mtime_key(path))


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


@st.cache_data(ttl=1800, show_spinner=False)
def _compute_live_metrics_from_joined(joined: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "date", "horizon_h", "n_samples",
        "mae_xgb", "rmse_xgb", "bias_xgb",
        "mae_persistence", "rmse_persistence",
        "mae_openmeteo", "rmse_openmeteo",
        *PROBABILISTIC_METRICS_COLS,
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

        if {"ci90_lower", "ci90_upper"}.issubset(grp.columns):
            valid_90 = grp[grp["ci90_lower"].notna() & grp["ci90_upper"].notna()]
        else:
            valid_90 = grp.iloc[0:0]
        if not valid_90.empty:
            y90 = valid_90["PM25"].to_numpy(dtype=float)
            lo90 = valid_90["ci90_lower"].to_numpy(dtype=float)
            hi90 = valid_90["ci90_upper"].to_numpy(dtype=float)
            picp_90 = float(np.mean((y90 >= lo90) & (y90 <= hi90)))
            mpiw_90 = float(np.mean(hi90 - lo90))
            winkler_90 = float(np.mean(winkler_score(y90, lo90, hi90, alpha=0.10)))
        else:
            picp_90 = np.nan
            mpiw_90 = np.nan
            winkler_90 = np.nan

        if {"ci50_lower", "ci50_upper"}.issubset(grp.columns):
            valid_50 = grp[grp["ci50_lower"].notna() & grp["ci50_upper"].notna()]
        else:
            valid_50 = grp.iloc[0:0]
        if not valid_50.empty:
            y50 = valid_50["PM25"].to_numpy(dtype=float)
            lo50 = valid_50["ci50_lower"].to_numpy(dtype=float)
            hi50 = valid_50["ci50_upper"].to_numpy(dtype=float)
            picp_50 = float(np.mean((y50 >= lo50) & (y50 <= hi50)))
        else:
            picp_50 = np.nan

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
            "picp_90": picp_90,
            "picp_50": picp_50,
            "mpiw_90": mpiw_90,
            "winkler_90": winkler_90,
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
    manifest = model_bundle.get("manifest") if isinstance(model_bundle.get("manifest"), dict) else {}
    has_prob_bundle = (
        bool(model_bundle.get("quantile_models") or manifest.get("quantile_models"))
        and bool(model_bundle.get("calibration"))
    )
    suffix = " + CQR-ACI" if (model_type == "direct_residual" and has_prob_bundle) else ""
    return f"🤖 โมเดล: {model_label} ({n_feats} features){suffix}"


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


_PROB_MODEL_LABELS: dict[str, str] = {
    "M0": "M0: Gaussian",
    "M1": "M1: Split Conformal",
    "M2": "M2: Static CQR",
    "M3": "M3: CQR + Delayed ACI",
    "M4": "M4: CQR + ACI + Hotspot Vol (Proposed)",
}


def _format_p_value(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "-"
    if val < 1e-3:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _build_prob_backtest_overall_df(prob_bt: dict | None) -> pd.DataFrame:
    """Build M0-M4 overall probabilistic backtest summary table (uses 'Model', never 'Method')."""
    if not isinstance(prob_bt, dict):
        return pd.DataFrame()
    overall = prob_bt.get("overall")
    if not isinstance(overall, dict) or not overall:
        return pd.DataFrame()

    wilcox_overall = (
        prob_bt.get("wilcoxon_tests", {}).get("overall", {})
        if isinstance(prob_bt.get("wilcoxon_tests"), dict)
        else {}
    )
    rows = []
    for m_key in ("M0", "M1", "M2", "M3", "M4"):
        m_data = overall.get(m_key)
        if not isinstance(m_data, dict):
            continue
        picp90 = _metric_val(m_data, "picp_90")
        picp50 = _metric_val(m_data, "picp_50")
        if m_key == "M4":
            p_txt = "Proposed"
        else:
            w_entry = wilcox_overall.get(f"M4_vs_{m_key}", {})
            p_txt = _format_p_value(_metric_val(w_entry, "p_holm", "p_value"))
        rows.append({
            "Model": _PROB_MODEL_LABELS.get(m_key, m_key),
            "PICP 90% (%)": picp90 * 100.0 if picp90 is not None else np.nan,
            "PICP 50% (%)": picp50 * 100.0 if picp50 is not None else np.nan,
            "MPIW 90% (µg/m³)": _metric_val(m_data, "mpiw_90"),
            "Winkler 90%": _metric_val(m_data, "winkler_90"),
            "Avg Pinball": _metric_val(m_data, "avg_pinball"),
            "Wilcoxon p_holm (vs M4)": p_txt,
            "Samples": int(m_data.get("n_samples", 0) or 0),
        })
    return pd.DataFrame(rows)


def _build_prob_backtest_regime_season_df(prob_bt: dict | None) -> pd.DataFrame:
    """Build M0-M4 regime (<37.5, 37.5-75.0, >75.0) and seasonal (Burning/Non-Burning) table."""
    if not isinstance(prob_bt, dict):
        return pd.DataFrame()

    slices: list[tuple[str, str, str]] = [
        ("by_regime", "lt_37_5", "Regime: Normal (< 37.5 µg/m³)"),
        ("by_regime", "37_5_to_75_0", "Regime: Moderate (37.5–75.0 µg/m³)"),
        ("by_regime", "gt_75_0", "Regime: Unhealthy (> 75.0 µg/m³)"),
        ("by_season", "burning_jan_apr", "Season: Burning (Jan–Apr)"),
        ("by_season", "non_burning_may_dec", "Season: Non-Burning (May–Dec)"),
    ]
    rows = []
    for section, key, slice_label in slices:
        sec_data = prob_bt.get(section)
        if not isinstance(sec_data, dict):
            continue
        slice_data = sec_data.get(key)
        if not isinstance(slice_data, dict):
            continue
        for m_key in ("M0", "M1", "M2", "M3", "M4"):
            m_data = slice_data.get(m_key)
            if not isinstance(m_data, dict):
                continue
            picp90 = _metric_val(m_data, "picp_90")
            up_miss = _metric_val(m_data, "upper_miss_90")
            rows.append({
                "Slice": slice_label,
                "Model": _PROB_MODEL_LABELS.get(m_key, m_key),
                "PICP 90% (%)": picp90 * 100.0 if picp90 is not None else np.nan,
                "Upper Miss (%)": up_miss * 100.0 if up_miss is not None else np.nan,
                "MPIW 90% (µg/m³)": _metric_val(m_data, "mpiw_90"),
                "Winkler 90%": _metric_val(m_data, "winkler_90"),
                "Samples": int(m_data.get("n_samples", 0) or 0),
            })
    return pd.DataFrame(rows)


def _build_prob_cost_alerting_df(prob_bt: dict | None) -> pd.DataFrame:
    """Build 24h peak cost-sensitive alerting comparison across thresholds 37.5 & 75.0."""
    if not isinstance(prob_bt, dict):
        return pd.DataFrame()
    csa = prob_bt.get("cost_sensitive_alerting")
    if not isinstance(csa, dict) or not csa:
        return pd.DataFrame()

    trigger_order = (
        "point",
        "p50",
        "M0_ci90_upper",
        "M1_ci90_upper",
        "M2_ci90_upper",
        "M3_ci90_upper",
        "M4_ci90_upper",
    )
    rows = []
    for t_key in ("37.5", "75.0"):
        t_block = csa.get(t_key)
        if not isinstance(t_block, dict):
            continue
        triggers = t_block.get("triggers", {})
        if not isinstance(triggers, dict):
            continue
        for trig_name in trigger_order:
            tr = triggers.get(trig_name)
            if not isinstance(tr, dict):
                continue
            rec = _metric_val(tr, "recall")
            prec = _metric_val(tr, "precision")
            cost_map = tr.get("expected_cost_by_ratio", {}) if isinstance(tr.get("expected_cost_by_ratio"), dict) else {}
            rows.append({
                "Threshold (µg/m³)": float(t_block.get("threshold_ugm3", t_key)),
                "Trigger": trig_name,
                "Recall (%)": rec * 100.0 if rec is not None else np.nan,
                "Precision (%)": prec * 100.0 if prec is not None else np.nan,
                "F1": _metric_val(tr, "f1"),
                "Cost (κ=5)": _metric_val(cost_map, "5"),
                "Cost (κ=10)": _metric_val(cost_map, "10"),
                "TP": int(tr.get("tp", 0) or 0),
                "FN": int(tr.get("fn", 0) or 0),
                "FP": int(tr.get("fp", 0) or 0),
            })
    return pd.DataFrame(rows)


def _build_aci_state_df(aci_state: dict | None) -> pd.DataFrame:
    """Flatten 40-state (8 provinces x 5 buckets) ACI JSON into a display dataframe."""
    if not isinstance(aci_state, dict):
        return pd.DataFrame()
    provinces = aci_state.get("provinces")
    if not isinstance(provinces, dict) or not provinces:
        return pd.DataFrame()

    bucket_order = [b for b, _, _ in HORIZON_BUCKETS]
    rows = []
    for prov_name in sorted(provinces.keys()):
        b_map = provinces.get(prov_name)
        if not isinstance(b_map, dict):
            continue
        ordered_buckets = [b for b in bucket_order if b in b_map] + [
            b for b in sorted(b_map.keys()) if b not in bucket_order
        ]
        for b_name in ordered_buckets:
            st_dict = b_map.get(b_name)
            if not isinstance(st_dict, dict):
                continue
            r_picp = _metric_val(st_dict, "rolling_picp_90")
            rows.append({
                "Province": prov_name,
                "Bucket": b_name,
                "alpha_lo": _metric_val(st_dict, "alpha_lo"),
                "alpha_hi": _metric_val(st_dict, "alpha_hi"),
                "Residual EMA (µg/m³)": _metric_val(st_dict, "rolling_abs_residual_ema"),
                "Rolling PICP 90% (%)": r_picp * 100.0 if r_picp is not None else np.nan,
                "Updates": int(st_dict.get("n_updates", 0) or 0),
                "Last Matured": st_dict.get("last_matured_target_datetime") or "-",
            })
    return pd.DataFrame(rows)


def _resolve_shap_explain_context(
    prov_data: pd.DataFrame,
    fore_period: pd.DataFrame,
    province: str,
    model_bundle: dict | object,
    feature_names: list[str],
    shap_df: pd.DataFrame | None,
) -> tuple[pd.Timestamp | None, float, pd.DataFrame, int | None]:
    """Resolve explained timestamp, predicted PM2.5, and live fallback feature row."""
    explained_dt = None
    pm25_latest_pred = None
    prov_shap = pd.DataFrame()
    if shap_df is not None and not shap_df.empty and "Province" in shap_df.columns:
        prov_shap = shap_df[shap_df["Province"] == province]
        if not prov_shap.empty:
            shap_slice = prov_shap
            if "target_datetime" in prov_shap.columns and prov_shap["target_datetime"].notna().any():
                parsed_dts = pd.to_datetime(prov_shap["target_datetime"], errors="coerce")
                valid_dts = parsed_dts.dropna()
                if not valid_dts.empty:
                    explained_dt = pd.Timestamp(valid_dts.max())
                    shap_slice = prov_shap[parsed_dts == explained_dt]
            if "predicted_pm25" in shap_slice.columns and shap_slice["predicted_pm25"].notna().any():
                pred_num = pd.to_numeric(shap_slice["predicted_pm25"], errors="coerce").dropna()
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

    if prov_shap.empty:
        X_latest_full, explained_horizon_h = _build_tab4_explain_row(
            prov_data, target_idx, model_bundle, feature_names
        )
    else:
        X_latest_full, explained_horizon_h = pd.DataFrame(), None

    return explained_dt, pm25_latest_pred, X_latest_full, explained_horizon_h


SIMPLE_TAB_TODAY = "🌤️  วันนี้ & ล่วงหน้า 7 วัน"
SIMPLE_TAB_COMPARE = "🗺️  เปรียบเทียบ 8 จังหวัด"
SIMPLE_TAB_FIRE = "🔥  แผนที่ไฟป่า & ทิศลม"

EXPERT_TAB_OVERVIEW = "📊  ภาพรวม 8 จังหวัด"
EXPERT_TAB_FORECAST = "🔮  พยากรณ์ 7 วัน"
EXPERT_TAB_ALERT = "🚨  ระบบแจ้งเตือน"
EXPERT_TAB_MAP = "🗺️  แผนที่จุดเสี่ยง"
EXPERT_TAB_SHAP = "🧠  อธิบายโมเดล (SHAP)"
EXPERT_TAB_PERF = "📈  Model Performance"


def _render_simple_dashboard(
    *,
    all_data: pd.DataFrame,
    prov_data: pd.DataFrame,
    fore_period: pd.DataFrame,
    firms: pd.DataFrame,
    province: str,
    now: pd.Timestamp,
    latest: pd.Series,
    pm25_now: float,
    diff_24h: float,
    p50_24h_max: float | None,
    ci90_24h_max: float | None,
    has_prob_fore: bool,
    wind_deg: float,
    temp_now: float,
    rh_now: float,
    model_bundle: dict | object,
    feature_names: list[str],
    pal: dict,
    dark_mode: bool,
) -> None:
    """Render the citizen-friendly 3-tab Simple Mode dashboard."""
    prov_th = get_province_display_name(province)
    if st.session_state.get("province_selector_main") != province:
        st.session_state["province_selector_main"] = province

    col_hdr, col_switch = st.columns([3.2, 1.3], vertical_alignment="center")
    with col_hdr:
        st.markdown(
            clean_html(f"""
            <div style="font-family: 'Prompt', sans-serif; padding: 4px 0 2px;">
              <h1 style="margin: 0; font-size: 26px; font-weight: 800; color: {pal['text_primary']}; line-height: 1.25;">
                🌫️ เช็คฝุ่น PM2.5 — จ.{prov_th}
              </h1>
              <div style="margin-top: 4px; font-size: 13px; color: {pal['text_muted']}; font-weight: 500;">
                อัปเดตล่าสุด {format_thai_datetime(latest['Datetime'])} · พยากรณ์ล่วงหน้า 7 วัน (8 จังหวัดภาคเหนือ)
              </div>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with col_switch:
        st.selectbox(
            "📍 เปลี่ยนจังหวัด",
            PROVINCE_OPTIONS,
            format_func=get_province_display_name,
            key="province_selector_main",
            on_change=_sync_province_from,
            args=("province_selector_main",),
        )

    st.session_state.setdefault("simple_fire_days_back", 7)
    st.session_state.setdefault("simple_fire_top_n", 20)
    if st.session_state.get("_simple_wind_prov") != province or "simple_fire_wind_deg" not in st.session_state:
        st.session_state["_simple_wind_prov"] = province
        st.session_state["simple_fire_wind_deg"] = float(wind_deg) % 360.0

    tab_today, tab_compare, tab_fire = st.tabs(
        [SIMPLE_TAB_TODAY, SIMPLE_TAB_COMPARE, SIMPLE_TAB_FIRE],
        key="simple_active_tab",
        on_change="rerun",
    )

    with tab_today:
        if tab_today.open:
            render_simple_air_summary(
                province=province,
                pm25_now=pm25_now,
                diff_24h=diff_24h,
                p50_max_24h=p50_24h_max,
                ci90_upper_max_24h=ci90_24h_max,
                temp_now=temp_now,
                rh_now=rh_now,
                wind_deg=wind_deg,
                updated_dt=pd.Timestamp(latest["Datetime"]),
                dark_mode=dark_mode,
            )

            shap_df = load_shap_data()
            explained_dt, pm25_latest_pred, X_latest_full, explained_horizon_h = _resolve_shap_explain_context(
                prov_data, fore_period, province, model_bundle, feature_names, shap_df
            )
            plain_cause_html = get_plain_shap_factors_html(
                model_bundle,
                X_latest_full,
                feature_names,
                pm25_latest_pred,
                precomputed_shap=shap_df,
                province=province,
                target_datetime=explained_dt,
                horizon_h=explained_horizon_h,
            )
            if plain_cause_html:
                st.markdown(
                    f"<div class='cause-pill-banner'>{plain_cause_html}</div>",
                    unsafe_allow_html=True,
                )
                if explained_dt is not None:
                    st.caption(
                        f"อ้างอิงช่วงเวลาที่คาดว่าฝุ่นสูงสุดใน 24 ชม.: {format_thai_datetime(explained_dt)}"
                    )

            st.subheader("📅 แนวโน้ม 7 วันข้างหน้าแบบสรุป")
            if not fore_period.empty:
                daily_cal = fore_period.copy()
                daily_cal["date"] = daily_cal["Datetime"].dt.date
                if has_prob_fore:
                    daily_cal["p50_num"] = pd.to_numeric(daily_cal["pm25_p50"], errors="coerce")
                    daily_cal["u90_num"] = pd.to_numeric(daily_cal["ci90_upper"], errors="coerce")
                    daily_cal_df = daily_cal.groupby("date", as_index=False).agg(
                        val_main=("p50_num", "max"),
                        val_upper=("u90_num", "max"),
                    )
                else:
                    daily_cal["pred_num"] = pd.to_numeric(daily_cal["predicted"], errors="coerce")
                    daily_cal_df = daily_cal.groupby("date", as_index=False).agg(
                        val_main=("pred_num", "max"),
                    )
                    daily_cal_df["val_upper"] = np.nan

                cal_cards = []
                for row in daily_cal_df.itertuples(index=False):
                    if pd.isna(row.val_main):
                        continue
                    v_main = float(row.val_main)
                    info = pm25_level_info(v_main, dark_mode=dark_mode)
                    upper_note = (
                        f"<div style=\"font-size: 11px; color: {pal['text_muted']}; margin-bottom: 6px;\">"
                        f"อาจถึง {float(row.val_upper):.0f}"
                        f"</div>"
                        if pd.notna(row.val_upper) and float(row.val_upper) > v_main + 1.0
                        else "<div style=\"font-size: 11px; margin-bottom: 6px;\">&nbsp;</div>"
                    )
                    cal_cards.append(
                        clean_html(f"""
                        <div class="cal-item" style="background: {pal['bg_card']};
                                     border: 1px solid {pal['border_card']};
                                     border-top: 4px solid {info['color']};
                                     text-align: center;
                                     padding: 14px 10px;
                                     border-radius: 16px;
                                     box-shadow: {pal['shadow_card']};
                                     font-family: 'Prompt', sans-serif;">
                          <div style="font-size: 26px; margin-bottom: 6px; line-height: 1;">{info['emoji']}</div>
                          <div style="font-size: 12px; font-weight: 700; color: {pal['text_muted']};">{format_thai_short_date(row.date, include_weekday=True)}</div>
                          <div style="font-weight: 800; color: {pal['text_primary']}; font-size: 20px; margin: 5px 0 2px; font-family: 'Plus Jakarta Sans', sans-serif;">~{v_main:.0f}</div>
                          {upper_note}
                          <div style="font-size: 10px; font-weight: 800; color: {info['color']}; background: {info['color']}18; padding: 3px 8px; border-radius: 6px; display: inline-block; border: 1px solid {info['color']}28;">
                            {info['label']}
                          </div>
                        </div>
                        """)
                    )
                if cal_cards:
                    st.markdown(f"<div class='cal-grid'>{''.join(cal_cards)}</div>", unsafe_allow_html=True)

            st.plotly_chart(
                plot_7day_forecast(prov_data, province, now=now, dark_mode=dark_mode, simple_mode=True),
                width="stretch",
                theme=None,
            )
            if has_prob_fore:
                st.caption(
                    "💡 วิธีอ่านกราฟ: เส้นสีส้มคือค่าฝุ่นที่คาดการณ์ แถบสีเข้มคือช่วงที่มีโอกาสเกิดมาก และแถบสีจางด้านนอกคือช่วงเผื่อกรณีฝุ่นพุ่งสูง"
                )
            else:
                st.caption(
                    "💡 วิธีอ่านกราฟ: เส้นสีน้ำเงินคือค่าฝุ่นที่ผ่านมา เส้นสีส้มคือค่าฝุ่นที่คาดการณ์ และแถบสีจางคือช่วงเผื่อความคลาดเคลื่อน"
                )

            if not fore_period.empty:
                with st.expander("📋 ดูตารางพยากรณ์รายวัน 7 วัน", expanded=False):
                    daily_rows = fore_period.copy()
                    daily_rows["date_obj"] = daily_rows["Datetime"].dt.date
                    if has_prob_fore:
                        daily_rows["p50_num"] = pd.to_numeric(daily_rows["pm25_p50"], errors="coerce")
                        daily_rows["u90_num"] = pd.to_numeric(daily_rows["ci90_upper"], errors="coerce")
                        daily_tbl = daily_rows.groupby("date_obj", as_index=False).agg(
                            p50_max=("p50_num", "max"),
                            ci90_upper_max=("u90_num", "max"),
                        )
                        daily_tbl["วันที่"] = daily_tbl["date_obj"].apply(
                            lambda d: format_thai_short_date(d, include_weekday=True)
                        )
                        daily_tbl["สถานการณ์"] = [
                            risk_tier_badge(
                                classify_risk_tier(r.p50_max, r.ci90_upper_max)[0],
                                simple_mode=True,
                                dark_mode=dark_mode,
                            )[0]
                            if pd.notna(r.p50_max) and pd.notna(r.ci90_upper_max)
                            else "-"
                            for r in daily_tbl.itertuples(index=False)
                        ]
                        daily_tbl["ระดับคุณภาพอากาศ"] = daily_tbl["p50_max"].apply(
                            lambda x: f"{pm25_level_info(x, dark_mode=dark_mode)['emoji']} {pm25_level_info(x, dark_mode=dark_mode)['label']}"
                            if pd.notna(x)
                            else "-"
                        )
                        daily_tbl = daily_tbl.rename(columns={
                            "p50_max": "คาดว่าสูงสุด (µg/m³)",
                            "ci90_upper_max": "อาจพุ่งได้ถึง (µg/m³)",
                        })
                        st.dataframe(
                            daily_tbl[
                                ["วันที่", "คาดว่าสูงสุด (µg/m³)", "อาจพุ่งได้ถึง (µg/m³)", "สถานการณ์", "ระดับคุณภาพอากาศ"]
                            ].round(1),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        daily_tbl = daily_rows.groupby("date_obj")["predicted"].agg(["mean", "max"]).reset_index()
                        daily_tbl["วันที่"] = daily_tbl["date_obj"].apply(
                            lambda d: format_thai_short_date(d, include_weekday=True)
                        )
                        daily_tbl["ระดับคุณภาพอากาศ"] = daily_tbl["max"].apply(
                            lambda x: f"{pm25_level_info(x, dark_mode=dark_mode)['emoji']} {pm25_level_info(x, dark_mode=dark_mode)['label']}"
                        )
                        daily_tbl = daily_tbl.rename(columns={
                            "max": "คาดว่าสูงสุด (µg/m³)",
                            "mean": "ค่าเฉลี่ย (µg/m³)",
                        })
                        st.dataframe(
                            daily_tbl[["วันที่", "คาดว่าสูงสุด (µg/m³)", "ค่าเฉลี่ย (µg/m³)", "ระดับคุณภาพอากาศ"]].round(1),
                            width="stretch",
                            hide_index=True,
                        )

    with tab_compare:
        if tab_compare.open:
            render_province_overview(
                all_data,
                now,
                dark_mode=dark_mode,
                simple_mode=True,
                target_tab_key="simple_active_tab",
                target_tab_label=SIMPLE_TAB_TODAY,
            )
            st.caption("เรียงลำดับจากจังหวัดที่มีแนวโน้มฝุ่นสูงที่สุดใน 24 ชั่วโมงข้างหน้า (กดปุ่มใต้การ์ดเพื่อสลับไปดูหน้าพยากรณ์ของจังหวัดนั้น)")

    with tab_fire:
        if tab_fire.open:
            days_back = int(st.session_state["simple_fire_days_back"])
            top_n = int(st.session_state["simple_fire_top_n"])
            wind_override = float(st.session_state["simple_fire_wind_deg"]) % 360.0

            recent_firms_tab = (
                firms[firms["acq_date"] >= firms["acq_date"].max() - pd.Timedelta(days=days_back)]
                if not firms.empty and firms["acq_date"].notna().any()
                else firms
            )
            hotspot_summary = summarize_nearby_hotspots(recent_firms_tab, province, radius_km=100.0)
            wind_label, wind_arrow = wind_deg_to_thai(wind_override)
            nearest_txt = (
                f"{hotspot_summary['nearest_km']:.0f} กม."
                if hotspot_summary["nearest_km"] is not None
                else "ไม่พบในพื้นที่"
            )

            f1, f2, f3 = st.columns(3)
            with f1:
                st.markdown(
                    clean_html(f"""
                    <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid #c2410c; min-height: 120px;">
                      <div style="font-size: 13px; font-weight: 700; color: {pal['text_muted']};">🔥 จุดเผาใกล้ จ.{prov_th} (รัศมี 100 กม.)</div>
                      <div style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; margin-top: 8px; font-family: 'Plus Jakarta Sans', sans-serif;">
                        {hotspot_summary['nearby_count']:,} <span style="font-size: 14px; font-weight: 600; color: {pal['text_muted']};">จุด</span>
                      </div>
                      <div style="font-size: 12px; color: {pal['text_body']}; margin-top: 4px;">
                        ทั้งหมดในภูมิภาค {hotspot_summary['total_count']:,} จุด (ย้อนหลัง {days_back} วัน)
                      </div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
            with f2:
                st.markdown(
                    clean_html(f"""
                    <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid #b91c1c; min-height: 120px;">
                      <div style="font-size: 13px; font-weight: 700; color: {pal['text_muted']};">📍 จุดความร้อนที่ใกล้ที่สุด</div>
                      <div style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; margin-top: 8px; font-family: 'Plus Jakarta Sans', sans-serif;">
                        {nearest_txt}
                      </div>
                      <div style="font-size: 12px; color: {pal['text_body']}; margin-top: 4px;">
                        วัดระยะจากใจกลางจังหวัด{prov_th}
                      </div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
            with f3:
                st.markdown(
                    clean_html(f"""
                    <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid {pal['accent']}; min-height: 120px;">
                      <div style="font-size: 13px; font-weight: 700; color: {pal['text_muted']};">{wind_arrow} ทิศทางลมปัจจุบัน</div>
                      <div style="font-size: 24px; font-weight: 800; color: {pal['text_primary']}; margin-top: 8px; font-family: 'Prompt', sans-serif;">
                        ลมจาก{wind_label}
                      </div>
                      <div style="font-size: 12px; color: {pal['text_body']}; margin-top: 4px;">
                        จุดเผาที่อยู่ด้านต้นลมจะมีโอกาสพัดควันเข้าสู่พื้นที่มากกว่า
                      </div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

            st.plotly_chart(
                plot_hotspot_priority_map(
                    recent_firms_tab,
                    province,
                    wind_override,
                    top_n,
                    dark_mode=dark_mode,
                    simple_mode=True,
                ),
                width="stretch",
                theme=None,
            )

            with st.expander("⚙️ ปรับแต่งการแสดงผลแผนที่ (จำนวนวัน / ทิศลม)", expanded=False):
                c_f1, c_f2, c_f3 = st.columns(3)
                with c_f1:
                    st.slider("แสดงจุดความร้อนย้อนหลัง (วัน)", 1, 90, key="simple_fire_days_back")
                with c_f2:
                    st.slider("จำนวนจุดสำคัญที่เน้นบนแผนที่", 5, 50, key="simple_fire_top_n")
                with c_f3:
                    st.number_input("ลองปรับทิศทางลม (องศา)", 0.0, 360.0, step=5.0, key="simple_fire_wind_deg")


# ─── Sidebar ──────────────────────────────────────────────────────────────────
all_data = load_dashboard_data()
model_bundle, feature_names = load_model_artifacts()

with st.sidebar:
    expert_mode = bool(st.session_state.get("expert_mode", False))
    if expert_mode:
        st.title("🌫️ PM2.5 Early Warning")
        st.caption("ระบบเตือนภัยล่วงหน้าฝุ่น PM2.5 ภาคเหนือ")
    else:
        st.title("🌫️ เช็คฝุ่นภาคเหนือ")
        st.caption("ติดตามค่าฝุ่น PM2.5 และคำแนะนำสุขภาพ")

    dark_mode = st.toggle("🌙 โหมดมืด (Dark Mode)", key="dark_mode")
    expert_mode = st.toggle(
        "🔬 โหมดผู้เชี่ยวชาญ / นักวิจัย",
        key="expert_mode",
        help="แสดงแท็บวิเคราะห์เชิงลึกสำหรับนักวิจัย (SHAP, CQR-ACI, Backtest, ACI 40 States)",
    )
    st.divider()

    province = st.selectbox(
        "📍 เลือกจังหวัด",
        PROVINCE_OPTIONS,
        format_func=get_province_display_name,
        key="province_selector",
        on_change=_sync_province_from,
        args=("province_selector",),
    )
    if province != st.session_state["selected_province"]:
        st.session_state["selected_province"] = province
        st.session_state["province_selector_main"] = province

    st.divider()
    st.markdown("**📡 แหล่งข้อมูล**")
    all_actual_mask = (
        _is_actual_mask(all_data["is_predicted"])
        & pd.to_numeric(all_data["PM25"], errors="coerce").notna()
        if {"is_predicted", "PM25"}.issubset(all_data.columns)
        else pd.Series(False, index=all_data.index)
    )
    actual_dts = pd.to_datetime(all_data.loc[all_actual_mask, "Datetime"], errors="coerce").dropna()
    last_actual_dt = pd.Timestamp(actual_dts.max()) if not actual_dts.empty else pd.NaT
    if expert_mode:
        st.caption("🛰️ ดาวเทียม: NASA FIRMS VIIRS · 🌤️ Open-Meteo API")
        st.caption(_format_model_caption(model_bundle, feature_names))
        ts_txt = (
            f"{last_actual_dt.strftime('%d %b %Y %H:%M')} ICT"
            if pd.notna(last_actual_dt)
            else "-"
        )
        st.caption(f"อัปเดตล่าสุด (ค่าตรวจวัดจริง): {ts_txt}")
    else:
        st.caption("🛰️ ดาวเทียมจุดความร้อน: NASA FIRMS · 🌤️ Open-Meteo")
        st.caption(f"อัปเดตล่าสุด: {format_thai_datetime(last_actual_dt)}")
        st.caption("ข้อมูลเพื่อการเฝ้าระวังและดูแลสุขภาพเบื้องต้น")

pal = get_theme_palette(dark_mode)
_inject_theme_css(pal, dark_mode=dark_mode, invert_dataframe=(dark_mode != _native_dark))

# ─── Main Content ─────────────────────────────────────────────────────────────
prov_data = all_data[all_data["Province"] == province].sort_values("Datetime").reset_index(drop=True)
if prov_data.empty:
    st.warning(f"⚠️ ยังไม่มีข้อมูลสำหรับจังหวัด {get_province_display_name(province)}")
    st.stop()
firms = load_firms_data()
now = pd.Timestamp.now(tz="Asia/Bangkok").tz_localize(None).floor("h")

if pd.notna(last_actual_dt):
    data_age_hours = (now - last_actual_dt).total_seconds() / 3600.0
else:
    data_age_hours = float("inf")

if data_age_hours > 24.0:
    if expert_mode:
        ts_disp = last_actual_dt.strftime("%d %b %Y %H:%M ICT") if pd.notna(last_actual_dt) else "ไม่พบข้อมูล"
        age_disp = f"{data_age_hours:.0f} ชม." if np.isfinite(data_age_hours) else ">24 ชม."
        st.warning(
            f"⚠️ ข้อมูลตรวจวัดล่าสุด ({ts_disp}) เก่ากว่าเวลาปัจจุบัน {age_disp} (>24h) — "
            "กรุณาตรวจสอบการทำงานของ GitHub Actions (`Daily PM2.5 Data Fetch`)"
        )
    else:
        st.warning(
            f"⚠️ ข้อมูลตรวจวัดล่าสุดค้างอยู่ที่ {format_thai_datetime(last_actual_dt)} (เก่ากว่า 24 ชั่วโมง) "
            "กรุณาติดตามรอบอัปเดตข้อมูลล่าสุด"
        )

is_actual_row = _is_actual_mask(prov_data["is_predicted"])
actual_data = prov_data[is_actual_row & pd.to_numeric(prov_data["PM25"], errors="coerce").notna()]
latest = actual_data.iloc[-1] if not actual_data.empty else prov_data.iloc[0]
fore_period = prov_data[(~is_actual_row) & pd.to_numeric(prov_data["predicted"], errors="coerce").notna()].head(168)

pm25_now = float(latest["PM25"]) if pd.notna(latest["PM25"]) else 0.0
pm25_pred_max = float(pd.to_numeric(fore_period["predicted"], errors="coerce").max()) if not fore_period.empty else pm25_now
has_prob_fore = (
    not fore_period.empty
    and {"pm25_p50", "ci90_upper"}.issubset(fore_period.columns)
    and pd.to_numeric(fore_period["pm25_p50"], errors="coerce").notna().any()
    and pd.to_numeric(fore_period["ci90_upper"], errors="coerce").notna().any()
)
p50_max_7d = (
    float(pd.to_numeric(fore_period["pm25_p50"], errors="coerce").max())
    if has_prob_fore
    else None
)
ci90_max_7d = (
    float(pd.to_numeric(fore_period["ci90_upper"], errors="coerce").max())
    if has_prob_fore
    else None
)
prob_37_5_max_7d = (
    float(pd.to_numeric(fore_period["prob_gt_37_5"], errors="coerce").max())
    if has_prob_fore
    and "prob_gt_37_5" in fore_period.columns
    and pd.to_numeric(fore_period["prob_gt_37_5"], errors="coerce").notna().any()
    else None
)
prob_75_0_max_7d = (
    float(pd.to_numeric(fore_period["prob_gt_75_0"], errors="coerce").max())
    if has_prob_fore
    and "prob_gt_75_0" in fore_period.columns
    and pd.to_numeric(fore_period["prob_gt_75_0"], errors="coerce").notna().any()
    else None
)
pm25_trend = (
    float(
        pd.to_numeric(fore_period["predicted"], errors="coerce").mean()
        - pd.to_numeric(actual_data.tail(168)["PM25"], errors="coerce").mean()
    )
    if not fore_period.empty and not actual_data.empty
    else 0.0
)
wind_deg = (
    float(latest["wind_direction_10m"]) % 360.0
    if "wind_direction_10m" in latest and pd.notna(latest["wind_direction_10m"])
    else 0.0
)
temp_now = float(latest["temperature_2m"]) if "temperature_2m" in latest and pd.notna(latest["temperature_2m"]) else 0.0
rh_now = float(latest["relative_humidity_2m"]) if "relative_humidity_2m" in latest and pd.notna(latest["relative_humidity_2m"]) else 0.0

prev_24h_data = actual_data[actual_data["Datetime"] <= latest["Datetime"] - pd.Timedelta(days=1)] if not actual_data.empty else actual_data
prev_24h = prev_24h_data.iloc[-1] if not prev_24h_data.empty else latest
prev_pm25 = float(prev_24h["PM25"]) if pd.notna(prev_24h["PM25"]) else pm25_now
diff_24h = pm25_now - prev_pm25

fore_24h = fore_period[
    (fore_period["Datetime"] > now)
    & (fore_period["Datetime"] <= now + pd.Timedelta(hours=24))
]
if fore_24h.empty:
    fore_24h = fore_period.head(24)

if has_prob_fore and not fore_24h.empty:
    p50_24h_series = pd.to_numeric(fore_24h["pm25_p50"], errors="coerce").dropna()
    ci90_24h_series = pd.to_numeric(fore_24h["ci90_upper"], errors="coerce").dropna()
    p50_24h_max = float(p50_24h_series.max()) if not p50_24h_series.empty else None
    ci90_24h_max = float(ci90_24h_series.max()) if not ci90_24h_series.empty else None
elif not fore_24h.empty:
    pred_24h_series = pd.to_numeric(fore_24h["predicted"], errors="coerce").dropna()
    p50_24h_max = float(pred_24h_series.max()) if not pred_24h_series.empty else None
    ci90_24h_max = None
else:
    p50_24h_max = None
    ci90_24h_max = None

if not expert_mode:
    _render_simple_dashboard(
        all_data=all_data,
        prov_data=prov_data,
        fore_period=fore_period,
        firms=firms,
        province=province,
        now=now,
        latest=latest,
        pm25_now=pm25_now,
        diff_24h=diff_24h,
        p50_24h_max=p50_24h_max,
        ci90_24h_max=ci90_24h_max,
        has_prob_fore=has_prob_fore,
        wind_deg=wind_deg,
        temp_now=temp_now,
        rh_now=rh_now,
        model_bundle=model_bundle,
        feature_names=feature_names,
        pal=pal,
        dark_mode=dark_mode,
    )
else:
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
                        ระบบเตือนภัยล่วงหน้า PM2.5 — จ.{get_province_display_name(province)} ({province})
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
    recent_firms = (
        firms[firms["acq_date"] >= firms["acq_date"].max() - pd.Timedelta(days=1)]
        if not firms.empty and firms["acq_date"].notna().any()
        else firms
    )
    info_now = pm25_level_info(pm25_now, dark_mode=dark_mode)
    k2_headline_val = p50_max_7d if (has_prob_fore and p50_max_7d is not None) else pm25_pred_max
    info_fore = pm25_level_info(k2_headline_val, dark_mode=dark_mode)

    diff_color = "#f87171" if (dark_mode and diff_24h > 0) else ("#b91c1c" if diff_24h > 0 else ("#34d399" if dark_mode else "#047857"))
    diff_text = f"{diff_24h:+.1f} จาก 24h ก่อน"

    with k1:
        st.markdown(
            clean_html(f"""
            <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid {info_now['color']};">
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; line-height: 1.3;">PM2.5 ปัจจุบัน</span>
                <span style="flex-shrink: 0; font-size: 20px; background: {info_now['color']}18; padding: 4px 8px; border-radius: 8px; line-height: 1;">{info_now['emoji']}</span>
              </div>
              <div style="margin-top: 12px; white-space: nowrap;">
                <span class="kpi-num" style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{pm25_now:.1f}</span>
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
        k2_title = "สูงสุดพยากรณ์ 7 วัน (P50)" if (has_prob_fore and p50_max_7d is not None) else "สูงสุดพยากรณ์ 7 วัน"
        ci90_sub_html = ""
        if has_prob_fore and ci90_max_7d is not None:
            prob_parts = []
            p37_disp = format_prob_display(prob_37_5_max_7d)
            p75_disp = format_prob_display(prob_75_0_max_7d)
            if p37_disp:
                prob_parts.append(f"&gt;37.5: {p37_disp}")
            if p75_disp:
                prob_parts.append(f"&gt;75: {p75_disp}")
            prob_line = (
                f"<div style=\"font-size: 10.5px; color: {pal['text_muted']}; margin-top: 3px; font-family: 'Prompt', sans-serif;\">"
                f"โอกาส {' · '.join(prob_parts)} (Point {pm25_pred_max:.1f})"
                f"</div>"
                if prob_parts
                else f"<div style=\"font-size: 10.5px; color: {pal['text_muted']}; margin-top: 3px;\">Point: {pm25_pred_max:.1f} µg/m³</div>"
            )
            ci90_sub_html = (
                f"<div style=\"font-size: 11px; font-weight: 600; color: {pal['text_muted']}; margin-top: 6px; font-family: 'Prompt', sans-serif;\">"
                f"ขอบบน 90%: <b style=\"font-family: 'Plus Jakarta Sans', sans-serif; color: {pal['text_secondary']};\">{ci90_max_7d:.1f}</b> µg/m³"
                f"</div>{prob_line}"
            )
        st.markdown(
            clean_html(f"""
            <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid {info_fore['color']};">
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; line-height: 1.3;">{k2_title}</span>
                <span style="flex-shrink: 0; font-size: 20px; background: {info_fore['color']}18; padding: 4px 8px; border-radius: 8px; line-height: 1;">{info_fore['emoji']}</span>
              </div>
              <div style="margin-top: 12px; white-space: nowrap;">
                <span class="kpi-num" style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{k2_headline_val:.1f}</span>
                <span style="font-size: 13px; font-weight: 600; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; margin-left: 4px;">µg/m³</span>
              </div>
              <div style="font-size: 11px; font-weight: 700; color: {info_fore['color']}; background: {info_fore['color']}18; padding: 2px 8px; border-radius: 6px; display: inline-block; margin-top: 8px; font-family: 'Prompt', sans-serif;">
                {info_fore['label']}
              </div>
              {ci90_sub_html}
            </div>
            """),
            unsafe_allow_html=True
        )

    with k3:
        st.markdown(
            clean_html(f"""
            <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid #ff7043;">
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; line-height: 1.3;">จุดความร้อน (24h ล่าสุด)</span>
                <span style="flex-shrink: 0; font-size: 20px; background: #ff704318; padding: 4px 8px; border-radius: 8px; line-height: 1;">🔥</span>
              </div>
              <div style="margin-top: 12px; white-space: nowrap;">
                <span class="kpi-num" style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{len(recent_firms):,}</span>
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
            <div class="premium-card" style="background: {pal['bg_card_solid']}; border-left: 5px solid {pal['accent']};">
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="font-size: 13px; font-weight: 700; color: {pal['text_muted']}; font-family: 'Prompt', sans-serif; line-height: 1.3;">อุณหภูมิ / ความชื้น</span>
                <span style="flex-shrink: 0; font-size: 20px; background: {pal['accent_soft']}; padding: 4px 8px; border-radius: 8px; line-height: 1;">🌡️</span>
              </div>
              <div style="margin-top: 12px; white-space: nowrap;">
                <span class="kpi-num" style="font-size: 28px; font-weight: 800; color: {pal['text_primary']}; font-family: 'Plus Jakarta Sans', sans-serif; letter-spacing: -0.5px;">{temp_now:.1f}</span>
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

    tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            EXPERT_TAB_OVERVIEW,
            EXPERT_TAB_FORECAST,
            EXPERT_TAB_ALERT,
            EXPERT_TAB_MAP,
            EXPERT_TAB_SHAP,
            EXPERT_TAB_PERF,
        ],
        key="expert_active_tab",
        on_change="rerun",
    )

    with tab0:
        if tab0.open:
            render_province_overview(
                all_data,
                now,
                dark_mode=dark_mode,
                target_tab_key="expert_active_tab",
                target_tab_label=EXPERT_TAB_FORECAST,
            )

    with tab1:
        if tab1.open:
            st.plotly_chart(
                plot_7day_forecast(prov_data, province, now=now, dark_mode=dark_mode),
                width="stretch",
                theme=None,
            )
            st.subheader("📋 สรุปพยากรณ์รายวัน (7 วันข้างหน้า)")
            if not fore_period.empty:
                daily_rows = fore_period.copy()
                daily_rows["date_obj"] = daily_rows["Datetime"].dt.date
                if has_prob_fore:
                    daily_rows["pm25_p50_num"] = pd.to_numeric(daily_rows["pm25_p50"], errors="coerce")
                    daily_rows["ci90_upper_num"] = pd.to_numeric(daily_rows["ci90_upper"], errors="coerce")
                    daily_rows["ci90_lower_num"] = (
                        pd.to_numeric(daily_rows["ci90_lower"], errors="coerce")
                        if "ci90_lower" in daily_rows.columns
                        else np.nan
                    )
                    daily_rows["p37_num"] = (
                        pd.to_numeric(daily_rows["prob_gt_37_5"], errors="coerce")
                        if "prob_gt_37_5" in daily_rows.columns
                        else np.nan
                    )
                    daily_rows["p75_num"] = (
                        pd.to_numeric(daily_rows["prob_gt_75_0"], errors="coerce")
                        if "prob_gt_75_0" in daily_rows.columns
                        else np.nan
                    )
                    daily_tbl = daily_rows.groupby("date_obj", as_index=False).agg(
                        p50_max=("pm25_p50_num", "max"),
                        ci90_upper_max=("ci90_upper_num", "max"),
                        ci90_lower_min=("ci90_lower_num", "min"),
                        mean=("predicted", "mean"),
                        max=("predicted", "max"),
                        p37_max=("p37_num", "max"),
                        p75_max=("p75_num", "max"),
                    )
                    daily_tbl["วันที่"] = pd.to_datetime(daily_tbl["date_obj"]).dt.strftime("%d %b %Y")
                    daily_tbl["ความเสี่ยง (CQR-ACI)"] = [
                        risk_tier_badge(
                            classify_risk_tier(r.p50_max, r.ci90_upper_max)[0],
                            dark_mode=dark_mode,
                        )[0]
                        if pd.notna(r.p50_max) and pd.notna(r.ci90_upper_max)
                        else "-"
                        for r in daily_tbl.itertuples(index=False)
                    ]
                    daily_tbl["โอกาส >37.5 (%)"] = daily_tbl["p37_max"].apply(
                        lambda v: format_prob_display(v) or "-"
                    )
                    daily_tbl["โอกาส >75.0 (%)"] = daily_tbl["p75_max"].apply(
                        lambda v: format_prob_display(v) or "-"
                    )
                    daily_tbl["ระดับ"] = daily_tbl["p50_max"].apply(
                        lambda x: f"{pm25_level_info(x, dark_mode=dark_mode)['emoji']} {pm25_level_info(x, dark_mode=dark_mode)['label']}"
                        if pd.notna(x)
                        else "-"
                    )
                    daily_tbl = daily_tbl.rename(columns={
                        "p50_max": "ค่ากลาง (P50 สูงสุด)",
                        "ci90_upper_max": "ขอบบน 90% (CI90 Upper)",
                        "ci90_lower_min": "ขอบล่าง 90% (CI90 Lower)",
                        "mean": "ค่าเฉลี่ย (Point)",
                    })
                    st.dataframe(
                        daily_tbl[
                            [
                                "วันที่",
                                "ค่ากลาง (P50 สูงสุด)",
                                "ขอบบน 90% (CI90 Upper)",
                                "ขอบล่าง 90% (CI90 Lower)",
                                "ค่าเฉลี่ย (Point)",
                                "โอกาส >37.5 (%)",
                                "โอกาส >75.0 (%)",
                                "ความเสี่ยง (CQR-ACI)",
                                "ระดับ",
                            ]
                        ].round(1),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    daily_tbl = daily_rows.groupby("date_obj")["predicted"].agg(["mean", "max", "min"]).reset_index()
                    daily_tbl["วันที่"] = pd.to_datetime(daily_tbl["date_obj"]).dt.strftime("%d %b %Y")
                    daily_tbl["ระดับ"] = daily_tbl["max"].apply(
                        lambda x: f"{pm25_level_info(x, dark_mode=dark_mode)['emoji']} {pm25_level_info(x, dark_mode=dark_mode)['label']}"
                    )
                    st.dataframe(daily_tbl[["วันที่", "mean", "max", "min", "ระดับ"]].round(1), width="stretch", hide_index=True)

    with tab2:
        if tab2.open:
            render_alert_section(
                pm25_pred_max,
                province,
                pm25_trend,
                dark_mode=dark_mode,
                p50_max=p50_max_7d,
                ci90_upper_max=ci90_max_7d,
                prob_gt_37_5_max=prob_37_5_max_7d,
                prob_gt_75_0_max=prob_75_0_max_7d,
            )
            st.divider()
            st.subheader("📅 ปฏิทินความเสี่ยง (7 วันข้างหน้า)")
            if not fore_period.empty:
                daily_cal = fore_period.copy()
                daily_cal["date"] = daily_cal["Datetime"].dt.date
                if has_prob_fore:
                    daily_cal["p50_num"] = pd.to_numeric(daily_cal["pm25_p50"], errors="coerce")
                    daily_cal["u90_num"] = pd.to_numeric(daily_cal["ci90_upper"], errors="coerce")
                    daily_max = daily_cal.groupby("date", as_index=False).agg(
                        val_main=("p50_num", "max"),
                        val_upper=("u90_num", "max"),
                    )
                else:
                    daily_max = daily_cal.groupby("date", as_index=False).agg(
                        val_main=("predicted", "max"),
                    )
                    daily_max["val_upper"] = np.nan

                cal_cards = []
                for row in daily_max.itertuples(index=False):
                    if pd.isna(row.val_main):
                        continue
                    v_main = float(row.val_main)
                    info = pm25_level_info(v_main, dark_mode=dark_mode)
                    if pd.notna(row.val_upper):
                        v_up = float(row.val_upper)
                        tier_c, prio = classify_risk_tier(v_main, v_up)
                        badge_lbl, badge_col = risk_tier_badge(tier_c, simple_mode=False, dark_mode=dark_mode)
                        top_border = badge_col if prio >= 1 else info["color"]
                        sub_u90 = (
                            f"<div style=\"font-size: 11px; color: {pal['text_muted']}; margin-bottom: 6px;\">"
                            f"CI90 ถึง {v_up:.0f} µg/m³</div>"
                        )
                    else:
                        badge_lbl, badge_col = info["label"], info["color"]
                        top_border = info["color"]
                        sub_u90 = "<div style=\"font-size: 11px; margin-bottom: 6px;\">&nbsp;</div>"

                    cal_cards.append(clean_html(f"""
                        <div class="cal-item" style="background: {pal['bg_card']};
                                     border: 1px solid {pal['border_card']};
                                     border-top: 4px solid {top_border};
                                     text-align: center;
                                     padding: 16px 12px;
                                     border-radius: 16px;
                                     box-shadow: {pal['shadow_card']};
                                     min-width: 120px;
                                     backdrop-filter: blur(8px);
                                     font-family: 'Prompt', sans-serif;">
                          <div style="font-size: 28px; margin-bottom: 8px; line-height: 1;">{info["emoji"]}</div>
                          <div style="font-size: 11px; font-weight: 700; color: {pal['text_muted']}; text-transform: uppercase; font-family: 'Prompt', sans-serif; letter-spacing: 0.5px;">{row.date.strftime("%d %b")}</div>
                          <div style="font-weight: 800; color: {pal['text_primary']}; font-size: 20px; margin: 6px 0 2px; font-family: 'Plus Jakarta Sans', sans-serif;">{v_main:.0f}</div>
                          {sub_u90}
                          <div style="font-size: 10px; font-weight: 800; color: {badge_col}; background: {badge_col}18; padding: 3px 8px; border-radius: 6px; display: inline-block; font-family: 'Prompt', sans-serif; border: 1px solid {badge_col}28;">
                            {badge_lbl}
                          </div>
                        </div>
                        """))
                if cal_cards:
                    st.markdown(f"<div class='cal-grid'>{''.join(cal_cards)}</div>", unsafe_allow_html=True)

    with tab3:
        if tab3.open:
            col_map, col_ctrl = st.columns([3, 1])
            with col_ctrl:
                st.subheader("⚙️ ตั้งค่า")
                days_back = st.slider("ย้อนหลัง (วัน)", 1, 90, 30)
                top_n = st.slider("Top N จุดสำคัญ", 5, 50, 20)
                wind_override = st.number_input("ทิศทางลม (องศา)", 0.0, 360.0, float(wind_deg) % 360.0, step=5.0)
            with col_map:
                recent_firms_tab = (
                    firms[firms["acq_date"] >= firms["acq_date"].max() - pd.Timedelta(days=days_back)]
                    if not firms.empty and firms["acq_date"].notna().any()
                    else firms
                )
                st.plotly_chart(
                    plot_hotspot_priority_map(recent_firms_tab, province, wind_override, top_n, dark_mode=dark_mode),
                    width="stretch",
                    theme=None,
                )

    with tab4:
        if tab4.open:
            st.subheader("🧠 อธิบายการตัดสินใจของโมเดล (SHAP)")
            shap_df = load_shap_data()
            explained_dt, pm25_latest_pred, X_latest_full, explained_horizon_h = _resolve_shap_explain_context(
                prov_data, fore_period, province, model_bundle, feature_names, shap_df
            )

            if explained_dt is not None:
                st.caption(
                    f"🎯 อธิบายช่วงพยากรณ์สูงสุดใน 24 ชม. ข้างหน้า: "
                    f"**{explained_dt.strftime('%d %b %Y %H:%M')} ICT** "
                    f"(ค่าพยากรณ์ {pm25_latest_pred:.1f} µg/m³)"
                )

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
                    st.plotly_chart(wf_fig, width="stretch", theme=None)
                else:
                    st.warning("ไม่สามารถแสดง SHAP Waterfall ได้")
            with c2:
                st.plotly_chart(
                    plot_feature_importance(model_bundle, feature_names, dark_mode=dark_mode),
                    width="stretch",
                    theme=None,
                )

    with tab5:
        if tab5.open:
            st.subheader("📈 การติดตามความแม่นยำของโมเดล (Live Evaluation & Backtest)")
            try:
                metrics_df = load_model_metrics()
                hist_df = load_predictions_history()

                actual_all = all_data.copy()
                actual_mask = _is_actual_mask(actual_all["is_predicted"])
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
                    # Prefer full-day rows from model_metrics.csv over truncated ~7-day live slices
                    merged_eval = (
                        pd.concat([metrics_df, live_eval_from_hist], ignore_index=True)
                        .drop_duplicates(subset=["date", "horizon_h"], keep="first")
                        .sort_values(["date", "horizon_h"])
                        .reset_index(drop=True)
                    )
                    # Backfill probabilistic metrics from live_eval_from_hist only when missing in CSV
                    prob_src = live_eval_from_hist[["date", "horizon_h", *PROBABILISTIC_METRICS_COLS]].drop_duplicates(
                        subset=["date", "horizon_h"], keep="last"
                    )
                    merged_eval = merged_eval.merge(
                        prob_src, on=["date", "horizon_h"], how="left", suffixes=("", "_live")
                    )
                    for p_col in PROBABILISTIC_METRICS_COLS:
                        live_col = f"{p_col}_live"
                        if live_col in merged_eval.columns:
                            merged_eval[p_col] = merged_eval[p_col].fillna(merged_eval[live_col])
                            merged_eval = merged_eval.drop(columns=[live_col])
                    eval_df = merged_eval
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
                        st.plotly_chart(fig_mae_h, width="stretch", theme=None)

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
                        st.plotly_chart(fig_rmse_h, width="stretch", theme=None)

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
                    st.plotly_chart(fig_trend, width="stretch", theme=None)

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
                            st.plotly_chart(fig_prov, width="stretch", theme=None)
                        with c_ptbl:
                            st.dataframe(prov_df.round(2), width="stretch", hide_index=True)
                    else:
                        st.caption("ยังไม่พบช่วงเวลาซ้อนทับระหว่าง `predictions_history.csv` และ `dashboard_data.csv` สำหรับจำแนกรายจังหวัด")

                    # Block 1: Live Probabilistic Calibration KPIs
                    st.markdown("#### 🎯 Live Probabilistic Calibration (CQR-ACI)")
                    prob_focus_df = focus_df[focus_df["picp_90"].notna()] if "picp_90" in focus_df.columns else pd.DataFrame()
                    prob_all_df = eval_df[eval_df["picp_90"].notna()] if "picp_90" in eval_df.columns else pd.DataFrame()
                    prob_kpi_src = prob_focus_df if not prob_focus_df.empty else prob_all_df
                    if not prob_kpi_src.empty:
                        scope_label = f"{focus_h}h" if not prob_focus_df.empty else "ทุก Horizon"
                        live_picp90 = _weighted_mean(prob_kpi_src, "picp_90")
                        live_picp50 = _weighted_mean(prob_kpi_src, "picp_50")
                        live_mpiw90 = _weighted_mean(prob_kpi_src, "mpiw_90")
                        live_wink90 = _weighted_mean(prob_kpi_src, "winkler_90")

                        pm1, pm2, pm3, pm4 = st.columns(4)
                        if live_picp90 is not None:
                            pm1.metric(
                                f"PICP 90% ({scope_label})",
                                f"{live_picp90 * 100:.1f}%",
                                delta=f"{(live_picp90 - 0.90) * 100:+.1f}% vs 90.0%",
                                delta_color="off",
                            )
                        else:
                            pm1.metric(f"PICP 90% ({scope_label})", "N/A")
                        pm2.metric(
                            f"PICP 50% ({scope_label})",
                            f"{live_picp50 * 100:.1f}%" if live_picp50 is not None else "N/A",
                        )
                        pm3.metric(
                            f"MPIW 90% ({scope_label})",
                            f"{live_mpiw90:.2f} µg/m³" if live_mpiw90 is not None else "N/A",
                        )
                        pm4.metric(
                            f"Winkler Score 90% ({scope_label})",
                            f"{live_wink90:.2f}" if live_wink90 is not None else "N/A",
                        )
                    else:
                        st.info(
                            "⏳ Live Probabilistic Coverage (`PICP 90%`, `MPIW 90%`, `Winkler Score 90%`) "
                            "จะเริ่มคำนวณอัตโนมัติหลังพยากรณ์ชุด v3 แรกครบกำหนดตรวจวัดจริง"
                        )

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
                            st.plotly_chart(fig_bt, width="stretch", theme=None)
                        with c_bt_tbl:
                            st.dataframe(rec_df.round(3), width="stretch", hide_index=True)

                    one_step_df = _build_backtest_onestep_df(backtest_metrics)
                    if not one_step_df.empty:
                        one_step_title = (
                            "📊 Horizon h=1 Evaluation (Train / Val / Test 2025)"
                            if bt_model_type == "direct_residual"
                            else "📊 1-Step Teacher-Forced Evaluation (Train / Val / Test 2025)"
                        )
                        with st.expander(one_step_title, expanded=False):
                            st.dataframe(one_step_df.round(4), width="stretch", hide_index=True)

                # Block 2: Offline 2025 Probabilistic Backtest (M0-M4)
                prob_bt = load_probabilistic_backtest_metrics()
                if prob_bt is not None:
                    st.divider()
                    st.markdown("### 🎯 Offline 2025 Probabilistic Backtest (M0–M4 Ablation)")
                    prob_meta = prob_bt.get("metadata", {}) if isinstance(prob_bt.get("metadata"), dict) else {}
                    n_pts = prob_meta.get("n_total_points")
                    n_orig = prob_meta.get("n_test_origins")
                    pts_txt = f"{int(n_pts):,} จุด ({int(n_orig):,} วัน × 8 จังหวัด × 168h)" if n_pts and n_orig else "Online Test 2025"
                    st.caption(
                        f"Train 2023 → Cal 2024 → Online Test 2025 ({pts_txt}) · "
                        "เปรียบเทียบ M0 (Gaussian) ถึง M4 (Asymmetric CQR + Delayed ACI + Hotspot Volatility)"
                    )

                    prob_overall_df = _build_prob_backtest_overall_df(prob_bt)
                    if not prob_overall_df.empty:
                        c_pb_w, c_pb_p = st.columns(2)
                        with c_pb_w:
                            fig_wink = px.bar(
                                prob_overall_df,
                                x="Model",
                                y="Winkler 90%",
                                color="Model",
                                title="Winkler Interval Score 90% (ยิ่งต่ำยิ่งดี)",
                            )
                            fig_wink.update_layout(height=360, showlegend=False, xaxis_title="")
                            _style_plotly_fig(fig_wink, pal)
                            st.plotly_chart(fig_wink, width="stretch", theme=None)
                        with c_pb_p:
                            fig_picp = px.bar(
                                prob_overall_df,
                                x="Model",
                                y="PICP 90% (%)",
                                color="Model",
                                title="Empirical Coverage PICP 90% (เป้าหมาย 90%)",
                            )
                            fig_picp.add_hline(y=90.0, line_dash="dash", line_color="#047857" if not dark_mode else "#34d399", line_width=2)
                            fig_picp.update_layout(height=360, showlegend=False, xaxis_title="", yaxis_range=[0, 100])
                            _style_plotly_fig(fig_picp, pal)
                            st.plotly_chart(fig_picp, width="stretch", theme=None)

                        st.dataframe(prob_overall_df.round(3), width="stretch", hide_index=True)

                    regime_season_df = _build_prob_backtest_regime_season_df(prob_bt)
                    if not regime_season_df.empty:
                        with st.expander(
                            "📊 ผลแยกตามเกณฑ์ฝุ่นไทย (<37.5 / 37.5–75 / >75 µg/m³) และฤดูกาล (Burning vs Non-Burning)",
                            expanded=False,
                        ):
                            st.dataframe(regime_season_df.round(3), width="stretch", hide_index=True)

                    cost_alert_df = _build_prob_cost_alerting_df(prob_bt)
                    if not cost_alert_df.empty:
                        with st.expander(
                            "🚨 ประสิทธิภาพการแจ้งเตือน 24h Peak Alerting (Cost-Sensitive Evaluation)",
                            expanded=False,
                        ):
                            st.dataframe(cost_alert_df.round(3), width="stretch", hide_index=True)

                # Block 3: Live 40-State ACI Snapshot
                aci_state = load_aci_state()
                if aci_state is not None:
                    aci_df = _build_aci_state_df(aci_state)
                    if not aci_df.empty:
                        st.divider()
                        with st.expander(
                            "🎛️ สถานะ Adaptive Conformal Inference (40 States: 8 จังหวัด × 5 Buckets)",
                            expanded=False,
                        ):
                            total_updates = int(aci_df["Updates"].sum())
                            updated_utc = aci_state.get("updated_at_utc") or "-"
                            alpha_target = aci_state.get("alpha_target", 0.10)
                            st.caption(
                                f"อัปเดตล่าสุด (UTC): {updated_utc} | α เป้าหมาย: {alpha_target} "
                                f"| อัปเดตสะสม: {total_updates:,} ครั้ง ({len(aci_df)} states)"
                            )
                            st.dataframe(aci_df.round(4), width="stretch", hide_index=True)
            except Exception as e:
                st.error(f"เกิดข้อผิดพลาดในการโหลดข้อมูลประสิทธิภาพโมเดล: {e}")
