"""Reusable UI components for PM2.5 Early Warning Dashboard."""

from pathlib import Path
import sys
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.config import (
        IS_HAZE_MONTHS,
        MODEL_HAZE_MONTHS,
        PROVINCE_COORDS,
        PROVINCE_LABELS,
        PROVINCE_MEAN_MAP,
    )
except ImportError:
    from config import (
        IS_HAZE_MONTHS,
        MODEL_HAZE_MONTHS,
        PROVINCE_COORDS,
        PROVINCE_LABELS,
        PROVINCE_MEAN_MAP,
    )

from src.preprocessing.build_features import build_features_batch


def clean_html(html_str: str) -> str:
    """Helper to strip all leading/trailing whitespace from each line of HTML to prevent Markdown code blocks."""
    return "\n".join(line.strip() for line in html_str.splitlines())


# ─── Constants ────────────────────────────────────────────────────────────────
# Thailand PM2.5 standards (µg/m³)
LEVELS = [
    (25,          "ดีมาก",               "#00e676", "🟢", "อากาศดีเยี่ยม ทำกิจกรรมกลางแจ้งได้"),
    (37,          "ดี",                   "#c6ff00", "🟡", "อากาศดี ทำกิจกรรมได้ตามปกติ"),
    (50,          "ปานกลาง",             "#ff9100", "🟠", "กลุ่มเสี่ยงควรลดกิจกรรมกลางแจ้ง"),
    (90,          "เริ่มมีผลต่อสุขภาพ",  "#ff1744", "🔴", "ทุกคนควรลดกิจกรรมกลางแจ้ง"),
    (float("inf"),"มีผลต่อสุขภาพ",       "#d500f9", "🟣", "หยุดทุกกิจกรรมกลางแจ้ง สวมหน้ากาก N95"),
]

FEATURE_DISPLAY_NAMES = {
    "pm25_lag_24h":         "PM2.5 เมื่อ 24h ก่อน",
    "pm25_lag_72h":         "PM2.5 เมื่อ 72h ก่อน",
    "pm25_roll_mean_24h":   "PM2.5 เฉลี่ย 24h",
    "pm25_roll_mean_168h":  "PM2.5 เฉลี่ย 7 วัน",
    "pm25_roll_max_24h":    "PM2.5 สูงสุด 24h",
    "hotspot_log":          "จุดความร้อน (log)",
    "frp_sum_log":          "ความรุนแรงไฟรวม (FRP log)",
    "frp_mean_log":         "ความรุนแรงไฟเฉลี่ย",
    "hotspot_x_haze":       "จุดร้อน × ฤดูหมอก",
    "frp_x_haze":           "FRP × ฤดูหมอก",
    "wind_dir_sin":         "ทิศทางลม (sin)",
    "wind_dir_cos":         "ทิศทางลม (cos)",
    "wind_x_hotspot":       "ลม × จุดร้อน",
    "is_haze_season":       "ฤดูหมอกควัน",
    "temperature_2m":       "อุณหภูมิ (°C)",
    "relative_humidity_2m": "ความชื้น (%)",
    "temp_x_humidity":      "อุณหภูมิ × ความชื้น",
    "surface_pressure":     "ความกดอากาศ",
    "wind_speed_10m":       "ความเร็วลม",
    "precipitation_log":    "ฝน (log)",
    "pm25_delta_24h":       "การเปลี่ยนแปลง PM2.5 24h",
}

# ─── Utility ──────────────────────────────────────────────────────────────────

def pm25_level_info(value: float) -> dict:
    """Return AQI level metadata dict for a given PM2.5 value."""
    for threshold, label, color, emoji, advice in LEVELS:
        if value <= threshold:
            return dict(label=label, color=color, emoji=emoji, advice=advice)
    return dict(label="มีผลต่อสุขภาพ", color="#d500f9", emoji="🟣",
                advice="หยุดทุกกิจกรรมกลางแจ้ง สวมหน้ากาก N95")


def pm25_level_indicator(pm25_value):
    """Backward-compatible wrapper."""
    info = pm25_level_info(pm25_value)
    return info["label"], info["emoji"]


# ─── Feature Engineering ──────────────────────────────────────────────────────

def build_province_features(
    df: pd.DataFrame,
    province: str,
    province_target_enc: dict | None = None,
) -> pd.DataFrame:
    """
    Reconstruct the 69-feature matrix from the merged CSV for a single province.
    Delegates to `src.preprocessing.build_features.build_features_batch` so
    feature engineering (`temp_x_humidity = temp * rh / 100`, `day/365`,
    `MODEL_HAZE_MONTHS=[3,4]`, `ddof=1`) matches training and inference.
    """
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    d = df.copy()
    if "Province" in d.columns:
        d = d[d["Province"] == province].copy()
        if d.empty:
            return d
    else:
        d["Province"] = province

    mean_map = dict(PROVINCE_MEAN_MAP)
    if province_target_enc:
        mean_map.update(province_target_enc)
    if province not in mean_map:
        mean_map[province] = float(d["PM25"].mean()) if "PM25" in d.columns and d["PM25"].notna().any() else 0.0

    featured = build_features_batch(
        d,
        province_mean_map=mean_map,
        province_labels=PROVINCE_LABELS,
    )
    if "pm25_lag_72h" in featured.columns and featured["pm25_lag_72h"].notna().any():
        featured = featured.dropna(subset=["pm25_lag_72h"])
    return featured.reset_index(drop=True)


# ─── Section 1: 7-Day Forecast ──────────────────────────────────────────────

def plot_7day_forecast(prov_data: pd.DataFrame, province: str, now: pd.Timestamp = None) -> go.Figure:
    """
    Ultra-polished 7-Day Forecast Chart:
      - Smooth spline curves
      - Clean annotations and 'Now' indicator
      - Subtle confidence bands and grid
      - Removed range slider for a cleaner look
    """
    if now is None:
        now = pd.Timestamp.now().floor('h')
        
    d = prov_data.sort_values("Datetime").tail(14 * 24).copy()
    hist = d[d["is_predicted"] == False]
    fore = d[d["is_predicted"] == True]
    if not hist.empty and not fore.empty:
        fore = pd.concat([hist.iloc[[-1]], fore], ignore_index=True)

    fig = go.Figure()

    # 1. Subtle Background Zones for Danger Levels
    fig.add_hrect(y0=37.5, y1=75, fillcolor="rgba(255, 145, 0, 0.03)", line_width=0, layer="below")
    fig.add_hrect(y0=75, y1=500, fillcolor="rgba(255, 23, 68, 0.03)", line_width=0, layer="below")

    # 2. Historical Actual (Smooth Line - Premium Theme Blue)
    fig.add_trace(go.Scatter(
        x=hist["Datetime"], y=hist["PM25"],
        name="อดีต (Actual)",
        line=dict(color="#0f62fe", width=3, shape='spline', smoothing=0.8),
        mode="lines",
        hovertemplate="<b>%{x|%d %b %H:%M}</b><br>PM2.5 จริง: %{y:.1f} µg/m³<extra></extra>"
    ))

    if not fore.empty:
        # 3. Confidence Band (Smooth and highly transparent)
        upper = fore["predicted"] * 1.15
        lower = fore["predicted"] * 0.85
        fig.add_trace(go.Scatter(
            x=pd.concat([fore["Datetime"], fore["Datetime"].iloc[::-1]]),
            y=pd.concat([upper, lower.iloc[::-1]]),
            fill='toself',
            fillcolor='rgba(15, 98, 254, 0.05)',
            line=dict(color='rgba(255,255,255,0)', shape='spline', smoothing=0.8),
            hoverinfo="skip",
            showlegend=True,
            name="ช่วงความไม่แน่นอน"
        ))

        # 4. Forecast Line (Smooth Area - Vibrant Prediction Coral/Orange)
        fig.add_trace(go.Scatter(
            x=fore["Datetime"], y=fore["predicted"],
            name="พยากรณ์ (Forecast)",
            line=dict(color="#ff7043", width=3.5, shape='spline', smoothing=0.8),
            fill='tozeroy',
            fillcolor='rgba(255, 112, 67, 0.05)',
            mode="lines",
            hovertemplate="<b>%{x|%d %b %H:%M}</b><br>พยากรณ์: %{y:.1f} µg/m³<br><extra></extra>"
        ))

        # 5. Highlight Peak Point with a nice annotation
        peak_idx = fore["predicted"].idxmax()
        peak_row = fore.loc[peak_idx]
        fig.add_annotation(
            x=peak_row["Datetime"],
            y=peak_row["predicted"],
            text=f"สูงสุด {peak_row['predicted']:.0f} µg/m³",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="#0f62fe",
            ax=0,
            ay=-40,
            font=dict(color="#0f62fe", size=12, family="Prompt, sans-serif"),
            bgcolor="rgba(15, 98, 254, 0.08)",
            bordercolor="#0f62fe",
            borderwidth=1,
            borderpad=4,
            opacity=0.95
        )

    # 6. 'Now' Vertical Line (Clean Slate Gray)
    fig.add_shape(
        type="line",
        x0=now, x1=now, y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color="#64748b", width=2, dash="dash"),
    )
    fig.add_annotation(
        x=now, y=1,
        xref="x", yref="paper",
        text=" ปัจจุบัน",
        showarrow=False,
        xanchor="left", yanchor="top",
        font=dict(color="#64748b", size=11, family="Prompt, sans-serif")
    )

    # 7. Threshold Lines
    fig.add_hline(y=37.5, line_dash="dot", line_color="#eab308", line_width=1.5)
    fig.add_annotation(x=0.01, y=37.5, xref="paper", yref="y", text="เริ่มมีผลกระทบ (37.5)", showarrow=False, font=dict(color="#eab308", size=10, family="Prompt, sans-serif"), yanchor="bottom")
    
    fig.add_hline(y=75, line_dash="dot", line_color="#ef4444", line_width=1.5)
    fig.add_annotation(x=0.01, y=75, xref="paper", yref="y", text="อันตราย (75)", showarrow=False, font=dict(color="#ef4444", size=10, family="Prompt, sans-serif"), yanchor="bottom")

    # 8. Clean Layout
    y_max = max(150, float(prov_data["PM25"].max()) * 1.1, float(fore["predicted"].max() if not fore.empty else 0) * 1.1)
    
    fig.update_layout(
        title=dict(
            text=f"แนวโน้มฝุ่น PM2.5 ล่วงหน้า 7 วัน — <b>{province}</b>",
            font=dict(size=16, family="Prompt, 'Plus Jakarta Sans', sans-serif", color="#1e293b")
        ),
        xaxis=dict(
            title="",
            showgrid=True,
            gridcolor="#f1f5f9",
            gridwidth=1,
            griddash="solid",
            showline=False,
            zeroline=False,
            tickfont=dict(family="'Plus Jakarta Sans', 'Prompt', sans-serif", color="#64748b", size=11)
        ),
        yaxis=dict(
            title=dict(
                text="ปริมาณฝุ่น PM2.5 (µg/m³)",
                font=dict(family="Prompt, sans-serif", color="#64748b", size=12)
            ),
            showgrid=True,
            gridcolor="#f1f5f9",
            gridwidth=1,
            showline=False,
            zeroline=False,
            tickfont=dict(family="'Plus Jakarta Sans', sans-serif", color="#64748b", size=11),
            range=[0, y_max]
        ),
        height=450,
        margin=dict(l=40, r=20, t=60, b=20),
        hovermode="x unified",
        legend=dict(
            orientation="h", 
            yanchor="bottom", 
            y=1.02, 
            xanchor="right", 
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, family="Prompt, sans-serif", color="#475569")
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1e293b")
    )

    return fig


# ─── Section 2: Alert System ──────────────────────────────────────────────────

def render_alert_section(pm25_max: float, province: str, pm25_trend: float = 0.0):
    """Overall alert banner + 3 risk-group cards + 7-day calendar."""
    info       = pm25_level_info(pm25_max)
    trend_icon = "📈" if pm25_trend > 2 else "📉" if pm25_trend < -2 else "➡️"
    trend_txt  = (
        f"{trend_icon} แนวโน้ม "
        f"{'สูงขึ้น' if pm25_trend > 0 else 'ต่ำลง'} "
        f"{abs(pm25_trend):.1f} µg/m³ เทียบกับสัปดาห์ก่อน"
    )

    st.markdown(
        clean_html(f"""
        <div style="background: rgba(255, 255, 255, 0.85);
                    border: 1px solid rgba(226, 232, 240, 0.8);
                    border-left: 6px solid {info['color']};
                    box-shadow: 0 10px 25px -5px rgba(148, 163, 184, 0.08), 0 4px 12px -2px rgba(148, 163, 184, 0.03);
                    padding: 24px 28px;
                    border-radius: 16px;
                    margin-bottom: 28px;
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    backdrop-filter: blur(10px);
                    font-family: 'Prompt', sans-serif;">
          <div>
            <h2 style="margin: 0; color: {info['color']}; font-family: 'Prompt', sans-serif; font-size: 20px; font-weight: 800; display: flex; align-items: center; gap: 8px;">
               {info['emoji']} {info['label']}
            </h2>
            <p style="margin: 10px 0 0; color: #475569; font-size: 14px; font-weight: 500; line-height: 1.5;">
              ความเสี่ยงสูงสุดในอีก 7 วันข้างหน้า: 
              <b style="color: {info['color']}; font-size: 16px; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; background: {info['color']}12; padding: 2px 8px; border-radius: 6px;">{pm25_max:.1f} µg/m³</b>
              &nbsp;|&nbsp; <span style="font-weight: 600; color: #334155; font-size: 13px;">{trend_txt}</span>
            </p>
            <div style="margin: 12px 0 0; color: #64748b; font-size: 13px; display: flex; align-items: center; gap: 10px;">
              <span style="background: {info['color']}15; padding: 3px 10px; border-radius: 6px; font-weight: 700; color: {info['color']}; font-size: 11px; text-transform: uppercase;">คำแนะนำ</span>
              <span style="color: #475569; font-weight: 500;">{info['advice']}</span>
            </div>
          </div>
          <div style="font-size: 52px; background: {info['color']}10; width: 84px; height: 84px; display: flex; align-items: center; justify-content: center; border-radius: 50%; opacity: 0.9; margin-left: 20px;">
            {info['emoji']}
          </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    groups = [
        {
            "title":  "🏥 โรงพยาบาล & คลินิก",
            "alert":  pm25_max > 50,
            "actions": [
                "เตรียมรับผู้ป่วยโรคระบบทางเดินหายใจเพิ่ม",
                "เพิ่มสต็อกยาพ่น / หน้ากาก N95",
                "แจ้งแผนกฉุกเฉินเตรียมพร้อม",
            ],
        },
        {
            "title":  "🏫 โรงเรียน & มหาวิทยาลัย",
            "alert":  pm25_max > 37,
            "actions": [
                "ยกเลิก / เลื่อนกิจกรรมกีฬากลางแจ้ง",
                "แจ้งผู้ปกครองและนักเรียน",
                "ตรวจสอบระบบกรองอากาศ HEPA",
            ],
        },
        {
            "title":  "👴 กลุ่มเสี่ยง (เด็ก / สูงอายุ / ผู้ป่วย)",
            "alert":  pm25_max > 37,
            "actions": [
                "อยู่ในอาคาร ปิดหน้าต่างและประตู",
                "สวมหน้ากาก N95 หากออกนอกบ้าน",
                "หลีกเลี่ยงออกกำลังกายกลางแจ้ง",
            ],
        },
    ]

    cols = st.columns(3)
    for col, g in zip(cols, groups):
        border = "#ef4444" if g["alert"] else "#10b981"
        status = "⚠️ แจ้งเตือนระดับสูง" if g["alert"] else "✅ ปกติและปลอดภัย"
        li = "".join(
            f"<li style='margin: 8px 0; color: #475569; font-size: 13px; line-height: 1.5; list-style-type: none; display: flex; align-items: flex-start; gap: 8px; font-weight: 500;'>"
            f"<span style='color: {border}; font-size: 10px; margin-top: 1px;'>◆</span><span>{a}</span></li>"
            for a in g["actions"]
        )
        with col:
            st.markdown(
                clean_html(f"""
                <div class="premium-card" style="border-top: 4px solid {border}; min-height: 200px; display: flex; flex-direction: column; justify-content: flex-start;">
                  <div style="margin-bottom: 12px;">
                    <span style="background: {border}12; color: {border}; font-size: 10px; font-weight: 800;
                                 padding: 4px 12px; border-radius: 9999px; display: inline-block; letter-spacing: 0.5px;">{status}</span>
                  </div>
                  <b style="font-size: 15px; color: #1e293b; font-family: 'Prompt', sans-serif; font-weight: 700; margin-bottom: 6px; display: block;">{g["title"]}</b>
                  <ul style="padding: 0; margin: 6px 0 0; font-family: 'Prompt', sans-serif;">
                    {li}
                  </ul>
                </div>
                """),
                unsafe_allow_html=True,
            )


# ─── Section 3: Hotspot Priority Map ─────────────────────────────────────────

def plot_hotspot_priority_map(
    firms_df: pd.DataFrame,
    province: str,
    wind_deg: float = 0.0,
    top_n: int = 20,
) -> go.Figure:
    """
    Hotspot map with priority score:
        priority = frp × (0.5 + wind_alignment) / (distance_km + 10)

    High priority = intense fire + close to province + upwind position.
    Top-N hotspots are highlighted with yellow rings.
    """
    coords = PROVINCE_COORDS[province]
    cx, cy = coords["lat"], coords["lon"]

    if firms_df is None or firms_df.empty:
        fig = go.Figure()
        fig.add_trace(go.Scattermapbox(
            lat=[cx], lon=[cy],
            mode="markers+text",
            marker=dict(size=14, color="#0f62fe"),
            text=[f"📍 {province}"],
            textposition="bottom right",
            textfont=dict(color="#1e293b", size=13, family="Prompt, sans-serif"),
            name=province,
        ))
        fig.update_layout(
            title=f"🗺️ แผนที่จุดความร้อน & ลำดับความสำคัญ — {province} (ไม่พบจุดความร้อน)",
            mapbox=dict(
                style="carto-positron",
                center={"lat": cx, "lon": cy},
                zoom=6,
            ),
            height=540,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#1e293b", family="Prompt, sans-serif"),
            legend=dict(orientation="h", y=-0.06, font=dict(family="Prompt, sans-serif")),
        )
        return fig

    df = firms_df.copy()

    # 4.5 Cross-border Hotspot identification (Simple BBox fallback)
    def identify_country(lat, lon):
        if 5.6 <= lat <= 20.5 and 97.3 <= lon <= 105.6:
            return "Thailand"
        return "Cross-border"

    df["country"] = df.apply(lambda r: identify_country(r["latitude"], r["longitude"]), axis=1)

    # Haversine distance to province centroid
    dlat = np.radians(df["latitude"] - cx)
    dlon = np.radians(df["longitude"] - cy)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(cx))
        * np.cos(np.radians(df["latitude"]))
        * np.sin(dlon / 2) ** 2
    )
    df["distance_km"] = 6371 * 2 * np.arcsin(np.sqrt(a.clip(0, 1)))

    # Wind alignment: hotspots upwind of province score higher
    bearing = np.degrees(np.arctan2(df["longitude"] - cy, df["latitude"] - cx)) % 360
    angle_diff = np.abs(((bearing - wind_deg + 180) % 360) - 180)
    wind_factor = (1 + np.cos(np.radians(angle_diff))) / 2  # 0=downwind → 1=upwind

    df["priority_score"] = (df["frp"].clip(0) * (0.5 + wind_factor)) / (df["distance_km"] + 10)

    fig = px.scatter_mapbox(
        df,
        lat="latitude", lon="longitude",
        color="priority_score",
        size=df["frp"].clip(1, 400).values,
        color_continuous_scale="YlOrRd",
        size_max=18,
        zoom=6,
        center={"lat": cx, "lon": cy},
        mapbox_style="carto-positron",
        hover_data={
            "latitude": False, "longitude": False,
            "priority_score": ":.3f", "frp": ":.1f", "distance_km": ":.0f",
            "country": True
        },
        labels={"priority_score": "คะแนนความสำคัญ", "frp": "FRP (MW)",
                "distance_km": "ระยะ (กม.)", "country": "ประเทศ"},
        title=f"🗺️ แผนที่จุดความร้อน & ลำดับความสำคัญ — {province}",
    )

    # Yellow rings around Top-N priority hotspots
    top = df.nlargest(top_n, "priority_score")
    fig.add_trace(go.Scattermapbox(
        lat=top["latitude"], lon=top["longitude"],
        mode="markers",
        marker=dict(size=22, color="rgba(255,160,0,0.3)"),
        name=f"🎯 Top {top_n} เป้าหมายดับไฟ",
        hoverinfo="skip",
    ))

    # Province centroid marker
    fig.add_trace(go.Scattermapbox(
        lat=[cx], lon=[cy],
        mode="markers+text",
        marker=dict(size=14, color="#0f62fe"),
        text=[f"📍 {province}"],
        textposition="bottom right",
        textfont=dict(color="#1e293b", size=13, family="Prompt, sans-serif"),
        name=province,
    ))

    fig.update_layout(
        height=540,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1e293b", family="Prompt, sans-serif"),
        legend=dict(orientation="h", y=-0.06, font=dict(family="Prompt, sans-serif")),
        coloraxis_colorbar=dict(
            title=dict(
                text="Priority",
                font=dict(family="Prompt, sans-serif")
            ),
            thickness=12
        ),
    )
    return fig


# ─── Section 4: SHAP Explainability ──────────────────────────────────────────

def _compute_shap(model, X_row: pd.DataFrame):
    """Compute SHAP values for a single row. Returns (shap_values, base_val) or (None, None)."""
    try:
        import shap
    except ImportError:
        return None, None
    if X_row is None or X_row.empty:
        return None, None
    X_single = X_row.iloc[[-1]] if len(X_row) > 1 else X_row
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_single)
    base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    sv = np.asarray(shap_values).reshape(-1)
    return sv, base_val


def _select_precomputed_shap_rows(
    precomputed_shap: pd.DataFrame | None,
    province: str | None,
    target_datetime: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, str]:
    """Filter precomputed SHAP DataFrame for a province and single target_datetime."""
    if (
        precomputed_shap is None
        or precomputed_shap.empty
        or province is None
        or "Province" not in precomputed_shap.columns
    ):
        return pd.DataFrame(), ""

    prov_shap = precomputed_shap[precomputed_shap["Province"] == province].copy()
    if prov_shap.empty:
        return pd.DataFrame(), ""

    explained_dt_str = ""
    if "target_datetime" in prov_shap.columns and prov_shap["target_datetime"].notna().any():
        prov_shap["_target_dt"] = pd.to_datetime(prov_shap["target_datetime"], errors="coerce")
        valid_dt = prov_shap["_target_dt"].dropna()
        if not valid_dt.empty:
            chosen_dt = None
            if target_datetime is not None:
                parsed_target = pd.to_datetime(target_datetime, errors="coerce")
                if pd.notna(parsed_target) and (prov_shap["_target_dt"] == parsed_target).any():
                    chosen_dt = parsed_target
            if chosen_dt is None:
                chosen_dt = valid_dt.max()
            prov_shap = prov_shap[prov_shap["_target_dt"] == chosen_dt].copy()
            explained_dt_str = f"{pd.Timestamp(chosen_dt).strftime('%d %b %Y %H:%M')} ICT"

    return prov_shap, explained_dt_str


def plot_shap_waterfall(
    model,
    X_latest: pd.DataFrame,
    feature_names: list,
    precomputed_shap: pd.DataFrame = None,
    province: str = None,
    target_datetime: str | pd.Timestamp | None = None,
) -> go.Figure | None:
    """
    SHAP waterfall bar chart for the explained forecast row.
    Red bars = features pushing PM2.5 higher.
    Green bars = features pushing PM2.5 lower.
    """
    sv = None
    base_val = 0.0
    final_pred = 0.0
    feat_df = pd.DataFrame()
    explained_dt_str = ""

    # 1. Try to use precomputed data
    prov_shap, explained_dt_str = _select_precomputed_shap_rows(
        precomputed_shap, province, target_datetime=target_datetime
    )
    if not prov_shap.empty:
        base_vals = (
            pd.to_numeric(prov_shap["base_value"], errors="coerce").dropna()
            if "base_value" in prov_shap.columns
            else pd.Series(dtype=float)
        )
        pred_vals = (
            pd.to_numeric(prov_shap["predicted_pm25"], errors="coerce").dropna()
            if "predicted_pm25" in prov_shap.columns
            else pd.Series(dtype=float)
        )
        feat_df = prov_shap.rename(
            columns={"feature_name": "feature", "shap_value": "shap", "feature_value": "value"}
        ).copy()
        feat_df["shap"] = pd.to_numeric(feat_df["shap"], errors="coerce").fillna(0.0)
        feat_df["value"] = pd.to_numeric(feat_df["value"], errors="coerce").fillna(0.0)
        base_val = float(base_vals.iloc[0]) if not base_vals.empty else 0.0
        final_pred = float(pred_vals.iloc[0]) if not pred_vals.empty else (base_val + float(feat_df["shap"].sum()))
        feat_df = feat_df.assign(abs_shap=lambda d: d["shap"].abs()).nlargest(15, "abs_shap")
        sv = feat_df["shap"].values

    # 2. Fallback to live computation
    if sv is None:
        if X_latest is None or X_latest.empty:
            return None
        sv, base_val = _compute_shap(model, X_latest.iloc[[-1]])
        if sv is None:
            return None

        final_pred = base_val + float(sv.sum())
        feat_df = (
            pd.DataFrame({
                "feature": feature_names,
                "shap": sv,
                "value": X_latest.iloc[-1].values,
            })
            .assign(abs_shap=lambda d: d["shap"].abs())
            .nlargest(15, "abs_shap")
        )
        if target_datetime is not None:
            parsed_target = pd.to_datetime(target_datetime, errors="coerce")
            if pd.notna(parsed_target):
                explained_dt_str = f"{pd.Timestamp(parsed_target).strftime('%d %b %Y %H:%M')} ICT"

    colors = ["#ef5350" if v > 0 else "#66bb6a" for v in feat_df["shap"]]
    labels = [
        FEATURE_DISPLAY_NAMES.get(r["feature"], r["feature"])
        + f" ({r['value']:.1f})"
        for _, r in feat_df.iterrows()
    ]

    fig = go.Figure(go.Bar(
        x=feat_df["shap"], y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.2f}" for v in feat_df["shap"]],
        textposition="outside",
        hovertemplate="%{y}<br>SHAP: %{x:+.2f} µg/m³<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#94a3b8", line_width=1.5)

    subtitle = f"Base = {base_val:.1f} | แดง = เพิ่มฝุ่น | เขียว = ลดฝุ่น"
    if explained_dt_str:
        subtitle = f"เวลาพยากรณ์: {explained_dt_str} | {subtitle}"

    fig.update_layout(
        title=dict(
            text=(
                f"SHAP Waterfall — โมเดลพยากรณ์ <b>{final_pred:.1f} µg/m³</b>"
                f"<br><sup>{subtitle}</sup>"
            ),
            font=dict(size=14, family="Prompt, sans-serif", color="#1e293b"),
        ),
        xaxis=dict(
            title=dict(
                text="SHAP Value (µg/m³)",
                font=dict(family="Prompt, sans-serif", color="#64748b", size=12)
            ),
            tickfont=dict(family="Inter, sans-serif", color="#64748b")
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(family="Prompt, sans-serif", color="#1e293b", size=11)
        ),
        height=480,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1e293b"),
        margin=dict(l=240, r=60),
    )
    return fig


def plot_feature_importance(model, feature_names: list) -> go.Figure:
    """Global feature importance bar chart (XGBoost Gain)."""
    imp = (
        pd.DataFrame({"feature": feature_names,
                      "importance": model.feature_importances_})
        .assign(display=lambda d: d["feature"].map(
            lambda x: FEATURE_DISPLAY_NAMES.get(x, x)))
        .sort_values("importance", ascending=True)
        .tail(20)
    )
    fig = px.bar(
        imp, x="importance", y="display", orientation="h",
        color="importance", color_continuous_scale=["#93c5fd", "#0f62fe"],
        labels={"importance": "Importance (Gain)", "display": "Feature"},
        title="📊 Global Feature Importance — Top 20 (XGBoost Gain)",
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1e293b", family="Prompt, sans-serif"), height=520,
        title=dict(
            font=dict(size=14, color="#1e293b", family="Prompt, sans-serif")
        ),
        xaxis=dict(tickfont=dict(family="Inter, sans-serif", color="#64748b")),
        yaxis=dict(tickfont=dict(family="Prompt, sans-serif", color="#1e293b", size=11)),
        showlegend=False, coloraxis_showscale=False,
    )
    return fig


def get_shap_summary_html(
    model,
    X_latest: pd.DataFrame,
    feature_names: list,
    pm25_pred: float,
    precomputed_shap: pd.DataFrame = None,
    province: str = None,
    target_datetime: str | pd.Timestamp | None = None,
) -> str:
    """
    Return an HTML sentence explaining the top driving factors.
    e.g. "โมเดลคาดว่าฝุ่นจะสูง 82.3 µg/m³ เพราะ: จุดความร้อน 42%, ค่าฝุ่นเมื่อวาน 31%"
    """
    feat_df = None
    display_pred = pm25_pred

    # 1. Try precomputed
    prov_shap, _ = _select_precomputed_shap_rows(
        precomputed_shap, province, target_datetime=target_datetime
    )
    if not prov_shap.empty:
        feat_df = prov_shap.rename(columns={"feature_name": "feature", "shap_value": "shap"}).copy()
        feat_df["shap"] = pd.to_numeric(feat_df["shap"], errors="coerce").fillna(0.0)
        if display_pred is None and "predicted_pm25" in prov_shap.columns:
            valid_pred = pd.to_numeric(prov_shap["predicted_pm25"], errors="coerce").dropna()
            if not valid_pred.empty:
                display_pred = float(valid_pred.iloc[0])

    # 2. Fallback live
    if feat_df is None:
        if X_latest is None or X_latest.empty:
            return ""
        sv, base_val = _compute_shap(model, X_latest.iloc[[-1]])
        if sv is None:
            return ""
        feat_df = pd.DataFrame({"feature": feature_names, "shap": sv})
        if display_pred is None:
            display_pred = base_val + float(sv.sum())

    if display_pred is None:
        display_pred = 0.0

    total_abs = np.abs(feat_df["shap"]).sum() + 1e-9

    # Top positive contributors (things making PM2.5 go UP)
    pos = feat_df[feat_df["shap"] > 0].nlargest(3, "shap")
    parts = []
    for _, row in pos.iterrows():
        pct = abs(row["shap"]) / total_abs * 100
        name = FEATURE_DISPLAY_NAMES.get(row["feature"], row["feature"])
        parts.append(f"<b>{name}</b> {pct:.0f}%")

    if parts:
        return (
            f"💬 โมเดลคาดว่าฝุ่นจะ <b style='color:#ff7043'>{display_pred:.1f} µg/m³</b> "
            f"เพราะ: " + " &nbsp;·&nbsp; ".join(parts)
        )

    neg = feat_df[feat_df["shap"] < 0].nsmallest(3, "shap")
    neg_parts = []
    for _, row in neg.iterrows():
        pct = abs(row["shap"]) / total_abs * 100
        name = FEATURE_DISPLAY_NAMES.get(row["feature"], row["feature"])
        neg_parts.append(f"<b>{name}</b> {pct:.0f}%")

    if not neg_parts:
        return ""
    return (
        f"💬 โมเดลคาดว่าฝุ่นจะอยู่ที่ <b style='color:#10b981'>{display_pred:.1f} µg/m³</b> "
        f"โดยปัจจัยลดฝุ่นหลักคือ: " + " &nbsp;·&nbsp; ".join(neg_parts)
    )


def render_province_overview(all_data: pd.DataFrame, now: pd.Timestamp):
    """
    Render 8-province ranking cards based on max predicted PM2.5 in next 24h.
    """
    # 1. Prepare data
    pred_rows = (
        all_data[all_data["is_predicted"] == True]
        if "is_predicted" in all_data.columns
        else all_data
    )
    forecast_24h = pred_rows[
        (pred_rows["Datetime"] > now)
        & (pred_rows["Datetime"] <= now + pd.Timedelta(hours=24))
    ]
    if forecast_24h.empty and not pred_rows.empty:
        forecast_24h = (
            pred_rows.sort_values("Datetime")
            .groupby("Province", as_index=False)
            .head(24)
        )

    actual_rows = all_data[all_data["PM25"].notna()]
    if "is_predicted" in actual_rows.columns:
        actual_rows = actual_rows[actual_rows["is_predicted"] == False]
    current_vals = (
        actual_rows.sort_values("Datetime")
        .groupby("Province")["PM25"]
        .last()
        .to_dict()
    )

    ranking = (
        forecast_24h.groupby("Province")["predicted"]
        .max()
        .reset_index()
        .sort_values("predicted", ascending=False)
    )

    # 2. Render Grid
    st.subheader("📊 สรุปสถานการณ์ 8 จังหวัดภาคเหนือ (พยากรณ์ 24h)")

    if ranking.empty:
        st.info("ยังไม่มีข้อมูลพยากรณ์สำหรับแสดงสรุป 8 จังหวัด")
        return

    cols = st.columns(4)
    for i, (_, row) in enumerate(ranking.iterrows()):
        prov = row["Province"]
        pred_max = float(row["predicted"]) if pd.notna(row["predicted"]) else 0.0
        curr_val = float(current_vals.get(prov, 0.0) or 0.0)
        info = pm25_level_info(pred_max)

        with cols[i % 4]:
            st.markdown(
                clean_html(f"""
                <div class="premium-card" style="border-top: 4px solid {info['color']}; text-align: center; margin-bottom: 12px; min-height: 200px; padding: 20px 16px; backdrop-filter: blur(10px); background: rgba(255,255,255,0.85);">
                  <h4 style="margin: 0 0 4px; color: #1e293b; font-size: 16px; font-weight: 750; font-family: 'Prompt', sans-serif;">📍 {prov}</h4>
                  <div style="font-size: 30px; margin: 8px 0; line-height: 1;">{info["emoji"]}</div>
                  <div style="font-size: 12px; color: #64748b; margin-bottom: 6px; font-family: 'Prompt', sans-serif;">
                    ปัจจุบัน: <b style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: #334155;">{curr_val:.1f}</b> µg/m³
                  </div>
                  <div style="font-size: 13px; color: #475569; font-weight: 600; margin-bottom: 8px; font-family: 'Prompt', sans-serif;">
                    พยากรณ์สูงสุด: <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; color: {info['color']}; font-size: 15px;">{pred_max:.1f}</span>
                  </div>
                  <div style="font-size: 10px; color: {info['color']}; font-weight: 800; background: {info['color']}12; padding: 3px 10px; border-radius: 9999px; display: inline-block; font-family: 'Prompt', sans-serif; border: 1px solid {info['color']}20;">
                    {info["label"]}
                  </div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            # Select province button styled cleanly under the card
            if st.button(
                f"เลือก {prov}",
                key=f"btn_{prov}",
                use_container_width=True,
                help=f"ดูรายละเอียดจังหวัด {prov}"
            ):
                st.session_state["selected_province"] = prov
                st.rerun()