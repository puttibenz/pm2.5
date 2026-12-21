"""Plotly visualization builders for PM2.5 forecasts, hotspot maps, and SHAP explainability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

try:
    from app.ui.theme import (
        FEATURE_DISPLAY_NAMES,
        HORIZON_BUCKETS,
        PROVINCE_COORDS,
        TIMEZONE,
        _classify_country_series,
        _haversine_km,
        get_horizon_bucket,
        get_province_display_name,
        get_theme_palette,
    )
except ImportError:  # pragma: no cover
    from ui.theme import (
        FEATURE_DISPLAY_NAMES,
        HORIZON_BUCKETS,
        PROVINCE_COORDS,
        TIMEZONE,
        _classify_country_series,
        _haversine_km,
        get_horizon_bucket,
        get_province_display_name,
        get_theme_palette,
    )


def plot_7day_forecast(
    prov_data: pd.DataFrame,
    province: str,
    now: pd.Timestamp = None,
    dark_mode: bool = False,
    simple_mode: bool = False,
) -> go.Figure:
    """
    7-Day Forecast Chart:
      - Calibrated 50% / 90% linear CQR-ACI fan bands centered on pm25_p50 (with legacy ±15% fallback)
      - Clean annotations and 'Now' indicator (Asia/Bangkok time)
      - Danger threshold zones and grid
      - Theme-aware colors for light & dark mode (plus citizen-friendly Thai copy when simple_mode=True)
    """
    pal = get_theme_palette(dark_mode)
    if now is None:
        now = pd.Timestamp.now(tz=TIMEZONE).tz_localize(None).floor("h")

    d_all = prov_data.sort_values("Datetime").copy()
    if "is_predicted" in d_all.columns:
        if pd.api.types.is_bool_dtype(d_all["is_predicted"]):
            is_pred_mask = d_all["is_predicted"].fillna(False)
        else:
            is_pred_mask = d_all["is_predicted"].astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})
    elif "PM25" in d_all.columns:
        is_pred_mask = pd.to_numeric(d_all["PM25"], errors="coerce").isna()
    else:
        is_pred_mask = pd.Series(True, index=d_all.index)

    # Align plotted window strictly to 7d actual + 7d (168h) forecast matching KPIs/tables
    hist = d_all[~is_pred_mask].tail(7 * 24).copy()
    fore_only = d_all[is_pred_mask].head(7 * 24).copy()
    d = pd.concat([hist, fore_only], ignore_index=True)

    prob_cols = ["pm25_p50", "ci50_lower", "ci50_upper", "ci90_lower", "ci90_upper"]
    has_prob = False
    if not fore_only.empty and set(prob_cols).issubset(fore_only.columns):
        for col in prob_cols:
            fore_only[col] = pd.to_numeric(fore_only[col], errors="coerce")
        valid_prob_mask = fore_only[prob_cols].notna().all(axis=1)
        if valid_prob_mask.any():
            has_prob = True
            fore_only = fore_only[valid_prob_mask].copy()

    fore = fore_only.copy()
    if not hist.empty and not fore.empty:
        if has_prob:
            hist_valid = hist[pd.to_numeric(hist["PM25"], errors="coerce").notna()]
            if not hist_valid.empty:
                anchor = hist_valid.iloc[[-1]].copy()
                anchor_val = float(pd.to_numeric(anchor["PM25"], errors="coerce").iloc[0])
                for col in prob_cols:
                    anchor[col] = anchor_val
                if "predicted" in anchor.columns:
                    anchor["predicted"] = anchor_val
                fore = pd.concat([anchor, fore], ignore_index=True)
        else:
            fore = pd.concat([hist.iloc[[-1]], fore], ignore_index=True)

    # Compute NaN-safe y_max from the plotted 14-day slice d (not full prov_data) so danger zone & ceiling adapt cleanly
    actual_vals = pd.to_numeric(d["PM25"], errors="coerce").dropna() if "PM25" in d.columns else pd.Series(dtype=float)
    actual_max = float(actual_vals.max()) if not actual_vals.empty else 0.0
    if has_prob and not fore_only.empty:
        fore_max = float(fore_only["ci90_upper"].max()) * 1.08
    elif not fore.empty and "predicted" in fore.columns:
        pred_vals = pd.to_numeric(fore["predicted"], errors="coerce").dropna()
        fore_max = float(pred_vals.max()) * 1.1 if not pred_vals.empty else 0.0
    else:
        fore_max = 0.0
    y_max = max(150.0, actual_max * 1.1, fore_max)
    danger_y1 = max(500.0, y_max * 1.1)

    fig = go.Figure()

    # 1. Subtle Background Zones for Danger Levels
    fig.add_hrect(y0=37.5, y1=75, fillcolor=pal["zone_warn"], line_width=0, layer="below")
    fig.add_hrect(y0=75, y1=danger_y1, fillcolor=pal["zone_danger"], line_width=0, layer="below")

    actual_trace_name = "ค่าฝุ่นที่ผ่านมา" if simple_mode else "อดีต (Actual)"

    if has_prob and not fore.empty:
        # 2. 90% Outer Fan Band (CQR-ACI) — linear segments prevent spline overshoot
        fig.add_trace(go.Scatter(
            x=pd.concat([fore["Datetime"], fore["Datetime"].iloc[::-1]]),
            y=pd.concat([fore["ci90_upper"], fore["ci90_lower"].iloc[::-1]]),
            fill="toself",
            fillcolor=pal["fan90_fill"],
            line=dict(color="rgba(255,255,255,0)", shape="linear"),
            hoverinfo="skip",
            showlegend=True,
            name="เผื่อกรณีฝุ่นพุ่งสูง" if simple_mode else "ช่วงความเชื่อมั่น 90% (CQR-ACI)",
        ))

        # 3. 50% Inner Fan Band
        fig.add_trace(go.Scatter(
            x=pd.concat([fore["Datetime"], fore["Datetime"].iloc[::-1]]),
            y=pd.concat([fore["ci50_upper"], fore["ci50_lower"].iloc[::-1]]),
            fill="toself",
            fillcolor=pal["fan50_fill"],
            line=dict(color="rgba(255,255,255,0)", shape="linear"),
            hoverinfo="skip",
            showlegend=True,
            name="ช่วงที่มีโอกาสเกิดมาก" if simple_mode else "ช่วงความเชื่อมั่น 50%",
        ))

        # 4. Historical Actual (Linear segments prevent negative spline overshoot)
        fig.add_trace(go.Scatter(
            x=hist["Datetime"], y=hist["PM25"],
            name=actual_trace_name,
            line=dict(color=pal["actual_line"], width=3, shape="linear"),
            mode="lines",
            hovertemplate=(
                "<b>%{x|%d %b %H:%M}</b><br>ค่าฝุ่นที่วัดได้: %{y:.1f} µg/m³<extra></extra>"
                if simple_mode
                else "<b>%{x|%d %b %H:%M}</b><br>PM2.5 จริง: %{y:.1f} µg/m³<extra></extra>"
            ),
        ))

        # 5. Median Forecast Line (pm25_p50) with unified band hover
        pred_series = (
            pd.to_numeric(fore["predicted"], errors="coerce").fillna(fore["pm25_p50"])
            if "predicted" in fore.columns
            else fore["pm25_p50"]
        )
        customdata = np.column_stack([
            fore["ci50_lower"].to_numpy(dtype=float),
            fore["ci50_upper"].to_numpy(dtype=float),
            fore["ci90_lower"].to_numpy(dtype=float),
            fore["ci90_upper"].to_numpy(dtype=float),
            pred_series.to_numpy(dtype=float),
        ])
        if simple_mode:
            fore_name = "ค่าที่คาดการณ์"
            fore_hover = (
                "<b>%{x|%d %b %H:%M}</b><br>"
                "คาดว่า: <b>%{y:.0f} µg/m³</b><br>"
                "ช่วงที่เป็นไปได้: %{customdata[0]:.0f}–%{customdata[1]:.0f} µg/m³<br>"
                "กรณีสูงสุดที่ต้องระวัง: ถึง %{customdata[3]:.0f} µg/m³"
                "<extra></extra>"
            )
        else:
            fore_name = "พยากรณ์กลาง (Median P50)"
            fore_hover = (
                "<b>%{x|%d %b %H:%M}</b><br>"
                "พยากรณ์กลาง P50: %{y:.1f} µg/m³<br>"
                "ช่วง 50%: %{customdata[0]:.1f}–%{customdata[1]:.1f} µg/m³<br>"
                "ช่วง 90%: %{customdata[2]:.1f}–%{customdata[3]:.1f} µg/m³<br>"
                "พยากรณ์จุด (Point): %{customdata[4]:.1f} µg/m³"
                "<extra></extra>"
            )
        fig.add_trace(go.Scatter(
            x=fore["Datetime"], y=fore["pm25_p50"],
            name=fore_name,
            line=dict(color=pal["p50_line"], width=3.5, shape="linear"),
            mode="lines",
            customdata=customdata,
            hovertemplate=fore_hover,
        ))

        # 6. Peak Annotation strictly on forecast rows (never past anchor)
        peak_idx = fore_only["pm25_p50"].idxmax()
        peak_row = fore_only.loc[peak_idx]
        peak_text = (
            f"คาดว่าสูงสุด ~{float(peak_row['pm25_p50']):.0f} (อาจถึง {float(peak_row['ci90_upper']):.0f})"
            if simple_mode
            else f"สูงสุด P50: {float(peak_row['pm25_p50']):.0f} (90% ถึง {float(peak_row['ci90_upper']):.0f})"
        )
        fig.add_annotation(
            x=peak_row["Datetime"],
            y=float(peak_row["pm25_p50"]),
            text=peak_text,
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor=pal["accent"],
            ax=0,
            ay=-40,
            font=dict(color=pal["accent"], size=12, family="Prompt, sans-serif"),
            bgcolor=pal["accent_soft"],
            bordercolor=pal["accent"],
            borderwidth=1,
            borderpad=4,
            opacity=0.95,
        )
    else:
        # 2. Historical Actual (Linear segments prevent negative spline overshoot)
        fig.add_trace(go.Scatter(
            x=hist["Datetime"], y=hist["PM25"],
            name=actual_trace_name,
            line=dict(color=pal["actual_line"], width=3, shape="linear"),
            mode="lines",
            hovertemplate=(
                "<b>%{x|%d %b %H:%M}</b><br>ค่าฝุ่นที่วัดได้: %{y:.1f} µg/m³<extra></extra>"
                if simple_mode
                else "<b>%{x|%d %b %H:%M}</b><br>PM2.5 จริง: %{y:.1f} µg/m³<extra></extra>"
            )
        ))

        if not fore.empty and "predicted" in fore.columns:
            fore_pred_num = pd.to_numeric(fore["predicted"], errors="coerce")
            # 3. Legacy Confidence Band
            upper = fore_pred_num * 1.15
            lower = np.maximum(0.0, fore_pred_num * 0.85)
            fig.add_trace(go.Scatter(
                x=pd.concat([fore["Datetime"], fore["Datetime"].iloc[::-1]]),
                y=pd.concat([upper, lower.iloc[::-1]]),
                fill="toself",
                fillcolor=pal["band_fill"],
                line=dict(color="rgba(255,255,255,0)", shape="linear"),
                hoverinfo="skip",
                showlegend=True,
                name="ช่วงเผื่อความคลาดเคลื่อน" if simple_mode else "ช่วงความไม่แน่นอน"
            ))

            # 4. Forecast Line
            fig.add_trace(go.Scatter(
                x=fore["Datetime"], y=fore_pred_num,
                name="ค่าที่คาดการณ์" if simple_mode else "พยากรณ์ (Forecast)",
                line=dict(color=pal["forecast_line"], width=3.5, shape="linear"),
                fill="tozeroy",
                fillcolor=pal["fore_fill"],
                mode="lines",
                hovertemplate=(
                    "<b>%{x|%d %b %H:%M}</b><br>คาดว่า: %{y:.0f} µg/m³<br><extra></extra>"
                    if simple_mode
                    else "<b>%{x|%d %b %H:%M}</b><br>พยากรณ์: %{y:.1f} µg/m³<br><extra></extra>"
                )
            ))

            # 5. Highlight Peak Point on forecast slice (guarded against all-NaN)
            fore_only_num = (
                pd.to_numeric(fore_only["predicted"], errors="coerce")
                if not fore_only.empty and "predicted" in fore_only.columns
                else pd.Series(dtype=float)
            )
            if not fore_only_num.dropna().empty:
                peak_idx = fore_only_num.idxmax()
                peak_row = fore_only.loc[peak_idx]
                peak_val = float(fore_only_num.loc[peak_idx])
            elif not fore_pred_num.dropna().empty:
                peak_idx = fore_pred_num.idxmax()
                peak_row = fore.loc[peak_idx]
                peak_val = float(fore_pred_num.loc[peak_idx])
            else:
                peak_row = None
                peak_val = None

            if peak_row is not None and peak_val is not None and np.isfinite(peak_val):
                fig.add_annotation(
                    x=peak_row["Datetime"],
                    y=peak_val,
                    text=(
                        f"คาดว่าสูงสุด ~{peak_val:.0f} µg/m³"
                        if simple_mode
                        else f"สูงสุด {peak_val:.0f} µg/m³"
                    ),
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=2,
                    arrowcolor=pal["accent"],
                    ax=0,
                    ay=-40,
                    font=dict(color=pal["accent"], size=12, family="Prompt, sans-serif"),
                    bgcolor=pal["accent_soft"],
                    bordercolor=pal["accent"],
                    borderwidth=1,
                    borderpad=4,
                    opacity=0.95
                )

    # 6. 'Now' Vertical Line (Clean Slate Gray)
    fig.add_shape(
        type="line",
        x0=now, x1=now, y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color=pal["text_muted"], width=2, dash="dash"),
    )
    fig.add_annotation(
        x=now, y=1,
        xref="x", yref="paper",
        text=" ตอนนี้" if simple_mode else " ปัจจุบัน",
        showarrow=False,
        xanchor="left", yanchor="top",
        font=dict(color=pal["text_muted"], size=11, family="Prompt, sans-serif")
    )

    # 7. Threshold Lines (WCAG AA contrast in Light Mode, bright in Dark Mode)
    warn_color = "#fbbf24" if dark_mode else "#b45309"
    danger_color = "#f87171" if dark_mode else "#b91c1c"
    warn_label = "เริ่มมีผลต่อสุขภาพ (37.5)" if simple_mode else "เริ่มมีผลกระทบ (37.5)"
    danger_label = "มีผลต่อสุขภาพ (75)" if simple_mode else "อันตราย (75)"
    fig.add_hline(y=37.5, line_dash="dot", line_color=warn_color, line_width=1.5)
    fig.add_annotation(x=0.01, y=37.5, xref="paper", yref="y", text=warn_label, showarrow=False, font=dict(color=warn_color, size=10, family="Prompt, sans-serif"), yanchor="bottom")

    fig.add_hline(y=75, line_dash="dot", line_color=danger_color, line_width=1.5)
    fig.add_annotation(x=0.01, y=75, xref="paper", yref="y", text=danger_label, showarrow=False, font=dict(color=danger_color, size=10, family="Prompt, sans-serif"), yanchor="bottom")

    # 8. Clean Layout
    chart_prov = f"จ.{get_province_display_name(province)}" if simple_mode else province

    fig.update_layout(
        title=dict(
            text=f"แนวโน้มฝุ่น PM2.5 ล่วงหน้า 7 วัน — <b>{chart_prov}</b>",
            y=0.97,
            yanchor="top",
            font=dict(size=15 if simple_mode else 16, family="Prompt, 'Plus Jakarta Sans', sans-serif", color=pal["text_primary"])
        ),
        xaxis=dict(
            title="",
            showgrid=True,
            gridcolor=pal["grid_color"],
            gridwidth=1,
            griddash="solid",
            showline=False,
            zeroline=False,
            tickfont=dict(family="'Plus Jakarta Sans', 'Prompt', sans-serif", color=pal["text_muted"], size=11)
        ),
        yaxis=dict(
            title=dict(
                text="ปริมาณฝุ่น PM2.5 (µg/m³)",
                font=dict(family="Prompt, sans-serif", color=pal["text_muted"], size=12)
            ),
            showgrid=True,
            gridcolor=pal["grid_color"],
            gridwidth=1,
            showline=False,
            zeroline=False,
            tickfont=dict(family="'Plus Jakarta Sans', sans-serif", color=pal["text_muted"], size=11),
            range=[0, y_max]
        ),
        height=460,
        margin=dict(l=40, r=20, t=95, b=20),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            bordercolor=pal["border_card"],
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, family="Prompt, sans-serif", color=pal["text_body"])
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"])
    )

    return fig


def plot_hotspot_priority_map(
    firms_df: pd.DataFrame,
    province: str,
    wind_deg: float = 0.0,
    top_n: int = 20,
    dark_mode: bool = False,
    simple_mode: bool = False,
) -> go.Figure:
    """
    Hotspot map with priority score:
        priority = frp × (0.5 + wind_alignment) / (distance_km + 10)

    High priority = intense fire + close to province + upwind position.
    Top-N hotspots are highlighted with yellow rings.
    """
    pal = get_theme_palette(dark_mode)
    coords = PROVINCE_COORDS.get(province) or PROVINCE_COORDS["Chiang Mai"]
    cx, cy = float(coords["lat"]), float(coords["lon"])
    prov_label = f"จ.{get_province_display_name(province)}" if simple_mode else province

    def _build_empty_map() -> go.Figure:
        fig_empty = go.Figure()
        # Use mode="markers" (circle layer) so MapLibre does not fetch missing maki/CARTO glyph assets
        fig_empty.add_trace(go.Scattermap(
            lat=[cx], lon=[cy],
            mode="markers",
            marker=dict(size=22, color="#ffffff", opacity=0.9),
            hoverinfo="skip",
            showlegend=False,
        ))
        fig_empty.add_trace(go.Scattermap(
            lat=[cx], lon=[cy],
            mode="markers",
            marker=dict(size=14, color=pal["accent"]),
            hovertext=[f"📍 {prov_label}"],
            hovertemplate="<b>%{hovertext}</b><extra></extra>",
            name=f"📍 {prov_label}",
        ))
        empty_title = (
            f"🗺️ แผนที่ไฟป่า & จุดความร้อน — {prov_label} (ไม่พบจุดความร้อนในช่วงเวลานี้)"
            if simple_mode
            else f"🗺️ แผนที่จุดความร้อน & ลำดับความสำคัญ — {province} (ไม่พบจุดความร้อน)"
        )
        fig_empty.update_layout(
            title=dict(
                text=empty_title,
                font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
            ),
            map=dict(
                style=pal["mapbox_style"],
                center={"lat": cx, "lon": cy},
                zoom=6,
            ),
            height=540,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
            legend=dict(orientation="h", y=-0.06, font=dict(family="Prompt, sans-serif", color=pal["text_body"])),
        )
        return fig_empty

    if firms_df is None or firms_df.empty:
        return _build_empty_map()

    df = firms_df.copy()
    if not {"latitude", "longitude"}.issubset(df.columns):
        return _build_empty_map()

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"]).copy()
    if df.empty:
        return _build_empty_map()

    if "frp" in df.columns:
        df["frp"] = pd.to_numeric(df["frp"], errors="coerce").fillna(0.0)
    else:
        df["frp"] = 0.0

    # Polygon-based Cross-border Hotspot identification (northern_8_provinces.geojson + Thailand outline)
    df["country"] = _classify_country_series(
        df["latitude"], df["longitude"], simple_mode=simple_mode
    )

    # Haversine distance to province centroid
    df["distance_km"] = _haversine_km(df["latitude"], df["longitude"], cx, cy)

    # Wind alignment with cos(lat) meridian scaling: hotspots upwind of province score higher
    dlon_scaled = (df["longitude"] - cy) * np.cos(np.radians(cx))
    bearing = np.degrees(np.arctan2(dlon_scaled, df["latitude"] - cx)) % 360.0
    angle_diff = np.abs(((bearing - float(wind_deg) + 180.0) % 360.0) - 180.0)
    wind_factor = (1.0 + np.cos(np.radians(angle_diff))) / 2.0  # 0=downwind → 1=upwind

    df["priority_score"] = (df["frp"].clip(lower=0.0) * (0.5 + wind_factor)) / (df["distance_km"] + 10.0)
    marker_sizes = df["frp"].clip(lower=1.0, upper=400.0).to_numpy(dtype=float)

    map_labels = (
        {"priority_score": "ระดับผลกระทบ", "frp": "ความรุนแรงไฟ", "distance_km": "ระยะห่าง (กม.)", "country": "พื้นที่"}
        if simple_mode
        else {"priority_score": "คะแนนความสำคัญ", "frp": "FRP (MW)", "distance_km": "ระยะ (กม.)", "country": "ประเทศ"}
    )
    map_title = (
        f"🗺️ แผนที่ไฟป่า & จุดความร้อนใกล้ {prov_label}"
        if simple_mode
        else f"🗺️ แผนที่จุดความร้อน & ลำดับความสำคัญ — {province}"
    )

    fig = px.scatter_map(
        df,
        lat="latitude", lon="longitude",
        color="priority_score",
        size=marker_sizes,
        color_continuous_scale="YlOrRd",
        size_max=18,
        zoom=6,
        center={"lat": cx, "lon": cy},
        map_style=pal["mapbox_style"],
        hover_data={
            "latitude": False, "longitude": False,
            "priority_score": ":.2f" if simple_mode else ":.3f",
            "frp": ":.1f",
            "distance_km": ":.0f",
            "country": True,
        },
        labels=map_labels,
        title=map_title,
    )

    # Yellow rings around Top-N priority hotspots
    top = df.nlargest(top_n, "priority_score")
    fig.add_trace(go.Scattermap(
        lat=top["latitude"], lon=top["longitude"],
        mode="markers",
        marker=dict(size=22, color=pal["hotspot_ring"]),
        name=(
            f"🎯 จุดเผาที่ต้องเฝ้าระวังใกล้พื้นที่ ({top_n} จุดสำคัญ)"
            if simple_mode
            else f"🎯 Top {top_n} เป้าหมายดับไฟ"
        ),
        hoverinfo="skip",
    ))

    # Province centroid marker (circle layer avoids MapLibre symbol icon/glyph 404s)
    fig.add_trace(go.Scattermap(
        lat=[cx], lon=[cy],
        mode="markers",
        marker=dict(size=22, color="#ffffff", opacity=0.9),
        hoverinfo="skip",
        showlegend=False,
    ))
    fig.add_trace(go.Scattermap(
        lat=[cx], lon=[cy],
        mode="markers",
        marker=dict(size=14, color=pal["accent"]),
        hovertext=[f"📍 {prov_label}"],
        hovertemplate="<b>%{hovertext}</b><extra></extra>",
        name=f"📍 {prov_label}",
    ))

    fig.update_layout(
        height=540,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        title=dict(font=dict(color=pal["text_primary"], family="Prompt, sans-serif")),
        legend=dict(orientation="h", y=-0.06, font=dict(family="Prompt, sans-serif", color=pal["text_body"])),
        coloraxis_colorbar=dict(
            title=dict(
                text="ระดับผลกระทบ" if simple_mode else "Priority",
                font=dict(family="Prompt, sans-serif", color=pal["text_primary"])
            ),
            tickfont=dict(color=pal["text_muted"]),
            thickness=12
        ),
    )
    return fig


def _resolve_shap_target(
    model,
    X_single: pd.DataFrame,
    horizon_h: int | None = None,
) -> tuple[object | None, float, list[str] | None]:
    """Resolve a single XGBRegressor and residual baseline offset from a model or bundle dict."""
    if model is None:
        return None, 0.0, None
    if not isinstance(model, dict):
        return model, 0.0, None

    model_type = str(model.get("model_type", "recursive"))
    models_map = model.get("models") or {}
    if not isinstance(models_map, dict) or not models_map:
        return None, 0.0, None

    target_model = None
    if model_type == "direct_residual" or len(models_map) > 1:
        h_val = horizon_h
        if h_val is None and "horizon_h" in X_single.columns:
            raw_h = pd.to_numeric(X_single["horizon_h"].iloc[-1], errors="coerce")
            if pd.notna(raw_h) and np.isfinite(raw_h):
                h_val = int(round(float(raw_h)))
        if h_val is not None and int(h_val) >= 1:
            buckets = model.get("horizon_buckets") or HORIZON_BUCKETS
            try:
                bucket_name = get_horizon_bucket(int(h_val), buckets)
                target_model = models_map.get(bucket_name)
            except (ValueError, KeyError):
                target_model = None
    if target_model is None:
        target_model = next((m for m in models_map.values() if m is not None), None)
    if target_model is None:
        return None, 0.0, None

    base_offset = 0.0
    if model_type == "direct_residual" and "diurnal_baseline_pm25" in X_single.columns:
        raw_db = pd.to_numeric(X_single["diurnal_baseline_pm25"].iloc[-1], errors="coerce")
        if pd.notna(raw_db) and np.isfinite(raw_db):
            base_offset = float(raw_db)
    elif model_type == "residual_recursive" and "pm25_lag_24h" in X_single.columns:
        raw_lag = pd.to_numeric(X_single["pm25_lag_24h"].iloc[-1], errors="coerce")
        if pd.notna(raw_lag) and np.isfinite(raw_lag):
            base_offset = float(raw_lag)

    feat_order = model.get("feature_list")
    return target_model, base_offset, (list(feat_order) if feat_order else None)


def _compute_shap(model, X_row: pd.DataFrame, horizon_h: int | None = None):
    """Compute SHAP values for a single row from a model or Phase 2 bundle. Returns (shap_values, base_val) or (None, None)."""
    try:
        import shap
    except ImportError:
        return None, None
    if model is None or X_row is None or X_row.empty:
        return None, None

    X_single = X_row.iloc[[-1]].copy() if len(X_row) > 1 else X_row.copy()
    target_model, base_offset, feat_order = _resolve_shap_target(
        model, X_single, horizon_h=horizon_h
    )
    if target_model is None:
        return None, None

    if feat_order and set(feat_order).issubset(X_single.columns):
        X_single = X_single[feat_order]

    expected_n = getattr(target_model, "n_features_in_", None)
    if expected_n is not None and X_single.shape[1] != int(expected_n):
        return None, None

    try:
        explainer = shap.TreeExplainer(target_model)
        shap_values = explainer.shap_values(X_single)
        expected_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        sv = np.asarray(shap_values, dtype=float).reshape(-1)
        base_val = float(base_offset + expected_val)
    except Exception:
        return None, None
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
    precomputed_shap: pd.DataFrame | None = None,
    province: str | None = None,
    target_datetime: str | pd.Timestamp | None = None,
    dark_mode: bool = False,
    horizon_h: int | None = None,
) -> go.Figure | None:
    """
    SHAP waterfall bar chart for the explained forecast row.
    Red bars = features pushing PM2.5 higher.
    Green bars = features pushing PM2.5 lower.
    """
    pal = get_theme_palette(dark_mode)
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

    # 2. Fallback to live computation (supports single XGBRegressor or bundle dict)
    if sv is None:
        if model is None or X_latest is None or X_latest.empty:
            return None
        X_single = X_latest.iloc[[-1]]
        sv, base_val = _compute_shap(model, X_single, horizon_h=horizon_h)
        if sv is None:
            return None

        bundle_feats = model.get("feature_list") if isinstance(model, dict) else None
        if bundle_feats and len(bundle_feats) == len(sv):
            use_cols = list(bundle_feats)
        elif feature_names and len(feature_names) == len(sv):
            use_cols = list(feature_names)
        elif len(X_single.columns) == len(sv):
            use_cols = list(X_single.columns)
        else:
            return None

        vals_row = (
            X_single[use_cols].iloc[0].to_numpy(dtype=float)
            if set(use_cols).issubset(X_single.columns)
            else X_single.iloc[0].to_numpy(dtype=float)[: len(sv)]
        )
        final_pred = max(0.0, base_val + float(sv.sum()))
        feat_df = (
            pd.DataFrame({
                "feature": use_cols,
                "shap": sv,
                "value": vals_row,
            })
            .assign(abs_shap=lambda d: d["shap"].abs())
            .nlargest(15, "abs_shap")
        )
        if target_datetime is not None:
            parsed_target = pd.to_datetime(target_datetime, errors="coerce")
            if pd.notna(parsed_target):
                explained_dt_str = f"{pd.Timestamp(parsed_target).strftime('%d %b %Y %H:%M')} ICT"

    colors = [pal["shap_pos"] if v > 0 else pal["shap_neg"] for v in feat_df["shap"]]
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
        cliponaxis=False,
        textfont=dict(color=pal["text_secondary"]),
        hovertemplate="%{y}<br>SHAP: %{x:+.2f} µg/m³<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=pal["zero_line"], line_width=1.5)

    subtitle = f"Base = {base_val:.1f} | แดง = เพิ่มฝุ่น | เขียว = ลดฝุ่น"
    if explained_dt_str:
        subtitle = f"เวลาพยากรณ์: {explained_dt_str} | {subtitle}"

    shap_vals = pd.to_numeric(feat_df["shap"], errors="coerce").fillna(0.0)
    min_shap = float(shap_vals.min()) if len(shap_vals) else 0.0
    max_shap = float(shap_vals.max()) if len(shap_vals) else 0.0
    max_abs = max(abs(min_shap), abs(max_shap), 0.5)
    pad_right = max(max_abs * 0.25, 0.7) if max_shap > 0 else max_abs * 0.05
    x_max = max(0.0, max_shap) + pad_right
    if min_shap < 0:
        right_extent = x_max - min_shap
        pad_left = max(0.45 * right_extent, max_abs * 0.35, 1.2)
        x_min = min_shap - pad_left
    else:
        x_min = 0.0
    x_range = [x_min, x_max]

    fig.update_layout(
        title=dict(
            text=(
                f"SHAP Waterfall — โมเดลพยากรณ์ <b>{final_pred:.1f} µg/m³</b>"
                f"<br><sup>{subtitle}</sup>"
            ),
            font=dict(size=14, family="Prompt, sans-serif", color=pal["text_primary"]),
        ),
        xaxis=dict(
            title=dict(
                text="SHAP Value (µg/m³)",
                font=dict(family="Prompt, sans-serif", color=pal["text_muted"], size=12)
            ),
            range=x_range,
            gridcolor=pal["grid_color"],
            tickfont=dict(family="Inter, sans-serif", color=pal["text_muted"])
        ),
        yaxis=dict(
            autorange="reversed",
            automargin=True,
            tickfont=dict(family="Prompt, sans-serif", color=pal["text_primary"], size=11)
        ),
        height=480,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"]),
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            bordercolor=pal["border_card"],
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        ),
        margin=dict(l=170, r=45),
    )
    return fig


def _extract_model_gain(model_obj, feature_names: list[str]) -> np.ndarray | None:
    """Extract normalized Gain importance vector aligned to ``feature_names`` for one XGBRegressor."""
    n_feats = len(feature_names)
    if model_obj is None or n_feats == 0:
        return None

    try:
        booster = model_obj.get_booster()
        scores = booster.get_score(importance_type="gain")
        if scores:
            vec = np.zeros(n_feats, dtype=float)
            for idx, feat_name in enumerate(feature_names):
                if feat_name in scores:
                    vec[idx] = float(scores[feat_name])
                elif f"f{idx}" in scores:
                    vec[idx] = float(scores[f"f{idx}"])
            total = float(vec.sum())
            if total > 0.0:
                return vec / total
    except Exception:
        pass

    if hasattr(model_obj, "feature_importances_"):
        fi = np.asarray(model_obj.feature_importances_, dtype=float).reshape(-1)
        if len(fi) == n_feats:
            fi = np.nan_to_num(fi, nan=0.0)
            total = float(fi.sum())
            return (fi / total) if total > 0.0 else fi
    return None


def plot_feature_importance(
    model_or_bundle,
    feature_names: list,
    dark_mode: bool = False,
) -> go.Figure:
    """Global feature importance bar chart (XGBoost normalized Gain across single or multi-bucket models)."""
    pal = get_theme_palette(dark_mode)

    feats = list(feature_names) if feature_names else []
    if not feats and isinstance(model_or_bundle, dict):
        feats = list(model_or_bundle.get("feature_list") or [])

    is_multi = False
    if isinstance(model_or_bundle, dict):
        models_map = model_or_bundle.get("models") or {}
        active_models = [m for m in models_map.values() if m is not None]
        is_multi = len(active_models) > 1
        bucket_vecs = [
            vec
            for vec in (_extract_model_gain(m, feats) for m in active_models)
            if vec is not None
        ]
        if bucket_vecs:
            imp_vals = np.mean(bucket_vecs, axis=0)
            total = float(imp_vals.sum())
            if total > 0.0:
                imp_vals = imp_vals / total
        else:
            imp_vals = np.zeros(len(feats), dtype=float)
    else:
        vec = _extract_model_gain(model_or_bundle, feats)
        imp_vals = vec if vec is not None else np.zeros(len(feats), dtype=float)

    imp = (
        pd.DataFrame({"feature": feats, "importance": imp_vals})
        .assign(display=lambda d: d["feature"].map(
            lambda x: FEATURE_DISPLAY_NAMES.get(x, x)))
        .sort_values("importance", ascending=True)
        .tail(20)
    )
    chart_title = (
        "📊 Global Feature Importance — Top 20<br><sup>XGBoost Multi-Horizon (Mean Gain)</sup>"
        if is_multi
        else "📊 Global Feature Importance — Top 20<br><sup>XGBoost (Gain)</sup>"
    )
    fig = px.bar(
        imp, x="importance", y="display", orientation="h",
        color="importance", color_continuous_scale=pal["gain_scale"],
        labels={"importance": "Importance (Gain)", "display": "Feature"},
        title=chart_title,
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text_primary"], family="Prompt, sans-serif"), height=520,
        title=dict(
            font=dict(size=14, color=pal["text_primary"], family="Prompt, sans-serif")
        ),
        xaxis=dict(
            gridcolor=pal["grid_color"],
            tickfont=dict(family="Inter, sans-serif", color=pal["text_muted"]),
            title_font=dict(color=pal["text_muted"]),
        ),
        yaxis=dict(
            tickfont=dict(family="Prompt, sans-serif", color=pal["text_primary"], size=11),
            title_font=dict(color=pal["text_muted"]),
        ),
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            bordercolor=pal["border_card"],
            font=dict(color=pal["text_primary"], family="Prompt, sans-serif"),
        ),
        showlegend=False, coloraxis_showscale=False,
    )
    return fig
