"""Daily PM2.5 alert dispatcher supporting Telegram Bot API and LINE Messaging API."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.aqi import HOURLY_AQI_DISCLAIMER_TH, classify_pm25
    from app.config import (
        NOTIFY_THRESHOLD_DANGER,
        NOTIFY_THRESHOLD_HIGH,
        NOTIFY_THRESHOLD_MODERATE,
        TIMEZONE,
    )
except ImportError:  # pragma: no cover
    from aqi import HOURLY_AQI_DISCLAIMER_TH, classify_pm25
    from config import (
        NOTIFY_THRESHOLD_DANGER,
        NOTIFY_THRESHOLD_HIGH,
        NOTIFY_THRESHOLD_MODERATE,
        TIMEZONE,
    )

load_dotenv()

DEFAULT_DATA_PATH = REPO_ROOT / "data" / "processed" / "dashboard_data.csv"
DEFAULT_NOTIFY_STATE_PATH = REPO_ROOT / "predictions" / ".notify_state.json"
DEFAULT_FIRMS_STATUS_PATH = REPO_ROOT / "data" / "processed" / "firms_status.json"
FIRMS_DEGRADED_NOTE_TH = (
    "⚠️ หมายเหตุระบบ: ข้อมูลจุดความร้อนดาวเทียม FIRMS ขัดข้องชั่วคราว (ใช้ค่าสำรองในการพยากรณ์)"
)
HTTP_TIMEOUT = 15
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
DEFAULT_RETRY_ATTEMPTS = 3
DEFAULT_RETRY_BACKOFF = 0.5
MAX_ERROR_TEXT_LEN = 300


def _sanitize_error_text(text: str, secret: str, max_len: int = MAX_ERROR_TEXT_LEN) -> str:
    safe = str(text)
    if secret:
        safe = safe.replace(secret, "***")
    if len(safe) > max_len:
        return safe[:max_len] + "...(truncated)"
    return safe


def _parse_retry_after(raw_val: str | None) -> float | None:
    if raw_val is None:
        return None
    try:
        secs = float(str(raw_val).strip())
        if math.isfinite(secs) and secs >= 0.0:
            return min(secs, 30.0)
    except (TypeError, ValueError):
        return None
    return None


def _load_notify_state(path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (json.JSONDecodeError, OSError, ValueError):
        return {}


def _save_notify_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            json.dump(state, tmp, indent=2, ensure_ascii=False)
            tmp.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def send_telegram(
    message: str,
    bot_token: str,
    chat_id: str,
    *,
    retries: int = DEFAULT_RETRY_ATTEMPTS,
    backoff: float = DEFAULT_RETRY_BACKOFF,
) -> bool:
    """Send notification message via Telegram Bot API with retry and token redaction."""
    token = (bot_token or "").strip()
    target_chat = (chat_id or "").strip()
    if not token or not target_chat:
        print("  Error: Telegram bot_token or chat_id is missing.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": target_chat, "text": message}
    max_attempts = max(int(retries), 1)

    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.post(url, json=payload, timeout=HTTP_TIMEOUT)
            if response.status_code == 200:
                print("  Success: Telegram notification sent.")
                return True
            safe_body = _sanitize_error_text(getattr(response, "text", ""), token)
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
                headers = getattr(response, "headers", None)
                retry_after = _parse_retry_after(
                    headers.get("Retry-After") if headers is not None and hasattr(headers, "get") else None
                )
                wait = retry_after if retry_after is not None else backoff * (2 ** (attempt - 1))
                print(
                    f"  WARN: Telegram API HTTP {response.status_code} "
                    f"(attempt {attempt}/{max_attempts}), retrying in {wait:.1f}s..."
                )
                time.sleep(wait)
                continue
            print(f"  Error: Telegram API failed ({response.status_code}): {safe_body}")
            return False
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            safe_err = _sanitize_error_text(str(exc), token)
            if attempt < max_attempts:
                wait = backoff * (2 ** (attempt - 1))
                print(
                    f"  WARN: Telegram transient error (attempt {attempt}/{max_attempts}): "
                    f"{safe_err}; retrying in {wait:.1f}s..."
                )
                time.sleep(wait)
                continue
            print(f"  Error: Failed to send Telegram notification: {safe_err}")
            return False
        except requests.RequestException as exc:
            safe_err = _sanitize_error_text(str(exc), token)
            print(f"  Error: Failed to send Telegram notification: {safe_err}")
            return False
        except Exception as exc:
            safe_err = _sanitize_error_text(str(exc), token)
            print(f"  Error: Unexpected error sending Telegram notification: {safe_err}")
            return False
    return False


def send_line_messaging(
    message: str,
    channel_token: str,
    to_id: str | None = None,
    *,
    retries: int = DEFAULT_RETRY_ATTEMPTS,
    backoff: float = DEFAULT_RETRY_BACKOFF,
) -> bool:
    """Send notification message via LINE Messaging API (push if to_id else broadcast) with retry."""
    token = (channel_token or "").strip()
    if not token:
        print("  Error: LINE channel_token is missing.")
        return False

    target_id = to_id.strip() if isinstance(to_id, str) else ""
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    payload: dict[str, Any]
    if target_id:
        url = "https://api.line.me/v2/bot/message/push"
        payload = {
            "to": target_id,
            "messages": [{"type": "text", "text": message}],
        }
        mode = "push"
    else:
        url = "https://api.line.me/v2/bot/message/broadcast"
        payload = {
            "messages": [{"type": "text", "text": message}],
        }
        mode = "broadcast"

    max_attempts = max(int(retries), 1)
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=HTTP_TIMEOUT
            )
            if response.status_code == 200:
                print(f"  Success: LINE Messaging ({mode}) sent.")
                return True
            safe_body = _sanitize_error_text(getattr(response, "text", ""), token)
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
                resp_headers = getattr(response, "headers", None)
                retry_after = _parse_retry_after(
                    resp_headers.get("Retry-After") if resp_headers is not None and hasattr(resp_headers, "get") else None
                )
                wait = retry_after if retry_after is not None else backoff * (2 ** (attempt - 1))
                print(
                    f"  WARN: LINE Messaging ({mode}) HTTP {response.status_code} "
                    f"(attempt {attempt}/{max_attempts}), retrying in {wait:.1f}s..."
                )
                time.sleep(wait)
                continue
            print(
                f"  Error: LINE Messaging ({mode}) failed "
                f"({response.status_code}): {safe_body}"
            )
            return False
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            safe_err = _sanitize_error_text(str(exc), token)
            if attempt < max_attempts:
                wait = backoff * (2 ** (attempt - 1))
                print(
                    f"  WARN: LINE Messaging ({mode}) transient error "
                    f"(attempt {attempt}/{max_attempts}): {safe_err}; retrying in {wait:.1f}s..."
                )
                time.sleep(wait)
                continue
            print(f"  Error: Failed to send LINE Messaging ({mode}): {safe_err}")
            return False
        except requests.RequestException as exc:
            safe_err = _sanitize_error_text(str(exc), token)
            print(f"  Error: Failed to send LINE Messaging ({mode}): {safe_err}")
            return False
        except Exception as exc:
            safe_err = _sanitize_error_text(str(exc), token)
            print(f"  Error: Unexpected error sending LINE Messaging ({mode}): {safe_err}")
            return False
    return False


def _format_calm_level(val: float) -> tuple[str, str]:
    """Return official Thai PCD 2023 emoji and level label for a PM2.5 value."""
    info = classify_pm25(val)
    return info["emoji"], info["level_th"]


def _format_pcd_aqi_summary(val: float) -> tuple[str, str]:
    """Return (emoji, '<level_th> | Thai AQI <N>') for summary lines."""
    info = classify_pm25(val)
    aqi_txt = str(info["thai_aqi"]) if info["thai_aqi"] is not None else "-"
    return info["emoji"], f"{info['level_th']} | Thai AQI {aqi_txt}"


def _load_firms_warning_note(firms_status_path: Path | None) -> str | None:
    """Return a Thai operational note only when firms_status.json explicitly reports status='error'."""
    if firms_status_path is None or not firms_status_path.exists():
        return None
    try:
        payload = json.loads(firms_status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    if isinstance(payload, dict) and payload.get("status") == "error":
        return FIRMS_DEGRADED_NOTE_TH
    return None


def _append_message_footer(
    lines: list[str],
    resolved_url: str,
    extra_notes: list[str] | None = None,
) -> str:
    """Append optional operational notes, hourly-equivalent Thai AQI disclaimer, and dashboard link."""
    notes = [n.strip() for n in (extra_notes or []) if n and n.strip()]
    if notes:
        lines.append("")
        lines.extend(notes)
    lines.append("")
    lines.append(HOURLY_AQI_DISCLAIMER_TH)
    if resolved_url:
        lines.append("")
        lines.append(f"ดูรายละเอียด:\n{resolved_url}")
    return "\n".join(lines)


def _resolve_threshold(
    threshold: float | None,
    default: float = float(NOTIFY_THRESHOLD_HIGH),
) -> float:
    """Resolve alert threshold from explicit arg, NOTIFY_THRESHOLD env, or default."""
    if threshold is not None:
        return float(threshold)
    env_val = os.environ.get("NOTIFY_THRESHOLD", "").strip()
    if env_val:
        try:
            return float(env_val)
        except ValueError:
            print(f"  WARN: Invalid NOTIFY_THRESHOLD={env_val!r}; using {default:g}.")
    return float(default)


def classify_risk_tier(
    p50_max: float,
    ci90_upper_max: float,
    *,
    orange_threshold: float = float(NOTIFY_THRESHOLD_MODERATE),
    red_threshold: float = float(NOTIFY_THRESHOLD_DANGER),
) -> tuple[str, int]:
    """Classify 24h probabilistic forecast peak into two-tier Watch/Confirmed risk levels."""
    orange_t = float(orange_threshold)
    eff_red = max(float(red_threshold), orange_t)
    p50 = float(p50_max)
    u90 = float(ci90_upper_max)

    if p50 >= eff_red:
        return "CONFIRMED_RED", 4
    if u90 >= eff_red:
        return "WATCH_RED", 3
    if orange_t < eff_red:
        if p50 >= orange_t:
            return "CONFIRMED_ORANGE", 2
        if u90 >= orange_t:
            return "WATCH_ORANGE", 1
    return "NORMAL", 0


def format_prob_display(prob: float | None) -> str:
    """Format display-only exceedance probability P(PM2.5 > T) with >=95% / <=5% clipping."""
    if prob is None:
        return ""
    try:
        val = float(prob)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(val):
        return ""
    if val >= 0.95:
        return ">95%"
    if val <= 0.05:
        return "<5%"
    return f"{val * 100:.0f}%"


def _resolve_daily_summary(daily_summary: bool | None) -> bool:
    """Resolve daily summary toggle from explicit arg or NOTIFY_DAILY_SUMMARY env."""
    if daily_summary is not None:
        return bool(daily_summary)
    return os.environ.get("NOTIFY_DAILY_SUMMARY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _build_probabilistic_alert_message(
    fore_24h: pd.DataFrame,
    today_str: str,
    resolved_url: str,
    include_summary: bool,
    threshold: float | None,
    extra_notes: list[str] | None = None,
) -> str | None:
    """Build v3 conformal Watch/Confirmed risk message with display-only exceedance prob."""
    prob_df = fore_24h.copy()
    prob_df["pm25_p50"] = pd.to_numeric(prob_df["pm25_p50"], errors="coerce")
    prob_df["ci90_upper"] = pd.to_numeric(prob_df["ci90_upper"], errors="coerce")
    for p_col in ("prob_gt_37_5", "prob_gt_75_0"):
        if p_col in prob_df.columns:
            prob_df[p_col] = pd.to_numeric(prob_df[p_col], errors="coerce")

    prob_valid = prob_df.dropna(subset=["pm25_p50", "ci90_upper"])
    if prob_valid.empty:
        print("  Info: No valid probabilistic forecast values found for next 24h.")
        return None

    agg_spec: dict[str, tuple[str, str]] = {
        "p50_max": ("pm25_p50", "max"),
        "ci90_upper_max": ("ci90_upper", "max"),
    }
    if "prob_gt_37_5" in prob_valid.columns:
        agg_spec["prob_37_5"] = ("prob_gt_37_5", "max")
    if "prob_gt_75_0" in prob_valid.columns:
        agg_spec["prob_75_0"] = ("prob_gt_75_0", "max")

    ranking = prob_valid.groupby("Province", as_index=False).agg(**agg_spec)
    orange_thresh = _resolve_threshold(threshold, default=float(NOTIFY_THRESHOLD_MODERATE))
    red_thresh = float(NOTIFY_THRESHOLD_DANGER)
    eff_red = max(red_thresh, orange_thresh)

    tiers = [
        classify_risk_tier(
            r.p50_max,
            r.ci90_upper_max,
            orange_threshold=orange_thresh,
            red_threshold=red_thresh,
        )
        for r in ranking.itertuples(index=False)
    ]
    ranking["tier"] = [t[0] for t in tiers]
    ranking["priority_rank"] = [t[1] for t in tiers]
    ranking = ranking.sort_values(
        ["priority_rank", "p50_max", "ci90_upper_max"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    alerts = ranking[ranking["priority_rank"] >= 1]
    if alerts.empty:
        if not include_summary:
            print("  Info: No provinces exceed the notification threshold.")
            return None

        thresh_label = f"{orange_thresh:g}"
        lines = [
            f"🌤️ สรุปพยากรณ์ PM2.5 ภาคเหนือ [{today_str}]",
            "",
            f"✅ ทุกจังหวัดอยู่ในเกณฑ์ปกติ (ไม่เกิน {thresh_label} µg/m³ ใน 24h ข้างหน้า)",
            "",
            "ค่าสูงสุด 24h รายจังหวัด:",
        ]
        for _, row in ranking.iterrows():
            province = row["Province"]
            p50_val = float(row["p50_max"])
            u90_val = float(row["ci90_upper_max"])
            emoji, pcd_summary = _format_pcd_aqi_summary(p50_val)
            lines.append(
                f"{emoji} {province}: P50 {p50_val:.1f} | 90% สูงสุด {u90_val:.1f} µg/m³ ({pcd_summary})"
            )
        return _append_message_footer(lines, resolved_url, extra_notes=extra_notes)

    tier_prefixes = {
        "CONFIRMED_RED": "🔴 [Confirmed]",
        "WATCH_RED": "⚠️🔴 [Watch]",
        "CONFIRMED_ORANGE": "🟠 [Confirmed]",
        "WATCH_ORANGE": "⚠️🟠 [Watch]",
    }
    lines = [
        f"🚨 แจ้งเตือน PM2.5 ภาคเหนือ [{today_str}]",
        "",
        "จังหวัดที่น่าเป็นห่วง (24h ข้างหน้า):",
    ]
    for _, row in alerts.iterrows():
        province = row["Province"]
        p50_val = float(row["p50_max"])
        u90_val = float(row["ci90_upper_max"])
        tier = str(row["tier"])
        prefix = tier_prefixes[tier]

        p50_info = classify_pm25(p50_val)
        u90_info = classify_pm25(u90_val)
        p50_aqi = p50_info["thai_aqi"]
        u90_aqi = u90_info["thai_aqi"]

        if tier.startswith("WATCH_"):
            if p50_aqi is not None and u90_aqi is not None and p50_aqi != u90_aqi:
                aqi_range = f"Thai AQI {p50_aqi}–{u90_aqi}"
            else:
                aqi_range = f"Thai AQI {u90_aqi if u90_aqi is not None else '-'}"
            pcd_note = f" | ขอบบน: {u90_info['level_th']} ({aqi_range})"
        else:
            aqi_txt = str(p50_aqi) if p50_aqi is not None else "-"
            pcd_note = f" | {p50_info['level_th']} (Thai AQI {aqi_txt})"

        prob_note = ""
        if tier in ("CONFIRMED_RED", "WATCH_RED") and math.isclose(eff_red, 75.0):
            p75_txt = format_prob_display(row.get("prob_75_0"))
            if p75_txt:
                prob_note = f" (โอกาส >75: {p75_txt})"
        elif tier in ("CONFIRMED_ORANGE", "WATCH_ORANGE") and math.isclose(orange_thresh, 37.5):
            p37_txt = format_prob_display(row.get("prob_37_5"))
            if p37_txt:
                prob_note = f" (โอกาส >37.5: {p37_txt})"

        lines.append(
            f"{prefix} {province}: P50 {p50_val:.1f} | 90% สูงสุด {u90_val:.1f} µg/m³{pcd_note}{prob_note}"
        )

    return _append_message_footer(lines, resolved_url, extra_notes=extra_notes)


def _evaluate_alert_message(
    data_path: Path = DEFAULT_DATA_PATH,
    dashboard_url: str | None = None,
    now_th: pd.Timestamp | None = None,
    daily_summary: bool | None = None,
    threshold: float | None = None,
    firms_status_path: Path | None = None,
) -> tuple[str | None, str]:
    """Evaluate 24h alert message and return (message, status_code)."""
    data_p = Path(data_path)
    if not data_p.exists():
        print(f"  Error: {data_p.name} not found ({data_p}).")
        return None, "missing_file"

    try:
        df = pd.read_csv(data_p, parse_dates=["Datetime"])
    except Exception as exc:
        print(f"  Error: Failed to parse {data_p.name} ({exc}).")
        return None, "corrupt_file"

    base_required = {"Datetime", "Province", "is_predicted"}
    has_pred_col = "predicted" in df.columns
    has_prob_cols = {"pm25_p50", "ci90_upper"}.issubset(df.columns)
    if df.empty or not base_required.issubset(df.columns) or not (has_pred_col or has_prob_cols):
        print("  Error: dashboard_data.csv is empty or missing required columns.")
        return None, "corrupt_file"

    if getattr(df["Datetime"].dt, "tz", None) is not None:
        df["Datetime"] = (
            df["Datetime"].dt.tz_convert(TIMEZONE).dt.tz_localize(None)
        )

    if not pd.api.types.is_bool_dtype(df["is_predicted"]):
        df["is_predicted"] = (
            df["is_predicted"].astype(str).str.strip().str.lower().eq("true")
        )

    if now_th is None:
        now_th = pd.Timestamp.now(tz="Asia/Bangkok").tz_localize(None)
    elif now_th.tzinfo is not None:
        now_th = now_th.tz_convert("Asia/Bangkok").tz_localize(None)

    horizon_end = now_th + pd.Timedelta(hours=24)
    fore_24h = df[
        (df["is_predicted"] == True)
        & (df["Datetime"] > now_th)
        & (df["Datetime"] <= horizon_end)
    ]

    if fore_24h.empty:
        print("  WARN: No forecast data found for next 24h (data may be stale).")
        return None, "stale_or_empty_window"

    today_str = now_th.strftime("%d %b %Y")
    resolved_url = (
        os.environ.get("DASHBOARD_URL", "").strip()
        if dashboard_url is None
        else dashboard_url.strip()
    )
    include_summary = _resolve_daily_summary(daily_summary)
    resolved_firms_path = (
        Path(firms_status_path)
        if firms_status_path is not None
        else (
            DEFAULT_FIRMS_STATUS_PATH
            if data_p.resolve() == DEFAULT_DATA_PATH.resolve()
            else data_p.parent / "firms_status.json"
        )
    )
    firms_note = _load_firms_warning_note(resolved_firms_path)
    extra_notes = [firms_note] if firms_note else None

    has_prob = False
    if {"pm25_p50", "ci90_upper"}.issubset(fore_24h.columns):
        p50_num = pd.to_numeric(fore_24h["pm25_p50"], errors="coerce")
        u90_num = pd.to_numeric(fore_24h["ci90_upper"], errors="coerce")
        has_prob = bool((p50_num.notna() & u90_num.notna()).any())

    if has_prob:
        msg = _build_probabilistic_alert_message(
            fore_24h=fore_24h,
            today_str=today_str,
            resolved_url=resolved_url,
            include_summary=include_summary,
            threshold=threshold,
            extra_notes=extra_notes,
        )
        return msg, ("ok" if msg is not None else "no_alert")

    if not has_pred_col:
        print("  WARN: No valid predicted values found for next 24h.")
        return None, "stale_or_empty_window"

    ranking = (
        fore_24h.dropna(subset=["predicted"])
        .groupby("Province")["predicted"]
        .max()
        .reset_index()
        .sort_values("predicted", ascending=False)
    )
    if ranking.empty:
        print("  WARN: No valid predicted values found for next 24h.")
        return None, "stale_or_empty_window"

    effective_threshold = _resolve_threshold(threshold)
    alerts = ranking[ranking["predicted"] > effective_threshold]

    if alerts.empty:
        if not include_summary:
            print("  Info: No provinces exceed the notification threshold.")
            return None, "no_alert"

        thresh_label = f"{effective_threshold:g}"
        lines = [
            f"🌤️ สรุปพยากรณ์ PM2.5 ภาคเหนือ [{today_str}]",
            "",
            f"✅ ทุกจังหวัดอยู่ในเกณฑ์ปกติ (ไม่เกิน {thresh_label} µg/m³ ใน 24h ข้างหน้า)",
            "",
            "ค่าสูงสุด 24h รายจังหวัด:",
        ]
        for _, row in ranking.iterrows():
            province = row["Province"]
            val = float(row["predicted"])
            emoji, pcd_summary = _format_pcd_aqi_summary(val)
            lines.append(f"{emoji} {province}: {val:.1f} µg/m³ ({pcd_summary})")
        return _append_message_footer(lines, resolved_url, extra_notes=extra_notes), "ok"

    lines = [
        f"🚨 แจ้งเตือน PM2.5 ภาคเหนือ [{today_str}]",
        "",
        "จังหวัดที่น่าเป็นห่วง (24h ข้างหน้า):",
    ]

    for _, row in alerts.iterrows():
        province = row["Province"]
        val = float(row["predicted"])
        emoji, pcd_summary = _format_pcd_aqi_summary(val)
        lines.append(f"{emoji} {province}: {val:.1f} µg/m³ ({pcd_summary})")

    return _append_message_footer(lines, resolved_url, extra_notes=extra_notes), "ok"


def build_alert_message(
    data_path: Path = DEFAULT_DATA_PATH,
    dashboard_url: str | None = None,
    now_th: pd.Timestamp | None = None,
    daily_summary: bool | None = None,
    threshold: float | None = None,
    firms_status_path: Path | None = None,
) -> str | None:
    """Build PM2.5 alert (or daily summary) message for the next 24h."""
    msg, _ = _evaluate_alert_message(
        data_path=data_path,
        dashboard_url=dashboard_url,
        now_th=now_th,
        daily_summary=daily_summary,
        threshold=threshold,
        firms_status_path=firms_status_path,
    )
    return msg


def run_notify(
    data_path: Path | None = None,
    dry_run: bool = False,
    daily_summary: bool | None = None,
    threshold: float | None = None,
    now_th: pd.Timestamp | None = None,
    *,
    strict_freshness: bool = False,
    force: bool = False,
    dedup: bool = True,
    state_path: Path | None = None,
    firms_status_path: Path | None = None,
) -> bool:
    """Evaluate 24h forecast alerts and dispatch to all configured channels."""
    telegram_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    line_token = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    line_to_id = os.environ.get("LINE_TO_ID", "").strip() or None
    DASHBOARD_URL = os.environ.get("DASHBOARD_URL", "").strip()

    if bool(telegram_token) ^ bool(telegram_chat_id):
        print(
            "  WARN: Incomplete Telegram config — both TELEGRAM_BOT_TOKEN "
            "and TELEGRAM_CHAT_ID are required. Skipping Telegram."
        )

    telegram_configured = bool(telegram_token and telegram_chat_id)
    line_configured = bool(line_token)

    if not dry_run and not strict_freshness and not telegram_configured and not line_configured:
        print(
            "  Info: No notification channels configured "
            "(TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID or LINE_CHANNEL_ACCESS_TOKEN). "
            "Skipping notification."
        )
        return True

    target_path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    msg, status = _evaluate_alert_message(
        data_path=target_path,
        dashboard_url=DASHBOARD_URL,
        now_th=now_th,
        daily_summary=daily_summary,
        threshold=threshold,
        firms_status_path=firms_status_path,
    )
    if status in {"missing_file", "corrupt_file"}:
        return False
    if status == "stale_or_empty_window":
        return not strict_freshness
    if msg is None:
        return True

    if dry_run:
        print("  [Dry Run] Generated notification message:\n")
        print(msg)
        return True

    if not telegram_configured and not line_configured:
        print(
            "  Info: No notification channels configured "
            "(TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID or LINE_CHANNEL_ACCESS_TOKEN). "
            "Skipping notification."
        )
        return True

    now_ref = (
        pd.Timestamp.now(tz=TIMEZONE).tz_localize(None)
        if now_th is None
        else (
            now_th.tz_convert(TIMEZONE).tz_localize(None)
            if now_th.tzinfo is not None
            else pd.Timestamp(now_th)
        )
    )
    today_ict = now_ref.strftime("%Y-%m-%d")
    msg_hash = hashlib.sha256(msg.encode("utf-8")).hexdigest()
    resolved_state_path = (
        Path(state_path)
        if state_path is not None
        else (
            DEFAULT_NOTIFY_STATE_PATH
            if data_path is None
            else target_path.parent / ".notify_state.json"
        )
    )

    if dedup and not force:
        prev_state = _load_notify_state(resolved_state_path)
        if (
            prev_state.get("last_notified_date_ict") == today_ict
            and prev_state.get("last_message_hash") == msg_hash
        ):
            print(
                f"  Info: Duplicate notification for {today_ict} already dispatched; "
                "skipping (pass --force to resend)."
            )
            return True

    results: list[bool] = []
    if telegram_configured:
        results.append(send_telegram(msg, telegram_token, telegram_chat_id))
    if line_configured:
        results.append(send_line_messaging(msg, line_token, line_to_id))

    all_ok = all(results)
    if all_ok and dedup:
        _save_notify_state(
            resolved_state_path,
            {
                "last_notified_date_ict": today_ict,
                "last_message_hash": msg_hash,
                "last_sent_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
    return all_ok


def format_failure_alert_message(
    *,
    workflow_name: str = "Daily PM2.5 Data Fetch",
    failed_step: str = "unknown",
    run_url: str | None = None,
    now_th: pd.Timestamp | None = None,
) -> str:
    """Format a concise Thai admin failure alert for GitHub Actions pipeline errors."""
    now_ref = (
        pd.Timestamp.now(tz=TIMEZONE).tz_localize(None)
        if now_th is None
        else (
            now_th.tz_convert(TIMEZONE).tz_localize(None)
            if now_th.tzinfo is not None
            else pd.Timestamp(now_th)
        )
    )
    ts_str = now_ref.strftime("%Y-%m-%d %H:%M ICT")
    step_clean = (failed_step or "unknown").strip() or "unknown"
    wf_clean = (workflow_name or "Daily PM2.5 Data Fetch").strip() or "Daily PM2.5 Data Fetch"
    lines = [
        f"❌ แจ้งเตือนระบบขัดข้อง: {wf_clean} [{ts_str}]",
        "",
        f"• ขั้นตอนที่ล้มเหลว: {step_clean}",
        "• ผลกระทบ: ข้อมูลพยากรณ์และสถานะ ACI รอบนี้ยังไม่ได้รับการอัปเดต",
    ]
    if run_url and str(run_url).strip():
        lines.append(f"• ตรวจสอบ Log: {str(run_url).strip()}")
    return "\n".join(lines)


def run_failure_alert(
    *,
    workflow_name: str = "Daily PM2.5 Data Fetch",
    failed_step: str = "unknown",
    run_url: str | None = None,
    dry_run: bool = False,
    channel: str = "telegram",
    now_th: pd.Timestamp | None = None,
) -> bool:
    """Send an operational failure alert (Telegram-only by default, bypasses CSV & dedup)."""
    msg = format_failure_alert_message(
        workflow_name=workflow_name,
        failed_step=failed_step,
        run_url=run_url,
        now_th=now_th,
    )
    if dry_run:
        print("\n[DRY RUN] Failure alert message:\n" + "-" * 40)
        print(msg)
        print("-" * 40)
        return True

    telegram_token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    telegram_chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    telegram_configured = bool(telegram_token and telegram_chat_id)

    line_token = (os.getenv("LINE_CHANNEL_ACCESS_TOKEN") or "").strip()
    line_to_id = (os.getenv("LINE_TO_ID") or "").strip() or None
    line_configured = channel == "all" and bool(line_token)

    if not telegram_configured and not line_configured:
        print(
            "  Info: No failure-alert credentials configured for "
            f"channel='{channel}'; skipping."
        )
        return False

    results: list[bool] = []
    if telegram_configured:
        results.append(send_telegram(msg, telegram_token, telegram_chat_id))
    if line_configured:
        results.append(send_line_messaging(msg, line_token, line_to_id))
    return all(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Send PM2.5 24h early-warning notifications."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and print the alert message without sending HTTP requests.",
    )
    parser.add_argument(
        "--daily-summary",
        action="store_true",
        help="Always send a daily regional PM2.5 summary even when no province exceeds threshold.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional path to dashboard_data.csv (defaults to data/processed/dashboard_data.csv).",
    )
    parser.add_argument(
        "--state-path",
        type=Path,
        default=None,
        help="Optional path to notification deduplication state JSON.",
    )
    parser.add_argument(
        "--firms-status-path",
        type=Path,
        default=None,
        help="Optional path to FIRMS status JSON (defaults to data/processed/firms_status.json).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force sending notification even if an identical message was already sent today.",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable daily duplicate notification suppression.",
    )
    parser.add_argument(
        "--strict-freshness",
        action="store_true",
        help="Exit non-zero if no forecast rows exist in the next 24h window.",
    )
    parser.add_argument(
        "--failure-alert",
        action="store_true",
        help="Send an operational workflow failure alert (bypasses CSV loading and daily dedup).",
    )
    parser.add_argument(
        "--failed-step",
        type=str,
        default="unknown",
        help="Failed workflow step label included in --failure-alert messages.",
    )
    parser.add_argument(
        "--workflow-name",
        type=str,
        default="Daily PM2.5 Data Fetch",
        help="Workflow name included in --failure-alert messages.",
    )
    parser.add_argument(
        "--run-url",
        type=str,
        default=None,
        help="Direct GitHub Actions run URL included in --failure-alert messages.",
    )
    parser.add_argument(
        "--channel",
        choices=("telegram", "all"),
        default="telegram",
        help="Target channel for --failure-alert (defaults to admin-only 'telegram').",
    )
    args = parser.parse_args()

    if args.failure_alert:
        print("\nSending operational failure alert...")
        ok = run_failure_alert(
            workflow_name=args.workflow_name,
            failed_step=args.failed_step,
            run_url=args.run_url,
            dry_run=args.dry_run,
            channel=args.channel,
        )
        print("Done.")
        sys.exit(0 if ok else 1)

    print("\nChecking for provinces needing notification...")
    ok = run_notify(
        data_path=args.data_path,
        dry_run=args.dry_run,
        daily_summary=True if args.daily_summary else None,
        strict_freshness=args.strict_freshness,
        force=args.force,
        dedup=not args.no_dedup,
        state_path=args.state_path,
        firms_status_path=args.firms_status_path,
    )
    print("Done.")
    sys.exit(0 if ok else 1)

