"""Daily PM2.5 alert dispatcher supporting Telegram Bot API and LINE Messaging API."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from app.config import NOTIFY_THRESHOLD_DANGER, NOTIFY_THRESHOLD_HIGH, TIMEZONE
except ImportError:  # pragma: no cover
    from config import NOTIFY_THRESHOLD_DANGER, NOTIFY_THRESHOLD_HIGH, TIMEZONE

load_dotenv()

DEFAULT_DATA_PATH = REPO_ROOT / "data" / "processed" / "dashboard_data.csv"
HTTP_TIMEOUT = 15


def send_telegram(message: str, bot_token: str, chat_id: str) -> bool:
    """Send notification message via Telegram Bot API."""
    token = (bot_token or "").strip()
    target_chat = (chat_id or "").strip()
    if not token or not target_chat:
        print("  Error: Telegram bot_token or chat_id is missing.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": target_chat, "text": message}

    try:
        response = requests.post(url, json=payload, timeout=HTTP_TIMEOUT)
        if response.status_code == 200:
            print("  Success: Telegram notification sent.")
            return True
        print(
            f"  Error: Telegram API failed ({response.status_code}): {response.text}"
        )
        return False
    except requests.RequestException as exc:
        safe_err = str(exc).replace(token, "***")
        print(f"  Error: Failed to send Telegram notification: {safe_err}")
        return False
    except Exception as exc:
        safe_err = str(exc).replace(token, "***")
        print(f"  Error: Unexpected error sending Telegram notification: {safe_err}")
        return False


def send_line_messaging(
    message: str,
    channel_token: str,
    to_id: str | None = None,
) -> bool:
    """Send notification message via LINE Messaging API (push if to_id else broadcast)."""
    token = (channel_token or "").strip()
    if not token:
        print("  Error: LINE channel_token is missing.")
        return False

    target_id = to_id.strip() if isinstance(to_id, str) else ""
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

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

    try:
        response = requests.post(
            url, headers=headers, json=payload, timeout=HTTP_TIMEOUT
        )
        if response.status_code == 200:
            print(f"  Success: LINE Messaging ({mode}) sent.")
            return True
        print(
            f"  Error: LINE Messaging ({mode}) failed "
            f"({response.status_code}): {response.text}"
        )
        return False
    except requests.RequestException as exc:
        print(f"  Error: Failed to send LINE Messaging ({mode}): {exc}")
        return False
    except Exception as exc:
        print(f"  Error: Unexpected error sending LINE Messaging ({mode}): {exc}")
        return False


def _format_calm_level(val: float) -> tuple[str, str]:
    """Return Thailand AQI emoji and label for forecast values within normal range."""
    if val <= 25.0:
        return "🟢", "ดีมาก"
    if val <= 37.5:
        return "🟡", "ดี"
    return "🟠", "ปานกลาง"


def _resolve_threshold(threshold: float | None) -> float:
    """Resolve alert threshold from explicit arg, NOTIFY_THRESHOLD env, or default."""
    if threshold is not None:
        return float(threshold)
    env_val = os.environ.get("NOTIFY_THRESHOLD", "").strip()
    if env_val:
        try:
            return float(env_val)
        except ValueError:
            print(f"  WARN: Invalid NOTIFY_THRESHOLD={env_val!r}; using {NOTIFY_THRESHOLD_HIGH}.")
    return float(NOTIFY_THRESHOLD_HIGH)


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


def build_alert_message(
    data_path: Path = DEFAULT_DATA_PATH,
    dashboard_url: str | None = None,
    now_th: pd.Timestamp | None = None,
    daily_summary: bool | None = None,
    threshold: float | None = None,
) -> str | None:
    """Build PM2.5 alert (or daily summary) message for the next 24h."""
    if not data_path.exists():
        print(f"  Error: {data_path.name} not found ({data_path}).")
        return None

    df = pd.read_csv(data_path, parse_dates=["Datetime"])
    required_cols = {"Datetime", "Province", "predicted", "is_predicted"}
    if df.empty or not required_cols.issubset(df.columns):
        print("  Info: dashboard_data.csv is empty or missing required columns.")
        return None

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
        print("  Info: No forecast data found for next 24h.")
        return None

    ranking = (
        fore_24h.dropna(subset=["predicted"])
        .groupby("Province")["predicted"]
        .max()
        .reset_index()
        .sort_values("predicted", ascending=False)
    )
    if ranking.empty:
        print("  Info: No valid predicted values found for next 24h.")
        return None

    effective_threshold = _resolve_threshold(threshold)
    include_summary = _resolve_daily_summary(daily_summary)
    alerts = ranking[ranking["predicted"] > effective_threshold]
    today_str = now_th.strftime("%d %b %Y")
    resolved_url = (
        os.environ.get("DASHBOARD_URL", "").strip()
        if dashboard_url is None
        else dashboard_url.strip()
    )

    if alerts.empty:
        if not include_summary:
            print("  Info: No provinces exceed the notification threshold.")
            return None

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
            emoji, label = _format_calm_level(val)
            lines.append(f"{emoji} {province}: {val:.1f} µg/m³ ({label})")
        if resolved_url:
            lines.append("")
            lines.append(f"ดูรายละเอียด:\n{resolved_url}")
        return "\n".join(lines)

    lines = [
        f"🚨 แจ้งเตือน PM2.5 ภาคเหนือ [{today_str}]",
        "",
        "จังหวัดที่น่าเป็นห่วง (24h ข้างหน้า):",
    ]

    for _, row in alerts.iterrows():
        province = row["Province"]
        val = float(row["predicted"])
        emoji = "🔴" if val > NOTIFY_THRESHOLD_DANGER else "🟠"
        label = (
            "มีผลต่อสุขภาพ"
            if val > NOTIFY_THRESHOLD_DANGER
            else "เริ่มมีผลต่อสุขภาพ"
        )
        lines.append(f"{emoji} {province}: {val:.1f} µg/m³ ({label})")

    if resolved_url:
        lines.append("")
        lines.append(f"ดูรายละเอียด:\n{resolved_url}")

    return "\n".join(lines)


def run_notify(
    data_path: Path | None = None,
    dry_run: bool = False,
    daily_summary: bool | None = None,
    threshold: float | None = None,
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

    if not dry_run and not telegram_configured and not line_configured:
        print(
            "  Info: No notification channels configured "
            "(TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID or LINE_CHANNEL_ACCESS_TOKEN). "
            "Skipping notification."
        )
        return True

    target_path = data_path or DEFAULT_DATA_PATH
    msg = build_alert_message(
        data_path=target_path,
        dashboard_url=DASHBOARD_URL,
        daily_summary=daily_summary,
        threshold=threshold,
    )
    if msg is None:
        return True

    if dry_run:
        print("  [Dry Run] Generated notification message:\n")
        print(msg)
        return True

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
    args = parser.parse_args()

    print("\nChecking for provinces needing notification...")
    ok = run_notify(
        dry_run=args.dry_run,
        daily_summary=True if args.daily_summary else None,
    )
    print("Done.")
    sys.exit(0 if ok else 1)

