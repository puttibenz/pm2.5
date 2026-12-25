"""Offline unit tests for app/notify.py."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import notify  # noqa: E402
from app.notify import (  # noqa: E402
    build_alert_message,
    classify_risk_tier,
    format_prob_display,
    run_notify,
    send_line_messaging,
    send_telegram,
)


def _write_dashboard_csv(path: Path, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    base_cols = ["Datetime", "Province", "PM25", "predicted", "is_predicted"]
    extra_cols = [c for c in df.columns if c not in base_cols]
    df.to_csv(path, columns=base_cols + extra_cols, index=False)


def test_bangkok_window_excludes_actuals_and_uses_bangkok_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DASHBOARD_URL", raising=False)
    data_path = tmp_path / "dashboard_data.csv"

    # 2026-03-14 20:00 UTC == 2026-03-15 03:00 Asia/Bangkok
    now_utc = pd.Timestamp("2026-03-14T20:00:00+00:00")

    _write_dashboard_csv(
        data_path,
        [
            # Actual row inside 24h window MUST be excluded (is_predicted == False)
            {
                "Datetime": "2026-03-15 06:00:00",
                "Province": "Chiang Mai",
                "PM25": 180.0,
                "predicted": 180.0,
                "is_predicted": False,
            },
            # Forecast at exact now_th (<= now_th) MUST be excluded
            {
                "Datetime": "2026-03-15 03:00:00",
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 150.0,
                "is_predicted": True,
            },
            # Forecast at +25h (> 24h) MUST be excluded
            {
                "Datetime": "2026-03-16 04:00:00",
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 160.0,
                "is_predicted": True,
            },
            # Forecast exactly at threshold 50.0 (not > 50) MUST be excluded
            {
                "Datetime": "2026-03-15 12:00:00",
                "Province": "Nan",
                "PM25": float("nan"),
                "predicted": 50.0,
                "is_predicted": True,
            },
            # Valid moderate-high alert (>50, <=75)
            {
                "Datetime": "2026-03-15 15:00:00",
                "Province": "Chiang Rai",
                "PM25": float("nan"),
                "predicted": 62.5,
                "is_predicted": True,
            },
            # Valid danger alert (>75) exactly at +24h boundary
            {
                "Datetime": "2026-03-16 03:00:00",
                "Province": "Lampang",
                "PM25": float("nan"),
                "predicted": 88.3,
                "is_predicted": True,
            },
        ],
    )

    msg = build_alert_message(data_path=data_path, now_th=now_utc)
    assert msg is not None
    # Uses Asia/Bangkok date (15 Mar 2026), not UTC date (14 Mar 2026)
    assert "[15 Mar 2026]" in msg
    assert "[14 Mar 2026]" not in msg

    assert "Chiang Mai" not in msg
    assert "Nan" not in msg
    assert "🔴 Lampang: 88.3 µg/m³ (มีผลกระทบต่อสุขภาพ | Thai AQI 218)" in msg
    assert "🟠 Chiang Rai: 62.5 µg/m³ (เริ่มมีผลกระทบต่อสุขภาพ | Thai AQI 167)" in msg
    assert "เทียบเท่ารายชั่วโมง" in msg
    # Sorted descending by predicted value
    assert msg.index("Lampang") < msg.index("Chiang Rai")
    # No placeholder URL when DASHBOARD_URL is unset
    assert "pm25-warning.streamlit.app" not in msg
    assert "ดูรายละเอียด" not in msg


def test_threshold_returns_none_and_dashboard_url_conditional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_path = tmp_path / "dashboard_data.csv"
    now_th = pd.Timestamp("2026-03-15 07:00:00")

    # All below threshold -> None
    _write_dashboard_csv(
        data_path,
        [
            {
                "Datetime": "2026-03-15 14:00:00",
                "Province": "Phrae",
                "PM25": float("nan"),
                "predicted": 48.0,
                "is_predicted": True,
            }
        ],
    )
    assert build_alert_message(data_path=data_path, now_th=now_th) is None

    # Above threshold with DASHBOARD_URL set
    _write_dashboard_csv(
        data_path,
        [
            {
                "Datetime": "2026-03-15 14:00:00",
                "Province": "Phrae",
                "PM25": float("nan"),
                "predicted": 78.2,
                "is_predicted": True,
            }
        ],
    )
    msg_with_url = build_alert_message(
        data_path=data_path,
        dashboard_url="https://pm25-north.example.com",
        now_th=now_th,
    )
    assert msg_with_url is not None
    assert "ดูรายละเอียด:\nhttps://pm25-north.example.com" in msg_with_url

    # Placeholder URL must not exist in notify.py source either
    notify_source = (REPO_ROOT / "app" / "notify.py").read_text(encoding="utf-8")
    assert "pm25-warning.streamlit.app" not in notify_source
    assert "notify-api.line.me" not in notify_source


def test_send_telegram_success_error_and_redaction(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple] = []

    def fake_post_ok(url: str, json: dict, timeout: int):
        calls.append((url, json, timeout))
        resp = MagicMock()
        resp.status_code = 200
        return resp

    monkeypatch.setattr(notify.requests, "post", fake_post_ok)
    assert send_telegram("PM2.5 alert", "bot_secret_tok", "-10012345") is True
    assert len(calls) == 1
    assert calls[0][0] == "https://api.telegram.org/botbot_secret_tok/sendMessage"
    assert calls[0][1] == {"chat_id": "-10012345", "text": "PM2.5 alert"}
    assert calls[0][2] == notify.HTTP_TIMEOUT

    def fake_post_err(url: str, json: dict, timeout: int):
        resp = MagicMock()
        resp.status_code = 401
        resp.text = "Unauthorized"
        return resp

    monkeypatch.setattr(notify.requests, "post", fake_post_err)
    assert send_telegram("PM2.5 alert", "bot_secret_tok", "-10012345") is False

    def fake_post_exc(url: str, json: dict, timeout: int):
        raise requests.RequestException("Failed connecting to botbot_secret_tok")

    monkeypatch.setattr(notify.requests, "post", fake_post_exc)
    assert send_telegram("PM2.5 alert", "bot_secret_tok", "-10012345") is False
    out = capsys.readouterr().out
    assert "bot_secret_tok" not in out
    assert "***" in out

    # Missing credentials should skip without calling requests.post
    called = False

    def should_not_call(*args, **kwargs):
        nonlocal called
        called = True
        return MagicMock(status_code=200)

    monkeypatch.setattr(notify.requests, "post", should_not_call)
    assert send_telegram("msg", "", "123") is False
    assert send_telegram("msg", "tok", "") is False
    assert called is False


def test_send_line_messaging_push_and_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[dict] = []

    def fake_post(url: str, headers: dict, json: dict, timeout: int):
        recorded.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        resp = MagicMock()
        resp.status_code = 200
        return resp

    monkeypatch.setattr(notify.requests, "post", fake_post)

    # Push mode when to_id is provided
    assert send_line_messaging("Haze alert", "line_tok_1", to_id="U123456") is True
    assert recorded[-1]["url"] == "https://api.line.me/v2/bot/message/push"
    assert recorded[-1]["headers"]["Authorization"] == "Bearer line_tok_1"
    assert recorded[-1]["json"] == {
        "to": "U123456",
        "messages": [{"type": "text", "text": "Haze alert"}],
    }

    # Broadcast mode when to_id is empty or None
    assert send_line_messaging("Haze alert", "line_tok_1", to_id="") is True
    assert recorded[-1]["url"] == "https://api.line.me/v2/bot/message/broadcast"
    assert recorded[-1]["json"] == {
        "messages": [{"type": "text", "text": "Haze alert"}],
    }
    assert send_line_messaging("Haze alert", "line_tok_1", to_id=None) is True
    assert recorded[-1]["url"] == "https://api.line.me/v2/bot/message/broadcast"

    # Error handling
    def fake_post_500(*args, **kwargs):
        resp = MagicMock()
        resp.status_code = 500
        resp.text = "Server Error"
        return resp

    monkeypatch.setattr(notify.requests, "post", fake_post_500)
    assert send_line_messaging("Haze alert", "line_tok_1", to_id="U123456") is False
    assert send_line_messaging("Haze alert", "line_tok_1", to_id=None) is False
    assert send_line_messaging("Haze alert", "") is False


def test_run_notify_graceful_skip_and_multichannel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_path = tmp_path / "dashboard_data.csv"
    now_bkk = pd.Timestamp.now(tz="Asia/Bangkok").tz_localize(None)
    _write_dashboard_csv(
        data_path,
        [
            {
                "Datetime": (now_bkk + pd.Timedelta(hours=2)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 95.0,
                "is_predicted": True,
            }
        ],
    )

    for var in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "LINE_CHANNEL_ACCESS_TOKEN",
        "LINE_TO_ID",
        "DASHBOARD_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    posted: list[str] = []

    def fake_post(url: str, **kwargs):
        posted.append(url)
        resp = MagicMock()
        resp.status_code = 200
        return resp

    monkeypatch.setattr(notify.requests, "post", fake_post)

    # No credentials -> graceful skip (True, zero HTTP calls)
    assert run_notify(data_path=data_path) is True
    assert posted == []

    # Partial Telegram config -> graceful skip
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "only_token")
    assert run_notify(data_path=data_path) is True
    assert posted == []

    # Dry-run -> builds message without HTTP requests
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "chat_1")
    assert run_notify(data_path=data_path, dry_run=True) is True
    assert posted == []

    # Configured Telegram + LINE Push + DASHBOARD_URL -> sends to both
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "line_tok")
    monkeypatch.setenv("LINE_TO_ID", "U_TARGET")
    monkeypatch.setenv("DASHBOARD_URL", "https://dash.example.org")
    assert run_notify(data_path=data_path, dry_run=False) is True
    assert posted == [
        "https://api.telegram.org/botonly_token/sendMessage",
        "https://api.line.me/v2/bot/message/push",
    ]


def test_daily_summary_mode_and_threshold_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_path = tmp_path / "dashboard_data.csv"
    now_th = pd.Timestamp("2026-12-09 06:30:00")

    _write_dashboard_csv(
        data_path,
        [
            {
                "Datetime": "2026-12-09 12:00:00",
                "Province": "Phrae",
                "PM25": float("nan"),
                "predicted": 36.7,
                "is_predicted": True,
            },
            {
                "Datetime": "2026-12-09 12:00:00",
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 23.0,
                "is_predicted": True,
            },
            {
                "Datetime": "2026-12-09 12:00:00",
                "Province": "Nan",
                "PM25": float("nan"),
                "predicted": 42.1,
                "is_predicted": True,
            },
        ],
    )

    monkeypatch.delenv("NOTIFY_DAILY_SUMMARY", raising=False)
    monkeypatch.delenv("NOTIFY_THRESHOLD", raising=False)

    # Strict default stays silent below 50
    assert build_alert_message(data_path=data_path, now_th=now_th) is None

    # Env var NOTIFY_DAILY_SUMMARY enables calm morning summary
    monkeypatch.setenv("NOTIFY_DAILY_SUMMARY", "true")
    summary_msg = build_alert_message(
        data_path=data_path,
        dashboard_url="https://dash.example.org",
        now_th=now_th,
    )
    assert summary_msg is not None
    assert "🌤️ สรุปพยากรณ์ PM2.5 ภาคเหนือ [09 Dec 2026]" in summary_msg
    assert "ไม่เกิน 50 µg/m³" in summary_msg
    assert "🟠 Nan: 42.1 µg/m³ (เริ่มมีผลกระทบต่อสุขภาพ | Thai AQI 112)" in summary_msg
    assert "🟡 Phrae: 36.7 µg/m³ (ปานกลาง | Thai AQI 97)" in summary_msg
    assert "🟢 Chiang Mai: 23.0 µg/m³ (ดี | Thai AQI 45)" in summary_msg
    assert "เทียบเท่ารายชั่วโมง" in summary_msg
    assert summary_msg.index("Nan") < summary_msg.index("Phrae") < summary_msg.index("Chiang Mai")
    assert "https://dash.example.org" in summary_msg

    # Lowering NOTIFY_THRESHOLD switches into urgent alert for Nan (> 37.5)
    monkeypatch.setenv("NOTIFY_THRESHOLD", "37.5")
    alert_msg = build_alert_message(data_path=data_path, now_th=now_th)
    assert alert_msg is not None
    assert "🚨 แจ้งเตือน PM2.5 ภาคเหนือ [09 Dec 2026]" in alert_msg
    assert "🟠 Nan: 42.1 µg/m³ (เริ่มมีผลกระทบต่อสุขภาพ | Thai AQI 112)" in alert_msg
    assert "Phrae" not in alert_msg

    # run_notify dispatches calm daily summary to Telegram when configured
    monkeypatch.setenv("NOTIFY_THRESHOLD", "invalid-float")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot_tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)

    sent: list[dict] = []

    def fake_post(url: str, json: dict, timeout: int):
        sent.append({"url": url, "json": json})
        resp = MagicMock()
        resp.status_code = 200
        return resp

    monkeypatch.setattr(notify.requests, "post", fake_post)
    assert run_notify(data_path=data_path, daily_summary=True, now_th=now_th) is True
    assert len(sent) == 1
    assert "สรุปพยากรณ์ PM2.5 ภาคเหนือ" in sent[0]["json"]["text"]


def test_classify_risk_tier_and_format_prob_display() -> None:
    assert classify_risk_tier(75.0, 90.0) == ("CONFIRMED_RED", 4)
    assert classify_risk_tier(61.0, 75.0) == ("WATCH_RED", 3)
    assert classify_risk_tier(37.5, 60.0) == ("CONFIRMED_ORANGE", 2)
    assert classify_risk_tier(31.5, 37.5) == ("WATCH_ORANGE", 1)
    assert classify_risk_tier(31.5, 37.4) == ("NORMAL", 0)

    # Custom Orange threshold override & Red-only mode when orange >= 75
    assert classify_risk_tier(45.0, 52.0, orange_threshold=50.0) == ("WATCH_ORANGE", 1)
    assert classify_risk_tier(45.0, 49.9, orange_threshold=50.0) == ("NORMAL", 0)
    assert classify_risk_tier(76.0, 79.0, orange_threshold=80.0) == ("NORMAL", 0)
    assert classify_risk_tier(76.0, 81.0, orange_threshold=80.0) == ("WATCH_RED", 3)
    assert classify_risk_tier(80.0, 95.0, orange_threshold=80.0) == ("CONFIRMED_RED", 4)

    assert format_prob_display(0.95) == ">95%"
    assert format_prob_display(0.99) == ">95%"
    assert format_prob_display(0.05) == "<5%"
    assert format_prob_display(0.01) == "<5%"
    assert format_prob_display(0.684) == "68%"
    assert format_prob_display(None) == ""
    assert format_prob_display(float("nan")) == ""
    assert format_prob_display(float("inf")) == ""


def test_v3_probabilistic_five_tiers_ordering_and_display_only_prob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DASHBOARD_URL", raising=False)
    monkeypatch.delenv("NOTIFY_THRESHOLD", raising=False)
    monkeypatch.delenv("NOTIFY_DAILY_SUMMARY", raising=False)

    data_path = tmp_path / "dashboard_data_v3.csv"
    now_th = pd.Timestamp("2026-03-15 07:00:00")

    _write_dashboard_csv(
        data_path,
        [
            # Actual row inside 24h window MUST still be excluded
            {
                "Datetime": "2026-03-15 09:00:00",
                "Province": "Phrae",
                "PM25": 200.0,
                "predicted": 200.0,
                "is_predicted": False,
                "pm25_p50": 200.0,
                "ci90_upper": 220.0,
                "prob_gt_37_5": 0.95,
                "prob_gt_75_0": 0.95,
            },
            # Tier 1: CONFIRMED_RED
            {
                "Datetime": "2026-03-15 15:00:00",
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 80.0,
                "is_predicted": True,
                "pm25_p50": 82.4,
                "ci90_upper": 104.2,
                "prob_gt_37_5": 0.95,
                "prob_gt_75_0": 0.68,
            },
            # Tier 2: WATCH_RED
            {
                "Datetime": "2026-03-15 16:00:00",
                "Province": "Chiang Rai",
                "PM25": float("nan"),
                "predicted": 60.0,
                "is_predicted": True,
                "pm25_p50": 61.0,
                "ci90_upper": 81.5,
                "prob_gt_37_5": 0.92,
                "prob_gt_75_0": 0.18,
            },
            # Tier 3: CONFIRMED_ORANGE with artificially high prob_gt_75_0=0.99
            # MUST NOT escalate to WATCH_RED because ci90_upper=59.8 < 75.0
            {
                "Datetime": "2026-03-15 17:00:00",
                "Province": "Lampang",
                "PM25": float("nan"),
                "predicted": 45.0,
                "is_predicted": True,
                "pm25_p50": 44.2,
                "ci90_upper": 59.8,
                "prob_gt_37_5": 0.72,
                "prob_gt_75_0": 0.99,
            },
            # Tier 4: WATCH_ORANGE
            {
                "Datetime": "2026-03-15 18:00:00",
                "Province": "Nan",
                "PM25": float("nan"),
                "predicted": 31.0,
                "is_predicted": True,
                "pm25_p50": 31.5,
                "ci90_upper": 42.1,
                "prob_gt_37_5": 0.24,
                "prob_gt_75_0": 0.05,
            },
            # Tier 5: NORMAL with artificially high prob_gt_*=0.99
            # MUST NOT trigger Watch/Confirmed because ci90_upper=31.0 < 37.5
            {
                "Datetime": "2026-03-15 19:00:00",
                "Province": "Phrae",
                "PM25": float("nan"),
                "predicted": 22.0,
                "is_predicted": True,
                "pm25_p50": 22.0,
                "ci90_upper": 31.0,
                "prob_gt_37_5": 0.99,
                "prob_gt_75_0": 0.99,
            },
        ],
    )

    msg = build_alert_message(data_path=data_path, now_th=now_th)
    assert msg is not None
    assert (
        "🔴 [Confirmed] Chiang Mai: P50 82.4 | 90% สูงสุด 104.2 µg/m³ "
        "| มีผลกระทบต่อสุขภาพ (Thai AQI 210) (โอกาส >75: 68%)"
    ) in msg
    assert (
        "⚠️🔴 [Watch] Chiang Rai: P50 61.0 | 90% สูงสุด 81.5 µg/m³ "
        "| ขอบบน: มีผลกระทบต่อสุขภาพ (Thai AQI 163–209) (โอกาส >75: 18%)"
    ) in msg
    assert (
        "🟠 [Confirmed] Lampang: P50 44.2 | 90% สูงสุด 59.8 µg/m³ "
        "| เริ่มมีผลกระทบต่อสุขภาพ (Thai AQI 118) (โอกาส >37.5: 72%)"
    ) in msg
    assert (
        "⚠️🟠 [Watch] Nan: P50 31.5 | 90% สูงสุด 42.1 µg/m³ "
        "| ขอบบน: เริ่มมีผลกระทบต่อสุขภาพ (Thai AQI 76–112) (โอกาส >37.5: 24%)"
    ) in msg
    assert "เทียบเท่ารายชั่วโมง" in msg
    assert "Phrae" not in msg
    assert "โอกาส >75: >95%" not in msg
    assert (
        msg.index("Chiang Mai")
        < msg.index("Chiang Rai")
        < msg.index("Lampang")
        < msg.index("Nan")
    )


def test_v3_threshold_override_calm_summary_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DASHBOARD_URL", raising=False)
    monkeypatch.delenv("NOTIFY_THRESHOLD", raising=False)
    monkeypatch.delenv("NOTIFY_DAILY_SUMMARY", raising=False)

    data_path = tmp_path / "dashboard_data_calm.csv"
    now_th = pd.Timestamp("2026-03-15 07:00:00")

    _write_dashboard_csv(
        data_path,
        [
            {
                "Datetime": "2026-03-15 15:00:00",
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 28.0,
                "is_predicted": True,
                "pm25_p50": 27.5,
                "ci90_upper": 34.0,
                "prob_gt_37_5": 0.05,
                "prob_gt_75_0": 0.05,
            },
            {
                "Datetime": "2026-03-15 15:00:00",
                "Province": "Nan",
                "PM25": float("nan"),
                "predicted": 20.0,
                "is_predicted": True,
                "pm25_p50": 19.2,
                "ci90_upper": 25.4,
                "prob_gt_37_5": 0.05,
                "prob_gt_75_0": 0.05,
            },
        ],
    )

    assert build_alert_message(data_path=data_path, now_th=now_th) is None

    summary_msg = build_alert_message(
        data_path=data_path, daily_summary=True, now_th=now_th
    )
    assert summary_msg is not None
    assert "ไม่เกิน 37.5 µg/m³" in summary_msg
    assert "🟡 Chiang Mai: P50 27.5 | 90% สูงสุด 34.0 µg/m³ (ปานกลาง | Thai AQI 60)" in summary_msg
    assert "🟢 Nan: P50 19.2 | 90% สูงสุด 25.4 µg/m³ (ดี | Thai AQI 36)" in summary_msg
    assert "เทียบเท่ารายชั่วโมง" in summary_msg

    # Threshold override: NOTIFY_THRESHOLD=50.0 suppresses Watch Orange below 50
    v3_mid = tmp_path / "dashboard_data_mid.csv"
    _write_dashboard_csv(
        v3_mid,
        [
            {
                "Datetime": "2026-03-15 15:00:00",
                "Province": "Lampang",
                "PM25": float("nan"),
                "predicted": 40.0,
                "is_predicted": True,
                "pm25_p50": 40.0,
                "ci90_upper": 48.0,
                "prob_gt_37_5": 0.60,
                "prob_gt_75_0": 0.05,
            },
            {
                "Datetime": "2026-03-15 15:00:00",
                "Province": "Phayao",
                "PM25": float("nan"),
                "predicted": 45.0,
                "is_predicted": True,
                "pm25_p50": 45.0,
                "ci90_upper": 55.0,
                "prob_gt_37_5": 0.70,
                "prob_gt_75_0": 0.05,
            },
        ],
    )
    monkeypatch.setenv("NOTIFY_THRESHOLD", "50")
    override_msg = build_alert_message(data_path=v3_mid, now_th=now_th)
    assert override_msg is not None
    assert (
        "⚠️🟠 [Watch] Phayao: P50 45.0 | 90% สูงสุด 55.0 µg/m³ "
        "| ขอบบน: เริ่มมีผลกระทบต่อสุขภาพ (Thai AQI 120–147)"
    ) in override_msg
    assert "โอกาส >37.5" not in override_msg
    assert "Lampang" not in override_msg

    # dry-run via run_notify with explicit data_path succeeds without HTTP calls
    assert run_notify(data_path=v3_mid, dry_run=True, now_th=now_th) is True
    out = capsys.readouterr().out
    assert "[Dry Run]" in out and "Phayao" in out


def test_air4thai_calm_level_thresholds() -> None:
    assert notify._format_calm_level(15.0) == ("🔵", "ดีมาก")
    assert notify._format_calm_level(15.1) == ("🟢", "ดี")
    assert notify._format_calm_level(25.0) == ("🟢", "ดี")
    assert notify._format_calm_level(25.1) == ("🟡", "ปานกลาง")
    assert notify._format_calm_level(37.5) == ("🟡", "ปานกลาง")
    assert notify._format_calm_level(37.6) == ("🟠", "เริ่มมีผลกระทบต่อสุขภาพ")
    assert notify._format_calm_level(75.0) == ("🟠", "เริ่มมีผลกระทบต่อสุขภาพ")
    assert notify._format_calm_level(75.1) == ("🔴", "มีผลกระทบต่อสุขภาพ")


def test_send_line_messaging_retry_503_and_token_redaction(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(notify.time, "sleep", lambda _: None)

    # 1. Retry on HTTP 503 then succeed on attempt 2
    attempts = {"n": 0}

    def fake_post_retry(url: str, headers: dict, json: dict, timeout: int):
        attempts["n"] += 1
        resp = MagicMock()
        resp.status_code = 503 if attempts["n"] == 1 else 200
        resp.text = "Service Unavailable"
        resp.headers = {}
        return resp

    monkeypatch.setattr(notify.requests, "post", fake_post_retry)
    assert send_line_messaging("Alert", "LINE_SECRET_TOKEN_XYZ", to_id="U123") is True
    assert attempts["n"] == 2

    # 2. RequestException redacts LINE secret token from logs
    def fake_post_exc(url: str, headers: dict, json: dict, timeout: int):
        raise requests.RequestException("Failed auth with LINE_SECRET_TOKEN_XYZ")

    monkeypatch.setattr(notify.requests, "post", fake_post_exc)
    assert send_line_messaging("Alert", "LINE_SECRET_TOKEN_XYZ", to_id="U123") is False
    out = capsys.readouterr().out
    assert "LINE_SECRET_TOKEN_XYZ" not in out
    assert "***" in out


def test_run_notify_daily_dedup_force_and_changed_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(notify.time, "sleep", lambda _: None)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot_tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "chat_99")
    monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("DASHBOARD_URL", raising=False)
    monkeypatch.delenv("NOTIFY_THRESHOLD", raising=False)

    data_path = tmp_path / "dashboard_data.csv"
    state_path = tmp_path / ".notify_state.json"
    now_th = pd.Timestamp("2026-03-15 07:00:00")

    _write_dashboard_csv(
        data_path,
        [
            {
                "Datetime": "2026-03-15 15:00:00",
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 42.0,
                "is_predicted": True,
                "pm25_p50": 42.0,
                "ci90_upper": 58.0,
                "prob_gt_37_5": 0.65,
                "prob_gt_75_0": 0.05,
            }
        ],
    )

    sent_msgs: list[str] = []

    def fake_post(url: str, json: dict, timeout: int):
        sent_msgs.append(json["text"])
        resp = MagicMock()
        resp.status_code = 200
        return resp

    monkeypatch.setattr(notify.requests, "post", fake_post)

    # First run sends and records dedup state
    assert run_notify(data_path=data_path, now_th=now_th, state_path=state_path) is True
    assert len(sent_msgs) == 1
    assert state_path.exists()

    # Duplicate same-day payload is skipped
    assert run_notify(data_path=data_path, now_th=now_th, state_path=state_path) is True
    assert len(sent_msgs) == 1

    # force=True bypasses dedup
    assert run_notify(data_path=data_path, now_th=now_th, force=True, state_path=state_path) is True
    assert len(sent_msgs) == 2

    # Escalating to CONFIRMED_RED changes message hash -> dispatches immediately
    _write_dashboard_csv(
        data_path,
        [
            {
                "Datetime": "2026-03-15 15:00:00",
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 85.0,
                "is_predicted": True,
                "pm25_p50": 85.0,
                "ci90_upper": 105.0,
                "prob_gt_37_5": 0.95,
                "prob_gt_75_0": 0.72,
            }
        ],
    )
    assert run_notify(data_path=data_path, now_th=now_th, state_path=state_path) is True
    assert len(sent_msgs) == 3
    assert "🔴 [Confirmed]" in sent_msgs[-1]


def test_run_notify_missing_corrupt_and_strict_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot_tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "chat_99")
    monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)

    # 1. Missing CSV -> returns False
    assert run_notify(data_path=tmp_path / "does_not_exist.csv", dry_run=True) is False

    # 2. Corrupt CSV (missing required columns) -> returns False
    corrupt_path = tmp_path / "corrupt.csv"
    corrupt_path.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    assert run_notify(data_path=corrupt_path, dry_run=True) is False

    # 3. Stale next-24h window: default returns True, strict_freshness=True returns False
    stale_path = tmp_path / "stale.csv"
    _write_dashboard_csv(
        stale_path,
        [
            {
                "Datetime": "2026-01-01 12:00:00",
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 55.0,
                "is_predicted": True,
            }
        ],
    )
    future_now = pd.Timestamp("2026-03-15 07:00:00")
    assert run_notify(data_path=stale_path, dry_run=True, now_th=future_now) is True
    assert (
        run_notify(
            data_path=stale_path,
            dry_run=True,
            now_th=future_now,
            strict_freshness=True,
        )
        is False
    )


def test_orange_exceedance_enriches_telegram_and_line_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_path = tmp_path / "dashboard_data_orange.csv"
    now_th = pd.Timestamp("2026-03-15 07:00:00")
    _write_dashboard_csv(
        data_path,
        [
            {
                "Datetime": "2026-03-15 12:00:00",
                "Province": "Chiang Rai",
                "PM25": float("nan"),
                "predicted": 40.0,
                "is_predicted": True,
                "pm25_p50": 37.6,
                "ci90_upper": 49.5,
                "prob_gt_37_5": 0.55,
                "prob_gt_75_0": 0.05,
            }
        ],
    )

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tg_tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "tg_chat")
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "line_tok")
    monkeypatch.setenv("LINE_TO_ID", "U_LINE")
    monkeypatch.delenv("DASHBOARD_URL", raising=False)
    monkeypatch.delenv("NOTIFY_THRESHOLD", raising=False)

    sent_payloads: list[dict] = []

    def fake_post(url: str, **kwargs):
        sent_payloads.append({"url": url, "json": kwargs.get("json")})
        resp = MagicMock()
        resp.status_code = 200
        return resp

    monkeypatch.setattr(notify.requests, "post", fake_post)
    assert run_notify(data_path=data_path, now_th=now_th) is True
    assert len(sent_payloads) == 2

    tg_text = sent_payloads[0]["json"]["text"]
    line_text = sent_payloads[1]["json"]["messages"][0]["text"]
    for payload_text in (tg_text, line_text):
        assert "🟠 [Confirmed] Chiang Rai" in payload_text
        assert "เริ่มมีผลกระทบต่อสุขภาพ (Thai AQI 101)" in payload_text
        assert "เทียบเท่ารายชั่วโมง" in payload_text


def test_notify_appends_firms_warning_only_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    monkeypatch.delenv("NOTIFY_THRESHOLD", raising=False)
    monkeypatch.delenv("DASHBOARD_URL", raising=False)
    now_th = pd.Timestamp("2026-12-20 06:30:00")
    status_path = tmp_path / "firms_status.json"

    calm_path = tmp_path / "dashboard_calm.csv"
    _write_dashboard_csv(
        calm_path,
        [
            {
                "Datetime": "2026-12-20 12:00:00",
                "Province": "Chiang Mai",
                "PM25": float("nan"),
                "predicted": 20.0,
                "is_predicted": True,
                "pm25_p50": 20.0,
                "ci90_upper": 30.0,
                "prob_gt_37_5": 0.05,
                "prob_gt_75_0": 0.05,
            }
        ],
    )
    alert_path = tmp_path / "dashboard_alert.csv"
    _write_dashboard_csv(
        alert_path,
        [
            {
                "Datetime": "2026-12-20 12:00:00",
                "Province": "Chiang Rai",
                "PM25": float("nan"),
                "predicted": 45.0,
                "is_predicted": True,
                "pm25_p50": 45.0,
                "ci90_upper": 60.0,
                "prob_gt_37_5": 0.80,
                "prob_gt_75_0": 0.05,
            }
        ],
    )

    # Absent status file -> no warning note
    msg_absent = build_alert_message(
        data_path=calm_path, now_th=now_th, daily_summary=True, firms_status_path=status_path
    )
    assert msg_absent is not None
    assert notify.FIRMS_DEGRADED_NOTE_TH not in msg_absent

    # status='ok' and 'fallback_ok' -> no warning note
    for good_status in ("ok", "fallback_ok"):
        status_path.write_text(json.dumps({"status": good_status}), encoding="utf-8")
        msg_ok = build_alert_message(
            data_path=calm_path, now_th=now_th, daily_summary=True, firms_status_path=status_path
        )
        assert msg_ok is not None
        assert notify.FIRMS_DEGRADED_NOTE_TH not in msg_ok

    # status='error' -> warning note appended in both calm summary and alert messages
    status_path.write_text(json.dumps({"status": "error", "error": "down"}), encoding="utf-8")
    msg_calm_err = build_alert_message(
        data_path=calm_path, now_th=now_th, daily_summary=True, firms_status_path=status_path
    )
    msg_alert_err = build_alert_message(
        data_path=alert_path, now_th=now_th, daily_summary=False, firms_status_path=status_path
    )
    assert msg_calm_err is not None and notify.FIRMS_DEGRADED_NOTE_TH in msg_calm_err
    assert msg_alert_err is not None and notify.FIRMS_DEGRADED_NOTE_TH in msg_alert_err


def test_failure_alert_telegram_only_ignores_line_and_skips_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "admin_tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "admin_chat")
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "line_tok")
    monkeypatch.setenv("LINE_TO_ID", "U_PUBLIC")
    monkeypatch.setattr(notify, "DEFAULT_DATA_PATH", tmp_path / "missing_dashboard.csv")

    tg_calls: list[tuple[str, str, str]] = []
    line_calls: list[str] = []

    def fake_tg(msg: str, token: str, chat_id: str, **kwargs) -> bool:
        tg_calls.append((msg, token, chat_id))
        return True

    def fake_line(msg: str, token: str, to_id: str | None = None, **kwargs) -> bool:
        line_calls.append(msg)
        return True

    monkeypatch.setattr(notify, "send_telegram", fake_tg)
    monkeypatch.setattr(notify, "send_line_messaging", fake_line)

    run_url = "https://github.com/puttibenz/pm2.5/actions/runs/51393881802"
    ok = notify.run_failure_alert(
        failed_step="fetch_daily.py (Fetch daily data)",
        run_url=run_url,
        now_th=pd.Timestamp("2026-12-25 00:25:00"),
    )
    assert ok is True
    assert len(tg_calls) == 1
    assert line_calls == []
    msg, tok, cid = tg_calls[0]
    assert tok == "admin_tok" and cid == "admin_chat"
    assert "fetch_daily.py (Fetch daily data)" in msg
    assert run_url in msg
    assert "2026-12-25 00:25 ICT" in msg

    # Explicit channel="all" opts into LINE as well
    ok_all = notify.run_failure_alert(
        failed_step="predict.py (Run predictions)",
        channel="all",
        now_th=pd.Timestamp("2026-12-25 00:25:00"),
    )
    assert ok_all is True
    assert len(tg_calls) == 2
    assert len(line_calls) == 1


def test_failure_alert_dry_run_and_missing_telegram(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "line_tok")

    posted: list[str] = []
    monkeypatch.setattr(notify.requests, "post", lambda url, **kwargs: posted.append(url))

    assert (
        notify.run_failure_alert(
            failed_step="sanity_check.py (Sanity check)",
            run_url="https://github.com/puttibenz/pm2.5/actions/runs/1",
            dry_run=True,
        )
        is True
    )
    out = capsys.readouterr().out
    assert "[DRY RUN] Failure alert message:" in out
    assert "sanity_check.py (Sanity check)" in out
    assert posted == []

    # Missing Telegram creds with default telegram-only channel returns False cleanly
    assert notify.run_failure_alert(failed_step="fetch", dry_run=False) is False
    assert posted == []

