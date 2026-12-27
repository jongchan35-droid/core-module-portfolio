"""텔레그램 알림 모듈(notifier.py) 단위 테스트."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests

from notifier import format_telegram_message, send_telegram_notification


def _sample_payload() -> dict:
    return {
        "generated_at": "2024-06-28T23:30:00+00:00",
        "as_of_date": "2024-06-28",
        "price_data_latest": "2024-06-28",
        "regime": "EQUITY_RISK_ON",
        "regime_description": "주식 강세 추세 국면 (모듈 A·B 공격 / 모듈 C 방어 | 주식 60% / 초단기채 15%)",
        "capital_krw": 100_000_000,
        "data_metadata": {"unrate_reference_month": "2024-05", "proxies_used": {}, "notes": []},
        "signals": {
            "module_a": {
                "selected_ticker": "QQQM",
                "is_defensive": False,
                "price_condition": {
                    "close": 5460.48,
                    "sma200": 4866.09,
                    "vs_sma200_pct": 0.12215,
                    "triggered": False,
                },
                "macro_condition": {
                    "reference_month": "2024-05",
                    "latest": 3.9,
                    "sma12": 3.77,
                    "vs_sma12_pp": 0.13,
                    "triggered": True,
                },
            },
            "module_b": {
                "selected_ticker": "VOO",
                "is_defensive": False,
                "top_candidate": "VOO",
                "top_candidate_score": 0.147669,
                "hurdle_ticker": "SGOV",
                "hurdle_score": 0.03126,
            },
            "module_c": {
                "selected_ticker": "SGOV",
                "is_defensive": True,
                "top_candidate": "TIP",
                "top_candidate_score": 0.01347,
                "hurdle_ticker": "SGOV",
                "hurdle_score": 0.03126,
            },
        },
        "allocations": {
            "direct_account_70pct": [
                {"ticker": "VOO", "weight": 0.25, "weight_pct": 25.0, "amount_krw": 25_000_000, "kr_etf": "TIGER 미국S&P500"},
                {"ticker": "QQQM", "weight": 0.20, "weight_pct": 20.0, "amount_krw": 20_000_000, "kr_etf": "TIGER 미국나스닥100"},
            ],
            "tax_advantaged_30pct": [
                {"ticker": "VOO", "weight": 0.15, "weight_pct": 15.0, "amount_krw": 15_000_000, "kr_etf": "TIGER 미국S&P500"},
                {"ticker": "SGOV", "weight": 0.15, "weight_pct": 15.0, "amount_krw": 15_000_000, "kr_etf": "TIGER 미국초단기(3개월이하)국채"},
            ],
        },
    }


def test_skip_without_exception_when_env_missing(capsys) -> None:
    sent = send_telegram_notification(_sample_payload(), env={})
    assert sent is False
    err = capsys.readouterr().err
    assert "TELEGRAM_BOT_TOKEN" in err
    assert "TELEGRAM_CHAT_ID" in err


def test_format_message_contains_key_sections() -> None:
    msg = format_telegram_message(_sample_payload())
    assert "2024-06-28" in msg
    assert "주식 강세 추세" in msg
    assert "5,460.48" in msg
    assert "UNRATE(2024-05)" in msg
    assert "일반 해외직투 계좌 (70%)" in msg
    assert "연금저축·IRP·ISA 계좌 (30%)" in msg
    assert "QQQM" in msg
    assert "SGOV" in msg


def test_send_success_when_env_configured() -> None:
    mock_resp = MagicMock(ok=True, status_code=200)
    with patch("notifier.requests.post", return_value=mock_resp) as mock_post:
        sent = send_telegram_notification(
            _sample_payload(),
            env={"TELEGRAM_BOT_TOKEN": "dummy-token", "TELEGRAM_CHAT_ID": "123456"},
        )
    assert sent is True
    mock_post.assert_called_once()
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["json"]["chat_id"] == "123456"
    assert call_kwargs["json"]["parse_mode"] == "HTML"


def test_network_error_does_not_leak_token(capsys) -> None:
    with patch("notifier.requests.post", side_effect=requests.ConnectionError("secret-token-xyz")):
        sent = send_telegram_notification(
            _sample_payload(),
            env={"TELEGRAM_BOT_TOKEN": "secret-token-xyz", "TELEGRAM_CHAT_ID": "123456"},
        )
    assert sent is False
    captured = capsys.readouterr()
    assert "secret-token-xyz" not in captured.err
    assert "secret-token-xyz" not in captured.out
