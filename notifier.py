"""텔레그램 월말 리밸런싱 알림 발송 모듈.

환경변수 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID가 모두 설정된 경우에만 발송하며,
미설정 시 예외를 발생시키지 않고 콘솔 경고만 출력해 로컬 테스트 호환성을 유지한다.
"""

from __future__ import annotations

import html
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

import requests

import config

TELEGRAM_API_BASE = "https://api.telegram.org"

REGIME_BADGES: Dict[str, str] = {
    "FULL_RISK_ON": "🟢 [강세 풀가동]",
    "EQUITY_RISK_ON": "🟢 [주식 강세 추세]",
    "MOMENTUM_DEFENSE": "🟡 [혼조·모멘텀 방어]",
    "MIXED_NEUTRAL": "🟡 [중립·혼조]",
    "MACRO_TREND_LOCK": "🟠 [이중잠금 방어]",
    "FULL_DEFENSE": "🔴 [전면 방어]",
}


def _fmt_pct(value: float) -> str:
    return f"{value * 100:+.2f}%"


def _fmt_krw(amount: int) -> str:
    return f"{amount:,}원"


def _escape(text: Any) -> str:
    return html.escape(str(text))


def format_telegram_message(payload: Mapping[str, Any]) -> str:
    """monthly_signal.json 페이로드를 텔레그램 HTML 포맷 메시지로 구성한다."""
    as_of = payload.get("as_of_date", "-")
    price_latest = payload.get("price_data_latest", "-")
    regime = str(payload.get("regime", "UNKNOWN"))
    regime_desc = str(payload.get("regime_description", ""))
    capital_krw = int(payload.get("capital_krw", 0))
    badge = REGIME_BADGES.get(regime, f"⚪ [{regime}]")

    signals = payload.get("signals", {})
    mod_a = signals.get("module_a", {})
    mod_b = signals.get("module_b", {})
    mod_c = signals.get("module_c", {})
    allocs = payload.get("allocations", {})

    price_cond = mod_a.get("price_condition", {})
    macro_cond = mod_a.get("macro_condition", {})
    unrate_month = macro_cond.get("reference_month", "-")

    lines: List[str] = [
        f"<b>📊 코어-모듈 포트폴리오 월말 리밸런싱</b>",
        f"• 기준일: <code>{_escape(as_of)}</code> (가격 최신: <code>{_escape(price_latest)}</code>)",
        f"• 국면: <b>{_escape(badge)}</b>",
        f"  {_escape(regime_desc)}",
        f"• 운용자금: <b>{_fmt_krw(capital_krw)}</b>",
        "",
        "<b>[모듈 판정 근거]</b>",
        (
            f"1) <b>모듈 A (20%) → {_escape(mod_a.get('selected_ticker', '-'))}</b> "
            f"({'대피' if mod_a.get('is_defensive') else '보유'})\n"
            f"   - ^GSPC: {price_cond.get('close', 0):,.2f} vs SMA200 {price_cond.get('sma200', 0):,.2f} "
            f"({_fmt_pct(float(price_cond.get('vs_sma200_pct', 0.0)))}) "
            f"[{'하회' if price_cond.get('triggered') else '상회'}]\n"
            f"   - UNRATE({_escape(unrate_month)}): {float(macro_cond.get('latest', 0.0)):.2f}% vs "
            f"SMA12 {float(macro_cond.get('sma12', 0.0)):.2f}% "
            f"({float(macro_cond.get('vs_sma12_pp', 0.0)):+.2f}%p) "
            f"[{'상승' if macro_cond.get('triggered') else '안정'}]"
        ),
        (
            f"2) <b>모듈 B (15%) → {_escape(mod_b.get('selected_ticker', '-'))}</b> "
            f"({'대피' if mod_b.get('is_defensive') else '편입'})\n"
            f"   - 1위 {_escape(mod_b.get('top_candidate', '-'))} "
            f"({_fmt_pct(float(mod_b.get('top_candidate_score', 0.0)))}) vs "
            f"{_escape(mod_b.get('hurdle_ticker', 'SGOV'))} "
            f"({_fmt_pct(float(mod_b.get('hurdle_score', 0.0)))})"
        ),
        (
            f"3) <b>모듈 C (15%) → {_escape(mod_c.get('selected_ticker', '-'))}</b> "
            f"({'대피' if mod_c.get('is_defensive') else '편입'})\n"
            f"   - 1위 {_escape(mod_c.get('top_candidate', '-'))} "
            f"({_fmt_pct(float(mod_c.get('top_candidate_score', 0.0)))}) vs "
            f"{_escape(mod_c.get('hurdle_ticker', 'SGOV'))} "
            f"({_fmt_pct(float(mod_c.get('hurdle_score', 0.0)))})"
        ),
        "",
        "<b>[계좌별 매수·유지 요약]</b>",
    ]

    def _append_account(title: str, items: List[Mapping[str, Any]]) -> None:
        lines.append(f"▸ <b>{_escape(title)}</b>")
        for item in items:
            ticker = _escape(item.get("ticker", "-"))
            weight_pct = float(item.get("weight_pct", float(item.get("weight", 0.0)) * 100.0))
            amt = int(item.get("amount_krw", 0))
            kr_etf = _escape(item.get("kr_etf", ""))
            lines.append(
                f"  • <code>{ticker}</code> {weight_pct:4.1f}% ({_fmt_krw(amt)}) — {kr_etf}"
            )

    _append_account("일반 해외직투 계좌 (70%)", allocs.get("direct_account_70pct", []))
    _append_account("연금저축·IRP·ISA 계좌 (30%)", allocs.get("tax_advantaged_30pct", []))

    data_meta = payload.get("data_metadata", {})
    notes = data_meta.get("notes") or []
    if notes:
        lines.append("")
        lines.append("<i>※ 참고: " + _escape(" / ".join(str(n) for n in notes)) + "</i>")

    return "\n".join(lines)


def _get_telegram_credentials(
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    source = env if env is not None else os.environ
    token = (source.get("TELEGRAM_BOT_TOKEN") or "").strip() or None
    chat_id = (source.get("TELEGRAM_CHAT_ID") or "").strip() or None
    return token, chat_id


def send_telegram_notification(
    payload: Mapping[str, Any],
    env: Optional[Mapping[str, str]] = None,
    timeout: int = config.HTTP_TIMEOUT_SECONDS,
) -> bool:
    """텔레그램으로 리밸런싱 신호를 발송한다.

    - 환경변수 미설정 시 예외 없이 콘솔 경고만 출력하고 False 반환.
    - 발송 실패 시에도 토큰이 로그에 노출되지 않도록 안전하게 경고 출력 후 False 반환.
    - 발송 성공 시 True 반환.
    """
    token, chat_id = _get_telegram_credentials(env)
    if not token or not chat_id:
        missing = []
        if not token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not chat_id:
            missing.append("TELEGRAM_CHAT_ID")
        print(
            f"[알림 스킵] 텔레그램 환경변수({', '.join(missing)})가 미설정되어 발송을 생략합니다.",
            file=sys.stderr,
        )
        return False

    message = format_telegram_message(payload)
    url = f"{TELEGRAM_API_BASE}/bot{token}/sendMessage"

    try:
        response = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": message,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=timeout,
        )
        if not response.ok:
            # 응답 상태 코드와 안전한 설명만 출력 (토큰 포함 URL 미노출)
            print(
                f"[알림 실패] Telegram API 응답 오류 (HTTP {response.status_code}).",
                file=sys.stderr,
            )
            return False
    except requests.RequestException as exc:
        # 예외 메시지에 URL/토큰이 섞이지 않도록 예외 타입명만 출력
        print(
            f"[알림 실패] Telegram API 네트워크 오류 ({type(exc).__name__}).",
            file=sys.stderr,
        )
        return False

    print("[알림 완료] 텔레그램 리밸런싱 알림을 정상 발송했습니다.")
    return True
