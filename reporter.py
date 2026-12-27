"""콘솔 리포트 출력 및 monthly_signal.json 산출물 저장 모듈."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from data_loader import MarketDataset
from signal_engine import (
    AllocationItem,
    MomentumModuleSignal,
    PortfolioSignalResult,
)


def _serialize_allocation(items: List[AllocationItem]) -> List[Dict[str, Any]]:
    return [
        {
            "ticker": item.ticker,
            "weight": round(item.weight, 6),
            "weight_pct": round(item.weight * 100.0, 2),
            "amount_krw": item.amount_krw,
            "kr_etf": item.kr_etf,
            "asset_class": item.asset_class,
            "sources": list(item.sources),
        }
        for item in items
    ]


def _serialize_momentum_module(sig: MomentumModuleSignal) -> Dict[str, Any]:
    return {
        "selected_ticker": sig.selected_ticker,
        "selected_kr_etf": config.KR_ETF_MAPPING.get(sig.selected_ticker, sig.selected_ticker),
        "is_defensive": sig.is_defensive,
        "weight": sig.weight,
        "top_candidate": sig.top_candidate,
        "top_candidate_score": round(sig.top_candidate_score, 6),
        "hurdle_ticker": sig.hurdle_ticker,
        "hurdle_score": round(sig.hurdle_score, 6),
        "score_spread": round(sig.score_spread, 6),
        "scores": {
            ticker: {
                "r_3m": round(detail.r_3m, 6),
                "r_6m": round(detail.r_6m, 6),
                "r_12m": round(detail.r_12m, 6),
                "score": round(detail.score, 6),
            }
            for ticker, detail in sig.scores.items()
        },
    }


def build_signal_payload(
    dataset: MarketDataset,
    result: PortfolioSignalResult,
    capital_krw: int,
    generated_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    """monthly_signal.json 저장용 딕셔너리 페이로드를 구성한다."""
    ts = generated_at or datetime.now(timezone.utc).astimezone()
    mod_a = result.module_a

    return {
        "generated_at": ts.isoformat(timespec="seconds"),
        "as_of_date": dataset.as_of_date.isoformat(),
        "price_data_latest": dataset.price_data_latest.isoformat(),
        "regime": result.regime,
        "regime_description": result.regime_description,
        "capital_krw": capital_krw,
        "asset_class_weights": {
            k: round(v, 6) for k, v in result.asset_class_weights.items()
        },
        "data_metadata": {
            "unrate_reference_month": mod_a.unrate_reference_month,
            "proxies_used": dict(dataset.proxies_used),
            "notes": list(dataset.data_notes),
        },
        "signals": {
            "module_a": {
                "selected_ticker": mod_a.selected_ticker,
                "selected_kr_etf": config.KR_ETF_MAPPING.get(
                    mod_a.selected_ticker, mod_a.selected_ticker
                ),
                "is_defensive": mod_a.is_defensive,
                "weight": mod_a.weight,
                "price_condition": {
                    "ticker": config.MODULE_A_INDEX_TICKER,
                    "close": round(mod_a.sp500_close, 4),
                    "sma200": round(mod_a.sp500_sma200, 4),
                    "vs_sma200_pct": round(mod_a.sp500_vs_sma200_pct, 6),
                    "triggered": mod_a.price_condition_triggered,
                },
                "macro_condition": {
                    "series_id": config.MODULE_A_MACRO_SERIES_ID,
                    "reference_month": mod_a.unrate_reference_month,
                    "latest": round(mod_a.unrate_latest, 4),
                    "sma12": round(mod_a.unrate_sma12, 4),
                    "vs_sma12_pp": round(mod_a.unrate_vs_sma12_pp, 4),
                    "triggered": mod_a.macro_condition_triggered,
                },
            },
            "module_b": _serialize_momentum_module(result.module_b),
            "module_c": _serialize_momentum_module(result.module_c),
        },
        "allocations": {
            "direct_account_70pct": _serialize_allocation(result.direct_account),
            "tax_advantaged_30pct": _serialize_allocation(result.tax_advantaged_account),
            "combined_100pct": _serialize_allocation(result.combined),
        },
    }


def save_signal_json(payload: Dict[str, Any], output_path: Path) -> Path:
    """monthly_signal.json 파일로 저장한다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    return output_path


def _fmt_pct(value: float) -> str:
    return f"{value * 100:+.2f}%"


def _fmt_krw(amount: int) -> str:
    return f"{amount:,}원"


def format_console_report(
    dataset: MarketDataset,
    result: PortfolioSignalResult,
    capital_krw: int,
    output_path: Optional[Path] = None,
) -> str:
    """터미널 출력용 한국어 리포트 문자열을 생성한다."""
    lines: List[str] = []
    sep = "=" * 78
    sub_sep = "-" * 78

    mod_a = result.module_a
    mod_b = result.module_b
    mod_c = result.module_c

    lines.append(sep)
    lines.append("  코어-모듈 하이브리드 포트폴리오 월말 리밸런싱 리포트")
    lines.append(sep)
    lines.append(f"  기준일 (--as-of)     : {dataset.as_of_date.isoformat()}")
    lines.append(f"  가격 데이터 최신일   : {dataset.price_data_latest.isoformat()}")
    lines.append(f"  실업률(UNRATE) 기준월: {mod_a.unrate_reference_month} (시차 차단 적용 확정치)")
    lines.append(f"  총 운용 자본금       : {_fmt_krw(capital_krw)}")
    lines.append(f"  판정 국면 (Regime)   : [{result.regime}] {result.regime_description}")

    if dataset.data_notes:
        lines.append(sub_sep)
        lines.append("  [데이터 참고/보간 사항]")
        for note in dataset.data_notes:
            lines.append(f"   - {note}")

    lines.append(sub_sep)
    lines.append("  [1] 모듈 A — 거시+가격 이중 잠금 (20%, 해외직투)")
    lines.append(
        f"   • 조건 1 (가격) : ^GSPC 종가 {mod_a.sp500_close:,.2f} vs "
        f"SMA200 {mod_a.sp500_sma200:,.2f} ({_fmt_pct(mod_a.sp500_vs_sma200_pct)}) "
        f"→ {'[TRUE: 200일선 하회]' if mod_a.price_condition_triggered else '[FALSE: 200일선 상회]'}"
    )
    lines.append(
        f"   • 조건 2 (거시) : UNRATE({mod_a.unrate_reference_month}) {mod_a.unrate_latest:.2f}% vs "
        f"SMA12 {mod_a.unrate_sma12:.2f}% ({mod_a.unrate_vs_sma12_pp:+.2f}%p) "
        f"→ {'[TRUE: 실업률 상승]' if mod_a.macro_condition_triggered else '[FALSE: 실업률 안정]'}"
    )
    lines.append(
        f"   ⇒ 최종 판정 (AND): {mod_a.selected_ticker} "
        f"({config.KR_ETF_MAPPING.get(mod_a.selected_ticker, mod_a.selected_ticker)}) "
        f"[{'대피 발동' if mod_a.is_defensive else '정상 보유'}]"
    )

    for idx, (title, sig) in enumerate(
        [
            ("모듈 B — 글로벌 주식 모멘텀 (15%, 절세계좌)", mod_b),
            ("모듈 C — 방어·실물 모멘텀 (15%, 절세계좌)", mod_c),
        ],
        start=2,
    ):
        lines.append(sub_sep)
        lines.append(f"  [{idx}] {title}")
        lines.append("   티커    |    3M     |    6M     |   12M     |  평균스코어  | 비고")
        for ticker, d in sig.scores.items():
            role = "허들(안전)" if ticker == sig.hurdle_ticker else (
                "후보 1위" if ticker == sig.top_candidate else "후보"
            )
            lines.append(
                f"   {ticker:<7} | {_fmt_pct(d.r_3m):>9} | {_fmt_pct(d.r_6m):>9} | "
                f"{_fmt_pct(d.r_12m):>9} | {_fmt_pct(d.score):>11} | {role}"
            )
        lines.append(
            f"   ⇒ 최종 판정: 1위 {sig.top_candidate}({_fmt_pct(sig.top_candidate_score)}) vs "
            f"{sig.hurdle_ticker}({_fmt_pct(sig.hurdle_score)}) "
            f"→ {sig.selected_ticker} "
            f"({config.KR_ETF_MAPPING.get(sig.selected_ticker, sig.selected_ticker)}) "
            f"[{'SGOV 대피' if sig.is_defensive else '모멘텀 편입'}]"
        )

    lines.append(sub_sep)
    lines.append("  [4] 계좌별 및 통합 포트폴리오 배분")

    def _append_alloc_table(header: str, items: List[AllocationItem]) -> None:
        lines.append(f"   ▶ {header}")
        for item in items:
            lines.append(
                f"     - {item.ticker:<5} {item.weight * 100:5.1f}%  "
                f"{_fmt_krw(item.amount_krw):>14}  | {item.kr_etf}"
            )

    _append_alloc_table(config.DIRECT_ACCOUNT.label, result.direct_account)
    _append_alloc_table(config.TAX_ADVANTAGED_ACCOUNT.label, result.tax_advantaged_account)
    _append_alloc_table("통합 포트폴리오 (100%)", result.combined)

    lines.append(sub_sep)
    ac_summary = " / ".join(
        f"{config.ASSET_CLASS_LABELS_KR.get(k, k)} {v * 100:.1f}%"
        for k, v in result.asset_class_weights.items()
    )
    lines.append(f"  [5] 자산군 요약: {ac_summary}")

    if output_path is not None:
        lines.append(f"  [6] JSON 저장 경로: {output_path.resolve()}")
    lines.append(sep)
    return "\n".join(lines)
