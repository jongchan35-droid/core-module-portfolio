"""코어-모듈 하이브리드 포트폴리오 순수 함수(Pure Function) 신호 엔진.

이 모듈은 어떠한 외부 I/O(네트워크, 파일, 시스템 시계)도 수행하지 않는다.
모든 계산은 입력으로 전달된 DataFrame/Series와 config 설정에만 의존한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

import config


@dataclass(frozen=True)
class ModuleASignal:
    """모듈 A (거시+가격 이중 잠금) 판정 결과."""

    selected_ticker: str
    is_defensive: bool
    price_condition_triggered: bool
    macro_condition_triggered: bool
    sp500_close: float
    sp500_sma200: float
    sp500_vs_sma200_pct: float
    unrate_latest: float
    unrate_sma12: float
    unrate_vs_sma12_pp: float
    unrate_reference_month: str
    weight: float


@dataclass(frozen=True)
class MomentumAssetDetail:
    """개별 자산의 3/6/12개월 수익률 및 평균 모멘텀 스코어."""

    ticker: str
    r_3m: float
    r_6m: float
    r_12m: float
    score: float


@dataclass(frozen=True)
class MomentumModuleSignal:
    """모듈 B / 모듈 C (상대+절대 모멘텀) 판정 결과."""

    module_name: str
    selected_ticker: str
    is_defensive: bool
    top_candidate: str
    top_candidate_score: float
    hurdle_ticker: str
    hurdle_score: float
    score_spread: float
    scores: Dict[str, MomentumAssetDetail]
    weight: float


@dataclass(frozen=True)
class AllocationItem:
    """계좌/통합 포트폴리오 내 개별 티커 배분 항목."""

    ticker: str
    weight: float
    amount_krw: int
    kr_etf: str
    asset_class: str
    sources: Tuple[str, ...]


@dataclass(frozen=True)
class PortfolioSignalResult:
    """전체 포트폴리오 신호 및 최종 배분 결과."""

    regime: str
    regime_description: str
    module_a: ModuleASignal
    module_b: MomentumModuleSignal
    module_c: MomentumModuleSignal
    direct_account: List[AllocationItem]
    tax_advantaged_account: List[AllocationItem]
    combined: List[AllocationItem]
    asset_class_weights: Dict[str, float]


def evaluate_module_a(
    sp500_daily_close: pd.Series,
    unrate_monthly: pd.Series,
    sma_window: int = config.MODULE_A_SMA_WINDOW,
    unrate_sma_months: int = config.MODULE_A_MACRO_SMA_MONTHS,
    risk_on_ticker: str = config.MODULE_A_RISK_ON_TICKER,
    safe_ticker: str = config.MODULE_A_SAFE_TICKER,
    weight: float = config.MODULE_A_WEIGHT,
) -> ModuleASignal:
    """모듈 A (거시+가격 이중 잠금) 신호를 순수 함수로 판정한다.

    규칙:
    - 조건 1 (가격): ^GSPC 일봉 종가 < ^GSPC 200거래일 단순이동평균(SMA200)
    - 조건 2 (거시): FRED UNRATE 최신 확정치 > 최근 12개월 이동평균(SMA12)
    - AND 조건: 두 조건이 모두 True일 때만 SGOV 대피, 하나라도 False이면 QQQM 보유
    """
    sp500 = sp500_daily_close.dropna().sort_index()
    if len(sp500) < sma_window:
        raise ValueError(
            f"^GSPC 일봉 데이터가 SMA{sma_window} 계산에 부족합니다: {len(sp500)}일"
        )

    unrate = unrate_monthly.dropna().sort_index()
    if len(unrate) < unrate_sma_months:
        raise ValueError(
            f"UNRATE 월간 데이터가 SMA{unrate_sma_months} 계산에 부족합니다: {len(unrate)}개월"
        )

    sp500_close = float(sp500.iloc[-1])
    sp500_sma200 = float(sp500.rolling(window=sma_window).mean().iloc[-1])
    price_triggered = sp500_close < sp500_sma200

    unrate_latest = float(unrate.iloc[-1])
    unrate_sma12 = float(unrate.rolling(window=unrate_sma_months).mean().iloc[-1])
    macro_triggered = unrate_latest > unrate_sma12

    ref_ts = pd.Timestamp(unrate.index[-1])
    ref_month = ref_ts.strftime("%Y-%m")

    is_defensive = price_triggered and macro_triggered
    selected = safe_ticker if is_defensive else risk_on_ticker

    return ModuleASignal(
        selected_ticker=selected,
        is_defensive=is_defensive,
        price_condition_triggered=price_triggered,
        macro_condition_triggered=macro_triggered,
        sp500_close=sp500_close,
        sp500_sma200=sp500_sma200,
        sp500_vs_sma200_pct=(sp500_close / sp500_sma200) - 1.0,
        unrate_latest=unrate_latest,
        unrate_sma12=unrate_sma12,
        unrate_vs_sma12_pp=unrate_latest - unrate_sma12,
        unrate_reference_month=ref_month,
        weight=weight,
    )


def compute_momentum_detail(
    monthly_close: pd.Series,
    ticker: str,
    lookbacks: Sequence[int] = config.MOMENTUM_LOOKBACK_MONTHS,
) -> MomentumAssetDetail:
    """월말 수정종가 시계열에서 3/6/12개월 단순 수익률과 산술 평균 스코어를 계산한다."""
    series = monthly_close.dropna().sort_index()
    max_lb = max(lookbacks)
    if len(series) < max_lb + 1:
        raise ValueError(
            f"티커 '{ticker}'의 월말 종가가 {max_lb}개월 모멘텀 계산에 부족합니다: {len(series)}개월"
        )

    p_now = float(series.iloc[-1])
    returns: Dict[int, float] = {}
    for lb in lookbacks:
        p_prev = float(series.iloc[-(lb + 1)])
        if p_prev <= 0:
            raise ValueError(f"티커 '{ticker}'의 {lb}개월 전 가격이 0 이하입니다: {p_prev}")
        returns[lb] = (p_now / p_prev) - 1.0

    score = sum(returns.values()) / len(lookbacks)
    return MomentumAssetDetail(
        ticker=ticker,
        r_3m=returns[3],
        r_6m=returns[6],
        r_12m=returns[12],
        score=score,
    )


def evaluate_momentum_module(
    monthly_closes: pd.DataFrame,
    module_name: str,
    candidates: Sequence[str],
    hurdle_ticker: str,
    weight: float,
    lookbacks: Sequence[int] = config.MOMENTUM_LOOKBACK_MONTHS,
) -> MomentumModuleSignal:
    """모듈 B / 모듈 C의 상대·절대 모멘텀 신호를 순수 함수로 판정한다.

    규칙:
    - 스코어: 월말 수정종가 기준 최근 3개월, 6개월, 12개월 단순 수익률의 산술 평균
    - 판정: 후보군 1위 스코어 > 안전자산(SGOV) 스코어이면 1위 보유, 이하(<=)이면 SGOV 대피
    """
    all_tickers = list(dict.fromkeys(list(candidates) + [hurdle_ticker]))
    missing = [t for t in all_tickers if t not in monthly_closes.columns]
    if missing:
        raise ValueError(f"{module_name} 계산에 필요한 티커 누락: {missing}")

    scores: Dict[str, MomentumAssetDetail] = {
        ticker: compute_momentum_detail(monthly_closes[ticker], ticker, lookbacks)
        for ticker in all_tickers
    }

    # 후보군 1위 선정 (동점 시 config 후보 순서 유지)
    top_candidate = max(candidates, key=lambda t: scores[t].score)
    top_score = scores[top_candidate].score
    hurdle_score = scores[hurdle_ticker].score

    # 엄격 초과(>)만 위험/대안 자산 보유, 이하(<=)이면 SGOV 대피
    is_defensive = not (top_score > hurdle_score)
    selected = hurdle_ticker if is_defensive else top_candidate

    return MomentumModuleSignal(
        module_name=module_name,
        selected_ticker=selected,
        is_defensive=is_defensive,
        top_candidate=top_candidate,
        top_candidate_score=top_score,
        hurdle_ticker=hurdle_ticker,
        hurdle_score=hurdle_score,
        score_spread=top_score - hurdle_score,
        scores=scores,
        weight=weight,
    )


def _aggregate_allocations(
    entries: Sequence[Tuple[str, float, str]],
    capital_krw: int,
    kr_etf_map: Mapping[str, str] = config.KR_ETF_MAPPING,
    asset_class_map: Mapping[str, str] = config.ASSET_CLASS_MAPPING,
) -> List[AllocationItem]:
    """(티커, 비중, 출처) 목록을 티커별로 합산해 AllocationItem 리스트로 변환한다."""
    weights: Dict[str, float] = {}
    sources: Dict[str, List[str]] = {}

    for ticker, w, source in entries:
        weights[ticker] = weights.get(ticker, 0.0) + w
        sources.setdefault(ticker, []).append(source)

    items: List[AllocationItem] = []
    for ticker, w in weights.items():
        rounded_w = round(w, 6)
        items.append(
            AllocationItem(
                ticker=ticker,
                weight=rounded_w,
                amount_krw=int(round(capital_krw * rounded_w)),
                kr_etf=kr_etf_map.get(ticker, ticker),
                asset_class=asset_class_map.get(ticker, "other"),
                sources=tuple(sources[ticker]),
            )
        )

    # 비중 내림차순, 티커 오름차순으로 정렬
    items.sort(key=lambda x: (-x.weight, x.ticker))
    return items


def classify_regime(
    module_a: ModuleASignal,
    module_b: MomentumModuleSignal,
    module_c: MomentumModuleSignal,
    asset_class_weights: Mapping[str, float],
) -> Tuple[str, str]:
    """전체 모듈 상태 및 자산군 비중을 바탕으로 현재 시장 국면을 분류한다."""
    eq_pct = round(asset_class_weights.get("equity", 0.0) * 100)
    cash_pct = round(asset_class_weights.get("ultra_short_bond", 0.0) * 100)

    if module_a.is_defensive and module_b.is_defensive and module_c.is_defensive:
        return (
            "FULL_DEFENSE",
            f"전면 방어 국면 (이중잠금 발동 + 모멘텀 전량 대피 | 주식 {eq_pct}% / 초단기채 {cash_pct}%)",
        )
    if module_a.is_defensive:
        return (
            "MACRO_TREND_LOCK",
            f"거시·추세 이중잠금 방어 국면 (모듈 A 대피 | 주식 {eq_pct}% / 초단기채 {cash_pct}%)",
        )
    if not module_b.is_defensive and not module_c.is_defensive:
        return (
            "FULL_RISK_ON",
            f"강세 추세 풀가동 국면 (모듈 A·B·C 전원 공격 | 주식 {eq_pct}% / 초단기채 {cash_pct}%)",
        )
    if not module_b.is_defensive:
        return (
            "EQUITY_RISK_ON",
            f"주식 강세 추세 국면 (모듈 A·B 공격 / 모듈 C 방어 | 주식 {eq_pct}% / 초단기채 {cash_pct}%)",
        )
    if module_b.is_defensive and module_c.is_defensive:
        return (
            "MOMENTUM_DEFENSE",
            f"혼조·모멘텀 방어 국면 (모듈 A 유지 / 모듈 B·C 대피 | 주식 {eq_pct}% / 초단기채 {cash_pct}%)",
        )
    return (
        "MIXED_NEUTRAL",
        f"중립·혼조 국면 (주식 {eq_pct}% / 초단기채 {cash_pct}%)",
    )


def evaluate_portfolio(
    daily_closes: pd.DataFrame,
    monthly_closes: pd.DataFrame,
    unrate_monthly: pd.Series,
    capital_krw: int = config.DEFAULT_CAPITAL_KRW,
) -> PortfolioSignalResult:
    """전체 코어-모듈 하이브리드 포트폴리오의 신호와 계좌별 최종 비중을 계산한다."""
    if config.MODULE_A_INDEX_TICKER not in daily_closes.columns:
        raise ValueError(
            f"모듈 A 계산용 지수 티커 '{config.MODULE_A_INDEX_TICKER}'가 daily_closes에 없습니다."
        )

    module_a = evaluate_module_a(
        sp500_daily_close=daily_closes[config.MODULE_A_INDEX_TICKER],
        unrate_monthly=unrate_monthly,
    )
    module_b = evaluate_momentum_module(
        monthly_closes=monthly_closes,
        module_name="module_b",
        candidates=config.MODULE_B_CANDIDATES,
        hurdle_ticker=config.MODULE_B_HURDLE_TICKER,
        weight=config.MODULE_B_WEIGHT,
    )
    module_c = evaluate_momentum_module(
        monthly_closes=monthly_closes,
        module_name="module_c",
        candidates=config.MODULE_C_CANDIDATES,
        hurdle_ticker=config.MODULE_C_HURDLE_TICKER,
        weight=config.MODULE_C_WEIGHT,
    )

    # 계좌 1: 일반 해외직투 계좌 (정적 코어 50% + 모듈 A 20% = 70%)
    direct_entries: List[Tuple[str, float, str]] = [
        (ticker, w, "static_core") for ticker, w in config.STATIC_CORE_WEIGHTS.items()
    ]
    direct_entries.append((module_a.selected_ticker, module_a.weight, "module_a"))

    # 계좌 2: 연금저축·IRP·ISA 계좌 (모듈 B 15% + 모듈 C 15% = 30%)
    tax_entries: List[Tuple[str, float, str]] = [
        (module_b.selected_ticker, module_b.weight, "module_b"),
        (module_c.selected_ticker, module_c.weight, "module_c"),
    ]

    direct_alloc = _aggregate_allocations(direct_entries, capital_krw)
    tax_alloc = _aggregate_allocations(tax_entries, capital_krw)
    combined_alloc = _aggregate_allocations(direct_entries + tax_entries, capital_krw)

    # 자산군별 합산 비중
    asset_class_weights: Dict[str, float] = {
        "equity": 0.0,
        "bond": 0.0,
        "real_asset": 0.0,
        "ultra_short_bond": 0.0,
    }
    for item in combined_alloc:
        asset_class_weights[item.asset_class] = round(
            asset_class_weights.get(item.asset_class, 0.0) + item.weight, 6
        )

    regime, regime_desc = classify_regime(module_a, module_b, module_c, asset_class_weights)

    return PortfolioSignalResult(
        regime=regime,
        regime_description=regime_desc,
        module_a=module_a,
        module_b=module_b,
        module_c=module_c,
        direct_account=direct_alloc,
        tax_advantaged_account=tax_alloc,
        combined=combined_alloc,
        asset_class_weights=asset_class_weights,
    )
