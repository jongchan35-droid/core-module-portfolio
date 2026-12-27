"""코어-모듈 하이브리드 포트폴리오 월간 워크포워드(Walk-Forward) 백테스트 엔진.

기존 signal_engine.py 및 data_loader.py의 핵심 판정·시차 차단 함수를 그대로 재사용하여,
과거 월말 시점별로 미래 정보 참조(Look-ahead Bias) 없이 리밸런싱 신호를 산출하고
익월 실제 총수익률(배당 재투자 수정종가 기준)을 누적 시뮬레이션한다.

산출물: backtest_results.json (backtest.html 정적 페이지에서 직접 로드)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import config
from data_loader import (
    DataValidationError,
    _splice_with_proxy,
    compute_unrate_cutoff_month,
    normalize_yfinance_close,
    parse_fred_unrate_csv,
    resample_month_end,
)
from signal_engine import evaluate_portfolio

# 백테스트 대상 전체 티커 (신호 계산용 + 실제 보유용)
BACKTEST_HOLDING_TICKERS: Tuple[str, ...] = (
    "^GSPC",
    "VOO",
    "VXUS",
    "QQQM",
    "GLDM",
    "IEF",
    "TIP",
    "VNQ",
    "SGOV",
)

# 상장 이전 구간 총수익률 역산 연결(back-splice) 프록시 매핑
# 동일 지수/자산 추종 ETF로 상장일 이전 구간만 연속 연결하여 2012년~현재 전체 시뮬레이션 지원
BACKTEST_PRE_INCEPTION_PROXIES: Dict[str, str] = {
    "SGOV": "BIL",   # 0-3M 미국채 <- 1-3M 미국채 (2007-05 상장)
    "QQQM": "QQQ",   # 나스닥100 <- 나스닥100 (1999-03 상장)
    "GLDM": "GLD",   # 금 현물 <- 금 현물 (2004-11 상장)
}

DEFAULT_BACKTEST_START = date(2012, 2, 29)
DEFAULT_BACKTEST_OUTPUT = Path("backtest_results.json")

# 주요 과거 시장 국면/위기 검증 구간 정의
CRISIS_EPISODES: Tuple[Dict[str, str], ...] = (
    {
        "id": "fed_2018_q4",
        "title": "2018 Q4 연준 긴축 급락장",
        "start_ym": "2018-09",
        "end_ym": "2018-12",
        "note": "단기 급락 조정(고용 안정) 구간에서의 방어력",
    },
    {
        "id": "covid_2020",
        "title": "2020 코로나 팬데믹 쇼크",
        "start_ym": "2020-01",
        "end_ym": "2020-06",
        "note": "실업률 급등 + 200일선 이탈(모듈 A 이중 잠금 발동) 및 V자 반등",
    },
    {
        "id": "inflation_2022",
        "title": "2022 인플레이션·금리인상 약세장",
        "start_ym": "2021-12",
        "end_ym": "2022-12",
        "note": "주식·채권 동반 하락장 속 모듈 B·C SGOV 대피 효과",
    },
    {
        "id": "bull_2023_2024",
        "title": "2023~2024 AI·금리 피크아웃 강세장",
        "start_ym": "2022-12",
        "end_ym": "2024-12",
        "note": "추세 강세장에서의 주식 60% 풀가동 수익 추종",
    },
)


def _fetch_fred_raw_csv() -> str:
    resp = requests.get(
        config.FRED_UNRATE_CSV_URL,
        timeout=config.HTTP_TIMEOUT_SECONDS,
        headers={"User-Agent": "core-module-portfolio-backtest/1.0"},
    )
    resp.raise_for_status()
    return resp.text


def _download_backtest_prices(
    start_date: date,
    end_date: date,
) -> Tuple[pd.DataFrame, Dict[str, str], List[str]]:
    """백테스트에 필요한 전체 티커와 프록시 티커의 수정종가(auto_adjust=True)를 수집·역산 연결한다."""
    # SMA200 + 12M 모멘텀 워밍업을 위해 start_date보다 500일 앞서 수집
    dl_start = start_date - timedelta(days=config.PRICE_LOOKBACK_CALENDAR_DAYS)
    end_exclusive = end_date + timedelta(days=1)

    all_tickers = list(
        dict.fromkeys(
            list(BACKTEST_HOLDING_TICKERS) + list(BACKTEST_PRE_INCEPTION_PROXIES.values())
        )
    )
    raw = yf.download(
        tickers=all_tickers,
        start=dl_start.isoformat(),
        end=end_exclusive.isoformat(),
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    closes = normalize_yfinance_close(raw, all_tickers)
    closes = closes.loc[closes.index <= pd.Timestamp(end_date)].sort_index()

    proxies_used: Dict[str, str] = {}
    proxy_notes: List[str] = []

    for target, proxy in BACKTEST_PRE_INCEPTION_PROXIES.items():
        if proxy not in closes.columns:
            raise DataValidationError(f"프록시 티커 '{proxy}' 데이터를 가져오지 못했습니다.")
        target_series = closes[target] if target in closes.columns else pd.Series(dtype=float)
        first_valid = target_series.first_valid_index()
        proxy_series = closes[proxy]
        if first_valid is None or first_valid.date() > start_date - timedelta(days=380):
            spliced, detail = _splice_with_proxy(target_series, proxy_series)
            closes[target] = spliced
            proxies_used[target] = proxy
            proxy_notes.append(f"{target} ← {proxy} ({detail})")

    # 필요한 보유 티커만 추출
    missing = [t for t in BACKTEST_HOLDING_TICKERS if t not in closes.columns]
    if missing:
        raise DataValidationError(f"백테스트 필수 티커 누락: {missing}")

    return closes[list(BACKTEST_HOLDING_TICKERS)].sort_index(), proxies_used, proxy_notes


def compute_performance_metrics(
    monthly_returns: Sequence[float],
    rf_monthly_returns: Optional[Sequence[float]] = None,
    dates: Optional[Sequence[str]] = None,
    turnovers: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """월간 수익률 시계열에서 핵심 퀀트 성과 지표(CAGR, MDD, 샤프, 소르티노, 칼마 등)를 계산한다."""
    rets = np.asarray(monthly_returns, dtype=float)
    n = len(rets)
    if n == 0:
        raise ValueError("성과 지표 계산용 월간 수익률이 비어 있습니다.")

    nav = np.concatenate(([1.0], np.cumprod(1.0 + rets)))
    total_return = float(nav[-1] - 1.0)
    years = n / 12.0
    cagr = float((nav[-1] ** (1.0 / years)) - 1.0) if years > 0 and nav[-1] > 0 else 0.0

    # 연환산 변동성
    ann_vol = float(np.std(rets, ddof=1) * math.sqrt(12.0)) if n > 1 else 0.0

    # 초과수익률 기반 샤프·소르티노
    if rf_monthly_returns is not None and len(rf_monthly_returns) == n:
        rf = np.asarray(rf_monthly_returns, dtype=float)
    else:
        rf = np.zeros(n, dtype=float)
    excess = rets - rf
    excess_std = float(np.std(excess, ddof=1)) if n > 1 else 0.0
    sharpe = float((np.mean(excess) / excess_std) * math.sqrt(12.0)) if excess_std > 1e-12 else 0.0

    downside = np.minimum(excess, 0.0)
    downside_dev = float(math.sqrt(np.mean(downside ** 2)))
    sortino = float((np.mean(excess) / downside_dev) * math.sqrt(12.0)) if downside_dev > 1e-12 else 0.0

    # 최대 낙폭(MDD) 및 발생 구간
    running_max = np.maximum.accumulate(nav)
    dd_curve = (nav / running_max) - 1.0
    mdd_idx = int(np.argmin(dd_curve))
    mdd = float(dd_curve[mdd_idx])
    peak_idx = int(np.argmax(nav[: mdd_idx + 1])) if mdd_idx > 0 else 0

    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-12 else 0.0
    win_rate = float(np.mean(rets > 0.0))
    best_month = float(np.max(rets))
    worst_month = float(np.min(rets))

    mdd_peak_date = dates[peak_idx] if dates and peak_idx < len(dates) else None
    mdd_trough_date = dates[mdd_idx] if dates and mdd_idx < len(dates) else None

    ann_turnover = (
        float(np.mean(turnovers) * 12.0)
        if turnovers is not None and len(turnovers) > 0
        else None
    )

    return {
        "months": n,
        "years": round(years, 2),
        "total_return": round(total_return, 6),
        "cagr": round(cagr, 6),
        "annualized_volatility": round(ann_vol, 6),
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "max_drawdown": round(mdd, 6),
        "mdd_peak_date": mdd_peak_date,
        "mdd_trough_date": mdd_trough_date,
        "calmar_ratio": round(calmar, 4),
        "win_rate": round(win_rate, 6),
        "best_month": round(best_month, 6),
        "worst_month": round(worst_month, 6),
        "annualized_turnover": round(ann_turnover, 6) if ann_turnover is not None else None,
    }


def _compute_one_way_turnover(
    prev_weights: Mapping[str, float],
    new_weights: Mapping[str, float],
) -> float:
    """직전 월말 비중 대비 신규 목표 비중의 편도 회전율(0.5 * sum(|w_new - w_old|))을 계산한다."""
    all_keys = set(prev_weights.keys()) | set(new_weights.keys())
    return 0.5 * sum(abs(new_weights.get(k, 0.0) - prev_weights.get(k, 0.0)) for k in all_keys)


def run_walk_forward_backtest(
    daily_closes: pd.DataFrame,
    unrate_full_series: pd.Series,
    start_date: date = DEFAULT_BACKTEST_START,
    end_date: Optional[date] = None,
    proxies_used: Optional[Mapping[str, str]] = None,
    proxy_notes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """순수 메모리 데이터 기반 월간 워크포워드 백테스트를 실행한다.

    규칙:
    - 각 월말 거래일 t에서 daily_closes[:t], monthly_closes[:t],
      UNRATE[<= compute_unrate_cutoff_month(t)]만 입력해 evaluate_portfolio()를 호출한다.
    - t 시점에 확정된 목표 비중 w_t로 다음 달 (t -> t+1) 실현 수익률을 계산한다.
    """
    monthly_all = resample_month_end(daily_closes).dropna(subset=list(BACKTEST_HOLDING_TICKERS))
    if len(monthly_all) < 15:
        raise DataValidationError("백테스트에 필요한 월말 데이터가 부족합니다.")

    # 실제 각 월 버킷의 마지막 거래일 매핑 (look-ahead 방지용 정확한 일봉 컷오프)
    daily_dates_by_month: Dict[Tuple[int, int], pd.Timestamp] = {}
    for ts in daily_closes.index:
        key = (ts.year, ts.month)
        daily_dates_by_month[key] = ts

    # 시작/종료 경계 필터링 (워밍업: 일봉 SMA200 및 월봉 13개월 확보)
    effective_end = end_date or daily_closes.index[-1].date()

    # 월말이 아직 완료되지 않은 당월 진행 중 버킷은 백테스트 완료 월말에서 제외
    # (마지막 거래일이 해당 월 25일 미만이면 미완료 월로 간주해 제외)
    valid_month_indices: List[int] = []
    for i, m_ts in enumerate(monthly_all.index):
        last_trade_ts = daily_dates_by_month.get((m_ts.year, m_ts.month))
        if last_trade_ts is None:
            continue
        trade_date = last_trade_ts.date()
        if trade_date < start_date or trade_date > effective_end:
            continue
        # 마지막 월이 아직 월말(25일 이후)에 도달하지 않았다면 미완료 월 제외
        if i == len(monthly_all.index) - 1 and trade_date.day < 25:
            continue
        # SMA200 및 12M 모멘텀 워밍업 확인
        if i < 12:
            continue
        sp500_slice = daily_closes["^GSPC"].loc[:last_trade_ts].dropna()
        if len(sp500_slice) < config.MODULE_A_SMA_WINDOW:
            continue
        valid_month_indices.append(i)

    if len(valid_month_indices) < 2:
        raise DataValidationError("유효한 백테스트 리밸런싱 월이 2개월 미만입니다.")

    # 각 월말 t에서 신호 산출 -> (t -> t+1) 수익률 적용
    strat_returns: List[float] = []
    voo_returns: List[float] = []
    bal_returns: List[float] = []
    rf_returns: List[float] = []
    turnovers: List[float] = []

    strat_nav = 1.0
    voo_nav = 1.0
    bal_nav = 1.0
    strat_peak = 1.0
    voo_peak = 1.0
    bal_peak = 1.0

    first_idx = valid_month_indices[0]
    first_m_ts = monthly_all.index[first_idx]
    first_trade_date = daily_dates_by_month[(first_m_ts.year, first_m_ts.month)].date()

    # 초기 시점(NAV = 1.0) 포인트 기록
    series_rows: List[Dict[str, Any]] = []
    nav_dates: List[str] = [first_trade_date.isoformat()]
    prev_weights: Optional[Dict[str, float]] = None

    regime_counts: Dict[str, int] = {}
    module_selection_counts: Dict[str, Dict[str, int]] = {
        "module_a": {},
        "module_b": {},
        "module_c": {},
    }

    # 먼저 첫 번째 시점의 초기 신호를 계산해 시계열 기준점으로 포함
    def _signal_at_index(idx_pos: int):
        m_ts = monthly_all.index[idx_pos]
        trade_ts = daily_dates_by_month[(m_ts.year, m_ts.month)]
        trade_dt = trade_ts.date()

        daily_slice = daily_closes.loc[:trade_ts]
        monthly_slice = monthly_all.iloc[: idx_pos + 1]
        cutoff_month = compute_unrate_cutoff_month(trade_dt)
        unrate_slice = unrate_full_series.loc[
            unrate_full_series.index <= pd.Timestamp(cutoff_month)
        ]

        res = evaluate_portfolio(
            daily_closes=daily_slice,
            monthly_closes=monthly_slice,
            unrate_monthly=unrate_slice,
            capital_krw=config.DEFAULT_CAPITAL_KRW,
        )
        weights = {item.ticker: item.weight for item in res.combined}
        return trade_dt, res, weights

    init_date, init_res, init_weights = _signal_at_index(first_idx)
    series_rows.append(
        {
            "date": init_date.isoformat(),
            "strategy_nav": 1.0,
            "voo_nav": 1.0,
            "balanced_60_40_nav": 1.0,
            "strategy_dd": 0.0,
            "voo_dd": 0.0,
            "balanced_dd": 0.0,
            "monthly_return": 0.0,
            "voo_monthly_return": 0.0,
            "balanced_monthly_return": 0.0,
            "turnover": 0.0,
            "regime": init_res.regime,
            "module_a": init_res.module_a.selected_ticker,
            "module_b": init_res.module_b.selected_ticker,
            "module_c": init_res.module_c.selected_ticker,
            "sp500_vs_sma200_pct": round(init_res.module_a.sp500_vs_sma200_pct, 6),
            "unrate_latest": round(init_res.module_a.unrate_latest, 2),
            "unrate_sma12": round(init_res.module_a.unrate_sma12, 2),
            "unrate_month": init_res.module_a.unrate_reference_month,
            "equity_pct": round(init_res.asset_class_weights.get("equity", 0.0), 4),
            "bond_pct": round(init_res.asset_class_weights.get("bond", 0.0), 4),
            "real_asset_pct": round(init_res.asset_class_weights.get("real_asset", 0.0), 4),
            "cash_pct": round(init_res.asset_class_weights.get("ultra_short_bond", 0.0), 4),
        }
    )

    current_res = init_res
    current_weights = init_weights
    prev_weights = dict(init_weights)

    for step in range(len(valid_month_indices) - 1):
        idx_t = valid_month_indices[step]
        idx_next = valid_month_indices[step + 1]

        # t 시점 신호 집계 (실제 투자 집행 기준)
        regime_counts[current_res.regime] = regime_counts.get(current_res.regime, 0) + 1
        module_selection_counts["module_a"][current_res.module_a.selected_ticker] = (
            module_selection_counts["module_a"].get(current_res.module_a.selected_ticker, 0) + 1
        )
        module_selection_counts["module_b"][current_res.module_b.selected_ticker] = (
            module_selection_counts["module_b"].get(current_res.module_b.selected_ticker, 0) + 1
        )
        module_selection_counts["module_c"][current_res.module_c.selected_ticker] = (
            module_selection_counts["module_c"].get(current_res.module_c.selected_ticker, 0) + 1
        )

        # (t -> t+1) 각 자산 실현 월간 수익률
        p_t = monthly_all.iloc[idx_t]
        p_next = monthly_all.iloc[idx_next]
        asset_rets = (p_next / p_t) - 1.0

        r_strat = float(sum(w * float(asset_rets[tkr]) for tkr, w in current_weights.items()))
        r_voo = float(asset_rets["VOO"])
        r_bal = float(0.60 * float(asset_rets["VOO"]) + 0.40 * float(asset_rets["IEF"]))
        r_rf = float(asset_rets["SGOV"])

        strat_nav *= 1.0 + r_strat
        voo_nav *= 1.0 + r_voo
        bal_nav *= 1.0 + r_bal

        strat_peak = max(strat_peak, strat_nav)
        voo_peak = max(voo_peak, voo_nav)
        bal_peak = max(bal_peak, bal_nav)

        strat_dd = (strat_nav / strat_peak) - 1.0
        voo_dd = (voo_nav / voo_peak) - 1.0
        bal_dd = (bal_nav / bal_peak) - 1.0

        # 다음 월말(t+1) 시점의 신규 리밸런싱 신호 산출
        next_date, next_res, next_weights = _signal_at_index(idx_next)
        # drifted weights 직후의 회전율 근사 (목표 비중 변화 기준)
        drifted_total = 1.0 + r_strat
        drifted_weights = {
            tkr: (w * (1.0 + float(asset_rets[tkr]))) / drifted_total
            for tkr, w in current_weights.items()
        }
        to = _compute_one_way_turnover(drifted_weights, next_weights)

        strat_returns.append(r_strat)
        voo_returns.append(r_voo)
        bal_returns.append(r_bal)
        rf_returns.append(r_rf)
        turnovers.append(to)
        nav_dates.append(next_date.isoformat())

        series_rows.append(
            {
                "date": next_date.isoformat(),
                "strategy_nav": round(strat_nav, 6),
                "voo_nav": round(voo_nav, 6),
                "balanced_60_40_nav": round(bal_nav, 6),
                "strategy_dd": round(strat_dd, 6),
                "voo_dd": round(voo_dd, 6),
                "balanced_dd": round(bal_dd, 6),
                "monthly_return": round(r_strat, 6),
                "voo_monthly_return": round(r_voo, 6),
                "balanced_monthly_return": round(r_bal, 6),
                "turnover": round(to, 6),
                "regime": next_res.regime,
                "module_a": next_res.module_a.selected_ticker,
                "module_b": next_res.module_b.selected_ticker,
                "module_c": next_res.module_c.selected_ticker,
                "sp500_vs_sma200_pct": round(next_res.module_a.sp500_vs_sma200_pct, 6),
                "unrate_latest": round(next_res.module_a.unrate_latest, 2),
                "unrate_sma12": round(next_res.module_a.unrate_sma12, 2),
                "unrate_month": next_res.module_a.unrate_reference_month,
                "equity_pct": round(next_res.asset_class_weights.get("equity", 0.0), 4),
                "bond_pct": round(next_res.asset_class_weights.get("bond", 0.0), 4),
                "real_asset_pct": round(next_res.asset_class_weights.get("real_asset", 0.0), 4),
                "cash_pct": round(next_res.asset_class_weights.get("ultra_short_bond", 0.0), 4),
            }
        )

        current_res = next_res
        current_weights = next_weights
        prev_weights = dict(next_weights)

    # 전체 기간 성과 지표
    summary = {
        "strategy": compute_performance_metrics(
            strat_returns, rf_returns, dates=nav_dates, turnovers=turnovers
        ),
        "voo": compute_performance_metrics(voo_returns, rf_returns, dates=nav_dates),
        "balanced_60_40": compute_performance_metrics(bal_returns, rf_returns, dates=nav_dates),
    }

    # 연도별 수익률 집계
    yearly_map: Dict[int, Dict[str, List[float]]] = {}
    for row in series_rows[1:]:
        yr = int(row["date"][:4])
        bucket = yearly_map.setdefault(yr, {"s": [], "v": [], "b": []})
        bucket["s"].append(row["monthly_return"])
        bucket["v"].append(row["voo_monthly_return"])
        bucket["b"].append(row["balanced_monthly_return"])

    yearly_returns: List[Dict[str, Any]] = []
    for yr in sorted(yearly_map.keys()):
        b = yearly_map[yr]
        s_ret = float(np.prod(1.0 + np.asarray(b["s"])) - 1.0)
        v_ret = float(np.prod(1.0 + np.asarray(b["v"])) - 1.0)
        bal_ret = float(np.prod(1.0 + np.asarray(b["b"])) - 1.0)
        yearly_returns.append(
            {
                "year": yr,
                "months": len(b["s"]),
                "strategy": round(s_ret, 6),
                "voo": round(v_ret, 6),
                "balanced_60_40": round(bal_ret, 6),
                "excess_vs_voo": round(s_ret - v_ret, 6),
                "excess_vs_60_40": round(s_ret - bal_ret, 6),
            }
        )

    # 주요 위기·국면 구간 성과 집계 (YYYY-MM 기준 매칭으로 월말 주말 오차 방지)
    episodes_out: List[Dict[str, Any]] = []
    for ep in CRISIS_EPISODES:
        sub_rows = [
            r for r in series_rows if ep["start_ym"] <= r["date"][:7] <= ep["end_ym"]
        ]
        # 기준 시작점(ep.start 직전 또는 첫 월) 포함해 누적 수익률·구간 MDD 산출
        if len(sub_rows) < 2:
            continue
        s_navs = np.asarray([r["strategy_nav"] for r in sub_rows], dtype=float)
        v_navs = np.asarray([r["voo_nav"] for r in sub_rows], dtype=float)
        b_navs = np.asarray([r["balanced_60_40_nav"] for r in sub_rows], dtype=float)

        def _sub_mdd(arr: np.ndarray) -> float:
            peak = np.maximum.accumulate(arr)
            return float(np.min((arr / peak) - 1.0))

        episodes_out.append(
            {
                "id": ep["id"],
                "title": ep["title"],
                "start": sub_rows[0]["date"],
                "end": sub_rows[-1]["date"],
                "note": ep["note"],
                "strategy_return": round(float(s_navs[-1] / s_navs[0] - 1.0), 6),
                "voo_return": round(float(v_navs[-1] / v_navs[0] - 1.0), 6),
                "balanced_return": round(float(b_navs[-1] / b_navs[0] - 1.0), 6),
                "strategy_mdd": round(_sub_mdd(s_navs), 6),
                "voo_mdd": round(_sub_mdd(v_navs), 6),
                "balanced_mdd": round(_sub_mdd(b_navs), 6),
                "avg_equity_pct": round(
                    float(np.mean([r["equity_pct"] for r in sub_rows[1:]])), 4
                ),
                "avg_cash_pct": round(
                    float(np.mean([r["cash_pct"] for r in sub_rows[1:]])), 4
                ),
            }
        )

    total_decisions = max(1, sum(regime_counts.values()))
    regime_distribution = [
        {
            "regime": k,
            "months": v,
            "ratio": round(v / total_decisions, 4),
        }
        for k, v in sorted(regime_counts.items(), key=lambda x: -x[1])
    ]

    return {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "period": {
            "start_date": series_rows[0]["date"],
            "end_date": series_rows[-1]["date"],
            "months": len(strat_returns),
            "years": round(len(strat_returns) / 12.0, 2),
        },
        "assumptions": {
            "rebalance_frequency": "매월 NYSE 최종 거래일 종가 기준 리밸런싱",
            "return_basis": "yfinance 배당 재투자 수정종가 (auto_adjust=True)",
            "lookahead_prevention": "FRED UNRATE 직전 월 확정치 시차 필터 적용, t월말 신호를 t→t+1월 수익률에 반영",
            "transaction_cost": "0% (세전·수수료 미반영 기준, 연평균 편도 회전율 별도 표기)",
            "proxies_used": dict(proxies_used or {}),
            "proxy_notes": list(proxy_notes or []),
        },
        "summary": summary,
        "regime_distribution": regime_distribution,
        "module_selection_counts": module_selection_counts,
        "crisis_episodes": episodes_out,
        "yearly_returns": yearly_returns,
        "series": series_rows,
    }


def _parse_date(raw: str) -> date:
    return datetime.strptime(raw, "%Y-%m-%d").date()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="코어-모듈 하이브리드 포트폴리오 월간 워크포워드 백테스트 실행기"
    )
    parser.add_argument(
        "--start",
        type=_parse_date,
        default=DEFAULT_BACKTEST_START,
        help=f"백테스트 시작 기준일 (YYYY-MM-DD, 기본값: {DEFAULT_BACKTEST_START.isoformat()})",
    )
    parser.add_argument(
        "--end",
        type=_parse_date,
        default=None,
        help="백테스트 종료 기준일 (YYYY-MM-DD, 미지정 시 최신 완료 월말)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_BACKTEST_OUTPUT,
        help=f"결과 JSON 저장 경로 (기본값: {DEFAULT_BACKTEST_OUTPUT})",
    )
    return parser


def run_backtest_cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    end_dt: date = args.end or date.today()

    try:
        daily_closes, proxies_used, proxy_notes = _download_backtest_prices(
            start_date=args.start,
            end_date=end_dt,
        )
        fred_csv = _fetch_fred_raw_csv()
        unrate_full = parse_fred_unrate_csv(fred_csv, as_of_date=end_dt + timedelta(days=60))
        payload = run_walk_forward_backtest(
            daily_closes=daily_closes,
            unrate_full_series=unrate_full,
            start_date=args.start,
            end_date=end_dt,
            proxies_used=proxies_used,
            proxy_notes=proxy_notes,
        )
    except (DataValidationError, ValueError, requests.RequestException) as exc:
        print(f"[백테스트 오류] {exc}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)

    s = payload["summary"]["strategy"]
    v = payload["summary"]["voo"]
    b = payload["summary"]["balanced_60_40"]
    p = payload["period"]

    print("=" * 78)
    print("  코어-모듈 하이브리드 포트폴리오 과거 백테스트 결과 요약")
    print("=" * 78)
    print(f"  기간: {p['start_date']} ~ {p['end_date']} ({p['months']}개월 / {p['years']}년)")
    print("-" * 78)
    print("  전략               |   CAGR  | 누적수익률 |    MDD   | 샤프  | 변동성")
    print(
        f"  코어-모듈 하이브리드 | {s['cagr']*100:+6.2f}% | {s['total_return']*100:+9.2f}% | "
        f"{s['max_drawdown']*100:7.2f}% | {s['sharpe_ratio']:5.2f} | {s['annualized_volatility']*100:5.2f}%"
    )
    print(
        f"  S&P 500 (VOO)      | {v['cagr']*100:+6.2f}% | {v['total_return']*100:+9.2f}% | "
        f"{v['max_drawdown']*100:7.2f}% | {v['sharpe_ratio']:5.2f} | {v['annualized_volatility']*100:5.2f}%"
    )
    print(
        f"  전통 60/40         | {b['cagr']*100:+6.2f}% | {b['total_return']*100:+9.2f}% | "
        f"{b['max_drawdown']*100:7.2f}% | {b['sharpe_ratio']:5.2f} | {b['annualized_volatility']*100:5.2f}%"
    )
    print("-" * 78)
    print(f"  연평균 편도 회전율 : {s['annualized_turnover']*100:.2f}%")
    print(f"  JSON 저장 경로     : {args.out.resolve()}")
    print("=" * 78)
    return 0


def main() -> None:
    sys.exit(run_backtest_cli())


if __name__ == "__main__":
    main()
