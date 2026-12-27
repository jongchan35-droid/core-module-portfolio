"""백테스트 엔진(backtest.py) 단위 테스트."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

from backtest import (
    BACKTEST_HOLDING_TICKERS,
    compute_performance_metrics,
    run_walk_forward_backtest,
)


def test_compute_performance_metrics_exact_values() -> None:
    # 12개월간 매월 +1% 일정 수익률, 무위험 0%
    rets = [0.01] * 12
    metrics = compute_performance_metrics(rets, rf_monthly_returns=[0.0] * 12)
    expected_total = (1.01 ** 12) - 1.0
    assert metrics["months"] == 12
    assert metrics["total_return"] == pytest.approx(expected_total, rel=1e-5)
    assert metrics["cagr"] == pytest.approx(expected_total, rel=1e-5)
    assert metrics["max_drawdown"] == pytest.approx(0.0)
    assert metrics["win_rate"] == pytest.approx(1.0)


def test_compute_performance_metrics_drawdown() -> None:
    # +10%, -20%, +5% -> NAV: 1.0 -> 1.1 -> 0.88 -> 0.924 -> MDD = 0.88/1.1 - 1 = -0.20
    rets = [0.10, -0.20, 0.05]
    dates = ["2024-01-31", "2024-02-29", "2024-03-31", "2024-04-30"]
    metrics = compute_performance_metrics(rets, dates=dates)
    assert metrics["max_drawdown"] == pytest.approx(-0.20, rel=1e-5)
    assert metrics["mdd_peak_date"] == "2024-02-29"
    assert metrics["mdd_trough_date"] == "2024-03-31"


def test_walk_forward_backtest_no_lookahead_and_schema() -> None:
    # 36개월(약 780 영업일) 합성 데이터 생성
    idx = pd.bdate_range("2020-01-02", "2023-12-29")
    n = len(idx)
    t = np.arange(n, dtype=float)

    daily = pd.DataFrame(
        {
            "^GSPC": 3000.0 * (1.0 + 0.0004 * t),
            "VOO": 300.0 * (1.0 + 0.00045 * t),
            "VXUS": 50.0 * (1.0 + 0.0002 * t),
            "QQQM": 100.0 * (1.0 + 0.0006 * t),
            "GLDM": 30.0 * (1.0 + 0.00015 * t),
            "IEF": 100.0 * (1.0 + 0.00005 * t),
            "TIP": 110.0 * (1.0 + 0.00008 * t),
            "VNQ": 80.0 * (1.0 + 0.0001 * t),
            "SGOV": 100.0 * (1.0 + 0.00012 * t),
        },
        index=idx,
    )
    assert set(daily.columns) == set(BACKTEST_HOLDING_TICKERS)

    unrate_idx = pd.date_range("2018-01-01", "2024-01-01", freq="MS")
    unrate = pd.Series([3.7] * len(unrate_idx), index=unrate_idx, name="UNRATE")

    res = run_walk_forward_backtest(
        daily_closes=daily,
        unrate_full_series=unrate,
        start_date=date(2021, 6, 30),
        end_date=date(2023, 12, 29),
    )

    assert res["period"]["months"] >= 24
    assert set(res["summary"].keys()) == {"strategy", "voo", "balanced_60_40"}
    assert len(res["series"]) == res["period"]["months"] + 1
    assert res["series"][0]["strategy_nav"] == pytest.approx(1.0)
    assert len(res["yearly_returns"]) >= 3

    # 모든 월의 실업률 기준월은 해당 리밸런싱 월보다 strictly 과거(Look-ahead 차단)
    for row in res["series"]:
        assert row["unrate_month"] < row["date"][:7]
