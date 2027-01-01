"""signal_engine 및 data_loader 핵심 로직 단위 테스트."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest
import requests

import config
from data_loader import (
    DataValidationError,
    MarketDataset,
    _splice_with_proxy,
    compute_unrate_cutoff_month,
    download_bls_unrate_series,
    download_fred_unrate_csv,
    fetch_fred_unrate,
    is_nyse_month_end_trading_day,
    normalize_yfinance_close,
    parse_bls_unrate_json,
    parse_fred_unrate_csv,
    resample_month_end,
    validate_price_data,
)
from main import run_cli
from reporter import build_signal_payload
from signal_engine import (
    compute_momentum_detail,
    evaluate_module_a,
    evaluate_momentum_module,
    evaluate_portfolio,
)


def _make_daily_series(
    values: list[float],
    end_date: str = "2024-06-28",
) -> pd.Series:
    idx = pd.bdate_range(end=end_date, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


def _make_monthly_series(
    values: list[float],
    end_month: str = "2024-06-30",
) -> pd.Series:
    try:
        idx = pd.date_range(end=end_month, periods=len(values), freq="ME")
    except ValueError:
        idx = pd.date_range(end=end_month, periods=len(values), freq="M")
    return pd.Series(values, index=idx, dtype=float)


def _make_unrate_series(
    values: list[float],
    end_month_start: str = "2024-05-01",
) -> pd.Series:
    idx = pd.date_range(end=end_month_start, periods=len(values), freq="MS")
    return pd.Series(values, index=idx, dtype=float, name="UNRATE")


# =============================================================================
# 1. 모듈 A (거시+가격 이중 잠금 AND 조건) 4가지 조합 테스트
# =============================================================================
class TestModuleA:
    def test_both_true_triggers_sgov_defense(self) -> None:
        # 200일선 하회(True) AND 실업률 > SMA12(True) -> SGOV
        sp500 = _make_daily_series([100.0] * 199 + [80.0])
        unrate = _make_unrate_series([3.5] * 11 + [5.5], end_month_start="2020-04-01")
        sig = evaluate_module_a(sp500, unrate)
        assert sig.price_condition_triggered is True
        assert sig.macro_condition_triggered is True
        assert sig.is_defensive is True
        assert sig.selected_ticker == "SGOV"
        assert sig.unrate_reference_month == "2020-04"

    def test_price_true_macro_false_keeps_qqqm(self) -> None:
        # 200일선 하회(True) AND 실업률 안정(False) -> QQQM 유지 (2022년 상반기 시나리오)
        sp500 = _make_daily_series([100.0] * 199 + [80.0])
        unrate = _make_unrate_series([5.0] * 11 + [3.6], end_month_start="2022-05-01")
        sig = evaluate_module_a(sp500, unrate)
        assert sig.price_condition_triggered is True
        assert sig.macro_condition_triggered is False
        assert sig.is_defensive is False
        assert sig.selected_ticker == "QQQM"

    def test_price_false_macro_true_keeps_qqqm(self) -> None:
        # 200일선 상회(False) AND 실업률 상승(True) -> QQQM 유지 (2020-05 반등 시나리오)
        sp500 = _make_daily_series([100.0] * 199 + [120.0])
        unrate = _make_unrate_series([3.5] * 11 + [14.8], end_month_start="2020-04-01")
        sig = evaluate_module_a(sp500, unrate)
        assert sig.price_condition_triggered is False
        assert sig.macro_condition_triggered is True
        assert sig.is_defensive is False
        assert sig.selected_ticker == "QQQM"

    def test_both_false_keeps_qqqm(self) -> None:
        # 200일선 상회(False) AND 실업률 안정(False) -> QQQM 유지
        sp500 = _make_daily_series([100.0] * 199 + [120.0])
        unrate = _make_unrate_series([4.0] * 11 + [3.8], end_month_start="2024-05-01")
        sig = evaluate_module_a(sp500, unrate)
        assert sig.price_condition_triggered is False
        assert sig.macro_condition_triggered is False
        assert sig.is_defensive is False
        assert sig.selected_ticker == "QQQM"

    def test_exact_boundary_equality_is_false(self) -> None:
        # 정확히 같을 때: close < sma200 (False), unrate > sma12 (False)
        sp500 = _make_daily_series([100.0] * 200)
        unrate = _make_unrate_series([4.0] * 12)
        sig = evaluate_module_a(sp500, unrate)
        assert sig.price_condition_triggered is False
        assert sig.macro_condition_triggered is False
        assert sig.selected_ticker == "QQQM"


# =============================================================================
# 2. 모듈 B / 모듈 C 모멘텀 스코어 및 허들 판정 테스트
# =============================================================================
class TestMomentumModules:
    def test_momentum_score_exact_formula(self) -> None:
        # 인덱스: -13(12M전)=100, -7(6M전)=110, -4(3M전)=120, -1(현재)=132
        prices = [100.0] * 13
        prices[0] = 100.0   # 12M 전
        prices[6] = 110.0   # 6M 전
        prices[9] = 120.0   # 3M 전
        prices[12] = 132.0  # 현재
        s = _make_monthly_series(prices)
        detail = compute_momentum_detail(s, "VOO")
        expected_3m = 132.0 / 120.0 - 1.0  # 0.10
        expected_6m = 132.0 / 110.0 - 1.0  # 0.20
        expected_12m = 132.0 / 100.0 - 1.0  # 0.32
        expected_score = (expected_3m + expected_6m + expected_12m) / 3.0
        assert detail.r_3m == pytest.approx(expected_3m)
        assert detail.r_6m == pytest.approx(expected_6m)
        assert detail.r_12m == pytest.approx(expected_12m)
        assert detail.score == pytest.approx(expected_score)

    def test_module_b_selects_top_candidate_above_hurdle(self) -> None:
        df = pd.DataFrame(
            {
                "VOO": _make_monthly_series(np.linspace(100, 125, 13).tolist()),
                "VXUS": _make_monthly_series(np.linspace(100, 110, 13).tolist()),
                "SGOV": _make_monthly_series(np.linspace(100, 104, 13).tolist()),
            }
        )
        sig = evaluate_momentum_module(
            monthly_closes=df,
            module_name="module_b",
            candidates=config.MODULE_B_CANDIDATES,
            hurdle_ticker=config.MODULE_B_HURDLE_TICKER,
            weight=config.MODULE_B_WEIGHT,
        )
        assert sig.selected_ticker == "VOO"
        assert sig.is_defensive is False

    def test_module_b_falls_back_to_sgov_when_equal_or_below(self) -> None:
        # 동점(==)인 경우에도 '초과(>)'가 아니므로 SGOV 대피
        same_curve = np.linspace(100, 105, 13).tolist()
        df = pd.DataFrame(
            {
                "VOO": _make_monthly_series(same_curve),
                "VXUS": _make_monthly_series(np.linspace(100, 95, 13).tolist()),
                "SGOV": _make_monthly_series(same_curve),
            }
        )
        sig = evaluate_momentum_module(
            monthly_closes=df,
            module_name="module_b",
            candidates=config.MODULE_B_CANDIDATES,
            hurdle_ticker=config.MODULE_B_HURDLE_TICKER,
            weight=config.MODULE_B_WEIGHT,
        )
        assert sig.selected_ticker == "SGOV"
        assert sig.is_defensive is True

    def test_module_c_selects_best_defensive_asset(self) -> None:
        df = pd.DataFrame(
            {
                "IEF": _make_monthly_series(np.linspace(100, 98, 13).tolist()),
                "TIP": _make_monthly_series(np.linspace(100, 112, 13).tolist()),
                "VNQ": _make_monthly_series(np.linspace(100, 102, 13).tolist()),
                "SGOV": _make_monthly_series(np.linspace(100, 104, 13).tolist()),
            }
        )
        sig = evaluate_momentum_module(
            monthly_closes=df,
            module_name="module_c",
            candidates=config.MODULE_C_CANDIDATES,
            hurdle_ticker=config.MODULE_C_HURDLE_TICKER,
            weight=config.MODULE_C_WEIGHT,
        )
        assert sig.selected_ticker == "TIP"
        assert sig.is_defensive is False


# =============================================================================
# 3. 전체 포트폴리오 계좌 합산 및 비중 정합성 테스트
# =============================================================================
class TestPortfolioAggregation:
    def test_weights_sum_to_exact_account_and_total_targets(self) -> None:
        # 2022-06 스타일: 모듈 A QQQM 유지, 모듈 B/C SGOV 대피 -> 주식 45% / 초단기채 30%
        daily = pd.DataFrame({"^GSPC": _make_daily_series([100.0] * 199 + [85.0])})
        monthly = pd.DataFrame(
            {
                "VOO": _make_monthly_series(np.linspace(100, 85, 13).tolist()),
                "VXUS": _make_monthly_series(np.linspace(100, 82, 13).tolist()),
                "IEF": _make_monthly_series(np.linspace(100, 88, 13).tolist()),
                "TIP": _make_monthly_series(np.linspace(100, 91, 13).tolist()),
                "VNQ": _make_monthly_series(np.linspace(100, 86, 13).tolist()),
                "SGOV": _make_monthly_series(np.linspace(100, 101, 13).tolist()),
            }
        )
        unrate = _make_unrate_series([5.0] * 11 + [3.6], end_month_start="2022-05-01")
        res = evaluate_portfolio(daily, monthly, unrate, capital_krw=100_000_000)

        direct_sum = sum(x.weight for x in res.direct_account)
        tax_sum = sum(x.weight for x in res.tax_advantaged_account)
        combined_sum = sum(x.weight for x in res.combined)

        assert direct_sum == pytest.approx(0.70)
        assert tax_sum == pytest.approx(0.30)
        assert combined_sum == pytest.approx(1.00)
        assert res.asset_class_weights["equity"] == pytest.approx(0.45)
        assert res.asset_class_weights["ultra_short_bond"] == pytest.approx(0.30)
        assert res.asset_class_weights["real_asset"] == pytest.approx(0.15)
        assert res.asset_class_weights["bond"] == pytest.approx(0.10)

        # 절세계좌는 SGOV 30% 단일 합산
        assert len(res.tax_advantaged_account) == 1
        assert res.tax_advantaged_account[0].ticker == "SGOV"
        assert res.tax_advantaged_account[0].weight == pytest.approx(0.30)
        assert res.tax_advantaged_account[0].amount_krw == 30_000_000


# =============================================================================
# 4. 데이터 로더 방어 검증, MultiIndex 정규화, FRED 시차 차단 테스트
# =============================================================================
class TestDataLoaderSafeguards:
    def test_normalize_multiindex_price_first(self) -> None:
        cols = pd.MultiIndex.from_product([["Close", "Volume"], ["VOO", "SGOV"]])
        raw = pd.DataFrame(
            [[400.0, 100.0, 1000, 2000], [405.0, 100.1, 1100, 2100]],
            index=pd.date_range("2024-06-27", periods=2),
            columns=cols,
        )
        norm = normalize_yfinance_close(raw, ["VOO", "SGOV"])
        assert list(norm.columns) == ["VOO", "SGOV"]
        assert norm.loc[pd.Timestamp("2024-06-28"), "VOO"] == 405.0

    def test_normalize_multiindex_ticker_first(self) -> None:
        cols = pd.MultiIndex.from_product([["VOO", "SGOV"], ["Close", "Volume"]])
        raw = pd.DataFrame(
            [[400.0, 1000, 100.0, 2000]],
            index=pd.date_range("2024-06-28", periods=1),
            columns=cols,
        )
        norm = normalize_yfinance_close(raw, ["VOO", "SGOV"])
        assert set(norm.columns) == {"VOO", "SGOV"}

    def test_validate_raises_on_missing_ticker(self) -> None:
        df = pd.DataFrame({"VOO": _make_daily_series([100.0] * 270)})
        with pytest.raises(DataValidationError, match="누락"):
            validate_price_data(df, ["VOO", "SGOV"], date(2024, 6, 28))

    def test_validate_raises_on_insufficient_trading_days(self) -> None:
        df = pd.DataFrame({"VOO": _make_daily_series([100.0] * 259)})
        with pytest.raises(DataValidationError, match="부족"):
            validate_price_data(df, ["VOO"], date(2024, 6, 28))

    def test_validate_raises_on_stale_data_over_7_days(self) -> None:
        df = pd.DataFrame(
            {"VOO": _make_daily_series([100.0] * 270, end_date="2024-06-20")}
        )
        with pytest.raises(DataValidationError, match="지연"):
            validate_price_data(df, ["VOO"], date(2024, 6, 28))

    def test_fred_lookahead_bias_filter(self) -> None:
        # 2020-05-29 기준 -> 2020-05 데이터는 미래 정보이므로 차단되고 2020-04까지만 포함되어야 함
        rows = ["observation_date,UNRATE"]
        months = pd.date_range("2019-01-01", "2020-06-01", freq="MS")
        for m in months:
            val = 14.8 if m == pd.Timestamp("2020-04-01") else (
                13.2 if m == pd.Timestamp("2020-05-01") else 3.6
            )
            rows.append(f"{m.strftime('%Y-%m-%d')},{val}")
        csv_text = "\n".join(rows)

        series = parse_fred_unrate_csv(csv_text, as_of_date=date(2020, 5, 29))
        assert series.index[-1] == pd.Timestamp("2020-04-01")
        assert series.iloc[-1] == pytest.approx(14.8)

    def test_unrate_cutoff_early_month_vs_month_end(self) -> None:
        # 2024-06-28 (월말) -> 2024-05 확정치 허용
        assert compute_unrate_cutoff_month(date(2024, 6, 28)) == date(2024, 5, 1)
        # 2024-06-03 (6월 첫 금요일 6월 7일 이전) -> 2024-04까지만 허용
        assert compute_unrate_cutoff_month(date(2024, 6, 3)) == date(2024, 4, 1)

    def test_resample_month_end_works(self) -> None:
        df = pd.DataFrame({"VOO": _make_daily_series([100.0] * 270, end_date="2024-06-28")})
        monthly = resample_month_end(df)
        assert len(monthly) >= 12
        assert monthly.index[-1].month == 6

    def test_splice_with_proxy_preserves_returns_without_jump(self) -> None:
        # 프록시는 매일 1%씩 상승, 대상은 마지막 4일만 존재하며 스케일이 2배 다른 상황
        idx = pd.bdate_range("2020-05-20", periods=8)
        proxy = pd.Series([100.0 * (1.01 ** i) for i in range(8)], index=idx)
        target = pd.Series([200.0 * (1.01 ** i) for i in range(4)], index=idx[4:])
        spliced, note = _splice_with_proxy(target, proxy)
        assert len(spliced) == 8
        # 연결 지점(idx[3] -> idx[4]) 수익률도 정확히 1% 유지
        jump_return = spliced.iloc[4] / spliced.iloc[3] - 1.0
        assert jump_return == pytest.approx(0.01, rel=1e-6)
        assert "역산 연결" in note

    def test_nyse_eom_check_and_cli_skip(self) -> None:
        is_eom_ok, last_day = is_nyse_month_end_trading_day(date(2024, 6, 28))
        assert is_eom_ok is True
        assert last_day == date(2024, 6, 28)

        is_eom_no, last_day2 = is_nyse_month_end_trading_day(date(2024, 6, 27))
        assert is_eom_no is False
        assert last_day2 == date(2024, 6, 28)

        # --check-eom으로 월말 아닌 날짜 실행 시 종료 코드 0 스킵
        rc = run_cli(["--as-of", "2024-06-27", "--check-eom"])
        assert rc == 0

    def test_json_payload_contains_all_required_fields(self) -> None:
        daily = pd.DataFrame({"^GSPC": _make_daily_series([100.0] * 200)})
        monthly = pd.DataFrame(
            {
                "VOO": _make_monthly_series(np.linspace(100, 120, 13).tolist()),
                "VXUS": _make_monthly_series(np.linspace(100, 110, 13).tolist()),
                "IEF": _make_monthly_series(np.linspace(100, 102, 13).tolist()),
                "TIP": _make_monthly_series(np.linspace(100, 106, 13).tolist()),
                "VNQ": _make_monthly_series(np.linspace(100, 101, 13).tolist()),
                "SGOV": _make_monthly_series(np.linspace(100, 104, 13).tolist()),
            }
        )
        unrate = _make_unrate_series([4.0] * 12)
        ds = MarketDataset(
            as_of_date=date(2024, 6, 28),
            daily_closes=daily,
            monthly_closes=monthly,
            unrate_series=unrate,
            price_data_latest=date(2024, 6, 28),
        )
        res = evaluate_portfolio(daily, monthly, unrate, capital_krw=100_000_000)
        payload = build_signal_payload(ds, res, capital_krw=100_000_000)

        for key in (
            "generated_at",
            "as_of_date",
            "price_data_latest",
            "regime",
            "capital_krw",
            "signals",
            "allocations",
        ):
            assert key in payload
        assert set(payload["signals"].keys()) == {"module_a", "module_b", "module_c"}
        assert set(payload["allocations"].keys()) == {
            "direct_account_70pct",
            "tax_advantaged_30pct",
            "combined_100pct",
        }

    def test_fred_download_retries_on_timeout_then_succeeds(self) -> None:
        ok_resp = MagicMock()
        ok_resp.text = "observation_date,UNRATE\n2024-05-01,3.9\n"
        ok_resp.raise_for_status.return_value = None

        with patch(
            "data_loader.requests.get",
            side_effect=[requests.ReadTimeout("timeout 1"), requests.ReadTimeout("timeout 2"), ok_resp],
        ) as mock_get, patch("data_loader.time.sleep") as mock_sleep:
            text = download_fred_unrate_csv(max_retries=4, backoff_seconds=1.0)

        assert "UNRATE" in text
        assert mock_get.call_count == 3
        assert mock_sleep.call_count == 2

    def test_fred_download_raises_after_max_retries(self) -> None:
        with patch(
            "data_loader.requests.get",
            side_effect=requests.ReadTimeout("persistent timeout"),
        ) as mock_get, patch("data_loader.time.sleep"):
            with pytest.raises(DataValidationError, match="3회 시도"):
                download_fred_unrate_csv(max_retries=3, backoff_seconds=0.1)
        assert mock_get.call_count == 3

    def test_parse_bls_unrate_json_and_skip_m13(self) -> None:
        payload = {
            "status": "REQUEST_SUCCEEDED",
            "Results": {
                "series": [
                    {
                        "seriesID": "LNS14000000",
                        "data": [
                            {"year": "2024", "period": "M13", "value": "4.0"},
                            {"year": "2024", "period": "M06", "value": "4.1"},
                            {"year": "2024", "period": "M05", "value": "4.0"},
                            {"year": "2024", "period": "M04", "value": "3.9"},
                        ],
                    }
                ]
            },
        }
        s = parse_bls_unrate_json(payload)
        assert len(s) == 3
        assert s.index[-1] == pd.Timestamp("2024-06-01")
        assert s.iloc[-1] == pytest.approx(4.1)

    def test_fetch_fred_unrate_falls_back_to_bls_with_lookahead_guard(self) -> None:
        months = pd.date_range("2023-01-01", "2024-06-01", freq="MS")
        bls_data = [
            {"year": str(m.year), "period": f"M{m.month:02d}", "value": "4.1" if m.month == 6 and m.year == 2024 else "3.9"}
            for m in months
        ]
        mock_post_resp = MagicMock()
        mock_post_resp.raise_for_status.return_value = None
        mock_post_resp.json.return_value = {
            "status": "REQUEST_SUCCEEDED",
            "Results": {"series": [{"seriesID": "LNS14000000", "data": bls_data}]},
        }

        with patch(
            "data_loader.download_fred_unrate_csv",
            side_effect=DataValidationError("FRED timeout"),
        ), patch("data_loader.requests.post", return_value=mock_post_resp):
            series = fetch_fred_unrate(as_of_date=date(2024, 6, 28))

        # 2024-06-28 기준 -> 2024-06 미래 데이터는 차단되고 2024-05까지만 남아야 함
        assert series.index[-1] == pd.Timestamp("2024-05-01")
        assert series.iloc[-1] == pytest.approx(3.9)

    def test_download_bls_chunks_over_10_years(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.side_effect = [
            {
                "status": "REQUEST_SUCCEEDED",
                "Results": {"series": [{"seriesID": "LNS14000000", "data": [{"year": "2015", "period": "M01", "value": "5.7"}]}]},
            },
            {
                "status": "REQUEST_SUCCEEDED",
                "Results": {"series": [{"seriesID": "LNS14000000", "data": [{"year": "2024", "period": "M05", "value": "4.0"}]}]},
            },
        ]
        with patch("data_loader.requests.post", return_value=mock_resp) as mock_post:
            series = download_bls_unrate_series(start_year=2010, end_year=2026)

        assert mock_post.call_count == 2
        assert len(series) == 2

