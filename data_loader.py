"""시장 가격(yfinance), 거시 지표(FRED UNRATE), NYSE 거래일 캘린더 수집 및 무결성 검증 모듈."""

from __future__ import annotations

import calendar
import io
import sys
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import pandas_market_calendars as mcal
import requests
import yfinance as yf

import config


class DataValidationError(RuntimeError):
    """데이터 누락, 기간 부족, 지연 등 무결성 검증 실패 시 발생하는 예외."""


@dataclass(frozen=True)
class MarketDataset:
    """신호 엔진에 전달할 검증 완료 데이터 번들."""

    as_of_date: date
    daily_closes: pd.DataFrame
    monthly_closes: pd.DataFrame
    unrate_series: pd.Series
    price_data_latest: date
    proxies_used: Dict[str, str] = field(default_factory=dict)
    data_notes: List[str] = field(default_factory=list)


def get_nyse_last_trading_day(year: int, month: int) -> date:
    """지정한 연·월의 NYSE 월말 최종 거래일을 반환한다."""
    nyse = mcal.get_calendar(config.NYSE_CALENDAR_NAME)
    month_start = date(year, month, 1)
    last_day_num = calendar.monthrange(year, month)[1]
    month_end = date(year, month, last_day_num)
    valid_days = nyse.valid_days(
        start_date=month_start.isoformat(),
        end_date=month_end.isoformat(),
    )
    if len(valid_days) == 0:
        raise DataValidationError(
            f"{year:04d}-{month:02d} NYSE 거래일 캘린더를 조회할 수 없습니다."
        )
    return valid_days[-1].date()


def is_nyse_month_end_trading_day(target_date: date) -> Tuple[bool, date]:
    """대상 날짜가 NYSE 월말 최종 거래일인지 여부와 해당 월의 최종 거래일을 반환한다."""
    last_trading_day = get_nyse_last_trading_day(target_date.year, target_date.month)
    return (target_date == last_trading_day), last_trading_day


def normalize_yfinance_close(raw: pd.DataFrame, tickers: Iterable[str]) -> pd.DataFrame:
    """yfinance.download() 반환 DataFrame(MultiIndex/단일 컬럼 모두)을 단일 티커 컬럼 Close DataFrame으로 정규화한다."""
    ticker_list = list(tickers)
    if raw is None or raw.empty:
        raise DataValidationError(
            f"yfinance에서 데이터를 받지 못했습니다. 요청 티커: {ticker_list}"
        )

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = set(raw.columns.get_level_values(0))
        level_1 = set(raw.columns.get_level_values(1))
        if "Close" in level_0:
            closes = raw["Close"].copy()
        elif "Close" in level_1:
            closes = raw.xs("Close", axis=1, level=1).copy()
        else:
            raise DataValidationError(
                f"yfinance MultiIndex 데이터에 'Close' 컬럼이 없습니다. 컬럼: {list(raw.columns)}"
            )
    else:
        if "Close" in raw.columns:
            if len(ticker_list) != 1:
                raise DataValidationError(
                    f"단일 컬럼 DataFrame이지만 복수 티커({ticker_list})가 요청되었습니다."
                )
            closes = raw[["Close"]].copy()
            closes.columns = [ticker_list[0]]
        else:
            closes = raw.copy()

    if isinstance(closes, pd.Series):
        if len(ticker_list) != 1:
            raise DataValidationError("Series 반환 시 단일 티커만 허용됩니다.")
        closes = closes.to_frame(name=ticker_list[0])

    # 인덱스 정규화 (timezone 제거 및 오름차순 정렬)
    idx = pd.to_datetime(closes.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    closes.index = idx.normalize()
    closes = closes.sort_index()
    closes = closes[~closes.index.duplicated(keep="last")]
    return closes


def resample_month_end(daily_closes: pd.DataFrame) -> pd.DataFrame:
    """일봉 종가를 월말 종가로 리샘플링한다. pandas 최신('ME') 우선, 구버전('M') 폴백."""
    try:
        monthly = daily_closes.resample("ME").last()
    except (ValueError, KeyError):
        monthly = daily_closes.resample("M").last()
    return monthly.dropna(how="all")


def _download_raw_closes(
    tickers: List[str],
    start_date: date,
    end_date_inclusive: date,
) -> pd.DataFrame:
    """auto_adjust=True 강제 적용하여 yfinance 수정종가를 수집한다."""
    # yfinance end 파라미터는 exclusive이므로 +1일
    end_exclusive = end_date_inclusive + timedelta(days=1)
    raw = yf.download(
        tickers=tickers,
        start=start_date.isoformat(),
        end=end_exclusive.isoformat(),
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    closes = normalize_yfinance_close(raw, tickers)
    cutoff_ts = pd.Timestamp(end_date_inclusive)
    closes = closes.loc[closes.index <= cutoff_ts]
    return closes


def _splice_with_proxy(
    target_series: pd.Series,
    proxy_series: pd.Series,
) -> Tuple[pd.Series, str]:
    """대상 티커의 상장 전 구간을 프록시 티커의 수익률로 역산 연결(back-splice)한다."""
    proxy_clean = proxy_series.dropna()
    target_clean = target_series.dropna()

    if proxy_clean.empty:
        return target_clean, "프록시 데이터 없음"

    if target_clean.empty:
        return proxy_clean.copy(), "대상 티커 상장 전 — 전 구간 프록시 대체"

    first_target_date = target_clean.index[0]
    first_target_price = float(target_clean.iloc[0])

    # 겹치는 첫 거래일(또는 직전 거래일) 기준으로 프록시 가격 스케일을 대상 티커 첫 가격에 맞춤
    if first_target_date in proxy_clean.index:
        anchor_proxy_price = float(proxy_clean.loc[first_target_date])
    else:
        prior_proxy = proxy_clean.loc[proxy_clean.index < first_target_date]
        if prior_proxy.empty:
            return target_clean, "프록시 선행 구간 없음"
        anchor_proxy_price = float(prior_proxy.iloc[-1])

    scale = first_target_price / anchor_proxy_price
    pre_part = proxy_clean.loc[proxy_clean.index < first_target_date] * scale
    combined = pd.concat([pre_part, target_clean]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    note = (
        f"상장일({first_target_date.date().isoformat()}) 이전 구간을 "
        f"프록시 수익률로 역산 연결"
    )
    return combined, note


def validate_price_data(
    daily_closes: pd.DataFrame,
    required_tickers: Iterable[str],
    as_of_date: date,
    min_trading_days: int = config.MIN_TRADING_DAYS,
    max_stale_days: int = config.MAX_DATA_STALE_DAYS,
) -> date:
    """가격 데이터 무결성 및 신선도를 검증한다.

    검증 항목:
    1) 요청 티커 누락 여부
    2) 각 티커의 유효 거래일 수 >= min_trading_days (기본 260일)
    3) 각 티커 최신 거래일이 기준일 대비 max_stale_days (기본 7일) 이내인지 여부
    """
    required = list(required_tickers)
    missing = [t for t in required if t not in daily_closes.columns]
    if missing:
        raise DataValidationError(f"요청 티커가 누락되었습니다: {missing}")

    latest_dates: List[date] = []
    for ticker in required:
        series = daily_closes[ticker].dropna()
        if series.empty:
            raise DataValidationError(f"티커 '{ticker}'의 유효한 가격 데이터가 없습니다.")

        n_days = len(series)
        if n_days < min_trading_days:
            raise DataValidationError(
                f"티커 '{ticker}'의 유효 거래일 수가 부족합니다: "
                f"{n_days}일 (최소 {min_trading_days}일 필요, 기준일: {as_of_date.isoformat()})"
            )

        ticker_latest = series.index[-1].date()
        lag_days = (as_of_date - ticker_latest).days
        if lag_days > max_stale_days:
            raise DataValidationError(
                f"티커 '{ticker}'의 데이터가 기준일 대비 {lag_days}일 지연되었습니다 "
                f"(최신 데이터: {ticker_latest.isoformat()}, 기준일: {as_of_date.isoformat()}, "
                f"허용 최대 지연: {max_stale_days}일)"
            )
        if lag_days < 0:
            raise DataValidationError(
                f"티커 '{ticker}'에 기준일({as_of_date.isoformat()}) 이후의 미래 데이터"
                f"({ticker_latest.isoformat()})가 포함되어 있습니다."
            )
        latest_dates.append(ticker_latest)

    return min(latest_dates)


def _first_friday_of_month(year: int, month: int) -> date:
    """해당 연·월의 첫 번째 금요일 날짜를 반환한다 (BLS 고용보고서 통상 공표일)."""
    first_day = date(year, month, 1)
    # weekday(): Monday=0 ... Friday=4
    days_until_friday = (4 - first_day.weekday()) % 7
    return first_day + timedelta(days=days_until_friday)


def compute_unrate_cutoff_month(as_of_date: date) -> date:
    """시차(Look-ahead Bias) 차단을 위한 FRED UNRATE 허용 최대 기준월(해당 월 1일)을 계산한다.

    미국 BLS 실업률(M월 기준치)은 통상 M+1월 첫 번째 금요일에 공표된다.
    따라서 기준일(as_of_date)이 속한 월(M)의 실업률은 월말 시점에도 아직 미공표 상태이므로,
    월말 실행 시 직전 월(M-1) 확정치까지만 허용한다.
    만약 기준일이 M월 첫 번째 금요일 이전(월초)이라면 M-2월까지만 허용한다.
    """
    first_of_month = date(as_of_date.year, as_of_date.month, 1)
    first_friday = _first_friday_of_month(as_of_date.year, as_of_date.month)

    # 직전 월 1일 (M-1)
    prev_month_last_day = first_of_month - timedelta(days=1)
    prev_month_first = date(prev_month_last_day.year, prev_month_last_day.month, 1)

    if as_of_date >= first_friday:
        return prev_month_first

    # 월초(첫 금요일 이전)에는 M-1 확정치도 미공표 가능 -> M-2월까지만 허용
    two_months_ago_last = prev_month_first - timedelta(days=1)
    return date(two_months_ago_last.year, two_months_ago_last.month, 1)


def _apply_unrate_lookahead_and_validate(series: pd.Series, as_of_date: date) -> pd.Series:
    """실업률 시계열에 시차(Look-ahead Bias) 차단 필터링과 기간·신선도 검증을 적용한다."""
    cutoff_month = compute_unrate_cutoff_month(as_of_date)
    filtered = series.dropna().sort_index()
    filtered = filtered[~filtered.index.duplicated(keep="last")]
    filtered = filtered.loc[filtered.index <= pd.Timestamp(cutoff_month)]
    filtered.name = config.MODULE_A_MACRO_SERIES_ID

    if len(filtered) < config.MODULE_A_MACRO_SMA_MONTHS:
        raise DataValidationError(
            f"실업률(UNRATE) 데이터가 부족합니다: {len(filtered)}개월 "
            f"(최소 {config.MODULE_A_MACRO_SMA_MONTHS}개월 필요, 기준일: {as_of_date.isoformat()})"
        )

    latest_obs_date = filtered.index[-1].date()
    # 월간 지표이므로 허용 기준월 대비 2개월(65일) 이상 지연 시 이상으로 간주
    if (cutoff_month - latest_obs_date).days > 65:
        raise DataValidationError(
            f"실업률(UNRATE) 데이터가 과도하게 지연되었습니다 "
            f"(최신 기준월: {latest_obs_date.strftime('%Y-%m')}, "
            f"기대 기준월: {cutoff_month.strftime('%Y-%m')})"
        )

    return filtered


def _parse_fred_csv_raw(csv_text: str) -> pd.Series:
    """FRED UNRATE CSV 텍스트를 필터링 없이 전체 월간 시계열로 파싱한다."""
    df = pd.read_csv(io.StringIO(csv_text))
    if df.shape[1] < 2:
        raise DataValidationError("FRED UNRATE CSV 형식이 올바르지 않습니다.")

    date_col = df.columns[0]
    value_col = (
        config.MODULE_A_MACRO_SERIES_ID
        if config.MODULE_A_MACRO_SERIES_ID in df.columns
        else df.columns[1]
    )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[date_col, value_col]).sort_values(date_col)

    series = pd.Series(
        data=df[value_col].astype(float).values,
        index=pd.DatetimeIndex(df[date_col]),
        name=config.MODULE_A_MACRO_SERIES_ID,
    )
    return series[~series.index.duplicated(keep="last")].sort_index()


def parse_fred_unrate_csv(csv_text: str, as_of_date: date) -> pd.Series:
    """FRED UNRATE CSV 텍스트를 파싱하고 시차 차단 필터링을 적용한다."""
    series = _parse_fred_csv_raw(csv_text)
    return _apply_unrate_lookahead_and_validate(series, as_of_date)


def parse_bls_unrate_json(payload: Dict[str, object]) -> pd.Series:
    """미국 노동통계국(BLS) Public API v1 JSON 응답을 UNRATE 월간 시계열로 파싱한다."""
    status = payload.get("status")
    if status != "REQUEST_SUCCEEDED":
        raise DataValidationError(
            f"BLS Public API 응답 실패: status={status}, message={payload.get('message')}"
        )

    results = payload.get("Results")
    series_list = results.get("series", []) if isinstance(results, dict) else []
    if not series_list:
        raise DataValidationError("BLS Public API 응답에 시계열 데이터가 비어 있습니다.")

    rows: List[Tuple[pd.Timestamp, float]] = []
    for entry in series_list[0].get("data", []):
        period = str(entry.get("period", ""))
        if not (len(period) == 3 and period.startswith("M") and period[1:].isdigit()):
            continue
        month_num = int(period[1:])
        if not (1 <= month_num <= 12):
            continue
        year_str = str(entry.get("year", ""))
        val_str = str(entry.get("value", ""))
        try:
            ts = pd.Timestamp(int(year_str), month_num, 1)
            val = float(val_str)
        except (TypeError, ValueError):
            continue
        rows.append((ts, val))

    if not rows:
        raise DataValidationError("BLS Public API에서 유효한 월간 실업률 항목을 파싱하지 못했습니다.")

    rows.sort(key=lambda item: item[0])
    series = pd.Series(
        data=[v for _, v in rows],
        index=pd.DatetimeIndex([t for t, _ in rows]),
        name=config.MODULE_A_MACRO_SERIES_ID,
    )
    return series[~series.index.duplicated(keep="last")].sort_index()


def download_fred_unrate_csv(
    url: str = config.FRED_UNRATE_CSV_URL,
    timeout: int = config.FRED_TIMEOUT_SECONDS,
    max_retries: int = config.FRED_MAX_RETRIES,
    backoff_seconds: float = config.HTTP_RETRY_BACKOFF_SECONDS,
) -> str:
    """FRED 공개 CSV를 지수 백오프 재시도와 함께 다운로드한다."""
    last_exc: Optional[Exception] = None
    attempts = max(1, max_retries)

    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "core-module-portfolio/1.0"},
            )
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < attempts:
                wait_sec = backoff_seconds * (2 ** (attempt - 1))
                print(
                    f"[재시도 {attempt}/{attempts}] FRED UNRATE 다운로드 실패 ({exc}) "
                    f"— {wait_sec:.1f}초 후 재시도합니다.",
                    file=sys.stderr,
                )
                time.sleep(wait_sec)

    raise DataValidationError(
        f"FRED UNRATE CSV 다운로드 실패 ({url}, {attempts}회 시도): {last_exc}"
    ) from last_exc


def download_bls_unrate_series(
    start_year: int,
    end_year: int,
    url: str = config.BLS_PUBLIC_API_URL,
    series_id: str = config.BLS_UNRATE_SERIES_ID,
    timeout: int = config.HTTP_TIMEOUT_SECONDS,
    max_retries: int = config.HTTP_MAX_RETRIES,
    backoff_seconds: float = config.HTTP_RETRY_BACKOFF_SECONDS,
) -> pd.Series:
    """미국 노동통계국(BLS) 공식 Public API v1에서 LNS14000000(UNRATE 원천) 시계열을 수집한다.

    BLS Public API v1은 API 키 없이 1회 최대 10년 구간 조회를 지원하므로,
    요청 기간이 10년을 초과하면 10년 단위로 자동 분할 조회해 병합한다.
    """
    chunks: List[pd.Series] = []
    cur_start = start_year
    attempts = max(1, max_retries)

    while cur_start <= end_year:
        cur_end = min(cur_start + 9, end_year)
        body = {
            "seriesid": [series_id],
            "startyear": str(cur_start),
            "endyear": str(cur_end),
        }

        last_exc: Optional[Exception] = None
        parsed_chunk: Optional[pd.Series] = None

        for attempt in range(1, attempts + 1):
            try:
                resp = requests.post(
                    url,
                    json=body,
                    timeout=timeout,
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": "core-module-portfolio/1.0",
                    },
                )
                resp.raise_for_status()
                parsed_chunk = parse_bls_unrate_json(resp.json())
                break
            except (requests.RequestException, ValueError, DataValidationError) as exc:
                last_exc = exc
                if attempt < attempts:
                    wait_sec = backoff_seconds * (2 ** (attempt - 1))
                    print(
                        f"[재시도 {attempt}/{attempts}] BLS({cur_start}-{cur_end}) 요청 실패 ({exc}) "
                        f"— {wait_sec:.1f}초 후 재시도합니다.",
                        file=sys.stderr,
                    )
                    time.sleep(wait_sec)

        if parsed_chunk is None:
            raise DataValidationError(
                f"BLS 공식 API 실업률 수집 실패 ({cur_start}-{cur_end}, {attempts}회 시도): {last_exc}"
            ) from last_exc

        chunks.append(parsed_chunk)
        cur_start = cur_end + 1

    combined = pd.concat(chunks).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    combined.name = config.MODULE_A_MACRO_SERIES_ID
    return combined


def fetch_fred_unrate(as_of_date: date) -> pd.Series:
    """FRED 공개 CSV에서 UNRATE 시계열을 수집하며, 차단/타임아웃 시 BLS 공식 API로 자동 폴백한다."""
    try:
        csv_text = download_fred_unrate_csv()
        return parse_fred_unrate_csv(csv_text, as_of_date)
    except DataValidationError as fred_err:
        print(
            f"[폴백] FRED CSV 응답 불가({fred_err}) → "
            f"미국 노동통계국(BLS) 공식 API({config.BLS_UNRATE_SERIES_ID})로 전환합니다.",
            file=sys.stderr,
        )
        bls_series = download_bls_unrate_series(
            start_year=as_of_date.year - 2,
            end_year=as_of_date.year,
        )
        return _apply_unrate_lookahead_and_validate(bls_series, as_of_date)


def fetch_unrate_full_series(start_year: int, end_year: int) -> pd.Series:
    """백테스트용 전체 기간 UNRATE 시계열을 수집한다 (FRED 우선, 실패 시 BLS 공식 API 폴백)."""
    try:
        csv_text = download_fred_unrate_csv()
        return _parse_fred_csv_raw(csv_text)
    except DataValidationError as fred_err:
        print(
            f"[폴백] 백테스트 FRED CSV 응답 불가({fred_err}) → "
            f"BLS 공식 API({config.BLS_UNRATE_SERIES_ID}, {start_year}-{end_year})로 전환합니다.",
            file=sys.stderr,
        )
        return download_bls_unrate_series(start_year=start_year, end_year=end_year)


def load_market_dataset(
    as_of_date: date,
    tickers: Iterable[str] = config.SIGNAL_PRICE_TICKERS,
    allow_pre_inception_proxy: bool = True,
) -> MarketDataset:
    """신호 계산에 필요한 가격(일봉·월봉)과 거시(UNRATE) 데이터를 수집 및 검증한다."""
    required_tickers = list(tickers)
    start_date = as_of_date - timedelta(days=config.PRICE_LOOKBACK_CALENDAR_DAYS)

    daily_closes = _download_raw_closes(required_tickers, start_date, as_of_date)

    proxies_used: Dict[str, str] = {}
    data_notes: List[str] = []

    # 상장 전 구간 프록시 보간 (예: 2020-05-29 기준 SGOV -> BIL 역산 연결)
    if allow_pre_inception_proxy:
        for ticker, proxy_ticker in config.HISTORICAL_PRE_INCEPTION_PROXY.items():
            if ticker not in required_tickers:
                continue
            existing_days = (
                int(daily_closes[ticker].dropna().shape[0])
                if ticker in daily_closes.columns
                else 0
            )
            if existing_days < config.MIN_TRADING_DAYS:
                proxy_df = _download_raw_closes([proxy_ticker], start_date, as_of_date)
                proxy_series = proxy_df[proxy_ticker]
                target_series = (
                    daily_closes[ticker]
                    if ticker in daily_closes.columns
                    else pd.Series(dtype=float)
                )
                spliced, detail = _splice_with_proxy(target_series, proxy_series)
                # 인덱스를 합집합으로 확장해 안전하게 대입
                daily_closes = daily_closes.reindex(daily_closes.index.union(spliced.index))
                daily_closes[ticker] = spliced
                proxies_used[ticker] = proxy_ticker
                data_notes.append(
                    f"{ticker} 유효 거래일 부족({existing_days}일) → {proxy_ticker}({detail})"
                )

    daily_closes = daily_closes.sort_index()
    price_data_latest = validate_price_data(
        daily_closes=daily_closes,
        required_tickers=required_tickers,
        as_of_date=as_of_date,
    )

    monthly_closes = resample_month_end(daily_closes[required_tickers])
    min_months = max(config.MOMENTUM_LOOKBACK_MONTHS) + 1
    for ticker in required_tickers:
        if ticker == config.MODULE_A_INDEX_TICKER:
            continue
        valid_months = int(monthly_closes[ticker].dropna().shape[0])
        if valid_months < min_months:
            raise DataValidationError(
                f"티커 '{ticker}'의 월말 종가 개수가 부족합니다: "
                f"{valid_months}개월 (최소 {min_months}개월 필요)"
            )

    unrate_series = fetch_fred_unrate(as_of_date)

    return MarketDataset(
        as_of_date=as_of_date,
        daily_closes=daily_closes[required_tickers],
        monthly_closes=monthly_closes,
        unrate_series=unrate_series,
        price_data_latest=price_data_latest,
        proxies_used=proxies_used,
        data_notes=data_notes,
    )
