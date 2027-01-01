"""코어-모듈 하이브리드 포트폴리오 전역 설정.

모든 티커, 비중, 계좌 구획, 전략 파라미터, 국내 상장 ETF 매핑을 이 파일 한 곳에서 관리한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


# =============================================================================
# 1. 정적 영구 코어 (50%, 일반 해외직투 계좌)
# =============================================================================
STATIC_CORE_WEIGHTS: Dict[str, float] = {
    "VOO": 0.25,
    "GLDM": 0.15,
    "IEF": 0.10,
}

# =============================================================================
# 2. 동적 모듈 설정 (총 50%)
# =============================================================================
# 모듈 A — 거시+가격 이중 잠금 (20%, 일반 해외직투 계좌)
MODULE_A_WEIGHT: float = 0.20
MODULE_A_INDEX_TICKER: str = "^GSPC"
MODULE_A_SMA_WINDOW: int = 200
MODULE_A_MACRO_SERIES_ID: str = "UNRATE"
MODULE_A_MACRO_SMA_MONTHS: int = 12
MODULE_A_RISK_ON_TICKER: str = "QQQM"
MODULE_A_SAFE_TICKER: str = "SGOV"

# 모듈 B — 글로벌 주식 모멘텀 (15%, 연금저축·IRP·ISA 계좌)
MODULE_B_WEIGHT: float = 0.15
MODULE_B_CANDIDATES: Tuple[str, ...] = ("VOO", "VXUS")
MODULE_B_HURDLE_TICKER: str = "SGOV"

# 모듈 C — 방어·실물 모멘텀 (15%, 연금저축·IRP·ISA 계좌)
MODULE_C_WEIGHT: float = 0.15
MODULE_C_CANDIDATES: Tuple[str, ...] = ("IEF", "TIP", "VNQ")
MODULE_C_HURDLE_TICKER: str = "SGOV"

# 모멘텀 룩백 기간 (월 단위)
MOMENTUM_LOOKBACK_MONTHS: Tuple[int, ...] = (3, 6, 12)

# =============================================================================
# 3. 데이터 수집 및 검증 설정
# =============================================================================
FRED_UNRATE_CSV_URL: str = (
    f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={MODULE_A_MACRO_SERIES_ID}"
)
# FRED UNRATE의 공식 원천 시계열 (미국 노동통계국 BLS 계절조정 실업률, API 키 불필요)
BLS_UNRATE_SERIES_ID: str = "LNS14000000"
BLS_PUBLIC_API_URL: str = "https://api.bls.gov/publicAPI/v1/timeseries/data/"

# 신호 계산에 실제로 가격이 필요한 티커 목록
SIGNAL_PRICE_TICKERS: Tuple[str, ...] = (
    MODULE_A_INDEX_TICKER,
    "VOO",
    "VXUS",
    "IEF",
    "TIP",
    "VNQ",
    "SGOV",
)

# 과거 시점(--as-of) 백테스트 시 상장 이전 구간 보간용 프록시 매핑
# SGOV(2020-05-26 상장)의 상장 전 구간은 동일 초단기 미국채 ETF(BIL, 2007-05 상장)로 수익률 연결
HISTORICAL_PRE_INCEPTION_PROXY: Dict[str, str] = {
    "SGOV": "BIL",
}

# 데이터 무결성/신선도 검증 기준
MIN_TRADING_DAYS: int = 260
MAX_DATA_STALE_DAYS: int = 7
PRICE_LOOKBACK_CALENDAR_DAYS: int = 500
FRED_TIMEOUT_SECONDS: int = 15
FRED_MAX_RETRIES: int = 2
HTTP_TIMEOUT_SECONDS: int = 30
HTTP_MAX_RETRIES: int = 3
HTTP_RETRY_BACKOFF_SECONDS: float = 2.0
NYSE_CALENDAR_NAME: str = "NYSE"

# =============================================================================
# 4. 계좌 구획 설정
# =============================================================================
@dataclass(frozen=True)
class AccountConfig:
    key: str
    label: str
    target_weight: float


DIRECT_ACCOUNT = AccountConfig(
    key="direct_account_70pct",
    label="일반 해외직투 계좌 (70%)",
    target_weight=0.70,
)

TAX_ADVANTAGED_ACCOUNT = AccountConfig(
    key="tax_advantaged_30pct",
    label="연금저축·IRP·ISA 계좌 (30%)",
    target_weight=0.30,
)

# =============================================================================
# 5. 국내 상장 ETF 매핑 및 자산군 분류
# =============================================================================
KR_ETF_MAPPING: Dict[str, str] = {
    "VOO": "TIGER 미국S&P500",
    "VXUS": "미국 외 글로벌·선진국 지수 ETF",
    "QQQM": "TIGER 미국나스닥100",
    "GLDM": "ACE KRX금현물",
    "IEF": "ACE 미국10년국채액티브",
    "TIP": "KODEX iShares 미국인플레이션국채액티브",
    "VNQ": "미국 리츠 ETF(또는 생략)",
    "SGOV": "TIGER 미국초단기(3개월이하)국채",
}

ASSET_CLASS_MAPPING: Dict[str, str] = {
    "VOO": "equity",
    "VXUS": "equity",
    "QQQM": "equity",
    "IEF": "bond",
    "TIP": "bond",
    "GLDM": "real_asset",
    "VNQ": "real_asset",
    "SGOV": "ultra_short_bond",
}

ASSET_CLASS_LABELS_KR: Dict[str, str] = {
    "equity": "주식",
    "bond": "채권",
    "real_asset": "금·실물",
    "ultra_short_bond": "초단기채(현금성)",
}

# 기본 출력 파일명
DEFAULT_OUTPUT_FILENAME: str = "monthly_signal.json"
DEFAULT_CAPITAL_KRW: int = 100_000_000


def get_all_portfolio_tickers() -> List[str]:
    """포트폴리오에 편입될 수 있는 모든 고유 티커 목록을 반환한다."""
    ordered = (
        list(STATIC_CORE_WEIGHTS.keys())
        + [MODULE_A_RISK_ON_TICKER, MODULE_A_SAFE_TICKER]
        + list(MODULE_B_CANDIDATES)
        + [MODULE_B_HURDLE_TICKER]
        + list(MODULE_C_CANDIDATES)
        + [MODULE_C_HURDLE_TICKER]
    )
    return list(dict.fromkeys(ordered))
