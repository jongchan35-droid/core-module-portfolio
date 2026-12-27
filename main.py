"""코어-모듈 하이브리드 포트폴리오 월말 리밸런싱 CLI 진입점."""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional, Sequence

import config
from data_loader import (
    DataValidationError,
    is_nyse_month_end_trading_day,
    load_market_dataset,
)
from notifier import send_telegram_notification
from reporter import build_signal_payload, format_console_report, save_signal_json
from signal_engine import evaluate_portfolio


def _parse_date(raw: str) -> date:
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"날짜 형식이 올바르지 않습니다: '{raw}' (YYYY-MM-DD 형식 필요)"
        ) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="코어-모듈 하이브리드 포트폴리오 월말 리밸런싱 신호 계산기"
    )
    parser.add_argument(
        "--as-of",
        type=_parse_date,
        default=None,
        help="기준일 (YYYY-MM-DD). 미지정 시 오늘 날짜 사용",
    )
    parser.add_argument(
        "--capital",
        type=int,
        default=config.DEFAULT_CAPITAL_KRW,
        help=f"총 운용 자본금(원화, 기본값: {config.DEFAULT_CAPITAL_KRW:,})",
    )
    parser.add_argument(
        "--check-eom",
        action="store_true",
        help="기준일이 NYSE 월말 최종 거래일이 아닌 경우 종료 코드 0으로 안전하게 스킵",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(config.DEFAULT_OUTPUT_FILENAME),
        help=f"JSON 결과 저장 경로 (기본값: {config.DEFAULT_OUTPUT_FILENAME})",
    )
    parser.add_argument(
        "--no-notify",
        action="store_true",
        help="텔레그램 환경변수가 설정되어 있더라도 알림 발송을 비활성화",
    )
    return parser


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.capital <= 0:
        print(f"[오류] 자본금(--capital)은 양의 정수여야 합니다: {args.capital}", file=sys.stderr)
        return 2

    as_of: date = args.as_of or date.today()

    if args.check_eom:
        try:
            is_eom, last_trading_day = is_nyse_month_end_trading_day(as_of)
        except DataValidationError as exc:
            print(f"[데이터 오류] {exc}", file=sys.stderr)
            return 1

        if not is_eom:
            print(
                f"[SKIP] {as_of.isoformat()}은 NYSE 월말 최종 거래일이 아닙니다 "
                f"(해당 월 최종 거래일: {last_trading_day.isoformat()}). 정상 종료(코드 0)합니다."
            )
            return 0

    try:
        dataset = load_market_dataset(as_of_date=as_of)
        result = evaluate_portfolio(
            daily_closes=dataset.daily_closes,
            monthly_closes=dataset.monthly_closes,
            unrate_monthly=dataset.unrate_series,
            capital_krw=args.capital,
        )
    except (DataValidationError, ValueError) as exc:
        print(f"[검증/계산 오류] {exc}", file=sys.stderr)
        return 1

    payload = build_signal_payload(
        dataset=dataset,
        result=result,
        capital_krw=args.capital,
    )
    saved_path = save_signal_json(payload, args.out)
    report = format_console_report(
        dataset=dataset,
        result=result,
        capital_krw=args.capital,
        output_path=saved_path,
    )
    print(report)

    if not args.no_notify:
        send_telegram_notification(payload)

    return 0


def main() -> None:
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
