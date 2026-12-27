# 코어-모듈 하이브리드 포트폴리오 월말 리밸런싱 신호 엔진

「코어-모듈 하이브리드 포트폴리오」의 월말 리밸런싱 신호를 자동 계산하고, 콘솔 리포트 및 `monthly_signal.json`을 생성하는 파이썬 프로그램입니다.

## 프로젝트 구조

- `config.py`: 포트폴리오 비중, 후보 티커, 안전자산, 국내 상장 ETF 매핑, 계좌 구획 설정
- `data_loader.py`: `yfinance`(`auto_adjust=True`) 수정종가 수집, FRED `UNRATE` 공개 CSV 수집(시차 차단), NYSE 월말 거래일 판별, 데이터 무결성·신선도 검증
- `signal_engine.py`: 순수 함수(Pure Function) 기반 모듈 A·B·C 신호 판정 및 계좌별 비중 합산
- `reporter.py`: 콘솔 리포트 출력 및 `monthly_signal.json` 저장
- `notifier.py`: 텔레그램 리밸런싱 알림 발송 (환경변수 미설정 시 예외 없이 경고 출력)
- `main.py`: CLI 진입점 (`--as-of`, `--capital`, `--check-eom`, `--out`, `--no-notify`)
- `index.html`: GitHub Pages 배포용 단일 파일 정적 대시보드 (`monthly_signal.json` 연동)
- `backtest.py`: 기존 `signal_engine.py`·`data_loader.py`를 그대로 재사용하는 월간 워크포워드 백테스트 엔진 (`backtest_results.json` 생성)
- `backtest.html`: 과거 백테스트 결과 전용 정적 시각화 페이지 (`backtest_results.json` 연동)
- `.github/workflows/monthly_rebalance.yml`: 매월 말 `23:30 UTC` 무인 자동 실행·커밋·알림 워크플로우
- `tests/`: 핵심 로직 및 텔레그램 알림 단위 테스트 (`pytest`)

## 전략 규칙

1. **정적 영구 코어 (50%, 일반 해외직투 계좌):** `VOO` 25%, `GLDM` 15%, `IEF` 10%
2. **모듈 A — 거시+가격 이중 잠금 (20%, 일반 해외직투 계좌):**
   - `^GSPC` 일봉 종가 < SMA200 **AND** FRED `UNRATE` 최신 확정치 > SMA12 → `SGOV` 대피, 그 외 `QQQM` 보유
3. **모듈 B — 글로벌 주식 모멘텀 (15%, 연금저축·IRP·ISA 계좌):**
   - 후보 `VOO`, `VXUS` / 허들 `SGOV` / 스코어 `(R_3M + R_6M + R_12M) / 3`
   - 1위 스코어 > `SGOV` 스코어이면 1위 보유, 이하이면 `SGOV` 대피
4. **모듈 C — 방어·실물 모멘텀 (15%, 연금저축·IRP·ISA 계좌):**
   - 후보 `IEF`, `TIP`, `VNQ` / 허들 `SGOV` / 스코어 및 판정 방식은 모듈 B와 동일

> **참고 (과거 시점 백테스트 경계 처리):** `SGOV`(2020-05-26 상장)의 상장 이전/초기 구간(`--as-of` 기준 유효 거래일 260일 미만)에 한해 동일 초단기 미국채 ETF(`BIL`)의 총수익률로 상장일 이전 구간을 역산 연결(back-splice)하고 리포트와 JSON 메타데이터에 명시합니다. 현재 및 2021년 하반기 이후 구간은 순수 `SGOV` 데이터만 사용합니다.

## 설치 및 실행

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 단위 테스트
pytest -v

# 특정 기준일 리밸런싱 신호 계산
python main.py --as-of 2024-06-28 --capital 100000000

# NYSE 월말 최종 거래일 여부 확인 가드 포함 실행
python main.py --as-of 2024-06-28 --capital 100000000 --check-eom --out monthly_signal.json
```
