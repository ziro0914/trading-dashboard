# 미국주식 대시보드

티커나 회사명(테슬라, tesla, TSLA)을 넣으면 종목정보, 시황, 관련 뉴스, MDD를 보여주는 Streamlit 앱.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run.sh
```

데이터는 Yahoo Finance, Google News, 네이버 증권 자동완성에서 가져온다. 투자 판단의 참고 자료로만 쓴다.

## 매매 신호 (GitHub 페이지 `#signals`)

`signals.py` 가 보유 종목(HOLDINGS)마다 RSI·이동평균·볼린저밴드·ATR로 매수 우위/관망/매도 우위와 분할 매수·익절·손절 가격대를 계산한다. 하루 종가 기준 참고용이며 실제 주문은 하지 않는다. 평단·수량은 브라우저(localStorage)에만 저장한다.

## 주식신호등 (GitHub 페이지 `#lights`)

`lights.py` 가 목록의 모든 종목마다 장기·단기 추세, MACD, RSI, 거래량, 52주 고점 거리를 초록(우호)·노랑(중립)·빨강(주의)으로 매기고 합산해 종합 신호를 낸다. `?t=티커#lights` 로 한 종목의 지표별 신호를 볼 수 있다. 하루 종가 기준 참고용이다.

### 주별·월별 통계와 장기 후보

`light_stats.py` 가 신호등 규칙을 과거 모든 날에 다시 적용해 주별·월별 신호 일수와 수익률을 내고, 최근 1년 신호(50점)·최근 3개월 신호(30점)·장기 추세 유지 비율(20점)로 장기 점수를 매긴다. 레버리지·인버스 ETF와 신호가 1년치보다 짧은 종목은 장기 순위에서 뺀다. 같은 등급이 과거 10년 동안 그 뒤 1년에 어떤 성과를 냈는지도 함께 보여준다(`light-backtest.json`). 신호등 추세만 본 순위이며 실적·밸류에이션은 보지 않는다.

## 스윙 모의매매 (신호등 결합)

- `swing.py update`: 20일 신고가 + 주식신호등 초록에 다음 날 시가 매수, 신호등 빨강이면 다음 날 시가 매도, 손절 1.5 ATR. 결과는 `history/swing/portfolio.json`, 화면은 모의매매 탭 위쪽. 실제 주문 없음.
- `swing_backtest.py`, `swing.py backtest`: 규칙 비교(2015~2022 학습, 2023~ 검증)와 무작위 진입 비교.
- `quant_lab.py [일봉 pickle]`: 퀀트 아이디어 16가지를 스윙 규칙에 하나씩 넣어 학습·검증 샤프 비교, 신호등 지표별 20일 수익 차이·IC, 부트스트랩·켈리. 결과 `history/quant-lab.json`(수동 실행, 약 6분). 개념 설명은 `quant_notes.json`. 화면은 모의매매 탭 스윙 아래 퀀트
- `daytrade_backtest.py`: 당일 청산 규칙 144개 비교(1시간봉 2년, 5분봉 60일).
