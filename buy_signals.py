"""매수 신호 5개: 공포지수 20 미만, VIX 30 이상, RSI 과매도, 고점 대비 큰 낙폭, 200일선 5% 넘게 아래.

켜진 개수로 행동을 정한다(0개 평소대로 적립, 1개 지켜보기, 2개 살 돈 준비, 3개 이상 비중 늘리기).
시장 신호(공포지수·VIX)는 모든 종목에 같고, 나머지 3개는 종목마다 계산한다. 매매를 권하지 않는 참고 자료다.
"""
import pandas as pd
import requests

from lights import rsi

FEAR_LIMIT = 20
VIX_LIMIT = 30
RSI_DAY_LIMIT = 30
RSI_WEEK_LIMIT = 35
MA_GAP_LIMIT = -0.05
DEPTHS = [-0.10, -0.14, -0.20, -0.30, -0.50]
MIN_YEAR_DAYS = 120
FEAR_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
    "Referer": "https://edition.cnn.com/",
    "Origin": "https://edition.cnn.com",
}
FEAR_RATINGS = {
    "extreme fear": "극단적 공포", "fear": "공포", "neutral": "중립", "greed": "탐욕", "extreme greed": "극단적 탐욕",
}


def signal(key, name, on, value, rule) -> dict:
    return {"key": key, "name": name, "on": on, "value": value, "rule": rule}


def load_fear_greed() -> dict | None:
    """CNN 공포·탐욕 지수 현재 값과 최근 1년 기록. 실패하면 None."""
    response = requests.get(FEAR_URL, headers=HEADERS, timeout=20)
    response.raise_for_status()
    data = response.json()
    now = data["fear_and_greed"]
    history = data.get("fear_and_greed_historical", {}).get("data", [])
    points = [(pd.Timestamp(item["x"], unit="ms").strftime("%Y-%m-%d"), round(float(item["y"]), 1)) for item in history]
    return {
        "score": round(float(now["score"]), 1),
        "rating": FEAR_RATINGS.get(str(now.get("rating", "")).lower(), now.get("rating")),
        "date": pd.Timestamp(now["timestamp"]).strftime("%Y-%m-%d") if now.get("timestamp") else None,
        "history": {"dates": [d for d, _ in points], "values": [v for _, v in points]},
    }


def market_signals(fear: dict | None, vix: float | None) -> list[dict]:
    fear_score = fear["score"] if fear else None
    return [
        signal(
            "fear", "공포지수 20 미만", fear_score is not None and fear_score < FEAR_LIMIT,
            "자료 없음" if fear_score is None else f"{fear_score:.0f} ({fear['rating']})",
            "CNN 공포·탐욕 지수가 20 아래면 켜짐. 0에 가까울수록 공포",
        ),
        signal(
            "vix", "VIX 30 이상", vix is not None and vix >= VIX_LIMIT,
            "자료 없음" if vix is None else f"{vix:.1f}",
            "앞으로 한 달 시장 출렁임 예상치. 30 넘으면 시장이 겁에 질린 상태",
        ),
    ]


def yearly_drops(adj: pd.Series) -> list[dict]:
    """해마다 그해 고점 대비 최대 하락률. 거래일이 너무 적은 첫해는 뺀다."""
    rows = []
    for year, values in adj.groupby(adj.index.year):
        if len(values) < MIN_YEAR_DAYS and year != adj.index[-1].year:
            continue
        rows.append({"year": int(year), "drop": float((values / values.cummax() - 1).min())})
    return rows


def depth_table(drops: list[dict], high: float) -> list[dict]:
    """하락 깊이별로 몇 해나 그만큼 빠졌는지, 그 깊이면 가격이 얼마인지."""
    years = len(drops)
    table = []
    for depth in DEPTHS:
        count = sum(row["drop"] <= depth for row in drops)
        table.append({
            "depth": depth,
            "count": count,
            "years": years,
            "every": years / count if count else None,
            "price": high * (1 + depth),
        })
    return table


def ticker_signals(close: pd.Series, adj: pd.Series) -> dict | None:
    """종목 신호 3개(RSI, 고점 대비 낙폭, 200일선)와 해마다 낙폭 통계."""
    close, adj = close.dropna().astype(float), adj.dropna().astype(float)
    if len(close) < 30:
        return None
    day_rsi = rsi(close)
    weekly = close.resample("W-FRI").last().dropna()
    week_rsi = rsi(weekly) if len(weekly) > 15 else None
    rsi_on = day_rsi <= RSI_DAY_LIMIT or (week_rsi is not None and week_rsi <= RSI_WEEK_LIMIT)
    week_text = "-" if week_rsi is None else f"{week_rsi:.0f}"

    drops = yearly_drops(adj)
    average = sum(row["drop"] for row in drops) / len(drops)
    high_close = float(close.tail(252).max())
    gap_high = float(close.iloc[-1] / high_close - 1)

    ma200 = float(close.tail(200).mean()) if len(close) >= 200 else None
    gap_ma = None if ma200 is None else float(close.iloc[-1] / ma200 - 1)

    items = [
        signal(
            "rsi", "RSI 과매도", rsi_on, f"일 {day_rsi:.0f} · 주 {week_text}",
            "하루 RSI 30 이하 또는 주간 RSI 35 이하면 켜짐. 너무 빨리 많이 팔렸다는 뜻",
        ),
        signal(
            "drop", "고점 대비 낙폭", gap_high <= average, f"{gap_high * 100:+.1f}% (기준 {average * 100:.1f}%)",
            f"52주 고점에서 이 종목의 해마다 평균 낙폭({average * 100:.1f}%)보다 더 빠지면 켜짐",
        ),
        signal(
            "ma200", "200일선 5% 넘게 아래", gap_ma is not None and gap_ma < MA_GAP_LIMIT,
            "자료 부족" if gap_ma is None else f"{gap_ma * 100:+.1f}%",
            "주가가 최근 200거래일 평균보다 5% 넘게 아래면 켜짐",
        ),
    ]
    return {
        "signals": items,
        "average": average,
        "gapHigh": gap_high,
        "high": high_close,
        "drops": drops,
        "depths": depth_table(drops, high_close),
    }


def action(count: int) -> str:
    if count >= 3:
        return "비중을 늘린다"
    if count == 2:
        return "살 돈을 준비한다"
    if count == 1:
        return "지켜본다"
    return "매달 사던 것만 산다"
