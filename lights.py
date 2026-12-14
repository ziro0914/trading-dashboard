"""주식신호등: 여러 기술적 지표를 초록(우호)·노랑(중립)·빨강(주의)으로 매기고 종합한다.

입력은 일봉 종가(Close)와 거래량(Volume). 하루 종가 기준 참고용이며 매매를 권하지 않는다.
"""
import math

import pandas as pd

GREEN, YELLOW, RED = "green", "yellow", "red"
POINTS = {GREEN: 1, YELLOW: 0, RED: -1}
MIN_DAYS = 60


def rsi(close: pd.Series, period: int = 14) -> float:
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    if loss.iloc[-1] == 0:
        return 100.0
    return float(100 - 100 / (1 + gain.iloc[-1] / loss.iloc[-1]))


def light(name: str, color: str, value: str, text: str) -> dict:
    return {"name": name, "color": color, "value": value, "text": text}


def long_trend(close: pd.Series) -> dict | None:
    if len(close) < 200:
        return None
    last, ma50, ma200 = close.iloc[-1], close.tail(50).mean(), close.tail(200).mean()
    value = f"200일선 대비 {(last / ma200 - 1) * 100:+.1f}%"
    if last > ma50 > ma200:
        return light("장기 추세", GREEN, value, "주가 > 50일선 > 200일선 정배열: 상승 추세")
    if last < ma50 < ma200:
        return light("장기 추세", RED, value, "주가 < 50일선 < 200일선 역배열: 하락 추세")
    return light("장기 추세", YELLOW, value, "이동평균이 엇갈린 혼조 구간")


def short_trend(close: pd.Series) -> dict:
    sma20 = close.rolling(20).mean()
    last, now, before = close.iloc[-1], sma20.iloc[-1], sma20.iloc[-6]
    value = f"20일선 대비 {(last / now - 1) * 100:+.1f}%"
    if last > now and now > before:
        return light("단기 추세", GREEN, value, "20일선 위에 있고 20일선이 오르는 중")
    if last < now and now < before:
        return light("단기 추세", RED, value, "20일선 아래에 있고 20일선이 내리는 중")
    return light("단기 추세", YELLOW, value, "20일선 근처에서 방향을 고르는 중")


def macd(close: pd.Series) -> dict:
    line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = line.ewm(span=9, adjust=False).mean()
    hist = line.iloc[-1] - signal.iloc[-1]
    # 가격 수준과 무관하게 보이도록 주가 대비 비율로 표시한다.
    value = f"MACD {line.iloc[-1] / close.iloc[-1] * 100:+.2f}% · 시그널 대비 {'위' if hist >= 0 else '아래'}"
    if line.iloc[-1] > signal.iloc[-1] and line.iloc[-1] > 0:
        return light("MACD", GREEN, value, "MACD가 0선과 시그널선 위: 상승 탄력")
    if line.iloc[-1] < signal.iloc[-1] and line.iloc[-1] < 0:
        return light("MACD", RED, value, "MACD가 0선과 시그널선 아래: 하락 탄력")
    return light("MACD", YELLOW, value, "MACD와 0선·시그널선이 엇갈림: 탄력이 바뀌는 중")


def momentum(close: pd.Series) -> dict:
    value = rsi(close)
    shown = f"RSI {value:.0f}"
    if value >= 70:
        return light("RSI", YELLOW, shown, "70 이상 과매수: 많이 올라 쉬어갈 수 있음")
    if value >= 50:
        return light("RSI", GREEN, shown, "50~70: 사는 힘이 우세")
    if value >= 40:
        return light("RSI", YELLOW, shown, "40~50: 힘이 약해지는 중")
    if value > 30:
        return light("RSI", RED, shown, "30~40: 파는 힘이 우세")
    return light("RSI", RED, shown, "30 이하 과매도: 하락 압력이 강함 (반등 여부는 확인 필요)")


def volume(close: pd.Series, vol: pd.Series | None) -> dict | None:
    if vol is None:
        return None
    vol = vol.reindex(close.index).fillna(0)
    base = vol.iloc[-55:-5].mean()
    if len(vol) < 55 or not base or math.isnan(base):
        return None
    ratio = vol.tail(5).mean() / base
    move = close.iloc[-1] / close.iloc[-6] - 1
    value = f"최근 5일 거래량 {ratio:.1f}배 · 5일 {move * 100:+.1f}%"
    if ratio >= 1.2 and move > 0:
        return light("거래량", GREEN, value, "평소보다 많은 거래량으로 상승: 매수세 유입")
    if ratio >= 1.2 and move < 0:
        return light("거래량", RED, value, "평소보다 많은 거래량으로 하락: 매도세 유입")
    return light("거래량", YELLOW, value, "거래량이 평소 수준이거나 방향이 뚜렷하지 않음")


def high_gap(close: pd.Series) -> dict:
    year = close.tail(252)
    gap = close.iloc[-1] / year.max() - 1
    value = f"52주 고점 대비 {gap * 100:+.1f}%"
    if gap >= -0.10:
        return light("52주 고점 거리", GREEN, value, "고점 근처: 시장이 강하게 보는 중")
    if gap >= -0.25:
        return light("52주 고점 거리", YELLOW, value, "고점에서 10~25% 아래: 조정 구간")
    return light("52주 고점 거리", RED, value, "고점에서 25% 넘게 아래: 큰 하락 구간")


def overall(score: int, count: int) -> str:
    """지표마다 초록 +1, 노랑 0, 빨강 −1을 더한다. 지표 수의 1/3 이상이면 초록, −1/3 이하면 빨강."""
    cut = max(2, math.ceil(count / 3))
    if score >= cut:
        return GREEN
    if score <= -cut:
        return RED
    return YELLOW


def evaluate(close: pd.Series, vol: pd.Series | None = None) -> dict | None:
    """종가(분할 반영)와 거래량으로 신호등을 만든다. 자료가 짧으면 None."""
    close = close.dropna().astype(float)
    if len(close) < MIN_DAYS:
        return None
    lights = [
        item
        for item in (long_trend(close), short_trend(close), macd(close), momentum(close), volume(close, vol), high_gap(close))
        if item is not None
    ]
    score = sum(POINTS[item["color"]] for item in lights)
    counts = {color: sum(item["color"] == color for item in lights) for color in (GREEN, YELLOW, RED)}
    return {"color": overall(score, len(lights)), "score": score, "counts": counts, "lights": lights}
