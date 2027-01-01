"""주식신호등의 주별·월별 통계와 장기 점수.

lights.py 의 규칙을 과거 모든 날에 똑같이 적용하므로 기록을 따로 쌓지 않아도 된다.
장기 점수는 신호등 추세만 본 값이다. 실적·밸류에이션은 보지 않으며 수익을 보장하지 않는다.
"""
import re

import numpy as np
import pandas as pd

import lights
from metrics import max_drawdown

YEAR, QUARTER, HALF = 252, 63, 126
WEEKS, MONTHS = 12, 12
NET_CUT = 1 / 3
GOOD_SCORE, WEAK_SCORE = 65, 45
GOOD, WATCH, WEAK = "good", "watch", "weak"
BACKTEST_YEARS = 10
# 매일 배수를 맞추느라 오래 들수록 값이 깎이는 상품은 장기 순위에서 뺀다.
LEVERAGED = re.compile(
    r"\b\d(\.\d+)?x\b|ultrapro|proshares ultra|proshares short|leveraged|inverse|\bbull\b|\bbear\b", re.I
)


def is_leveraged(name: str | None) -> bool:
    return bool(LEVERAGED.search(name or ""))


def points(green: pd.Series, red: pd.Series, valid: pd.Series | None = None) -> pd.Series:
    """초록 +1, 노랑 0, 빨강 −1. 계산할 수 없는 날은 NaN."""
    result = green.astype(float) - red.astype(float)
    return result if valid is None else result.where(valid)


def daily(close: pd.Series, vol: pd.Series | None = None) -> pd.DataFrame:
    """날마다의 종합 신호(signal: 1·0·−1)와 장기 추세(trend). lights.evaluate 를 날마다 부른 것과 같다."""
    close = close.dropna().astype(float)
    days = pd.Series(np.arange(1, len(close) + 1), index=close.index)
    ma20, ma50, ma200 = (close.rolling(n).mean() for n in (20, 50, 200))

    trend = points((close > ma50) & (ma50 > ma200), (close < ma50) & (ma50 < ma200), days >= 200)
    before = ma20.shift(5)
    short = points((close > ma20) & (ma20 > before), (close < ma20) & (ma20 < before))

    line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = line.ewm(span=9, adjust=False).mean()
    macd = points((line > signal) & (line > 0), (line < signal) & (line < 0))

    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rsi = (100 - 100 / (1 + gain / loss.where(loss != 0))).where(loss != 0, 100.0)
    momentum = points((rsi >= 50) & (rsi < 70), rsi < 40)

    parts = [trend, short, macd, momentum]
    names = ["trend", "short", "macd", "rsi"]
    if vol is not None:
        vol = vol.reindex(close.index).fillna(0).astype(float)
        base = vol.rolling(50).mean().shift(5)
        ratio = vol.rolling(5).mean() / base.where(base > 0)
        move = close / close.shift(5) - 1
        parts.append(points((ratio >= 1.2) & (move > 0), (ratio >= 1.2) & (move < 0), base > 0))
        names.append("volume")
    gap = close / close.rolling(YEAR, min_periods=1).max() - 1
    parts.append(points(gap >= -0.10, gap < -0.25))
    names.append("high")

    table = pd.concat(parts, axis=1, keys=names)
    score, count = table.sum(axis=1), table.notna().sum(axis=1)
    cut = np.maximum(2, np.ceil(count / 3))
    overall = points(score >= cut, score <= -cut)
    out = pd.DataFrame({"signal": overall, "trend": trend, "score": score})
    for name in names[1:]:
        out[f"part_{name}"] = table[name]
    out["part_trend"] = trend
    return out[days >= lights.MIN_DAYS]


def net_color(net: float) -> str:
    """기간의 (초록 일수 − 빨강 일수) ÷ 전체 일수로 그 기간의 색을 정한다."""
    return lights.GREEN if net >= NET_CUT else lights.RED if net <= -NET_CUT else lights.YELLOW


def periods(signal: pd.Series, adjusted: pd.Series, freq: str, limit: int) -> list[dict]:
    """주(freq='W-FRI') 또는 달(freq='M')마다 신호 일수와 수익률. 최신 기간이 마지막."""
    ends = adjusted.groupby(adjusted.index.to_period(freq)).last()
    returns = ends / ends.shift(1) - 1
    rows = []
    for period, group in list(signal.groupby(signal.index.to_period(freq)))[-limit:]:
        change = returns.get(period)
        rows.append(
            {
                "start": group.index[0].strftime("%Y-%m-%d"),
                "end": group.index[-1].strftime("%Y-%m-%d"),
                "green": int((group == 1).sum()),
                "yellow": int((group == 0).sum()),
                "red": int((group == -1).sum()),
                "color": net_color(group.mean()),
                "return": None if change is None or pd.isna(change) else float(change),
            }
        )
    return rows


def long_scores(table: pd.DataFrame) -> pd.DataFrame:
    """날마다의 장기 점수(0~100)와 등급. 그날까지의 신호만 쓴다. 신호가 1년치보다 짧으면 NaN.

    1년 신호 50점 + 최근 3개월 신호 30점 + 1년 중 장기 추세가 초록인 비율 20점.
    """
    year = table["signal"].rolling(YEAR).mean()
    quarter = table["signal"].rolling(QUARTER).mean()
    trend = (table["trend"] == 1).astype(float).where(table["trend"].notna())
    trend = trend.rolling(YEAR, min_periods=HALF).mean()
    score = 50 * (year + 1) / 2 + 30 * (quarter + 1) / 2 + 20 * trend
    grade = pd.Series(WATCH, index=table.index, dtype=object)
    grade[(score >= GOOD_SCORE) & (quarter > 0)] = GOOD
    grade[score < WEAK_SCORE] = WEAK
    return pd.DataFrame({"score": score, "quarter": quarter, "trend": trend, "grade": grade.where(score.notna())})


def summarize(close: pd.Series, vol: pd.Series | None, adjusted: pd.Series) -> dict | None:
    """한 종목의 주별·월별 통계와 장기 점수. 자료가 짧으면 None, 1년이 안 되면 long 만 None."""
    table = daily(close, vol)
    if table.empty:
        return None
    result = {
        "weeks": periods(table["signal"], adjusted, "W-FRI", WEEKS),
        "months": periods(table["signal"], adjusted, "M", MONTHS),
        "long": None,
    }
    last = long_scores(table).iloc[-1]
    if pd.notna(last["score"]):
        year = table["signal"].tail(YEAR)
        prices = adjusted.tail(YEAR + 1)
        result["long"] = {
            "score": round(float(last["score"])),
            "grade": last["grade"],
            "green": float((year == 1).mean()),
            "yellow": float((year == 0).mean()),
            "red": float((year == -1).mean()),
            "quarter": float(last["quarter"]),
            "trend": float(last["trend"]),
            "return1y": float(prices.iloc[-1] / prices.iloc[0] - 1),
            "mdd1y": max_drawdown(prices)["mdd"],
        }
    return result


def samples(close: pd.Series, vol: pd.Series | None, adjusted: pd.Series, benchmark: pd.Series) -> pd.DataFrame:
    """매달 마지막 거래일의 등급과 그 뒤 6개월·1년 수익률. 과거 검증용."""
    scores = long_scores(daily(close, vol))
    base = benchmark.reindex(adjusted.index).ffill()
    frame = pd.DataFrame({"grade": scores["grade"]})
    for label, span in (("half", HALF), ("year", YEAR)):
        frame[label] = adjusted.shift(-span) / adjusted - 1
        frame[f"{label}Excess"] = frame[label] - (base.shift(-span) / base - 1)
    frame = frame[frame.index >= adjusted.index[-1] - pd.DateOffset(years=BACKTEST_YEARS)]
    # 아직 끝나지 않은 이번 달은 뒤 수익률이 없어 아래에서 저절로 빠진다.
    monthly = frame.groupby(frame.index.to_period("M")).tail(1)
    return monthly[monthly["grade"].notna()].dropna(subset=["half", "halfExcess"])


def backtest(frames: list[pd.DataFrame]) -> dict | None:
    """등급별로 그 뒤 수익률을 모은다. 지금 목록에 있는 종목만 쓰므로 절대 수익률은 부풀려져 있다."""
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return None
    whole = pd.concat(frames)

    def describe(rows: pd.DataFrame) -> dict:
        result = {}
        for label in ("half", "year"):
            known = rows.dropna(subset=[label, f"{label}Excess"])
            result[label] = {
                "count": len(known),
                "mean": float(known[label].mean()) if len(known) else None,
                "median": float(known[label].median()) if len(known) else None,
                "beat": float((known[f"{label}Excess"] > 0).mean()) if len(known) else None,
            }
        return result

    return {
        "from": whole.index.min().strftime("%Y-%m"),
        "to": whole.index.max().strftime("%Y-%m"),
        "tickers": len(frames),
        "grades": {grade: describe(whole[whole["grade"] == grade]) for grade in (GOOD, WATCH, WEAK)},
        "all": describe(whole),
    }
