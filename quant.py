"""모의매매 v2: 퀀트 개념으로 종목을 고르고 청산을 관리한다. 실제 주문은 하지 않는다.

쓰는 개념
1. 시장 국면 필터(regime filter): SPY가 50일선 아래면 그날은 종목 수를 줄이거나 쉰다.
2. 주식신호등 필터: lights.py 와 같은 규칙으로 계산한 종합 신호가 빨강인 종목은 고르지 않는다.
3. 다요인 순위(multi-factor ranking): 3개월 모멘텀, 상대 거래량, 신호등 점수, 돌파 강도를
   후보들 사이에서 순위로 바꿔(횡단면 순위) 평균한 점수가 높은 순서로 고른다.
4. VWAP 확인: 5분봉 종가가 기준가와 그날 VWAP 위에 있을 때만 진입한다.
5. 청산 관리: 목표가(R 배수), 일정 이익 뒤 손절가를 본전으로 올리는 규칙을 검증 결과로 정한다.
규칙 값은 daytrade_backtest.py 의 앞 기간(학습)에서 고르고 뒤 기간(검증)으로 확인한다.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

import light_stats


@dataclass(frozen=True)
class Rule:
    name: str = "v1"
    target_r: float = 1.0         # 목표가 = 진입가 + target_r × 1주당 위험
    breakeven_r: float | None = None  # 고가가 이만큼(R) 오르면 손절가를 진입가로 올린다
    vwap: bool = False            # 진입 봉 종가가 VWAP 위여야 진입
    lights_min: int | None = None  # 종합 신호(−1·0·1)가 이 값 이상인 종목만. None이면 보지 않음
    rank: str = "dollarVolume"    # dollarVolume(v1) 또는 factor(다요인 순위)
    regime: bool = False          # SPY 50일선 아래면 risk_off_picks 개만
    risk_off_picks: int = 1
    near_fill: bool = True        # 돌파 종목이 모자라면 돌파 직전 종목으로 채운다
    min_rvol: float = 0.0         # 전일 거래량 ÷ 20일 평균 최소값

    def describe(self) -> dict:
        return asdict(self)


V1 = Rule()


def with_(rule: Rule, **changes) -> Rule:
    return replace(rule, **changes)


# ------------------------------------------------------------------ 신호등·국면

def light_table(close: pd.Series, vol: pd.Series | None) -> pd.DataFrame:
    """날마다의 종합 신호(signal: 1·0·−1)와 점수(score). 그날 종가까지만 쓴다(미래 정보 없음)."""
    return light_stats.daily(close, vol)


def regime_on(spy_close: pd.Series) -> pd.Series:
    """SPY 종가가 50일선 위면 True. 그날 종가 기준이므로 다음 날 매매에 쓴다."""
    spy_close = spy_close.dropna()
    return spy_close > spy_close.rolling(50).mean()


# ------------------------------------------------------------------ 순위

def factor_scores(rows: list[dict]) -> list[dict]:
    """후보마다 요인을 0~1 순위로 바꿔 평균한 factor 점수를 붙인다(횡단면 순위, 큰 값이 좋음)."""
    if not rows:
        return rows
    frame = pd.DataFrame(rows)
    parts = []
    for column in ("mom63", "volumeRatio", "lightScore", "breakout"):
        if column in frame and frame[column].notna().any():
            parts.append(frame[column].rank(pct=True).fillna(0.5))
    score = sum(parts) / len(parts) if parts else pd.Series(0.5, index=frame.index)
    return [{**row, "factor": float(value)} for row, value in zip(rows, score)]


def order_candidates(hits: list[dict], near: list[dict], rule: Rule) -> list[tuple[str, dict]]:
    """규칙에 맞는 후보를 고를 순서대로 돌려준다. (kind, candidate)"""
    def keep(row):
        if rule.lights_min is not None and (row.get("light") is None or row["light"] < rule.lights_min):
            return False
        return row.get("volumeRatio", 0) >= rule.min_rvol

    hits = [r for r in hits if keep(r)]
    near = [r for r in near if keep(r)] if rule.near_fill else []
    if rule.rank == "factor":
        hits = sorted(factor_scores(hits), key=lambda r: r["factor"], reverse=True)
    return [("breakout", r) for r in hits] + [("near", r) for r in near]


def picks_today(rule: Rule, base_picks: int, market_on: bool | None) -> int:
    if rule.regime and market_on is False:
        return min(base_picks, rule.risk_off_picks)
    return base_picks


# ------------------------------------------------------------------ 성과 지표

def performance(trades: list[dict], risk_dollars: float = 50.0) -> dict:
    """체결된 매매들의 R로 승률, 기대값, 손익비(profit factor), 최대 낙폭, 일별 샤프 비슷한 값."""
    filled = [t for t in trades if t.get("triggered")]
    r = np.array([t["r"] for t in filled], dtype=float)
    if not len(r):
        return {"trades": 0, "planned": len(trades)}
    by_day: dict[str, float] = {}
    for t in filled:
        by_day[t["date"]] = by_day.get(t["date"], 0.0) + t["r"]
    daily = np.array([by_day[d] for d in sorted(by_day)])
    curve = np.cumsum(daily)
    peak = np.maximum.accumulate(np.concatenate([[0.0], curve]))[1:]
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {
        "planned": len(trades),
        "trades": int(len(r)),
        "days": int(len(daily)),
        "winRate": float((r > 0).mean()),
        "avgR": float(r.mean()),
        "totalR": float(r.sum()),
        "pnl": float(r.sum() * risk_dollars),
        "profitFactor": float(gains / losses) if losses > 0 else None,
        "maxDrawdownR": float((peak - curve).max()),
        "sharpe": float(daily.mean() / daily.std() * np.sqrt(252)) if len(daily) > 1 and daily.std() > 0 else None,
        "target": sum(t["outcome"] == "target" for t in filled),
        "stop": sum(t["outcome"] == "stop" for t in filled),
        "breakeven": sum(t["outcome"] == "breakeven" for t in filled),
        "close": sum(t["outcome"] == "close" for t in filled),
    }
