"""며칠 보유(스윙) 모의매매 규칙 검증. 일봉(분할·배당 반영)으로 여러 해를 돌린다.

python swing_backtest.py [일봉 pickle]   결과: history/swing-backtest.json

- 신호는 그날 종가까지의 자료로 계산하고, 다음 날 시가에 산다(미래 정보 없음).
- 손절가는 장중 저가로 확인하고, 시가가 손절가 아래로 갭하락하면 시가에 판다.
- 추세 청산 신호도 종가로 확인하고 다음 날 시가에 판다.
- 매매마다 왕복 0.1%(수수료·슬리피지)를 뺀다.
- 지금 유니버스 종목만 쓰므로 생존 편향이 있다. 그래서 신호 없이 아무 날에나 산 '무작위 진입'을
  같은 청산 규칙으로 돌려 함께 보여준다. 신호의 실력 = 신호 결과 − 무작위 진입 결과.
"""
import itertools
import json
import sys
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

import daytrade as dt
import light_stats

OUT = dt.ROOT / "history" / "swing-backtest.json"
TEST_FROM = "2023-01-01"
COST = 0.001


@dataclass(frozen=True)
class Swing:
    signal: str = "breakout"      # breakout(20일 종가 신고가), green(신호등이 초록으로 바뀜), random
    lights_green: bool = False    # 진입 날 신호등 초록일 때만
    regime: bool = False          # SPY가 200일선 위일 때만
    stop_atr: float = 2.0         # 첫 손절 = 진입가 − stop_atr × ATR14
    exit: str = "low10"           # low10/low20(N일 최저 종가 이탈), chandelier(최고 종가 − 3 ATR), hold5, red(신호등 빨강)
    max_hold: int = 60

    @property
    def name(self) -> str:
        parts = [{"breakout": "20일 신고가", "green": "신호등 초록 전환", "random": "무작위 진입"}[self.signal]]
        if self.lights_green and self.signal != "green":
            parts.append("신호등 초록")
        if self.regime:
            parts.append("SPY 200일선 위")
        parts.append(f"손절 {self.stop_atr:g}ATR")
        parts.append({"low10": "10일 최저 이탈 청산", "low20": "20일 최저 이탈 청산", "chandelier": "고점−3ATR 청산",
                      "hold5": "5일 보유", "red": "신호등 빨강 청산"}[self.exit])
        return " · ".join(parts)


def prepare(daily: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    frame = pd.DataFrame({k: daily[k][ticker] for k in ("Open", "High", "Low", "Close", "Volume")}).dropna()
    if len(frame) < 260:
        return None
    table = light_stats.daily(frame["Close"], frame["Volume"])
    frame["light"] = table["signal"].reindex(frame.index)
    frame["atr"] = dt.atr(frame)
    close = frame["Close"]
    frame["breakout"] = close > close.rolling(20).max().shift()
    frame["turnGreen"] = (frame["light"] == 1) & (frame["light"].shift() != 1)
    frame["low10"] = close.rolling(10).min().shift()
    frame["low20"] = close.rolling(20).min().shift()
    return frame


def run(frame: pd.DataFrame, rule: Swing, regime: pd.Series, seed: int) -> list[dict]:
    o, h, l, c = (frame[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    atr, light = frame["atr"].to_numpy(), frame["light"].to_numpy()
    low10, low20 = frame["low10"].to_numpy(), frame["low20"].to_numpy()
    if rule.signal == "breakout":
        signal = frame["breakout"].to_numpy()
    elif rule.signal == "green":
        signal = frame["turnGreen"].to_numpy()
    else:
        signal = (np.arange(len(frame)) + seed) % 15 == 0
    on = regime.reindex(frame.index).fillna(False).to_numpy()
    dates = frame.index
    trades, i, n = [], 252, len(frame)
    while i < n - 1:
        ok = signal[i] and np.isfinite(atr[i]) and atr[i] > 0
        if ok and rule.lights_green and light[i] != 1:
            ok = False
        if ok and rule.regime and not on[i]:
            ok = False
        if not ok:
            i += 1
            continue
        entry_day = i + 1
        entry = o[entry_day]
        risk = rule.stop_atr * atr[i]
        stop = entry - risk
        top = c[i]
        exit_price, exit_day = None, None
        j = entry_day
        while j < n:
            if l[j] <= stop:
                exit_price, exit_day = min(o[j], stop) if j > entry_day else min(stop, entry), j
                break
            top = max(top, c[j])
            leave = False
            if rule.exit == "low10":
                leave = c[j] < low10[j]
            elif rule.exit == "low20":
                leave = c[j] < low20[j]
            elif rule.exit == "chandelier":
                leave = c[j] < top - 3 * atr[j]
            elif rule.exit == "hold5":
                leave = j - entry_day >= 4
            elif rule.exit == "red":
                leave = light[j] == -1
            if j - entry_day >= rule.max_hold - 1:
                leave = True
            if leave:
                if j + 1 < n:
                    exit_price, exit_day = o[j + 1], j + 1
                break
            j += 1
        if exit_price is None:
            break  # 아직 들고 있는 매매는 빼고 끝낸다
        ret = exit_price / entry - 1 - COST
        trades.append({"date": dates[entry_day].strftime("%Y-%m-%d"), "r": (exit_price - entry - COST * entry) / risk,
                       "ret": ret, "days": int(exit_day - entry_day + 1)})
        i = exit_day
    return trades


def stats(trades: list[dict]) -> dict:
    if not trades:
        return {"trades": 0}
    r = np.array([t["r"] for t in trades])
    ret = np.array([t["ret"] for t in trades])
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    years = {}
    for t in trades:
        years.setdefault(t["date"][:4], []).append(t["r"])
    return {
        "trades": int(len(r)),
        "winRate": float((r > 0).mean()),
        "avgR": float(r.mean()),
        "avgReturn": float(ret.mean()),
        "profitFactor": float(gains / losses) if losses else None,
        "avgDays": float(np.mean([t["days"] for t in trades])),
        "years": {y: round(float(np.mean(v)), 3) for y, v in sorted(years.items())},
        "positiveYears": sum(np.mean(v) > 0 for v in years.values()),
        "yearCount": len(years),
    }


def grid() -> list[Swing]:
    rules = []
    for signal, lights_green, regime, stop, exit_ in itertools.product(
        ("breakout", "green", "random"), (False, True), (False, True), (1.5, 2.0, 3.0),
        ("low10", "low20", "chandelier", "hold5", "red"),
    ):
        if signal != "breakout" and lights_green:
            continue
        rules.append(Swing(signal, lights_green, regime, stop, exit_))
    return rules


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else None
    if source:
        daily = pd.read_pickle(source)
    else:
        stocks = dt.read_stocks()
        daily = dt._yf().download(stocks + ["SPY"], period="12y", interval="1d", auto_adjust=True, progress=False)
        daily.index = pd.to_datetime(daily.index).tz_localize(None).normalize()
    spy = daily["Close"]["SPY"].dropna()
    regime = spy > spy.rolling(200).mean()
    tickers = [t for t in daily["Close"].columns if t != "SPY" and t not in dt.ETFS]
    frames = {t: f for t in tickers if (f := prepare(daily, t)) is not None}
    rows = []
    for rule in grid():
        trades = []
        for k, (t, frame) in enumerate(frames.items()):
            trades += [{**x, "ticker": t} for x in run(frame, rule, regime, k)]
        train = [t for t in trades if t["date"] < TEST_FROM]
        test = [t for t in trades if t["date"] >= TEST_FROM]
        rows.append({"rule": {**asdict(rule), "name": rule.name}, "train": stats(train), "test": stats(test), "all": stats(trades)})
        print(f"{rule.name:60s} train {rows[-1]['train'].get('avgR', 0):+.3f} ({len(train)})  test {rows[-1]['test'].get('avgR', 0):+.3f} ({len(test)})")
    OUT.write_text(json.dumps(dt.clean({"from": str(daily.index[0].date()), "to": str(daily.index[-1].date()),
                                        "testFrom": TEST_FROM, "tickers": len(frames), "cost": COST, "rows": rows}),
                              ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
