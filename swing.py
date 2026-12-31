"""스윙 모의매매: 20일 신고가 + 주식신호등 초록에 사고, 신호등이 빨강이 되거나 손절가에 닿으면 판다.

python swing.py update            최근 2년 일봉으로 '지난 1년 같은 규칙이었다면'과 실시간 모의 계좌를 다시 계산
python swing.py backtest [pickle] 여러 해 일봉으로 계좌 단위 성과(연수익률·최대 낙폭, SPY 비교)

규칙(swing_backtest.py 의 2015~2022년 학습 구간에서 고르고 2023년 이후로 확인한 것)
- 진입: 그날 종가가 직전 20거래일 종가를 모두 넘고(20일 신고가) 그날 신호등 종합이 초록 → 다음 날 시가에 매수
- 같은 날 후보가 빈자리보다 많으면 3개월 수익률(모멘텀)이 큰 순서
- 수량: 손절까지 잃는 돈이 계좌의 1%(5,000달러면 50달러), 한 종목은 계좌의 1/MAX_POSITIONS 이하
- 손절: 진입가 − 1.5 × ATR14 (장중 저가로 확인, 갭하락이면 시가)
- 청산: 신호등 종합이 빨강이 된 날 종가 확인 → 다음 날 시가 매도
- 매매마다 편도 0.05% 비용. 실제 주문은 하지 않는다.
"""
import json
import math
import sys
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

import daytrade as dt
import light_stats

FOLDER = dt.ROOT / "history" / "swing"
ACCOUNT = 5000.0
RISK_SHARE = 0.01
MAX_POSITIONS = 5
STOP_ATR = 1.5
SIDE_COST = 0.0005
LIVE_START = "2027-01-04"
RANDOM_SEEDS = 10   # 실시간 모의 계좌 시작(이 날 시가부터 매매)


def prepare(frame: pd.DataFrame) -> pd.DataFrame | None:
    """한 종목 일봉에 신호를 붙인다. 모든 값은 그날 종가까지의 자료로만 계산한다."""
    frame = frame.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(frame) < 120:
        return None
    close = frame["Close"]
    table = light_stats.daily(close, frame.get("Volume"))
    frame["light"] = table["signal"].reindex(frame.index)
    frame["atr"] = dt.atr(frame)
    frame["entry"] = (close > close.rolling(20).max().shift()) & (frame["light"] == 1)
    frame["exit"] = frame["light"] == -1
    frame["mom63"] = close / close.shift(63) - 1
    return frame


def frames_from(daily: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        try:
            one = pd.DataFrame({k: daily[k][t] for k in ("Open", "High", "Low", "Close", "Volume")})
        except KeyError:
            continue
        if (prepared := prepare(one)) is not None:
            out[t] = prepared
    return out


def simulate(frames: dict[str, pd.DataFrame], start: str, account: float = ACCOUNT, end: str | None = None) -> dict:
    """start 날 시가부터 계좌를 굴린다. 신호는 전날 종가에서 나온 것만 쓴다."""
    days = sorted({d for f in frames.values() for d in f.index if d >= pd.Timestamp(start)})
    if end:
        days = [d for d in days if d <= pd.Timestamp(end)]
    cash, positions, closed, curve = account, {}, [], []
    pending_in: list[str] = []
    pending_out: set[str] = set()
    prev_day = None
    for day in days:
        bars = {t: f.loc[day] for t, f in frames.items() if day in f.index}
        # 1) 시가: 전날 정한 매도, 그다음 매수
        for t in sorted(pending_out):
            if t in positions and t in bars:
                cash += sell(positions.pop(t), t, day, float(bars[t]["Open"]), "신호등 빨강", closed)
        pending_out = set()
        equity = cash + sum(p["shares"] * float(bars[t]["Open"]) if t in bars else p["value"] for t, p in positions.items())
        for t in pending_in:
            if len(positions) >= MAX_POSITIONS or t in positions or t not in bars or prev_day is None:
                continue
            frame = frames[t]
            if prev_day not in frame.index:
                continue
            price = float(bars[t]["Open"])
            risk = STOP_ATR * float(frame.at[prev_day, "atr"])
            if not (math.isfinite(risk) and risk > 0 and price > 0):
                continue
            budget = min(cash, equity / MAX_POSITIONS)
            shares = min(math.floor(equity * RISK_SHARE / risk), math.floor(budget / (price * (1 + SIDE_COST))))
            if shares <= 0:
                continue
            cost = shares * price * (1 + SIDE_COST)
            cash -= cost
            positions[t] = {"shares": shares, "entry": price, "stop": round(price - risk, 2), "risk": risk,
                            "date": day.strftime("%Y-%m-%d"), "value": shares * price}
        pending_in = []
        # 2) 장중: 손절
        for t in list(positions):
            if t not in bars:
                continue
            p, bar = positions[t], bars[t]
            if float(bar["Low"]) <= p["stop"]:
                fill = min(float(bar["Open"]), p["stop"]) if p["date"] != day.strftime("%Y-%m-%d") else p["stop"]
                cash += sell(positions.pop(t), t, day, fill, "손절", closed)
        # 3) 종가: 평가, 다음 날 할 일
        for t, p in positions.items():
            if t in bars:
                p["value"] = p["shares"] * float(bars[t]["Close"])
                p["last"] = float(bars[t]["Close"])
                if bool(bars[t]["exit"]):
                    pending_out.add(t)
        equity = cash + sum(p["value"] for p in positions.values())
        curve.append({"date": day.strftime("%Y-%m-%d"), "equity": equity, "cash": cash, "positions": len(positions)})
        free = MAX_POSITIONS - len(positions) + len(pending_out)
        candidates = [(t, float(b["mom63"]) if pd.notna(b["mom63"]) else -9) for t, b in bars.items()
                      if bool(b["entry"]) and t not in positions]
        candidates.sort(key=lambda x: x[1], reverse=True)
        pending_in = [t for t, _ in candidates[:max(0, free)]]
        prev_day = day
    return {
        "start": start,
        "account": account,
        "equity": curve[-1]["equity"] if curve else account,
        "curve": curve,
        "open": [{"ticker": t, **p} for t, p in positions.items()],
        "closed": closed,
        "nextBuys": pending_in,
        "nextSells": sorted(pending_out),
    }


def sell(position: dict, ticker: str, day, price: float, reason: str, closed: list) -> float:
    proceeds = position["shares"] * price * (1 - SIDE_COST)
    paid = position["shares"] * position["entry"] * (1 + SIDE_COST)
    closed.append({
        "ticker": ticker, "date": position["date"], "exitDate": day.strftime("%Y-%m-%d"), "shares": position["shares"],
        "entry": position["entry"], "exit": price, "stop": position["stop"], "reason": reason,
        "pnl": proceeds - paid, "ret": proceeds / paid - 1, "r": (proceeds - paid) / (position["shares"] * position["risk"]),
    })
    return proceeds


def summary(result: dict, benchmark: pd.Series | None = None) -> dict:
    curve = pd.Series([c["equity"] for c in result["curve"]], index=pd.to_datetime([c["date"] for c in result["curve"]]))
    if curve.empty:
        return {}
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 1 / 365.25)
    total = curve.iloc[-1] / result["account"] - 1
    mdd = float((curve / curve.cummax() - 1).min())
    trades = result["closed"]
    r = np.array([t["r"] for t in trades]) if trades else np.array([])
    out = {
        "from": curve.index[0].strftime("%Y-%m-%d"), "to": curve.index[-1].strftime("%Y-%m-%d"),
        "equity": float(curve.iloc[-1]), "return": float(total), "cagr": float((1 + total) ** (1 / years) - 1) if years >= 1 else None,
        "mdd": mdd, "trades": len(trades), "winRate": float((r > 0).mean()) if len(r) else None,
        "avgR": float(r.mean()) if len(r) else None,
        "avgDays": float(np.mean([(pd.Timestamp(t["exitDate"]) - pd.Timestamp(t["date"])).days for t in trades])) if trades else None,
        "exposure": float(np.mean([c["positions"] for c in result["curve"]]) / MAX_POSITIONS),
    }
    if benchmark is not None:
        spy = benchmark.reindex(curve.index).ffill().dropna()
        if len(spy) > 1:
            out["spyReturn"] = float(spy.iloc[-1] / spy.iloc[0] - 1)
            out["spyMdd"] = float((spy / spy.cummax() - 1).min())
            out["spyCagr"] = float((spy.iloc[-1] / spy.iloc[0]) ** (1 / years) - 1) if years >= 1 else None
    return out


def load(period: str) -> pd.DataFrame:
    stocks = dt.read_stocks()
    daily = dt._yf().download(stocks + ["SPY"], period=period, interval="1d", auto_adjust=True, progress=False, threads=True)
    daily.index = pd.to_datetime(daily.index).tz_localize(None).normalize()
    return daily


def complete_days(daily: pd.DataFrame) -> pd.DataFrame:
    """장중이면 아직 끝나지 않은 오늘 일봉은 뺀다."""
    now = datetime.now(timezone.utc).astimezone(dt.ET)
    close_at = dt.session_times(now.date())["close"]
    if now.time() < close_at:
        daily = daily[daily.index < pd.Timestamp(now.date())]
    return daily


def update():
    daily = complete_days(load("3y"))
    tickers = [t for t in daily["Close"].columns if t not in dt.ETFS and t != "SPY"]
    frames = frames_from(daily, tickers)
    spy = daily["Close"]["SPY"].dropna()
    last = daily.index[-1]
    year_ago = (last - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
    replay = simulate(frames, year_ago)
    live = simulate(frames, LIVE_START) if last >= pd.Timestamp(LIVE_START) else None
    FOLDER.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated": datetime.now(timezone.utc).isoformat(),
        "asOf": last.strftime("%Y-%m-%d"),
        "rule": {"account": ACCOUNT, "riskShare": RISK_SHARE, "maxPositions": MAX_POSITIONS, "stopAtr": STOP_ATR,
                 "cost": SIDE_COST, "liveStart": LIVE_START},
        "replay": {**replay, "summary": summary(replay, spy)},
        "live": {**live, "summary": summary(live, spy)} if live else {"start": LIVE_START, "summary": {}},
    }
    (FOLDER / "portfolio.json").write_text(json.dumps(dt.clean(payload), ensure_ascii=False, indent=1))
    print("스윙 모의 계좌:", payload["asOf"], "지난 1년", payload["replay"]["summary"].get("return"),
          "다음 매수", replay["nextBuys"], "다음 매도", replay["nextSells"])


def backtest(source: str | None):
    daily = pd.read_pickle(source) if source else load("12y")
    tickers = [t for t in daily["Close"].columns if t not in dt.ETFS and t != "SPY"]
    frames = frames_from(daily, tickers)
    spy = daily["Close"]["SPY"].dropna()
    periods = (("학습 2016~2022", "2016-01-04", "2022-12-31"), ("검증 2023~", "2023-01-03", None), ("전체 2016~", "2016-01-04", None))
    rows = {}
    for label, start, end in periods:
        rows[label] = summary(simulate(frames, start, 100_000.0, end), spy)
        print(label, json.dumps(dt.clean(rows[label]), ensure_ascii=False))
    # 같은 청산 규칙에 진입만 무작위(하루 1/15 확률)로 바꾼 계좌 10개: 생존 편향과 운을 가늠하는 기준
    for seed in range(RANDOM_SEEDS):
        rng = np.random.default_rng(100 + seed)
        noise = {t: f.assign(entry=rng.random(len(f)) < 1 / 15) for t, f in frames.items()}
        for label, start, end in periods:
            got = summary(simulate(noise, start, 100_000.0, end), spy)
            rows[label].setdefault("randomCagr", []).append(got["cagr"])
            rows[label].setdefault("randomMdd", []).append(got["mdd"])
    for label in rows:
        cagr, mdd = rows[label].pop("randomCagr"), rows[label].pop("randomMdd")
        rows[label]["random"] = {"seeds": len(cagr), "cagrMedian": float(np.median(cagr)), "cagrP10": float(np.percentile(cagr, 10)),
                                 "cagrP90": float(np.percentile(cagr, 90)), "mddMedian": float(np.median(mdd))}
        print(label, "무작위 진입", rows[label]["random"])
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "backtest.json").write_text(json.dumps(dt.clean({"created": datetime.now(timezone.utc).isoformat(),
                                                               "tickers": len(frames), "periods": rows}),
                                                     ensure_ascii=False, indent=1))


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "update":
        update()
    elif command == "backtest":
        backtest(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
