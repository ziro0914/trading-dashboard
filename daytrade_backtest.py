"""모의매매 규칙 검증: v1(지금 규칙)과 퀀트 개념을 더한 규칙들을 과거에 똑같이 돌려 비교한다.

python daytrade_backtest.py            1시간봉 2년(학습 앞 60% · 검증 뒤 40%) + 5분봉 60일 확인
결과는 history/daytrade-backtest.json 에 저장되고 모의매매 탭 위쪽에 표시된다.

- 종목 선정은 그날 전날 종가까지의 자료만 쓴다(미래 정보 없음).
- 1시간봉은 5분봉보다 거칠다: 진입이 늦고, 한 봉에 손절·목표가 모두 닿으면 손절로 본다(보수적).
- 지금 유니버스에 있는 종목만 쓰므로(생존 편향) 절대 성과는 부풀려져 있을 수 있다. 규칙끼리 비교용이다.
- 수수료·슬리피지는 넣지 않았다. 대신 1회당 0.02R 을 빼서 본다(slippage).
"""
import itertools
import json
import sys
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

import daytrade as dt
import quant

OUT = dt.ROOT / "history" / "daytrade-backtest.json"
TRAIN_SHARE = 0.6
MIN_TRADES = 40
SLIPPAGE_R = 0.02


def rule_grid() -> list[quant.Rule]:
    exits = [(1.0, None), (1.5, None), (2.0, None), (1.5, 0.75), (2.0, 1.0), (3.0, 1.0)]
    rules = []
    for lights_min, rank, regime, use_vwap, (target, be) in itertools.product(
        (None, 0, 1), ("dollarVolume", "factor"), (False, True), (False, True), exits
    ):
        name = "+".join(
            part for part in (
                {None: "", 0: "신호등≠빨강", 1: "신호등초록"}[lights_min],
                "다요인순위" if rank == "factor" else "",
                "시장국면" if regime else "",
                "VWAP" if use_vwap else "",
                f"목표{target:g}R" + (f"·본전{be:g}R" if be else ""),
            ) if part
        )
        rules.append(quant.Rule(name=name, target_r=target, breakeven_r=be, vwap=use_vwap, lights_min=lights_min,
                                rank=rank, regime=regime, risk_off_picks=1))
    return rules


def enrich(rows: list[dict], closes: pd.DataFrame, light_rows: dict) -> list[dict]:
    for row in rows:
        close = closes[row["ticker"]].dropna()
        row["mom63"] = float(close.iloc[-1] / close.iloc[-64] - 1) if len(close) > 64 else None
        signal, score = light_rows.get(row["ticker"], (None, None))
        row["light"], row["lightScore"] = signal, score
    return rows


def split_sessions(bars: pd.DataFrame) -> dict[date, pd.DataFrame]:
    out = {}
    for day in sorted(set(bars.index.date)):
        session = dt.session_bars(bars, day)
        if len(session):
            out[day] = session
    return out


def load_bars_many(tickers: list[str], interval: str, period: str) -> dict[str, dict[date, pd.DataFrame]]:
    frame = dt._yf().download(tickers, period=period, interval=interval, auto_adjust=False, progress=False,
                              threads=True, group_by="ticker")
    out = {}
    for ticker in tickers:
        try:
            one = frame[ticker][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        except KeyError:
            continue
        if one.empty:
            continue
        one.index = pd.to_datetime(one.index).tz_convert(dt.ET)
        out[ticker] = split_sessions(one)
    return out


def simulate(daily: pd.DataFrame, sessions: dict, rules: list[quant.Rule], today: date) -> dict[str, list[dict]]:
    """날마다 규칙별로 종목을 고르고 그날 봉으로 결과를 낸다."""
    closes, highs, volumes = daily["Close"], daily["High"], daily["Volume"]
    tickers = [t for t in closes.columns if t != "SPY"]
    lights_by = {}
    levels_by = {}
    for t in tickers:
        frame = dt.single_daily(daily, t)
        if len(frame) < 80:
            continue
        lights_by[t] = quant.light_table(frame["Close"], frame["Volume"])
        levels_by[t] = dt.daily_levels(frame)
    market = quant.regime_on(closes["SPY"]) if "SPY" in closes else pd.Series(dtype=bool)
    days = sorted({d for s in sessions.values() for d in s if d < today})
    results = {rule.name: [] for rule in rules}
    for day in days:
        key = pd.Timestamp(day)
        past = daily.index[daily.index < key]
        if len(past) < 70:
            continue
        last = past[-1]
        part = slice(None, last)
        hits, near = dt.find_breakouts(closes.loc[part, tickers], highs.loc[part, tickers], volumes.loc[part, tickers])
        light_rows = {}
        for t, table in lights_by.items():
            if last in table.index:
                row = table.loc[last]
                light_rows[t] = (None if pd.isna(row["signal"]) else int(row["signal"]),
                                 None if pd.isna(row["score"]) else float(row["score"]))
        enrich(hits, closes.loc[part], light_rows)
        enrich(near, closes.loc[part], light_rows)
        on = bool(market.get(last)) if last in market.index else None
        for rule in rules:
            want = quant.picks_today(rule, dt.PICKS, on)
            chosen, seen = 0, set()
            for kind, candidate in quant.order_candidates(hits, near[:15], rule)[:30]:
                if chosen >= want:
                    break
                t = candidate["ticker"]
                if dt.company(t) in seen or t not in levels_by or day not in sessions.get(t, {}):
                    continue
                if key not in levels_by[t].index:
                    continue
                level, risk = levels_by[t].at[key, "level"], levels_by[t].at[key, "risk"]
                if not (np.isfinite(level) and np.isfinite(risk)) or risk <= 0 or level > dt.ACCOUNT / dt.PICKS:
                    continue
                seen.add(dt.company(t))
                chosen += 1
                outcome = dt.run_rule(sessions[t][day], float(level), float(risk), day, rule)
                if outcome["triggered"]:
                    outcome["r"] -= SLIPPAGE_R
                results[rule.name].append({"date": day.isoformat(), "ticker": t, "kind": kind, **outcome})
    return results


def periods(results: dict[str, list[dict]], cut: str) -> dict[str, dict]:
    out = {}
    for name, trades in results.items():
        out[name] = {
            "train": quant.performance([t for t in trades if t["date"] < cut]),
            "test": quant.performance([t for t in trades if t["date"] >= cut]),
            "all": quant.performance(trades),
        }
    return out


def score(perf: dict) -> float:
    if perf.get("trades", 0) < MIN_TRADES:
        return -9
    return perf["avgR"]


def main():
    today = datetime.now(timezone.utc).astimezone(dt.ET).date()
    stocks = dt.read_stocks()
    rules = rule_grid()
    daily = dt._yf().download(stocks + ["SPY"], period="3y", interval="1d", auto_adjust=False, progress=False, threads=True)
    daily.index = pd.to_datetime(daily.index).tz_localize(None).normalize()
    daily = daily[daily.index < pd.Timestamp(today)]

    hourly = load_bars_many(stocks, "60m", "730d")
    hourly_res = simulate(daily, hourly, rules, today)
    days = sorted({t["date"] for trades in hourly_res.values() for t in trades})
    cut = days[int(len(days) * TRAIN_SHARE)]
    hourly_perf = periods(hourly_res, cut)
    best = max(rules, key=lambda r: score(hourly_perf[r.name]["train"]))
    top = sorted(rules, key=lambda r: score(hourly_perf[r.name]["train"]), reverse=True)[:10]

    keep = {rules[0].name, best.name, *[r.name for r in top]}
    five = load_bars_many(stocks, "5m", "60d")
    five_rules = [r for r in rules if r.name in keep]
    five_res = simulate(daily, five, five_rules, today)

    report = {
        "created": datetime.now(timezone.utc).isoformat(),
        "hourly": {"from": days[0], "to": days[-1], "cut": cut},
        "baseline": rules[0].name,
        "best": best.describe(),
        "top": [{"rule": r.describe(), **hourly_perf[r.name]} for r in top],
        "baselinePerf": hourly_perf[rules[0].name],
        "fiveMinute": {name: quant.performance(trades) for name, trades in five_res.items()},
        "grid": {name: {k: v.get("avgR") for k, v in perf.items()} | {"trainTrades": perf["train"].get("trades")}
                 for name, perf in hourly_perf.items()},
        "slippageR": SLIPPAGE_R,
    }
    OUT.write_text(json.dumps(dt.clean(report), ensure_ascii=False, indent=1))
    print(json.dumps(dt.clean({k: report[k] for k in ("hourly", "best", "baselinePerf")}), ensure_ascii=False, indent=1))
    for row in report["top"]:
        print(row["rule"]["name"], "train", round(row["train"]["avgR"], 3), row["train"]["trades"],
              "test", row["test"].get("avgR"), row["test"].get("trades"))
    for name, perf in report["fiveMinute"].items():
        print("5m", name, perf.get("avgR"), perf.get("trades"), perf.get("winRate"))


if __name__ == "__main__":
    sys.exit(main())
