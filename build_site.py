"""GitHub Pages용 정적 사이트를 dist/ 에 만든다. 실행: python build_site.py [티커 ...]"""
import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from data import (
    BENCHMARK,
    MARKET_SYMBOLS,
    load_history,
    load_info,
    load_market,
    load_news,
    load_next_earnings,
    load_sectors,
    market_news,
    search_naver,
    short_name,
)
import ark_trades
import buy_signals
import daytrade
import etf_flows
import light_stats
import lights
import signals
from flows import load_flows, load_saved_days, load_ticker_map, save_day, save_ticker_map
from metrics import drawdown, max_drawdown, performance, slice_window, technical_summary

ROOT = Path(__file__).parent
DIST = ROOT / "dist"
WINDOWS = {"1년": 1, "3년": 3, "5년": 5, "10년": 10, "전체": None}
MAX_POINTS = 400
PAUSE_SECONDS = 0.4
MAX_FAILURE_RATE = 0.3
SPARK_DAYS = 60
INFO_FIELDS = [
    "longName", "shortName", "quoteType", "sector", "industry", "category", "exchange",
    "currentPrice", "regularMarketPrice", "previousClose", "marketCap", "totalAssets",
    "trailingPE", "forwardPE", "trailingEps", "fiftyTwoWeekHigh", "fiftyTwoWeekLow",
    "dividendYield", "beta", "targetMeanPrice", "recommendationKey",
    "numberOfAnalystOpinions", "longBusinessSummary",
]


def clean(value):
    """JSON에 넣을 수 있게 NaN을 None으로, 소수는 적당히 줄인다."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 4)
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return value


def day(value) -> str | None:
    return None if value is None else value.strftime("%Y-%m-%d")


def read_universe() -> dict[str, list[str]]:
    universe = {}
    for line in (ROOT / "universe.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            ticker, *aliases = [part.strip() for part in line.split(",")]
            universe[ticker] = aliases
    return universe


def build_window(hist, benchmark, years, compare) -> dict:
    close = hist["Close"]
    ma50, ma200 = close.rolling(50).mean(), close.rolling(200).mean()
    adjusted = slice_window(hist["Adj Close"], years)
    bench = slice_window(benchmark, years)
    bench = bench[bench.index >= adjusted.index[0]]
    dd = drawdown(adjusted)
    bench_dd = drawdown(bench).reindex(adjusted.index) if compare else None
    detail = max_drawdown(adjusted)

    # 점 수를 줄이되 MDD 저점과 마지막 날은 반드시 남긴다.
    step = max(1, len(adjusted) // MAX_POINTS)
    keep = set(adjusted.index[::step]) | {detail["trough"], adjusted.index[-1]}
    points = adjusted.index[adjusted.index.isin(keep)]

    result = {
        "dates": [day(date) for date in points],
        "close": close.reindex(points).tolist(),
        "ma50": ma50.reindex(points).tolist(),
        "ma200": ma200.reindex(points).tolist(),
        "drawdown": dd.reindex(points).tolist(),
        "benchDrawdown": bench_dd.reindex(points).tolist() if compare else None,
        "mdd": detail["mdd"],
        "peak": day(detail["peak"]),
        "trough": day(detail["trough"]),
        "recovery": day(detail["recovery"]),
        "current": detail["current"],
        "benchMdd": max_drawdown(bench)["mdd"] if compare and len(bench) > 1 else None,
    }
    result.update(performance(adjusted))
    return result


def build_light_stats(ticker, hist, info) -> dict | None:
    """신호등 주별·월별 통계. 실패해도 종목 화면은 그대로 만든다."""
    try:
        result = light_stats.summarize(hist["Close"], hist["Volume"], hist["Adj Close"])
    except Exception as error:
        print("LIGHT STATS FAIL", ticker, repr(error)[:160], flush=True)
        return None
    if result and result["long"]:
        name = f"{info.get('longName') or ''} {info.get('shortName') or ''}"
        result["long"]["leveraged"] = info.get("quoteType") == "ETF" and light_stats.is_leveraged(name)
    return result


def build_light_backtest(tickers, benchmark):
    """장기 점수가 과거에 실제로 도움이 됐는지 목록의 개별 주식으로 확인한다."""
    frames = []
    for ticker in tickers:
        try:
            if load_info(ticker).get("quoteType") == "EQUITY":
                hist = load_history(ticker)
                frames.append(light_stats.samples(hist["Close"], hist["Volume"], hist["Adj Close"], benchmark))
        except Exception as error:
            print("LIGHT BACKTEST FAIL", ticker, repr(error)[:160], flush=True)
    write_json(DIST / "data" / "light-backtest.json", light_stats.backtest(frames))


def light_index(stats) -> dict | None:
    """목록 화면에 쓸 만큼만 줄인 통계. 색은 오래된 것부터 g·y·r 한 글자씩."""
    if not stats:
        return None
    return {
        "weeks": "".join(row["color"][0] for row in stats["weeks"]),
        "months": "".join(row["color"][0] for row in stats["months"]),
        "long": stats["long"],
    }


def build_buy_signals(ticker, hist) -> dict | None:
    try:
        return buy_signals.ticker_signals(hist["Close"], hist["Adj Close"])
    except Exception as error:
        print("BUY SIGNALS FAIL", ticker, repr(error)[:160], flush=True)
        return None


def load_fear():
    try:
        return buy_signals.load_fear_greed()
    except Exception as error:
        print("FEAR GREED FAIL", repr(error)[:200], flush=True)
        return None


def build_ticker(ticker, benchmark) -> dict:
    hist = load_history(ticker)
    if len(hist) < 2:
        raise ValueError("가격 데이터 없음")
    info = load_info(ticker)
    is_etf = info.get("quoteType") == "ETF"
    try:
        earnings = None if is_etf else load_next_earnings(ticker)
    except Exception:
        earnings = None
    try:
        news = load_news(ticker, None if is_etf else short_name(info.get("longName")))
    except Exception:
        news = []
    span_days = (hist.index[-1] - hist.index[0]).days
    compare = ticker != BENCHMARK and not benchmark.empty
    windows = {
        label: build_window(hist, benchmark, years, compare)
        for label, years in WINDOWS.items()
        if years is None or span_days >= years * 365
    }
    return {
        "ticker": ticker,
        "benchmark": BENCHMARK if compare else None,
        "info": {field: info.get(field) for field in INFO_FIELDS},
        "lastClose": float(hist["Close"].iloc[-1]),
        "prevClose": float(hist["Close"].iloc[-2]),
        "priceDate": day(hist.index[-1]),
        "earnings": day(earnings),
        "technical": technical_summary(hist["Close"]),
        "lights": lights.evaluate(hist["Close"], hist["Volume"]),
        "lightStats": build_light_stats(ticker, hist, info),
        "buySignals": build_buy_signals(ticker, hist),
        "windows": windows,
        "news": [{**item, "time": item["time"].isoformat()} for item in news],
    }


def build_market() -> dict:
    market = load_market()
    rows = []
    for symbol, label in MARKET_SYMBOLS.items():
        series = market[symbol].dropna()
        if len(series) >= 2:
            rows.append(
                {
                    "symbol": symbol,
                    "label": label,
                    "last": float(series.iloc[-1]),
                    "previous": float(series.iloc[-2]),
                    "spark": series.tail(SPARK_DAYS).tolist(),
                }
            )
    spx, vix = market["^GSPC"].dropna(), market["^VIX"].dropna()
    vix_last = float(vix.iloc[-1]) if len(vix) else None
    fear = load_fear()
    return {
        "rows": rows,
        "fear": fear,
        "marketSignals": buy_signals.market_signals(fear, vix_last),
        "spxGap": float(spx.iloc[-1] / spx.tail(200).mean() - 1) if len(spx) >= 200 else None,
        "vix": float(vix.iloc[-1]) if len(vix) else None,
        "date": day(spx.index[-1]),
    }


def korean_name(ticker) -> str | None:
    try:
        return next((item["name"] for item in search_naver(ticker) if item["ticker"] == ticker), None)
    except Exception:
        return None


def write_json(path: Path, payload):
    path.write_text(json.dumps(clean(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":")))


def build_daytrade():
    """모의매매 게시물: 목록용 요약(daytrade.json)과 게시물별 전체 파일."""
    folder = DIST / "data" / "daytrade"
    folder.mkdir(parents=True, exist_ok=True)
    summary = []
    for path in sorted(daytrade.POSTS.glob("*.json"), reverse=True) if daytrade.POSTS.exists() else []:
        post = daytrade.upgrade(json.loads(path.read_text()))
        write_json(folder / path.name, post)
        trades = []
        for trade in post["trades"]:
            result = trade.get("result") or {}
            trades.append(
                {
                    "ticker": trade["ticker"],
                    "name": trade["name"],
                    "kind": trade["kind"],
                    "verdict": trade["timemachine"]["replay"]["verdict"][0],
                    "status": result.get("status"),
                    "triggered": result.get("triggered"),
                    "outcome": result.get("outcome"),
                    "r": result.get("r"),
                    "pnl": result.get("pnl"),
                }
            )
        summary.append({"date": post["date"], "trades": trades})
    write_json(DIST / "data" / "daytrade.json", summary)


def build_swing():
    """스윙 모의 계좌(history/swing/portfolio.json)와 검증 결과를 화면용 하나로 묶는다."""
    def read(path):
        try:
            return json.loads(path.read_text())
        except Exception:
            return None

    history = daytrade.ROOT / "history"
    research = {"portfolio": (read(history / "swing" / "backtest.json") or {}).get("periods")}
    intraday = read(history / "daytrade-backtest.json")
    if intraday:
        tests = [v["test"] for v in intraday["grid"].values() if v.get("test") is not None]
        research["intraday"] = {
            "from": intraday["hourly"]["from"], "cut": intraday["hourly"]["cut"], "to": intraday["hourly"]["to"],
            "rules": len(tests), "positiveTest": sum(t > 0 for t in tests), "bestTest": max(tests) if tests else None,
            "baseline": {k: intraday["baselinePerf"][k].get("avgR") for k in ("train", "test")},
        }
    swing_rules = read(history / "swing-backtest.json")
    if swing_rules:
        def find(**want):
            return next((r for r in swing_rules["rows"] if all(r["rule"][k] == v for k, v in want.items())), None)
        chosen = find(signal="breakout", lights_green=True, regime=False, stop_atr=1.5, exit="red")
        random = find(signal="random", regime=False, stop_atr=1.5, exit="red")
        if chosen and random:
            research["rule"] = {
                "from": swing_rules["from"], "testFrom": swing_rules["testFrom"],
                "train": chosen["train"]["avgR"], "test": chosen["test"]["avgR"],
                "trainRandom": random["train"]["avgR"], "testRandom": random["test"]["avgR"],
                "trades": chosen["all"]["trades"], "positiveYears": chosen["all"]["positiveYears"],
                "years": chosen["all"]["yearCount"],
            }
    write_json(DIST / "data" / "swing.json", {"portfolio": read(history / "swing" / "portfolio.json"), "research": research})


def build_quant():
    """퀀트 노트(quant_notes.json)와 퀀트 실험실 결과(history/quant-lab.json)를 화면용 하나로 묶는다."""
    notes = json.loads((daytrade.ROOT / "quant_notes.json").read_text())
    lab_path = daytrade.ROOT / "history" / "quant-lab.json"
    lab = json.loads(lab_path.read_text()) if lab_path.exists() else None
    write_json(DIST / "data" / "quant.json", {**notes, "lab": lab})


def daily_bars(ticker) -> pd.DataFrame:
    """매매 신호용 일봉(분할·배당 반영 시가·고가·저가·종가), 최근 5년."""
    hist = yf.Ticker(ticker).history(period="5y", auto_adjust=True)
    hist.index = hist.index.tz_localize(None).normalize()
    return hist.dropna(subset=["High", "Low", "Close"])


def build_signals():
    def name(ticker):
        info = load_info(ticker)
        return info.get("shortName") or info.get("longName")

    payload = signals.build(daily_bars, name)
    payload["updated"] = datetime.now(timezone.utc).isoformat()
    write_json(DIST / "data" / "signals.json", payload)


def main():
    universe = read_universe()
    tickers = sys.argv[1:] or list(universe)
    shutil.rmtree(DIST, ignore_errors=True)
    (DIST / "data").mkdir(parents=True)
    shutil.copy(ROOT / "site" / "index.html", DIST / "index.html")
    (DIST / ".nojekyll").touch()

    benchmark = load_history(BENCHMARK)["Adj Close"]
    write_json(DIST / "data" / "market.json", build_market())
    try:
        news = market_news()
        write_json(DIST / "data" / "market-news.json", [{**item, "time": item["time"].isoformat()} for item in news])
    except Exception as error:
        print("MARKET NEWS FAIL", repr(error)[:200], flush=True)
    try:
        write_json(DIST / "data" / "sectors.json", load_sectors())
    except Exception as error:
        print("SECTORS FAIL", repr(error)[:200], flush=True)

    try:
        known = load_ticker_map()
        flows = load_flows(tickers=known)
        write_json(DIST / "data" / "flows.json", flows)
        save_day(flows["daily"])
        save_ticker_map(known)
    except Exception as error:
        flows = None
        print("FLOWS FAIL", repr(error)[:200], flush=True)
    if flows and len(sys.argv) == 1:
        # 순위에 오른 종목은 목록 밖이어도 눌러볼 수 있게 함께 만든다.
        rows = [row for view in flows.values() for side in ("netBuy", "netSell") for row in view[side]]
        tickers += [ticker for ticker in dict.fromkeys(row["ticker"] for row in rows) if ticker and ticker not in universe]

    write_json(DIST / "data" / "flows-history.json", load_saved_days())

    try:
        write_json(DIST / "data" / "etf-flows.json", etf_flows.load_etf_flows())
    except Exception as error:
        print("ETF FLOWS FAIL", repr(error)[:200], flush=True)
    write_json(DIST / "data" / "etf-flows-history.json", etf_flows.load_saved_days())

    try:
        ark_trades.load_ark_trades()
    except Exception as error:
        print("ARK FAIL", repr(error)[:200], flush=True)
    write_json(DIST / "data" / "ark-history.json", ark_trades.load_saved_days())

    build_daytrade()
    try:
        build_swing()
    except Exception as error:
        print("SWING FAIL", repr(error)[:200], flush=True)
    try:
        build_quant()
    except Exception as error:
        print("QUANT FAIL", repr(error)[:200], flush=True)
    try:
        build_signals()
    except Exception as error:
        print("SIGNALS FAIL", repr(error)[:200], flush=True)

    index, failed = [], []
    for ticker in tickers:
        try:
            payload = build_ticker(ticker, benchmark)
            write_json(DIST / "data" / f"{ticker}.json", payload)
            info = payload["info"]
            light = payload["lights"]
            price = info.get("currentPrice") or info.get("regularMarketPrice") or payload["lastClose"]
            previous = info.get("previousClose") or payload["prevClose"]
            index.append(
                {
                    "ticker": ticker,
                    "type": info.get("quoteType"),
                    "price": price,
                    "change": price / previous - 1,
                    "earnings": payload["earnings"],
                    "name": info.get("longName") or info.get("shortName") or ticker,
                    "korean": korean_name(ticker),
                    "aliases": universe.get(ticker, []),
                    "light": {"color": light["color"], "score": light["score"]} if light else None,
                    "lightStats": light_index(payload["lightStats"]),
                }
            )
            print("OK", ticker, flush=True)
        except Exception as error:
            failed.append(ticker)
            print("FAIL", ticker, repr(error)[:160], flush=True)
        time.sleep(PAUSE_SECONDS)

    try:
        build_light_backtest([ticker for ticker in tickers if ticker in universe and ticker not in failed], benchmark)
    except Exception as error:
        print("LIGHT BACKTEST FAIL", repr(error)[:200], flush=True)

    write_json(
        DIST / "data" / "index.json",
        {"updated": datetime.now(timezone.utc).isoformat(), "tickers": index},
    )
    print(f"{len(index)} ok, {len(failed)} failed: {failed}")
    # 실패가 많으면 배포를 멈춰 이전 사이트를 유지한다.
    if len(failed) > len(tickers) * MAX_FAILURE_RATE:
        sys.exit(1)


if __name__ == "__main__":
    main()
