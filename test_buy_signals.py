import numpy as np
import pandas as pd

import buy_signals


def series(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_crash_turns_on_ticker_signals():
    up = np.linspace(100, 200, 900)
    crash = np.linspace(200, 120, 60)
    close = series(np.r_[up, crash])
    result = buy_signals.ticker_signals(close, close)
    on = {item["key"]: item["on"] for item in result["signals"]}
    assert on == {"rsi": True, "drop": True, "ma200": True}
    assert result["gapHigh"] < -0.35
    assert result["depths"][0]["depth"] == -0.10
    assert result["depths"][-1]["price"] == result["high"] * 0.5


def test_steady_rise_has_no_ticker_signals():
    wiggle = np.sin(np.arange(900) / 5) * 3
    close = series(np.linspace(100, 300, 900) + wiggle)
    result = buy_signals.ticker_signals(close, close)
    assert not any(item["on"] for item in result["signals"])


def test_yearly_drops_skip_short_first_year():
    close = series(np.linspace(100, 110, 300), start="2020-12-01")
    years = [row["year"] for row in buy_signals.yearly_drops(close)]
    assert 2020 not in years and 2021 in years


def test_market_signals_and_actions():
    items = buy_signals.market_signals({"score": 15, "rating": "극단적 공포"}, 32.0)
    assert [item["on"] for item in items] == [True, True]
    missing = buy_signals.market_signals(None, None)
    assert not any(item["on"] for item in missing) and missing[0]["value"] == "자료 없음"
    assert [buy_signals.action(n) for n in (0, 1, 2, 3, 5)] == [
        "매달 사던 것만 산다", "지켜본다", "살 돈을 준비한다", "비중을 늘린다", "비중을 늘린다"]
