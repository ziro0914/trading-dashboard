import numpy as np
import pandas as pd

import lights


def series(values, volume=None):
    index = pd.bdate_range("2023-01-02", periods=len(values))
    close = pd.Series(values, index=index, dtype=float)
    vol = None if volume is None else pd.Series(volume, index=index, dtype=float)
    return close, vol


def test_steady_uptrend_is_green():
    close, vol = series(np.linspace(50, 150, 300), np.r_[np.full(295, 1e6), np.full(5, 2e6)])
    result = lights.evaluate(close, vol)
    assert result["color"] == "green"
    assert {item["name"] for item in result["lights"]} >= {"장기 추세", "MACD", "거래량"}
    assert all(item["color"] != "red" for item in result["lights"])


def test_steady_downtrend_is_red():
    close, vol = series(np.linspace(150, 50, 300), np.r_[np.full(295, 1e6), np.full(5, 2e6)])
    result = lights.evaluate(close, vol)
    assert result["color"] == "red"
    assert result["score"] <= -4


def test_short_history_skips_long_trend():
    rng = np.random.default_rng(3)
    close, _ = series(50 * np.exp(np.cumsum(rng.normal(0, 0.02, 120))))
    result = lights.evaluate(close)
    names = [item["name"] for item in result["lights"]]
    assert "장기 추세" not in names and "거래량" not in names
    assert result["color"] in {"green", "yellow", "red"}
    assert sum(result["counts"].values()) == len(names)


def test_too_short_returns_none():
    close, _ = series(np.linspace(10, 20, 30))
    assert lights.evaluate(close) is None


def test_overall_thresholds():
    assert lights.overall(2, 6) == "green"
    assert lights.overall(1, 6) == "yellow"
    assert lights.overall(-2, 6) == "red"
    assert lights.overall(2, 4) == "green"
