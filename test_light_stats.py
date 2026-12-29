import numpy as np
import pandas as pd
import pytest

import light_stats
import lights

POINTS = {"green": 1, "yellow": 0, "red": -1}


def walk(days, seed=1, drift=0.0005):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(end="2026-12-28", periods=days)
    close = pd.Series(80 * np.exp(np.cumsum(rng.normal(drift, 0.02, days))), index=index)
    return close, pd.Series(rng.lognormal(14, 0.5, days), index=index)


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("with_volume", [True, False])
def test_daily_matches_the_light_shown_each_day(seed, with_volume):
    close, vol = walk(420, seed)
    vol = vol if with_volume else None
    table = light_stats.daily(close, vol)
    assert len(table) == 420 - lights.MIN_DAYS + 1
    for day in table.index:
        shown = lights.evaluate(close[:day], None if vol is None else vol[:day])
        assert table.loc[day, "signal"] == POINTS[shown["color"]], day


def test_periods_count_every_day_once():
    close, vol = walk(600)
    signal = light_stats.daily(close, vol)["signal"]
    months = light_stats.periods(signal, close, "M", 12)
    assert len(months) == 12 and months[-1]["end"] == "2026-12-28"
    assert [m["start"] for m in months] == sorted(m["start"] for m in months)
    for month in months:
        assert month["green"] + month["yellow"] + month["red"] == len(signal[month["start"]:month["end"]])
    november = close["2026-11"].iloc[-1] / close["2026-10"].iloc[-1] - 1
    assert months[-2]["return"] == pytest.approx(november)
    weeks = light_stats.periods(signal, close, "W-FRI", 12)
    assert weeks[-1]["start"] == "2026-12-28" and weeks[-2]["end"] == "2026-12-25"


def test_grades_follow_the_trend():
    index = pd.bdate_range("2023-01-02", periods=700)
    rng = np.random.default_rng(0)
    noise = np.cumsum(rng.normal(0, 0.004, 700))
    up = pd.Series(50 * np.exp(np.linspace(0, 1.5, 700) + noise), index=index)
    down = pd.Series(50 * np.exp(np.linspace(0, -1.5, 700) + noise), index=index)
    good, weak = (light_stats.summarize(s, None, s)["long"] for s in (up, down))
    assert good["grade"] == "good" and weak["grade"] == "weak"
    assert 0 <= weak["score"] < good["score"] <= 100
    assert good["green"] + good["yellow"] + good["red"] == pytest.approx(1)


def test_short_history_has_periods_but_no_long_score():
    close, vol = walk(200)
    result = light_stats.summarize(close, vol, close)
    assert result["long"] is None and result["months"]
    assert light_stats.summarize(close.head(30), None, close.head(30)) is None


def test_scores_do_not_look_ahead():
    close, vol = walk(900)
    full = light_stats.long_scores(light_stats.daily(close, vol))["score"]
    cut = light_stats.long_scores(light_stats.daily(close[:700], vol[:700]))["score"]
    pd.testing.assert_series_equal(full[cut.index], cut)


def test_backtest_uses_only_finished_windows():
    close, vol = walk(1200)
    benchmark = pd.Series(100.0, index=close.index)
    frame = light_stats.samples(close, vol, close, benchmark)
    assert frame.index.max() <= close.index[-1 - light_stats.HALF]
    day = frame.index[0]
    at = close.index.get_loc(day)
    assert frame.loc[day, "half"] == pytest.approx(close.iloc[at + 126] / close.iloc[at] - 1)
    result = light_stats.backtest([frame, frame.head(0)])
    assert result["tickers"] == 1
    assert sum(g["half"]["count"] for g in result["grades"].values()) == result["all"]["half"]["count"] == len(frame)
    assert light_stats.backtest([]) is None


def test_leveraged_names():
    for name in ("ProShares UltraPro QQQ", "ProShares UltraPro Short QQQ", "ProShares Ultra QQQ",
                 "Direxion Daily Semiconductor Bull 3X Shares", "GraniteShares 2x Long NVDA Daily ETF"):
        assert light_stats.is_leveraged(name), name
    for name in ("Invesco QQQ Trust", "JPMorgan Ultra-Short Income ETF", "iShares 20+ Year Treasury Bond ETF", None):
        assert not light_stats.is_leveraged(name), name
