import numpy as np
import pandas as pd

import quant
import swing


def frame(closes, lights, start="2026-01-01"):
    index = pd.bdate_range(start, periods=len(closes))
    closes = np.array(closes, dtype=float)
    out = pd.DataFrame({"Open": closes, "High": closes + 0.5, "Low": closes - 0.5, "Close": closes, "Volume": 1e6}, index=index)
    out["light"] = lights
    out["atr"] = 1.0
    out["entry"] = False
    out["exit"] = out["light"] == -1
    out["mom63"] = 0.0
    return out


def test_buys_next_open_and_sells_after_red():
    closes = [100] * 5 + [101, 102, 103, 104, 105]
    lights = [1] * 7 + [-1] + [0] * 2
    f = frame(closes, lights)
    f.loc[f.index[4], "entry"] = True
    result = swing.simulate({"AAA": f}, str(f.index[0].date()), 5000.0)
    trade = result["closed"][0]
    assert trade["date"] == f.index[5].strftime("%Y-%m-%d") and trade["entry"] == 101
    assert trade["exitDate"] == f.index[8].strftime("%Y-%m-%d") and trade["exit"] == 104
    assert trade["reason"] == "신호등 빨강"


def test_stop_hit_and_risk_sizing():
    closes = [100] * 6 + [97] * 4
    f = frame(closes, [1] * 10)
    f.loc[f.index[4], "entry"] = True
    result = swing.simulate({"AAA": f}, str(f.index[0].date()), 5000.0)
    trade = result["closed"][0]
    # 1주당 위험 1.5달러 → 50달러 / 1.5 = 33주, 한 종목 한도 1,000달러 → 9주
    assert trade["shares"] == 9 and trade["reason"] == "손절" and trade["exit"] == 97


def test_factor_ranking_prefers_stronger_candidate():
    rows = [{"ticker": "A", "mom63": 0.1, "volumeRatio": 1, "lightScore": 1, "breakout": 0.01, "light": 1},
            {"ticker": "B", "mom63": 0.5, "volumeRatio": 3, "lightScore": 4, "breakout": 0.03, "light": 1},
            {"ticker": "C", "mom63": 0.9, "volumeRatio": 5, "lightScore": 5, "breakout": 0.05, "light": -1}]
    order = quant.order_candidates(rows, [], quant.Rule(rank="factor", lights_min=0))
    assert [c["ticker"] for _, c in order] == ["B", "A"]
