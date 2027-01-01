"""퀀트 실험실: 널리 알려진 퀀트 아이디어를 지금 스윙 모의매매 규칙에 한 가지씩 바꿔 넣고 검증한다.

python quant_lab.py [일봉 pickle]   결과: history/quant-lab.json (사이트 모의매매 탭 '퀀트 노트'에 표시)

- 계좌 단위 비교: swing.simulate 에 Config 를 바꿔 학습(2016~2022)·검증(2023~)·전체 기간을 돌린다.
- 채택 기준: 학습과 검증 두 기간 모두 지금 규칙보다 샤프지수가 0.1 이상 높고 최대 낙폭이 5%p 넘게 나빠지지 않을 것.
  여러 개를 시험하면 우연히 좋아 보이는 것이 생기므로(다중 검정) 한 기간만 좋은 것은 채택하지 않는다.
- 신호등 지표 검증: 지표마다 초록인 날과 빨강인 날의 다음 20거래일 수익률 차이(그날 종가 확인 → 다음 날 시가 매수).
- 견고성: 지금 규칙 매매들의 R을 다시 뽑아(부트스트랩) 평균 R의 90% 구간, 순서를 섞어 최대 낙폭 분포를 본다.
지금 종목 목록으로 과거를 돌리므로 생존 편향이 있다. 규칙 사이의 차이만 의미 있게 본다.
"""
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import daytrade as dt
import swing

OUT = dt.ROOT / "history" / "quant-lab.json"
PERIODS = (("train", "2016-01-04", "2022-12-31"), ("test", "2023-01-03", None), ("all", "2016-01-04", None))
LAB_ACCOUNT = 100_000.0
ADOPT_SHARPE = 0.1
ADOPT_MDD = 0.05
HORIZON = 20
PARTS = ("trend", "short", "macd", "rsi", "volume", "high")

B = swing.BASE
VARIANTS = {
    "base": ("지금 규칙", B),
    "noLights": ("신호등 필터 없이 20일 신고가만", replace(B, entry="breakout")),
    "tsmom": ("+ 시계열 모멘텀(12-1개월 수익률 > 0)", replace(B, entry="tsmom")),
    "rankMom12": ("순위: 12-1개월 모멘텀", replace(B, rank="mom12_1")),
    "rankLowVol": ("순위: 저변동성 우선", replace(B, rank="lowvol")),
    "rankHigh52": ("순위: 52주 고점에 가까운 순", replace(B, rank="high52")),
    "rankRvol": ("순위: 상대 거래량 큰 순", replace(B, rank="rvol")),
    "risk05": ("위험 계좌 0.5%", replace(B, risk_share=0.005)),
    "risk2": ("위험 계좌 2%", replace(B, risk_share=0.02)),
    "pos10": ("최대 10종목", replace(B, max_positions=10)),
    "stop1": ("손절 1 ATR", replace(B, stop_atr=1.0)),
    "stop25": ("손절 2.5 ATR", replace(B, stop_atr=2.5)),
    "trail3": ("+ 트레일링 스톱(최고 종가 − 3 ATR)", replace(B, trail_atr=3.0)),
    "trailOnly": ("신호등 청산 대신 트레일링 스톱만", replace(B, exit="none", trail_atr=3.0)),
    "hold20": ("+ 최대 20거래일 보유", replace(B, max_hold=20)),
    "pullback": ("평균회귀: 200일선 위 RSI(2)<10 매수, 5일선 회복 매도", replace(B, entry="pullback", exit="sma5", stop_atr=3.0)),
    "cost02": ("비용 편도 0.2%(슬리피지 크게)", replace(B, cost=0.002)),
}


def account_runs(daily: pd.DataFrame, tickers: list[str], spy: pd.Series) -> dict:
    cache, rows = {}, {}
    for key, (label, cfg) in VARIANTS.items():
        sig = (cfg.entry, cfg.exit)
        if sig not in cache:
            cache[sig] = swing.frames_from(daily, tickers, cfg)
        frames = cache[sig]
        row = {"label": label, "config": cfg.describe()}
        for name, start, end in PERIODS:
            result = swing.simulate(frames, start, LAB_ACCOUNT, end, cfg)
            row[name] = swing.summary(result, spy, cfg.max_positions)
            if key == "base" and name == "all":
                row["_trades"] = result["closed"]
        rows[key] = row
        print(f"{label:45s} 학습 샤프 {row['train'].get('sharpe', 0):.2f} 검증 {row['test'].get('sharpe', 0):.2f} "
              f"연 {row['all'].get('cagr', 0):.1%} MDD {row['all'].get('mdd', 0):.1%}")
    base = rows["base"]
    for key, row in rows.items():
        if key == "base":
            continue
        better = all(row[p].get("sharpe", -9) - base[p].get("sharpe", 0) >= ADOPT_SHARPE for p in ("train", "test"))
        safe = all(row[p].get("mdd", -1) >= base[p].get("mdd", 0) - ADOPT_MDD for p in ("train", "test"))
        worse = all(row[p].get("sharpe", -9) < base[p].get("sharpe", 0) for p in ("train", "test"))
        row["verdict"] = "adopt" if better and safe else "worse" if worse else "mixed"
    # 무작위 진입(같은 청산 규칙): 생존 편향을 가늠하는 기준
    frames = cache[(B.entry, B.exit)]
    random = {p: [] for p, _, _ in PERIODS}
    for seed in range(5):
        rng = np.random.default_rng(200 + seed)
        noise = {t: f.assign(entry=rng.random(len(f)) < 1 / 15) for t, f in frames.items()}
        for name, start, end in PERIODS:
            random[name].append(swing.summary(swing.simulate(noise, start, LAB_ACCOUNT, end), spy).get("sharpe"))
    rows["base"]["randomSharpe"] = {p: float(np.median(v)) for p, v in random.items()}
    return rows


def robustness(trades: list[dict], seed: int = 7) -> dict:
    """부트스트랩 평균 R 구간과, 같은 매매를 순서만 섞었을 때의 최대 낙폭(1% 위험 복리) 분포."""
    r = np.array([t["r"] for t in trades])
    rng = np.random.default_rng(seed)
    means = [rng.choice(r, len(r)).mean() for _ in range(2000)]
    mdds = []
    for _ in range(1000):
        path = np.cumprod(1 + 0.01 * rng.permutation(r))
        mdds.append((path / np.maximum.accumulate(path) - 1).min())
    streak, longest = 0, 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        longest = max(longest, streak)
    win = r[r > 0].mean() if (r > 0).any() else 0
    loss = -r[r <= 0].mean() if (r <= 0).any() else 0
    p = float((r > 0).mean())
    kelly = p - (1 - p) / (win / loss) if loss and win else None
    return {
        "trades": int(len(r)), "avgR": float(r.mean()), "avgR5": float(np.percentile(means, 5)), "avgR95": float(np.percentile(means, 95)),
        "winRate": p, "avgWinR": float(win), "avgLossR": float(loss), "kelly": kelly,
        "mddMedian": float(np.median(mdds)), "mddP5": float(np.percentile(mdds, 5)), "longestLosing": int(longest),
    }


def light_parts(daily: pd.DataFrame, tickers: list[str]) -> dict:
    """신호등 지표마다 초록/빨강인 날 다음 20거래일 수익률(다음 날 시가 → 21일째 시가)."""
    pools = {p: {(name, c): [] for name, _, _ in PERIODS[:2] for c in (1, -1)} for p in PARTS + ("signal",)}
    ic = {name: [] for name, _, _ in PERIODS[:2]}
    scores, fwds = {}, {}
    for t in tickers:
        try:
            frame = pd.DataFrame({k: daily[k][t] for k in ("Open", "Close", "Volume")}).dropna()
        except KeyError:
            continue
        if len(frame) < 260:
            continue
        table = swing.light_stats.daily(frame["Close"], frame["Volume"])
        fwd = (frame["Open"].shift(-(HORIZON + 1)) / frame["Open"].shift(-1) - 1).reindex(table.index)
        scores[t], fwds[t] = table["score"], fwd
        for name, start, end in PERIODS[:2]:
            span = (table.index >= start) & (table.index <= (end or "2100"))
            for part in PARTS + ("signal",):
                col = table["signal"] if part == "signal" else table.get(f"part_{part}")
                if col is None:
                    continue
                for c in (1, -1):
                    pools[part][(name, c)].append(fwd[span & (col == c).to_numpy()].dropna())
    out = {}
    for part, pool in pools.items():
        row = {}
        for name, _, _ in PERIODS[:2]:
            green, red = pd.concat(pool[(name, 1)]), pd.concat(pool[(name, -1)])
            row[name] = {"green": float(green.mean()), "red": float(red.mean()), "spread": float(green.mean() - red.mean()),
                         "greenDays": int(len(green)), "redDays": int(len(red))}
        out[part] = row
    # 정보계수(IC): 날마다 종목들 사이에서 신호등 점수 순위와 이후 20일 수익률 순위의 상관, 그 평균
    s, f = pd.DataFrame(scores), pd.DataFrame(fwds)
    daily_ic = s.rank(axis=1).corrwith(f.rank(axis=1), axis=1)
    for name, start, end in PERIODS[:2]:
        part = daily_ic[(daily_ic.index >= start) & (daily_ic.index <= (end or "2100"))].dropna()
        ic[name] = {"mean": float(part.mean()), "tstat": float(part.mean() / part.std() * np.sqrt(len(part) / HORIZON)), "days": int(len(part))}
    return {"parts": out, "ic": ic}


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else None
    daily = pd.read_pickle(source) if source else swing.load("12y")
    tickers = [t for t in daily["Close"].columns if t not in dt.ETFS and t != "SPY"]
    spy = daily["Close"]["SPY"].dropna()
    runs = account_runs(daily, tickers, spy)
    trades = runs["base"].pop("_trades")
    payload = {
        "created": datetime.now(timezone.utc).isoformat(),
        "from": str(daily.index[0].date()), "to": str(daily.index[-1].date()), "tickers": len(tickers),
        "rule": {"adoptSharpe": ADOPT_SHARPE, "adoptMdd": ADOPT_MDD, "periods": {p: [s, e] for p, s, e in PERIODS}, "horizon": HORIZON},
        "variants": runs,
        "robustness": robustness(trades),
        "lights": light_parts(daily, tickers),
    }
    OUT.write_text(json.dumps(dt.clean(payload), ensure_ascii=False, indent=1))
    print(json.dumps(dt.clean({"robustness": payload["robustness"], "ic": payload["lights"]["ic"]}), ensure_ascii=False))


if __name__ == "__main__":
    main()
