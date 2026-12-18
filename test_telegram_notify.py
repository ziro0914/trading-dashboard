from datetime import datetime

import telegram_notify as tn


def item(ticker, signal, score):
    return {
        "ticker": ticker, "leverage": 3, "date": "2026-12-04", "close": 40.0, "change": 0.012,
        "signal": signal, "score": score, "rsi": 35.0,
        "levels": {
            "buy": [{"price": 38.0}, {"price": 36.5}],
            "takeProfit": [{"price": 43.0}, {"price": 45.0}],
            "stop": {"price": 34.0},
        },
    }


def test_message_orders_lights_and_counts():
    payload = {"items": [item("PLTR", "sell", -3), item("SOXL", "buy", 2), item("DNN", "hold", 0)], "errors": ["SMU"]}
    text = tn.format_message(payload, datetime(2026, 12, 7, 22, 0))
    assert "🟢 매수 1 · 🟡 관망 1 · 🔴 매도 1" in text
    assert text.index("🟢 SOXL") < text.index("🟡 DNN") < text.index("🔴 PLTR")
    assert "분할매수 $38.00 / $36.50" in text and "손절 $34.00" in text
    assert "SMU" in text


def test_split_respects_limit():
    text = "\n".join("x" * 50 for _ in range(200))
    chunks = tn.split(text, 500)
    assert all(len(c) <= 500 for c in chunks)
    assert "\n".join(chunks) == text


def test_skips_without_secrets(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr(tn, "send", lambda *a: (_ for _ in ()).throw(AssertionError("sent")))
    assert tn.main() == 0
