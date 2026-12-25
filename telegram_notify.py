"""매매 신호(dist/data/signals.json)를 텔레그램으로 신호등처럼 보낸다.

실행: python telegram_notify.py [signals.json 경로]
환경변수 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 가 없으면 아무것도 보내지 않고 끝낸다.
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "dist" / "data" / "signals.json"
SITE_URL = "https://ziro0914.github.io/trading-dashboard/#signals"
KST = timezone(timedelta(hours=9))
LIGHTS = {"buy": ("🟢", "매수"), "hold": ("🟡", "관망"), "sell": ("🔴", "매도")}
ORDER = {"buy": 0, "hold": 1, "sell": 2}
LIMIT = 4000  # 텔레그램 한 메시지 최대 4096자


def money(value: float) -> str:
    return f"${value:,.2f}"


def line(item: dict) -> str:
    light, word = LIGHTS.get(item["signal"], ("⚪", "?"))
    levels = item["levels"]
    buys = " / ".join(money(level["price"]) for level in levels["buy"])
    takes = " / ".join(money(level["price"]) for level in levels["takeProfit"])
    lev = f" ({item['leverage']}x)" if item.get("leverage", 1) > 1 else ""
    return (
        f"{light} {item['ticker']}{lev} {word} · 점수 {item['score']:+d}\n"
        f"   {money(item['close'])} ({item['change'] * 100:+.1f}%) · RSI {item['rsi']:.0f}\n"
        f"   분할매수 {buys}\n"
        f"   익절 {takes} · 손절 {money(levels['stop']['price'])}"
    )


def format_message(payload: dict, now: datetime | None = None) -> str:
    now = now or datetime.now(KST)
    items = sorted(payload.get("items", []), key=lambda item: (ORDER.get(item["signal"], 1), -abs(item["score"])))
    counts = {key: sum(item["signal"] == key for item in items) for key in LIGHTS}
    date = items[0]["date"] if items else "-"
    parts = [
        f"🚦 보유 종목 신호등 ({now:%m/%d %H:%M} KST, {date} 종가 기준)",
        f"🟢 매수 {counts['buy']} · 🟡 관망 {counts['hold']} · 🔴 매도 {counts['sell']}",
        "",
    ]
    parts += [line(item) for item in items]
    if payload.get("errors"):
        parts.append(f"\n⚠️ 자료 못 받은 종목: {', '.join(payload['errors'])}")
    parts.append(f"\n자세히: {SITE_URL}\n※ 종가 기준 참고용 신호이며 주문은 하지 않습니다.")
    return "\n".join(parts)


def split(text: str, limit: int = LIMIT) -> list[str]:
    """빈 줄·줄 단위로 끊어 텔레그램 길이 제한 안에 맞춘다."""
    chunks, current = [], ""
    for block in text.split("\n"):
        candidate = f"{current}\n{block}" if current else block
        if len(candidate) > limit and current:
            chunks.append(current)
            current = block
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def send(token: str, chat_id: str, text: str) -> None:
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text, "disable_web_page_preview": "true"}).encode()
    request = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
    with urllib.request.urlopen(request, timeout=20) as response:
        body = json.load(response)
    if not body.get("ok"):
        raise RuntimeError(f"텔레그램 응답 오류: {body.get('description')}")


def main() -> int:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 가 없어 텔레그램 알림을 건너뜁니다.")
        return 0
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    if not path.exists():
        print(f"{path} 가 없어 텔레그램 알림을 건너뜁니다.")
        return 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not payload.get("items"):
        print("신호가 하나도 없어 텔레그램 알림을 건너뜁니다.")
        return 0
    for chunk in split(format_message(payload)):
        send(token, chat_id, chunk)
    print(f"텔레그램으로 {len(payload['items'])}종목 신호를 보냈습니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
