"""
Feasibility test for the Forex scanner.
Checks three things:
  1. Can we read candles from Twelve Data (1min, 15min, 2h)?
  2. How old is the newest candle (data delay)?
  3. Can we send a Telegram message?

Uses only the Python standard library (no pip install needed).

Environment variables (set as GitHub Secrets):
  TWELVE_DATA_KEY   (required)
  TG_TOKEN          (optional, Telegram bot token)
  TG_CHAT           (optional, your Telegram chat id)
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

SYMBOL = "EUR/USD"
INTERVALS = ["1min", "15min", "2h"]


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "scanner-test"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_candles(interval, key):
    params = {
        "symbol": SYMBOL,
        "interval": interval,
        "outputsize": 5,
        "timezone": "UTC",
        "apikey": key,
    }
    url = "https://api.twelvedata.com/time_series?" + urllib.parse.urlencode(params)
    return get_json(url)


def send_telegram(token, chat, text):
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    with urllib.request.urlopen(url, data=data, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    key = os.environ.get("TWELVE_DATA_KEY")
    if not key:
        print("ERROR: TWELVE_DATA_KEY is not set")
        sys.exit(1)

    now = datetime.now(timezone.utc)
    print(f"Now (UTC): {now:%Y-%m-%d %H:%M:%S}")
    summary = []

    for interval in INTERVALS:
        try:
            res = fetch_candles(interval, key)
        except Exception as e:
            print(f"[{interval}] request failed: {e}")
            summary.append(f"{interval}: FAILED ({e})")
            continue

        if res.get("status") == "error" or "values" not in res:
            msg = res.get("message", res)
            print(f"[{interval}] API error: {msg}")
            summary.append(f"{interval}: API error")
            continue

        newest = res["values"][0]
        # Twelve Data gives the candle OPEN time
        ts = datetime.strptime(newest["datetime"], "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc
        )
        age_min = (now - ts).total_seconds() / 60
        print(
            f"[{interval}] newest candle open={newest['datetime']} UTC, "
            f"age={age_min:.1f} min, close={newest['close']}"
        )
        summary.append(f"{interval}: newest {newest['datetime']} UTC (age {age_min:.0f} min)")

    token = os.environ.get("TG_TOKEN")
    chat = os.environ.get("TG_CHAT")
    if token and chat:
        try:
            out = send_telegram(token, chat, "Scanner test:\n" + "\n".join(summary))
            print("Telegram sent:", out.get("ok"))
        except Exception as e:
            print("Telegram failed:", e)
    else:
        print("Telegram skipped (TG_TOKEN / TG_CHAT not set)")


if __name__ == "__main__":
    main()
