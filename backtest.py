"""
backtest.py - replay the strategy over past day(s) and list every signal.

Environment variables
  TWELVE_DATA_KEY, TG_TOKEN, TG_CHAT
  BT_DATE      a Tehran date "2026-12-08", or a range "2026-12-01..2026-12-05"
  BT_SYMBOLS   optional, comma separated names, default = all five
  BT_TELEGRAM  "0" to print only (default sends the summary to Telegram)

The day is the working window 06:00-18:00 Tehran time. The engine only sees
candles that were closed at the end of that day, exactly like the live scanner,
so the signals are the ones the live scanner would have found (alert age limits
and shift changes are not simulated). Every signal is also judged with the
result rules (stop = 2-minute fractal, 1R / 2R / 4R, take profit 3R).
"""
from __future__ import annotations

import calendar
import os
import sys
import time

import report as R
import scanner as SC
import strategy as S


def parse_days(text):
    def d(x):
        y, m, dd = (int(p) for p in x.strip().split("-"))
        return calendar.timegm((y, m, dd, 0, 0, 0)) - S.TEHRAN_OFFSET  # Tehran midnight, UTC epoch

    if ".." in text:
        a, b = text.split("..")
        first, last = d(a), d(b)
    else:
        first = last = d(text)
    days, t = [], first
    while t <= last:
        days.append(t + 12 * 3600)  # an instant inside that Tehran day
        t += 86400
    return days


def backtest_day(api, name, td, day_start, day_end):
    """Returns list of (Signal, judged) for one symbol and one day."""
    h1 = api.candles(td, "1h", SC.H1_HISTORY, end=day_end)
    m15 = api.candles(td, "15min", SC.M15_HISTORY, end=day_end)
    m1 = api.candles(td, "1min", SC.M1_HISTORY, end=day_end)
    now = day_end
    m2 = [c for c in S.build_m2(m1) if c.close_time <= now]
    res = S.run_engine(S.closed_only(S.build_h2(h1), now), S.closed_only(m15, now), m2, day_start)
    out = []
    for sig in res.signals:
        if day_start <= sig.time <= day_end:
            out.append((sig, R.judge(sig, m1, int(day_end), R.pip_size(name))))
    return out, res


def format_signal(name, sig, j):
    d = "BUY↗️" if sig.direction == "BUY" else "SELL↘️"
    ex = "\n(ستاپ قبلی؛ جهت دو ساعته یک بار عوض شده بود)" if sig.h2_changed else ""
    return (f"{name} — {d} | {SC.tehran_hm(sig.time)} (ایران){ex}\n"
            f"ورود: {sig.entry} | حد ضرر (فراکتال): {sig.stop} | ریسک {j['risk_pips']:.1f} پیپ\n"
            f"ارزیابی: {R.NAMES[j['cls']]} | بیشترین حرکت: {j['mfe_r']:.1f}R | "
            f"با هدف ۳R: {R.TRADE[j['trade']]} ({j['realized_r']:+.1f}R)\n"
            f"{R.details_text(sig)}")


def main():
    key = os.environ.get("TWELVE_DATA_KEY")
    text = os.environ.get("BT_DATE", "").strip()
    if not key or not text:
        print("ERROR: TWELVE_DATA_KEY and BT_DATE are required")
        sys.exit(1)
    names = [x.strip().upper() for x in os.environ.get("BT_SYMBOLS", "").split(",") if x.strip()]
    symbols = [s for s in SC.SYMBOLS if not names or s[0] in names]
    api = SC.TwelveData(key, SC.Clock())
    tg = SC.Telegram(os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT")) if os.environ.get("BT_TELEGRAM", "1") != "0" else None
    lines_all = []
    for inst in parse_days(text):
        day_start, day_end = SC.tehran_day_bounds(inst)
        label = time.strftime("%Y-%m-%d", time.gmtime(inst + S.TEHRAN_OFFSET))
        if SC.tehran_weekday(inst) > 4:
            print(f"{label}: weekend, skipped")
            continue
        items, errors = [], []
        for name, td in symbols:
            try:
                got, _ = backtest_day(api, name, td, day_start, day_end)
                items += [(name, s, j) for s, j in got]
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name}: {e}")
        items.sort(key=lambda x: x[1].time)
        head = f"🧪 بک‌تست {label} (۰۶:۰۰ تا ۱۸:۰۰ تهران): {len(items)} سیگنال"
        blocks = [head] + [format_signal(n, s, j) for n, s, j in items]
        if items:
            cnt = {k: sum(1 for _, _, j in items if j["cls"] == k) for k in R.NAMES}
            blocks.append("جمع‌بندی: " + " | ".join(f"{R.NAMES[k]} {v}" for k, v in cnt.items())
                          + f"\nمجموع با هدف ۳R: {sum(j['realized_r'] for _, _, j in items):+.1f}R")
        if errors:
            blocks.append("⚠️ خطا: " + "; ".join(errors))
        text_out = "\n\n".join(blocks)
        print(text_out)
        lines_all.append(text_out)
        if tg:
            msg, parts = "", []
            for b in blocks:
                if len(msg) + len(b) > 3500:
                    parts.append(msg)
                    msg = ""
                msg += b + "\n\n"
            parts.append(msg)
            for p in parts:
                tg.send(p)
    with open("backtest_result.txt", "w", encoding="utf-8") as f:
        f.write("\n\n=========\n\n".join(lines_all))


if __name__ == "__main__":
    main()
