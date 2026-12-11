"""
trades.py - offline backtest that lists EVERY trade on one line, then the totals.

Uses the 1-minute CSV files in DATA_DIR (same as sweep.py) and the current strategy rules.
Environment variables
  DATA_DIR    default "data"
  SW_FROM, SW_TO   Tehran days "2026-09-01" (default: all data)
  SW_SYMBOLS  e.g. "EURUSD,XAUUSD" (default all five)
  SC_ON       scenarios to switch on, e.g. "momentum" (see scenarios.py)
  TG_TOKEN, TG_CHAT   if set, the list is also sent to Telegram
Output: trades_result.txt
"""
from __future__ import annotations

import os
import sys
import time

import report as R
import scanner as SC
import scenarios as SCN
import engine as S
import sweep as W


def _t(t, ref):
    """MetaTrader time of a candle; with the date when it is not on the signal's day."""
    if t is None:
        return "-"
    off = S.sofia_offset(t)
    d = time.gmtime(t + off)
    dr = time.gmtime(ref + S.sofia_offset(ref))
    hm = f"{d.tm_hour:02d}:{d.tm_min:02d}"
    return hm if (d.tm_mon, d.tm_mday) == (dr.tm_mon, dr.tm_mday) else f"{d.tm_mon:02d}-{d.tm_mday:02d} {hm}"


SEP = "-" * 50


def _r(x):
    return f"{x:g}R" if abs(x) > 1e-9 else "0R"


def one_line(day, name, sig, j):
    """One trade block in the trader's format."""
    info = sig.info or {}
    t = info.get("signal", sig.time)
    direction = f"BUY↗️" if sig.direction == "BUY" else "SELL↘️"
    mark = {"FAIL": "❌", "NEUTRAL": "⚪", "USEFUL": "✅", "EXCELLENT": "✅✅", "OPEN": "⏳"}[j["cls"]]
    if j["cls"] == "EXCELLENT" and j["mfe_r"] >= 6.0:   # an even bigger move: three ticks
        mark = "✅✅✅"
    h2_arrow = "↘️" if sig.direction == "BUY" else "↗️"   # the finished H2 candle = the current trend
    lines = [
        f"{R.server_hm(t)} - {name} - {direction} - {mark} {_r(round(j['realized_r'], 1))}",
        f"(H2) - {h2_arrow} {_t(info.get('h2'), t)}",
        f"(M15) - {_t(info.get('tooth'), t)}",
    ]
    if info.get("mfi_peak") is not None:
        parts = []
        if info.get("mfi_peak1") is not None:
            parts.append(f"{_t(info['mfi_peak1'], t)} 1️⃣")
        parts.append(f"{_t(info['mfi_peak'], t)} 2️⃣")
        lines.append("(M2) - " + " - ".join(parts))
    else:
        lines.append(f"(M2) - ▶️ {_t(t, t)}")
    return "\n".join(lines)


def main():
    data_dir = os.environ.get("DATA_DIR", "data")
    names = [x.strip().upper() for x in os.environ.get("SW_SYMBOLS", "").split(",") if x.strip()] or W.NAMES
    data = {}
    for n in names:
        d = W.load_symbol(data_dir, n)
        if d is not None:
            data[n] = d
    if not data:
        print("ERROR: no data files found")
        sys.exit(1)
    lo = max(d["m1"][0].t for d in data.values())
    hi = min(d["m1"][-1].t for d in data.values())
    first = W.parse_day(os.environ["SW_FROM"]) if os.environ.get("SW_FROM") else lo + 86400
    last = W.parse_day(os.environ["SW_TO"]) if os.environ.get("SW_TO") else hi - 86400
    days = W.tehran_days(first, last)
    selected = [x.strip() for x in os.environ.get("SC_ON", "").split(",") if x.strip()]
    kwargs, desc = SCN.build(selected)
    W._DATA.update(data)

    rows = []   # (day label, time, name, sig, judged)
    for label, ds, de in days:
        for n in data:
            h1, m15, m1 = W.slice_day(data[n], de)
            if len(m1) < 200 or not h1 or not m15:
                continue
            res = S.run_engine(S.build_h2(h1), m15, S.build_m2(m1), ds, **kwargs)
            for sig in res.signals:
                if ds <= sig.time <= de:
                    rows.append((label, sig.time, n, sig, R.judge(sig, m1, int(de), R.pip_size(n))))
    rows.sort(key=lambda r: r[1])

    # which results to show (checkboxes): SHOW_FLAGS = "fail,neutral,profit" as true/false; none ticked = all
    flags = [x.strip().lower() == "true" for x in os.environ.get("SHOW_FLAGS", "").split(",")]
    flags += [False] * (3 - len(flags))
    want, want_names = set(), []
    for on, classes, label in ((flags[0], {"FAIL"}, "ضررها"), (flags[1], {"NEUTRAL"}, "خنثی‌ها"),
                               (flags[2], {"USEFUL", "EXCELLENT"}, "سودها")):
        if on:
            want |= classes
            want_names.append(label)
    all_count = len(rows)
    if want:
        rows = [r for r in rows if r[4]["cls"] in want]

    out = [f"📈 بک‌تست {days[0][0]} تا {days[-1][0]} ({len(days)} روز کاری)",
           f"سناریو: {desc}",
           ("نمایش: فقط " + " و ".join(want_names)) if want else "نمایش: همه معامله‌ها",
           "ساعت‌ها به وقت متاتریدر (کندل ورود). R = برابر ریسک.", ""]
    day = None
    for label, _, n, sig, j in rows:
        if label != day:
            day = label
            out.append(label.replace("-", "/") + SEP)
        out.append(one_line(label, n, sig, j))
        out.append("")
    cnt = {k: sum(1 for r in rows if r[4]["cls"] == k) for k in R.NAMES}
    total = sum(r[4]["realized_r"] for r in rows)
    buys = sum(1 for r in rows if r[3].direction == "BUY")
    out += ["", "═══ جمع‌بندی ═══", f"معامله‌های نمایش‌داده‌شده: {len(rows)}"
                    + (f" از کل {all_count}" if want else "") + f" (خرید {buys} | فروش {len(rows) - buys})"]
    out += [f"{R.NAMES[k]}: {v}" for k, v in cnt.items() if k != "OPEN" or v]
    out.append(f"مجموع نتیجه با هدف ۳R و ریسک‌فری: {total:+.1f}R")
    if os.environ.get("FEATURES", "").lower() == "true":
        cols = ["risk", "zone", "wave", "gap", "lower", "ret", "over", "wait", "p1"]
        out += ["", "═══ جدول ویژگی‌ها (برای تحلیل) ═══", "نماد,جهت,ساعت,نتیجه,mfe,R," + ",".join(cols)]
        for _, _, n, sig, j in rows:
            f = (sig.info or {}).get("feat")
            if not f:
                continue
            t0 = (sig.info or {}).get("signal", sig.time)
            vals = ",".join("" if f.get(k) is None else f"{f[k]:.2f}" for k in cols)
            out.append(f"{n},{sig.direction[0]},{R.server_hm(t0)[:2]},{j['cls'][0]},{j['mfe_r']:.1f},"
                       f"{j['realized_r']:.1f},{vals}")
    text = "\n".join(out)
    print(text)
    with open("trades_result.txt", "w", encoding="utf-8") as f:
        f.write(text)
    if os.environ.get("TG_TOKEN") and os.environ.get("TG_CHAT"):
        tg = SC.Telegram(os.environ["TG_TOKEN"], os.environ["TG_CHAT"])
        msg = ""
        for line in out:
            if len(msg) + len(line) > 3500:
                tg.send(msg)
                time.sleep(1.1)
                msg = ""
            msg += line + "\n"
        tg.send(msg)


if __name__ == "__main__":
    main()
