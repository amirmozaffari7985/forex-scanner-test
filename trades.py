"""
trades.py - offline backtest: lists EVERY trade of the chosen days in the trader's format, then the totals.
Two ticks add debug output:
  wave_debug    the SHORT debug (P1, P2 ...: every H2 wave and why it ended) after the list, in trades_result.txt
  claude_debug  the LONG debug for Claude, in its own file claude_debug.txt (never sent to Telegram)

It reads 1-minute CSV files (the output of dukascopy-node: timestamp in ms UTC, open, high, low, close)
from DATA_DIR and runs the SAME engine the live scanner runs.

Environment variables
  DATA_DIR     default "data"
  SW_FROM, SW_TO   Tehran days "2026-09-01" (default: all data)
  SYM_EURUSD ... SYM_XAUUSD   "true" / "false" (the ticks; none ticked = all five)
  SHOW_FLAGS   "losses,neutral,profits" as true/false; none true = show all trades
  WAVE_DEBUG, CLAUDE_DEBUG   "true" switches the debug on
  ANALYSIS_EXPORT   "true" writes the analysis_* files for Claude's fixed analysis (see analysis_export.py);
  DATA_PACK         "true" (with ANALYSIS_EXPORT) also writes market_data.zip, the 1-minute data
  TG_TOKEN, TG_CHAT   if set, the trade list (not the debug) is also sent to Telegram; nothing is sent when analysis_export is on or when
                      CLAUDE_DEBUG is on
Output: trades_result.txt (and claude_debug.txt)
"""
from __future__ import annotations

import bisect
import calendar
import csv
import glob
import os
import sys
import time

import analysis_export as AE
import claude_debug as CD
import debug_report as DR
import engine as S
import lionsgate_export as LG
import report as R
import scanner as SC

NAMES = [n for n, _ in SC.SYMBOLS]
FILE_KEY = {n: n.lower() for n in NAMES}
SEP = R.SEP


# ---------------------------------------------------------------- data
def load_csv(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        cols = {k.strip().lower(): k for k in (rd.fieldnames or [])}
        tcol = cols.get("timestamp") or cols.get("time") or cols.get("date")
        need = [cols.get(k) for k in ("open", "high", "low", "close")]
        if tcol is None or None in need:
            raise ValueError(f"{path}: need columns timestamp, open, high, low, close (got {rd.fieldnames})")
        for row in rd:
            raw = row[tcol].strip()
            try:
                t = float(raw)
                if t > 1e11:
                    t /= 1000.0
                t = int(t)
            except ValueError:
                t = calendar.timegm(time.strptime(raw[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S"))
            o, h, l, c = (float(row[k]) for k in need)
            out.append(S.Candle(t - t % 60, o, h, l, c, 60))
    return out


def load_symbol(data_dir, name):
    files = sorted(glob.glob(os.path.join(data_dir, "**", FILE_KEY[name] + "*.csv"), recursive=True))
    if not files:
        return None
    by_t = {}
    for p in files:
        for c in load_csv(p):
            by_t[c.t] = c
    m1 = [by_t[t] for t in sorted(by_t)]
    h1 = S._aggregate(m1, lambda t: t // 3600, lambda t: (t // 3600) * 3600, 3600)
    m15 = S._aggregate(m1, lambda t: t // 900, lambda t: (t // 900) * 900, 900)
    return {"m1": m1, "h1": h1, "m15": m15,
            "t_m1": [c.t for c in m1], "t_h1": [c.t for c in h1], "t_m15": [c.t for c in m15]}


def slice_day(d, day_end):
    """The candles the live scanner would hold at day_end (same history sizes)."""
    def last(lst, ts, dur, n):
        i = bisect.bisect_right(ts, day_end - dur)   # candles with close_time <= day_end
        return lst[max(0, i - n):i]
    return (last(d["h1"], d["t_h1"], 3600, SC.H1_HISTORY),
            last(d["m15"], d["t_m15"], 900, SC.M15_HISTORY),
            last(d["m1"], d["t_m1"], 60, SC.M1_HISTORY))


def tehran_days(first_epoch, last_epoch):
    """Tehran weekday dates between two instants -> list of (label, day_start, day_end)."""
    days, t = [], first_epoch
    while t <= last_epoch:
        if SC.tehran_weekday(t) <= 4:
            ds, de = SC.tehran_day_bounds(t)
            label = time.strftime("%Y-%m-%d", time.gmtime(t + S.TEHRAN_OFFSET))
            if not days or days[-1][0] != label:
                days.append((label, ds, de))
        t += 86400
    return days


def parse_day(text):
    y, m, d = (int(p) for p in text.split("-"))
    return calendar.timegm((y, m, d, 12, 0, 0)) - S.TEHRAN_OFFSET


# ---------------------------------------------------------------- run
def collect(data, days, want_debug):
    """Run the engine over every day and symbol -> (rows, debug entries)."""
    rows = []     # (day label, time, name, signal, judged)
    debug = []
    h2_full = {}  # symbol -> 2-hour candles of ALL the data (the debug also lists waves outside the window)
    for label, ds, de in days:
        for n in data:
            h1, m15, m1 = slice_day(data[n], de)
            if len(m1) < 200 or not h1 or not m15:
                continue
            res = S.run_engine(S.build_h2(h1), m15, S.build_m2(m1), m1=m1)   # nothing is forgotten at the day start
            judged = {id(g): R.judge(g, m1, int(de), R.pip_size(n)) for g in res.signals}
            for sig in res.signals:
                if ds <= sig.time <= de:
                    rows.append((label, sig.time, n, sig, judged[id(sig)]))
            if want_debug:
                if n not in h2_full:
                    h2_full[n] = S.build_h2(data[n]["h1"])
                debug.append({"label": label, "name": n, "res": res, "judged": judged, "ds": ds, "de": de,
                              "h2": h2_full[n], "m15": m15, "m2": S.build_m2(m1), "m1": m1})
    return rows, debug


def finish(out, telegram_lines, claude_lines=None):
    """Save trades_result.txt (and claude_debug.txt); send the list to Telegram if the secrets are set and the
    Claude debug is off."""
    text = "\n".join(out)
    print(text)
    with open("trades_result.txt", "w", encoding="utf-8") as f:
        f.write(text)
    if claude_lines:
        with open("claude_debug.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(claude_lines))
        print(f"claude_debug.txt written ({len(claude_lines)} lines)")
        return
    if os.environ.get("ANALYSIS_EXPORT", "").strip().lower() == "true":
        print("analysis_export is on: nothing is sent to Telegram")
        return
    if os.environ.get("TG_TOKEN") and os.environ.get("TG_CHAT"):
        tg = SC.Telegram(os.environ["TG_TOKEN"], os.environ["TG_CHAT"])
        msg = ""
        for line in telegram_lines:
            if len(msg) + len(line) > 3500:
                tg.send(msg)
                time.sleep(1.1)
                msg = ""
            msg += line + "\n"
        tg.send(msg)


def main():
    pct = os.environ.get("M2_MIN_OUT_PCT", "").strip()      # minimum stretch (percent of the candle size) for the M2 layer
    if pct:
        S.M2_OVERRIDE = {"min_out_pct": float(pct)}
    data_dir = os.environ.get("DATA_DIR", "data")
    names = [n for n in NAMES if os.environ.get("SYM_" + n, "").strip().lower() != "false"] or NAMES   # ticks; none = all
    data = {}
    for n in names:
        d = load_symbol(data_dir, n) if n in FILE_KEY else None
        if d is not None:
            data[n] = d
    if not data:
        print("ERROR: no data files found")
        sys.exit(1)
    lo = max(d["m1"][0].t for d in data.values())
    hi = min(d["m1"][-1].t for d in data.values())
    first = parse_day(os.environ["SW_FROM"]) if os.environ.get("SW_FROM") else lo + 86400
    last = parse_day(os.environ["SW_TO"]) if os.environ.get("SW_TO") else hi - 86400
    days = tehran_days(first, last)
    want_wave = os.environ.get("WAVE_DEBUG", "").strip().lower() == "true"
    want_claude = os.environ.get("CLAUDE_DEBUG", "").strip().lower() == "true"

    rows, debug = collect(data, days, want_wave or want_claude)
    rows.sort(key=lambda r: r[1])

    # which results to show (ticks): SHOW_FLAGS = "losses,neutral,profits" as true/false; none ticked = all
    flags = [x.strip().lower() == "true" for x in os.environ.get("SHOW_FLAGS", "").split(",")]
    flags += [False] * (3 - len(flags))
    want, want_names = set(), []
    for on, classes, label in ((flags[0], {"FAIL"}, "ضررها"), (flags[1], {"NEUTRAL"}, "خنثی‌ها"),
                               (flags[2], {"USEFUL", "EXCELLENT"}, "سودها")):
        if on:
            want |= classes
            want_names.append(label)
    all_count = len(rows)
    rows_all = list(rows)                                   # the analysis files always hold ALL trades
    if want:
        rows = [r for r in rows if r[4]["cls"] in want]

    try:                                                    # the file for the MetaTrader indicator Lions Gate
        print(f"LionsGate_trades.csv: {LG.write_csv(rows, data, days)} trades")
    except Exception as e:                                  # it must never stop the backtest
        print("WARNING: LionsGate_trades.csv was not written:", e)

    if os.environ.get("ANALYSIS_EXPORT", "").strip().lower() == "true":     # the data files for Claude's fixed analysis
        try:
            print(AE.write_all(rows_all, data, days, names, data_dir=data_dir,
                               pack=os.environ.get("DATA_PACK", "").strip().lower() == "true",
                               extra={"M2_MIN_OUT_PCT": pct or "(layer default)"}, file_key=FILE_KEY))
        except Exception as e:                              # it must never stop the backtest
            import traceback
            traceback.print_exc()
            print("WARNING: the analysis files were not written:", e)

    out = [f"📈 بک‌تست {days[0][0]} تا {days[-1][0]} ({len(days)} روز کاری)",
           ("نمایش: فقط " + " و ".join(want_names)) if want else "نمایش: همه معامله‌ها",
           f"ساعت‌ها به وقت متاتریدر (کندل ورود). حجم ۰.۰۱ لات، اسپرد {R.SPREAD_PIPS:g} پیپ، نتیجه‌ها به دلار."]
    if pct:
        out.append(f"حداقل کشش از کانال: {pct}٪ اندازهٔ کندل")
    out.append("")
    head = [x for x in out if x]
    only_summary = os.environ.get("SUMMARY_ONLY", "").strip().lower() == "true"   # Telegram gets only the final summary
    day = None
    for label, _, n, sig, j in rows:
        if label != day:
            day = label
            out.append(label.replace("-", "/") + SEP)
        out.append(R.trade_block(n, sig, j))
        out.append("")
    cnt = {k: sum(1 for r in rows if r[4]["cls"] == k) for k in R.NAMES}
    total = sum(R.usd_net(r[4]) for r in rows)
    buys = sum(1 for r in rows if r[3].direction == "BUY")
    mark = len(out) + 1
    out += ["", "═══ جمع‌بندی ═══", f"معامله‌های نمایش‌داده‌شده: {len(rows)}"
                    + (f" از کل {all_count}" if want else "") + f" (خرید {buys} | فروش {len(rows) - buys})"]
    out += [f"{R.NAMES[k]}: {v}" for k, v in cnt.items() if k != "OPEN" or v]
    out.append(f"مجموع نتیجه با اسپرد: {total:+.2f}$ | اکانت {R.ACCOUNT_START:.0f}$ می‌شود {R.ACCOUNT_START + total:.2f}$")
    trade_list = (head + [""] + out[mark:]) if only_summary else list(out)   # the file keeps the full list either way
    first, last = days[0][0].replace("-", "/"), days[-1][0].replace("-", "/")
    if want_wave:
        out += ["", ""] + DR.render(debug, first, last, len(days))
    finish(out, trade_list, CD.render(debug, first, last, len(days)) if want_claude else None)


if __name__ == "__main__":
    main()
