"""
lionsgate_export.py - writes LionsGate_trades.csv for the MetaTrader indicator Lions Gate (LionsGate.mq5).
It does not decide anything: every number comes from the same engine and the same judging (report.judge) as the
backtest list, so the chart shows exactly the trades of the list. Only the exit times are added here, by walking the
1-minute candles with the SAME rules as report.judge (the stop first inside a candle; risk free at +1R; target 3R).
All times are written in MetaTrader (broker) time, like the list: "yyyy.mm.dd hh:mm".
"""
from __future__ import annotations

import time as _time

import engine as S
import report as R

COLS = ["symbol", "direction", "time", "entry", "stop", "target", "riskfree_time", "exit_time", "result", "r",
        "mfe", "h2_time", "m15_time", "m2_time1", "m2_time2"]


def _t(t):
    if not t:
        return ""
    return _time.strftime("%Y.%m.%d %H:%M", _time.gmtime(t + S.sofia_offset(t)))


def _p(x):
    return f"{x:.6f}"


def trade_times(sig, m1, end):
    """(result, riskfree open time, exit open time) with the rules of report.judge."""
    sgn = 1 if sig.direction == "BUY" else -1
    risk = abs(sig.entry - sig.stop)
    cs = [c for c in m1 if c.t >= sig.time and c.close_time <= end]
    moved, t_rf, t_x, res = False, None, None, "OPEN"
    for c in cs:
        fav = ((c.h - sig.entry) if sgn == 1 else (sig.entry - c.l)) / risk
        adv = ((sig.entry - c.l) if sgn == 1 else (c.h - sig.entry)) / risk
        if adv >= (-R.BE_R if moved else 1.0):
            t_x, res = c.t, ("BE" if moved else "SL")
            break
        if fav >= 1.0 and not moved:
            moved, t_rf = True, c.t
        if fav >= R.TP_R:
            t_x, res = c.t, "TP"
            break
    if res == "OPEN" and cs:
        t_x = cs[-1].close_time
    return res, t_rf, t_x


def write_csv(rows, data, days, path="LionsGate_trades.csv"):
    """rows: (day label, time, symbol, signal, judged) as made by trades.collect."""
    de_of = {label: de for label, _, de in days}
    cache = {}
    lines = [",".join(COLS)]
    for label, _, name, sig, j in rows:
        risk = abs(sig.entry - sig.stop)
        if risk <= 0:
            continue
        key = (name, label)
        if key not in cache:
            cache[key] = slice_m1(data[name], de_of[label])
        info = sig.info or {}
        res, t_rf, t_x = trade_times(sig, cache[key], int(de_of[label]))
        sgn = 1 if sig.direction == "BUY" else -1
        target = sig.entry + sgn * R.TP_R * risk
        first = info.get("mfi_peak1")
        second = info.get("mfi_peak")
        row = [name, sig.direction, _t(info.get("signal", sig.time)), _p(sig.entry), _p(sig.stop), _p(target),
               _t(t_rf), _t(t_x), res, f"{j['realized_r']:.2f}", f"{j['mfe_r']:.2f}", _t(info.get("h2")),
               _t(info.get("tooth")), _t(first), _t(second)]
        lines.append(",".join(row))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return len(lines) - 1


def slice_m1(d, day_end):
    """The 1-minute candles the judge used for that day (same as trades.slice_day)."""
    import bisect
    import scanner as SC
    i = bisect.bisect_right(d["t_m1"], day_end - 60)
    return d["m1"][max(0, i - SC.M1_HISTORY):i]
