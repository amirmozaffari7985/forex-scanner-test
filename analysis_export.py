"""
analysis_export.py - the data files for Claude's FIXED analysis report (sections: losses, abnormal trades,
technical, risk, psychology, calendar). It decides nothing: every trade comes from the same engine and the same
judging (report.judge) as the backtest list.

Why it exists: the exit rules (stop distance, target, risk-free), the time and fake-trade waits and the filters on
the trade features can all be tried OFFLINE on these files, so no new "Trades list" run is needed for them.
Only a change INSIDE the engine (an M15 or M2 rule that changes which trades happen) needs a new run, or the data pack.

Files written (names start with "analysis_"):
  analysis_header.txt        the settings of this run (layer, its CONFIG, risk rules, period, symbols)
  analysis_trades.csv        one row per trade: ids, times (MetaTrader time), prices, official result and the features
  analysis_paths.txt.gz      one line per trade: the 1-minute path before and after the entry, to the end of the day
  analysis_days.csv          one row per day and symbol: the day range and the number of trades (for the days without a trade)
  market_data.zip            only with the data-pack tick: the 1-minute CSV files, so Claude can re-run the engine

Path line:  id|P:tokens|F:tokens
  P = the 60 minutes BEFORE the entry minute (oldest first), F = from the entry minute to the end of the day.
  token = fav/adv/close in hundredths of the risk R, measured from the ENTRY price in the TRADE direction
          fav = best point of the candle, adv = worst point (positive = against the trade), close = close (positive = for the trade)
  "~n" before a token means n minutes without a candle came before it.
All times in the csv are MetaTrader (broker) time "yyyy.mm.dd hh:mm" plus the UTC epoch of the entry.
"""
from __future__ import annotations

import bisect
import gzip
import glob
import os
import time as _time
import zipfile

import engine as S
import report as R
import scanner as SC
from layer_m2_channel import atr_list

PRE_MINUTES = 60

COLS = ["id", "symbol", "day", "direction", "entry_epoch", "entry_time", "hour", "weekday", "month", "dom",
        "h2_time", "tooth_time", "m15_break_time", "m2_time1", "m2_time2",
        "entry", "stop", "risk_pips", "risk_atr",
        "cls", "trade", "r", "mfe_r", "end_r",
        "min_h2_to_entry", "min_break_to_entry", "min_m2stage_to_entry",
        "tooth_zone_atr", "h2_range_atr", "m15_max_range_atr4", "m15_last_range_atr", "m2_max_range_atr30",
        "m2_wick_frac30", "m2_flips30", "m2_big_candles30", "stretch_atr", "entry_vs_zone_atr15"]


def _t(t):
    if not t:
        return ""
    return _time.strftime("%Y.%m.%d %H:%M", _time.gmtime(t + S.sofia_offset(t)))


def _mt(t):
    return _time.gmtime(t + S.sofia_offset(t))


def slice_m1(d, day_end):
    i = bisect.bisect_right(d["t_m1"], day_end - 60)
    return d["m1"][max(0, i - SC.M1_HISTORY):i]


def _agg(m1, size):
    return S._aggregate(m1, lambda t: t // size, lambda t: (t // size) * size, size)


class _Ctx:
    """Candles and ATR lists of one (symbol, day), built once."""
    def __init__(self, d, de):
        self.m1 = slice_m1(d, de)
        self.t_m1 = [c.t for c in self.m1]
        self.m2 = S.build_m2(self.m1)
        self.t_m2 = [c.t for c in self.m2]
        self.m15 = _agg(self.m1, 900)
        self.t_m15 = [c.t for c in self.m15]
        h1 = _agg(self.m1, 3600)
        self.h2 = S.build_h2(h1)
        self.t_h2 = [c.t for c in self.h2]
        self.atr2 = atr_list(self.m2, 14)
        self.atr15 = atr_list(self.m15, 14)
        self.atrh2 = atr_list(self.h2, 14)


def _at(lst_t, lst, t):
    i = bisect.bisect_left(lst_t, t)
    return (i, lst[i]) if i < len(lst) and lst_t[i] == t else (None, None)


def _features(sig, ctx):
    """The numbers about the market BEFORE the entry (nothing after it is used)."""
    info = sig.info or {}
    sig_t = info.get("signal", sig.time)
    f = {}
    risk = abs(sig.entry - sig.stop)
    # last closed M2 candle before the entry candle
    i2 = bisect.bisect_left(ctx.t_m2, sig_t) - 1
    a2 = ctx.atr2[i2] if 0 <= i2 < len(ctx.atr2) else None
    f["risk_atr"] = round(risk / a2, 3) if a2 else ""
    # the M15 tooth zone, the H2 candle that gave the direction
    i, c = _at(ctx.t_m15, ctx.m15, info.get("tooth"))
    f["tooth_zone_atr"] = round((c.h - c.l) / ctx.atr15[i], 3) if c is not None and ctx.atr15[i] else ""
    # entry price against the edge of the broken M15 zone, in M15 ATR: positive = beyond the edge in the trade direction
    zone = info.get("m15_zone")
    ib, _cb = _at(ctx.t_m15, ctx.m15, info.get("m15_break"))
    if zone and ib is not None and ctx.atr15[ib]:
        edge = zone[0] if sig.direction == "SELL" else zone[1]
        dist = (edge - sig.entry) if sig.direction == "SELL" else (sig.entry - edge)
        f["entry_vs_zone_atr15"] = round(dist / ctx.atr15[ib], 3)
    else:
        f["entry_vs_zone_atr15"] = ""
    i, c = _at(ctx.t_h2, ctx.h2, info.get("h2"))
    f["h2_range_atr"] = round((c.h - c.l) / ctx.atrh2[i], 3) if c is not None and ctx.atrh2[i] else ""
    # news-like candles: the biggest of the last 4 closed M15 candles, and the last one
    j = bisect.bisect_right(ctx.t_m15, sig_t - 900) - 1                 # last M15 candle closed at or before the entry
    rr = [(ctx.m15[k].h - ctx.m15[k].l) / ctx.atr15[k] for k in range(max(0, j - 3), j + 1) if ctx.atr15[k]]
    f["m15_max_range_atr4"] = round(max(rr), 3) if rr else ""
    f["m15_last_range_atr"] = round(rr[-1], 3) if rr else ""
    # the last 30 M2 candles: size, wicks, direction flips
    w = [(ctx.m2[k], ctx.atr2[k]) for k in range(max(0, i2 - 29), i2 + 1) if ctx.atr2[k]]
    if w:
        f["m2_max_range_atr30"] = round(max((c.h - c.l) / a for c, a in w), 3)
        wick = [1 - abs(c.c - c.o) / (c.h - c.l) for c, a in w if c.h > c.l]
        f["m2_wick_frac30"] = round(sum(wick) / len(wick), 3) if wick else ""
        dirs = [1 if c.c >= c.o else -1 for c, a in w]
        f["m2_flips30"] = sum(1 for k in range(1, len(dirs)) if dirs[k] != dirs[k - 1])
        f["m2_big_candles30"] = sum(1 for c, a in w if (c.h - c.l) > 2.0 * a)
    else:
        f["m2_max_range_atr30"] = f["m2_wick_frac30"] = f["m2_flips30"] = f["m2_big_candles30"] = ""
    # how far price stretched in the trade direction in the last 10 M2 candles (a spike before the entry)
    lo = max(0, i2 - 9)
    seg = ctx.m2[lo:i2 + 1]
    if seg and a2:
        f["stretch_atr"] = round((max(c.h for c in seg) - min(c.l for c in seg)) / a2, 3)
    else:
        f["stretch_atr"] = ""
    return f


def _tok(c, sgn, entry, risk):
    if sgn == 1:
        fav, adv, cl = (c.h - entry), (entry - c.l), (c.c - entry)
    else:
        fav, adv, cl = (entry - c.l), (c.h - entry), (entry - c.c)
    return f"{round(fav / risk * 100)}/{round(adv / risk * 100)}/{round(cl / risk * 100)}"


def _line(tag, cs, sgn, entry, risk):
    out, prev = [], None
    for c in cs:
        if prev is not None and c.t != prev + 60:
            out.append(f"~{(c.t - prev) // 60 - 1}")
        out.append(_tok(c, sgn, entry, risk))
        prev = c.t
    return tag + ":" + " ".join(out)


def header_text(days, names, extra):
    cfg = S.layer_m2.config(S.M2_OVERRIDE or None)
    lines = ["analysis header",
             f"layer_m2: {S.M2_LAYER}", f"layer_m2 CONFIG (merged): {cfg}", f"M2_OVERRIDE: {S.M2_OVERRIDE}",
             f"M15_RETRACE: {S.M15_RETRACE}", f"REJECT_ATR: {S.REJECT_ATR}", f"OPPOSITE_RESET_ON: {S.OPPOSITE_RESET_ON}",
             f"report.TP_R: {R.TP_R}", f"report.BE_R: {R.BE_R} (risk free at +1R)",
             f"scanner window (Tehran): {SC.WINDOW_START_H} to {SC.WINDOW_END_H}",
             f"period: {days[0][0]} to {days[-1][0]} ({len(days)} working days)", f"symbols: {', '.join(names)}",
             "times: MetaTrader (Sofia) time; no spread in the data (Dukascopy bid)"]
    lines += [f"{k}: {v}" for k, v in extra.items()]
    return "\n".join(lines) + "\n"


def write_all(rows, data, days, names, data_dir=None, pack=False, extra=None, file_key=None):
    """rows: (day label, time, symbol, signal, judged) from trades.collect, ALL trades (before the show ticks)."""
    de_of = {label: (ds, de) for label, ds, de in days}
    cache = {}
    n_ids = {}
    trades, paths = [COLS], []
    for label, _, name, sig, j in rows:
        risk = abs(sig.entry - sig.stop)
        if risk <= 0:
            continue
        ds, de = de_of[label]
        key = (name, label)
        if key not in cache:
            cache.clear()                          # rows are in time order: one context at a time is enough
            cache[key] = _Ctx(data[name], de)
        ctx = cache[key]
        info = sig.info or {}
        sig_t = info.get("signal", sig.time)
        k = n_ids.get(name, 0) + 1
        n_ids[name] = k
        tid = f"{name}-{k:04d}"
        sgn = 1 if sig.direction == "BUY" else -1
        ft = _features(sig, ctx)
        g = _mt(sig_t)
        post = [c for c in ctx.m1 if c.t >= sig.time and c.close_time <= int(de)]
        pre = [c for c in ctx.m1 if sig.time - PRE_MINUTES * 60 <= c.t < sig.time]
        h2_t, tooth_t = info.get("h2"), info.get("tooth")
        row = [tid, name, label, sig.direction, str(int(sig_t)), _t(sig_t), str(g.tm_hour), str(g.tm_wday),
               str(g.tm_mon), str(g.tm_mday), _t(h2_t), _t(tooth_t), _t(info.get("m15_break")),
               _t(info.get("mfi_peak1")), _t(info.get("mfi_peak")),
               f"{sig.entry:.6f}", f"{sig.stop:.6f}", f"{j['risk_pips']:.2f}", str(ft["risk_atr"]),
               j["cls"], j["trade"], f"{j['realized_r']:.3f}", f"{j['mfe_r']:.3f}", f"{j['end_r']:.3f}",
               str(int((sig_t - h2_t) // 60) if h2_t else ""), str(int((sig_t - info["m15_break"]) // 60) if info.get("m15_break") else ""),
               str(int((sig_t - info["mfi_peak1"]) // 60) if info.get("mfi_peak1") else ""),
               str(ft["tooth_zone_atr"]), str(ft["h2_range_atr"]), str(ft["m15_max_range_atr4"]),
               str(ft["m15_last_range_atr"]), str(ft["m2_max_range_atr30"]), str(ft["m2_wick_frac30"]),
               str(ft["m2_flips30"]), str(ft["m2_big_candles30"]), str(ft["stretch_atr"]), str(ft["entry_vs_zone_atr15"])]
        trades.append(row)
        paths.append(f"{tid}|{_line('P', pre, sgn, sig.entry, risk)}|{_line('F', post, sgn, sig.entry, risk)}")
    with open("analysis_trades.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(",".join(r) for r in trades) + "\n")
    with gzip.open("analysis_paths.txt.gz", "wt", encoding="utf-8") as f:
        f.write("\n".join(paths) + "\n")
    # the days: range of each day and symbol (for the low-volume days) and the count of trades
    cnt = {}
    for label, _, name, sig, j in rows:
        cnt[(label, name)] = cnt.get((label, name), 0) + 1
    dl = ["day,symbol,weekday,day_range_pips,trades"]
    for label, ds, de in days:
        wd = _time.gmtime(ds + S.TEHRAN_OFFSET).tm_wday
        for name in names:
            d = data.get(name)
            if d is None:
                continue
            a, b = bisect.bisect_left(d["t_m1"], ds), bisect.bisect_right(d["t_m1"], de)
            seg = d["m1"][a:b]
            if not seg:
                continue
            rng = (max(c.h for c in seg) - min(c.l for c in seg)) / R.pip_size(name)
            dl.append(f"{label},{name},{wd},{rng:.1f},{cnt.get((label, name), 0)}")
    with open("analysis_days.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(dl) + "\n")
    with open("analysis_header.txt", "w", encoding="utf-8") as f:
        f.write(header_text(days, names, extra or {}))
    out = f"analysis files: {len(trades) - 1} trades"
    if pack and data_dir:
        out += f", {write_pack(data_dir, names, file_key)}"
    return out


def _decimals(s):
    return len(s.split(".")[1]) if "." in s else 0


def write_pack(data_dir, names, file_key):
    """market_data.zip: the 1-minute candles of the chosen symbols in a COMPACT text form (about 4 times smaller than the
    CSV), so Claude can run the engine itself. One file per symbol, "<symbol>.m1.txt":
      line 1:  symbol,scale,first_minute      (price = integer / scale; first_minute = epoch seconds of the first candle)
      next:    dt,do,dh,dl,dc                  dt = minutes since the previous candle; do = open - previous close (the first open whole);
               dh = high - max(open, close); dl = min(open, close) - low; dc = close - open     (all integers)
    Claude decodes it back to CSV files with decode_pack.py (kept by Claude)."""
    import csv
    n_rows, n_files = 0, 0
    with zipfile.ZipFile("market_data.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in names:
            by_t, dec = {}, 0
            for p in sorted(glob.glob(os.path.join(data_dir, "**", file_key[name] + "*.csv"), recursive=True)):
                with open(p, newline="", encoding="utf-8") as f:
                    rd = csv.DictReader(f)
                    cols = {k.strip().lower(): k for k in (rd.fieldnames or [])}
                    tcol = cols.get("timestamp") or cols.get("time") or cols.get("date")
                    for row in rd:
                        t = float(row[tcol].strip())
                        t = int(t / 1000 if t > 1e11 else t)
                        vals = [row[cols[k]].strip() for k in ("open", "high", "low", "close")]
                        dec = max(dec, *(_decimals(v) for v in vals))
                        by_t[t - t % 60] = vals
            if not by_t:
                continue
            scale = 10 ** dec
            lines, prev_c, prev_t = [], None, None
            for t in sorted(by_t):
                o, h, l, c = (round(float(v) * scale) for v in by_t[t])
                if prev_t is None:
                    lines.append(f"{name},{scale},{t}")
                    prev_c, prev_t = 0, t - 60          # the first open is stored whole
                lines.append(f"{(t - prev_t) // 60},{o - prev_c},{h - max(o, c)},{min(o, c) - l},{c - o}")
                prev_c, prev_t = c, t
            z.writestr(f"{name}.m1.txt", "\n".join(lines) + "\n")
            n_rows += len(by_t)
            n_files += 1
    return f"market_data.zip ({n_files} symbols, {n_rows} candles, {os.path.getsize('market_data.zip') / 1e6:.1f} MB)"
