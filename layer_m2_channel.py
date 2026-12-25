"""
layer_m2_channel.py - layer 3, ALTERNATIVE scenario: "enter at the top of the retracement, stop behind the envelope".
It sits next to layer_m2.py (the three-retracements scenario) and does not touch it. The engine picks one of
the two with the single line M2_LAYER in engine.py.

Chart set-up the rules come from (SELL; BUY is the mirror):
  * M5 CHANNEL: two Smoothed moving averages, period 3, one on the High and one on the Low of the 5-minute candles
    (built from the 1-minute candles). They hug the price like a band.
  * M2 ENVELOPE: Envelopes on the 2-minute candles: period 30, deviation 0.030 (percent), method Smoothed,
    apply to Median price (High+Low)/2. The upper band is the wall for SELL (the lower band for BUY).

Rules:
  1. The M15 layer breaks (as always). From the open of the break candle on the M5 candles are watched.
  2. ARMED: an M5 candle CLOSES with a part of its shadow or body outside the channel: its high is above the upper
     line (SELL; for BUY its low is below the lower line). The retracement has stretched.
  3. ENTRY: while armed, the highest 1-minute high since the first outside candle (the stretch top) must be a
     confirmed 1-minute FRACTAL (a high above the two candles before it and the two after it: the peak is made),
     and the 1-minute candle that has just closed must be back INSIDE the channel (its close below the upper line).
     Entry = that close. Entries are checked on the 2-minute closes only (the same time grid as the engine).
  4. CHASE FILTER: no entry when the 2-minute close is already max_chase_atr x ATR beyond the close chase_candles
     candles earlier (price has just run away from the top). The stretch is dropped, nothing is taken, and the
     layer waits for the next 5-minute candle that closes outside the channel.
  5. STOP: behind the envelope wall or behind the stretch top, whichever is farther (the wall is where price must
     not go; the stretch top is a safety if price was already beyond the wall), + stop_buffer_atr x ATR(2-minute);
     never closer than min_risk_atr x ATR to the entry.
  6. CANCEL: made by the M15 layer (a close beyond the broken M15 zone). The engine then waits for the next M15 break,
     on the same tooth or a better one, and the M5 channel is watched again from zero.
  One trade per setup: after the entry the engine waits for the next M15 break.

Report times (the report shows them as the 1st and 2nd mark of the M2 line):
  1st = open time of the 5-minute candle that holds the stretch top, 2nd = open time of the 1-minute fractal peak.

To go back to the previous scenario: in engine.py set M2_LAYER = "layer_m2". Nothing else changes.
Keep the names NEEDS_M1, CONFIG, config, WARMUP_SECONDS, prepare, Setup.
"""
from __future__ import annotations

from bisect import bisect_right
from typing import List, Optional

from core import M1, Candle, _aggregate, merged_config

NEEDS_M1 = True              # the engine hands this layer the 1-minute candles too

CONFIG = {
    "channel_period": 3,         # smoothed moving averages on the 5-minute High and Low
    "env_period": 30,            # envelope on the 2-minute candles
    "env_percent": 0.030,        # deviation in PERCENT of the price (0.030 = 0.03 %, about 3 pips on EURUSD)
    "atr_period": 14,            # ATR on the 2-minute candles
    "stop_buffer_atr": 0.3,      # extra room behind the wall, x ATR
    "min_risk_atr": 1.0,         # the stop is never closer than this to the entry, x ATR
    "max_chase_atr": None,       # CHASE FILTER (OFF by default; 1.5 was the value that looked useful): no entry if price already moved this much (x ATR) in the trade
                                 # direction over the last chase_candles 2-minute candles; None = filter off
    "chase_candles": 3,
}

WARMUP_SECONDS = 240 * 60    # 1-minute history needed before the M15 break (the smoothed envelope needs time to settle)
M5 = 300


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2channel")
    if int(cfg["channel_period"]) < 1 or int(cfg["env_period"]) < 1:
        raise ValueError("M2channel: periods must be at least 1")
    return cfg


def smma(values: List[float], period: int) -> List[Optional[float]]:
    """Smoothed moving average as in MetaTrader: the first value is the simple average, then (prev*(n-1)+x)/n."""
    out: List[Optional[float]] = [None] * len(values)
    if len(values) < period:
        return out
    cur = sum(values[:period]) / period
    out[period - 1] = cur
    for i in range(period, len(values)):
        cur = (cur * (period - 1) + values[i]) / period
        out[i] = cur
    return out


def atr_list(m2: List[Candle], period: int):
    tr = []
    for i, c in enumerate(m2):
        prev = m2[i - 1].c if i else c.o
        tr.append(max(c.h - c.l, abs(c.h - prev), abs(c.l - prev)))
    out = [None] * len(m2)
    for i in range(period - 1, len(m2)):
        out[i] = sum(tr[i - period + 1: i + 1]) / period
    return out


class Context:
    def __init__(self, m2: List[Candle], cfg: dict, m1: Optional[List[Candle]]):
        self.m2, self.cfg = m2, cfg
        self.m1 = sorted(m1 or [], key=lambda c: c.t)
        self.m1_open = [c.t for c in self.m1]
        self.m1_close = [c.close_time for c in self.m1]
        self.m5 = _aggregate(self.m1, lambda t: t // M5, lambda t: (t // M5) * M5, M5)
        self.m5_close = [c.close_time for c in self.m5]
        n = int(cfg["channel_period"])
        self.up5 = smma([c.h for c in self.m5], n)       # the upper line of the channel
        self.lo5 = smma([c.l for c in self.m5], n)       # the lower line of the channel
        base = smma([(c.h + c.l) / 2.0 for c in m2], int(cfg["env_period"]))
        k = float(cfg["env_percent"]) / 100.0
        self.env_up = [None if b is None else b * (1.0 + k) for b in base]
        self.env_lo = [None if b is None else b * (1.0 - k) for b in base]
        self.atr = atr_list(m2, cfg["atr_period"])


def prepare(m2: List[Candle], override=None, m1: Optional[List[Candle]] = None) -> Context:
    return Context(m2, config(override), m1)


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        self.ctx = ctx
        self.direction = direction
        self.break_open, self.break_close = break_open, break_close
        self.zone = zone
        self.next5 = None        # next 5-minute candle index to read
        self.first_out = None    # open time of the first 5-minute candle that closed outside the channel
        self.armed = False
        self.seen_fractal = None  # open time of the fractal already reported to the debug
        self.debug = []

    def take_debug(self):
        out, self.debug = self.debug, []
        return out

    @property
    def is_armed(self):
        return self.armed

    @property
    def sell(self):
        return self.direction == "SELL"

    # ------------------------------------------------------------------
    def on_candle(self, idx: int, time_: int):
        ctx = self.ctx
        events, signal = [], None
        n5 = bisect_right(ctx.m5_close, time_)           # the 5-minute candles closed by now
        if self.next5 is None:
            j = 0
            while j < n5 and ctx.m5[j].t < self.break_close:
                j += 1
            self.next5 = j
        while self.next5 < n5:
            k = self.next5
            self.next5 += 1
            c = ctx.m5[k]
            line = ctx.up5[k] if self.sell else ctx.lo5[k]
            if line is None:
                continue
            out = c.h > line if self.sell else c.l < line
            if out and self.first_out is None:
                self.first_out, self.armed = c.t, True
                events.append(("M2_ARMED", f"{self.direction} 5-minute candle closed outside the channel"))
                self.debug.append(("M2_PEAK", f"{self.direction} 5-minute candle outside the channel t={c.t}"))
        if self.first_out is not None:
            signal = self._try_entry(idx, time_, n5)
        return events, signal

    def _try_entry(self, idx: int, time_: int, n5: int):
        ctx, m1 = self.ctx, self.ctx.m1
        e = bisect_right(ctx.m1_close, time_) - 1          # last 1-minute candle closed by now
        if e < 4 or ctx.m1_close[e] != time_:               # entries only on the 2-minute grid, no gap in the data
            return None
        a = bisect_right(ctx.m1_open, self.first_out - 1)   # first 1-minute candle of the stretch
        if a > e - 2:
            return None
        sell = self.sell
        key = (lambda c: c.h) if sell else (lambda c: -c.l)
        j = max(range(a, e + 1), key=lambda q: (key(m1[q]), -q))     # the stretch top (the earliest one on a tie)
        if j > e - 2 or j < 2:
            return None                                      # the top is too fresh to be a confirmed fractal
        if not all(key(m1[j]) > key(m1[q]) for q in (j - 2, j - 1, j + 1, j + 2)):
            return None
        peak_t = m1[j].t
        if self.seen_fractal != peak_t:
            self.seen_fractal = peak_t
            self.debug.append(("M2_ARMED", f"{self.direction} fractal peak confirmed t={peak_t} prev={self.first_out}"))
        k5 = n5 - 1
        if k5 < 0:
            return None
        line = ctx.up5[k5] if sell else ctx.lo5[k5]
        if line is None:
            return None
        last = m1[e]
        inside = last.c < line if sell else last.c > line
        if not inside:
            return None
        atr = ctx.atr[idx]
        wall = ctx.env_up[idx] if sell else ctx.env_lo[idx]
        if atr is None or wall is None:
            return None
        cfg = ctx.cfg
        lim, nc = cfg["max_chase_atr"], int(cfg["chase_candles"])
        if lim is not None and idx >= nc:
            run = (ctx.m2[idx - nc].c - ctx.m2[idx].c) if sell else (ctx.m2[idx].c - ctx.m2[idx - nc].c)
            if run >= lim * atr:
                self.debug.append(("M2_DROP", f"{self.direction} price already ran {run / atr:.1f} ATR in {nc * 2} minutes, "
                                              f"stretch dropped t={peak_t}"))
                self.first_out, self.armed, self.seen_fractal = None, False, None
                return None
        top = m1[j].h if sell else m1[j].l
        if sell:
            stop = max(wall, top) + cfg["stop_buffer_atr"] * atr
            stop = max(stop, last.c + cfg["min_risk_atr"] * atr)
        else:
            stop = min(wall, top) - cfg["stop_buffer_atr"] * atr
            stop = min(stop, last.c - cfg["min_risk_atr"] * atr)
        top_m5 = (peak_t // M5) * M5
        info = {"mfi_peak1": top_m5, "mfi_peak": peak_t, "signal": last.t}
        return {"entry": last.c, "stop": stop, "info": info}
