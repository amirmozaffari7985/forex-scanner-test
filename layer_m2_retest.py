"""
layer_m2_retest.py - layer 3, ALTERNATIVE scenario: "the second look". It sits next to layer_m2.py (three retracements)
and layer_m2_channel.py (enter at the top of the retracement) and does not touch them. The engine picks one of the
three with the single line M2_LAYER in engine.py.

Chart set-up (SELL; BUY is the mirror). The SAME channel is drawn on two time frames:
  * M5 CHANNEL: two Smoothed moving averages, period 3, one on the High and one on the Low of the 5-minute candles
    (built from the 1-minute candles).
  * M2 CHANNEL: the very same two lines on the 2-minute candles.
  * M2 ENVELOPE (only for the stop): Envelopes period 30, deviation 0.030 %, Smoothed, Median price.
  * ONE percentage `min_out_pct` is used everywhere: a candle "stretches" out of a channel only when the part of it
    that sticks out is at least this share of the candle's own size (High - Low). A hair-line touch is no stretch.

Rules:
  1. The M15 layer breaks (as always). From then on the M5 candles are watched.
  2. ARMED: an M5 candle CLOSES with a real stretch above the upper M5 line (shadow or body). Its high is the TOP.
  3. After that candle closed, the 2-minute candles are watched (only those that open after it closed). Two things can
     happen, and only these two:
     a) STRONGER RETRACEMENT: a 2-minute candle stretches above the upper M2 line AND goes higher than the TOP, or a
        later M5 candle makes a real stretch with a higher high. Everything is forgotten and the layer waits for the next
        M5 candle with a real stretch (the new TOP), then starts again.
     b) THE RETRACEMENT FAILS: price turns back and a 2-minute candle stretches out of the channel on the TRADE side
        (below the lower M2 line for SELL). Its high and low form the BAND. If a 2-minute candle then closes above the
        band, the band is dropped (a new trade-side stretch makes a new band).
  4. ENTRY: a 2-minute candle closes beyond the band in the trade direction (below its low for SELL). Entry = that close.
  5. STOP: behind the envelope wall or behind the highest high since the arming (the TOP), whichever is farther,
     + stop_buffer_atr x ATR(2-minute); never closer than min_risk_atr x ATR to the entry.
  6. NO TIME LIMIT: the layer waits until one of the two things in rule 3 happens (it is quick: price is squeezed in the
     narrow channel) or until the M15 layer cancels. One trade per setup.

Report times: 1st = open time of the M5 candle that armed (its high is the TOP), 2nd = open time of the band candle,
"signal" = open time of the 2-minute candle that gave the entry.

To go back: in engine.py set M2_LAYER = "layer_m2_channel" (or "layer_m2"). Nothing else changes.
Keep the names NEEDS_M1, CONFIG, config, WARMUP_SECONDS, prepare, Setup.
"""
from __future__ import annotations

from bisect import bisect_right
from typing import List, Optional

from core import Candle, _aggregate, merged_config
from layer_m2_channel import atr_list, smma

NEEDS_M1 = True              # the engine hands this layer the 1-minute candles too (the M5 candles are built from them)

CONFIG = {
    "channel_period": 3,         # smoothed moving averages on High and Low, on M5 and on M2
    "min_out_pct": 10.0,         # a stretch counts when this PERCENT of the candle's own size sticks out of the channel
    "env_period": 30,            # envelope on the 2-minute candles (stop wall)
    "env_percent": 0.030,        # deviation in PERCENT of the price
    "atr_period": 14,            # ATR on the 2-minute candles
    "stop_buffer_atr": 0.3,      # extra room behind the wall, x ATR
    "min_risk_atr": 1.0,         # the stop is never closer than this to the entry, x ATR
}

WARMUP_SECONDS = 240 * 60
M5 = 300


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2retest")
    if int(cfg["channel_period"]) < 1 or int(cfg["env_period"]) < 1:
        raise ValueError("M2retest: periods must be at least 1")
    if float(cfg["min_out_pct"]) < 0:
        raise ValueError("M2retest: min_out_pct must not be negative")
    return cfg


class Context:
    def __init__(self, m2: List[Candle], cfg: dict, m1: Optional[List[Candle]]):
        self.m2, self.cfg = m2, cfg
        self.m1 = sorted(m1 or [], key=lambda c: c.t)
        self.m5 = _aggregate(self.m1, lambda t: t // M5, lambda t: (t // M5) * M5, M5)
        self.m5_close = [c.close_time for c in self.m5]
        n = int(cfg["channel_period"])
        self.up5 = smma([c.h for c in self.m5], n)
        self.lo5 = smma([c.l for c in self.m5], n)
        self.up2 = smma([c.h for c in m2], n)            # the same channel on the 2-minute candles
        self.lo2 = smma([c.l for c in m2], n)
        base = smma([(c.h + c.l) / 2.0 for c in m2], int(cfg["env_period"]))
        k = float(cfg["env_percent"]) / 100.0
        self.env_up = [None if b is None else b * (1.0 + k) for b in base]
        self.env_lo = [None if b is None else b * (1.0 - k) for b in base]
        self.atr = atr_list(m2, cfg["atr_period"])


def prepare(m2: List[Candle], override=None, m1: Optional[List[Candle]] = None) -> Context:
    return Context(m2, config(override), m1)


def stretch_pct(c: Candle, line: Optional[float], upper: bool) -> float:
    """Share (0..1) of the candle's own size that sticks out of the line: above it (upper) or below it."""
    if line is None:
        return 0.0
    rng = c.h - c.l
    if rng <= 0:
        return 0.0
    out = (c.h - line) if upper else (line - c.l)
    return max(0.0, out) / rng


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        self.ctx = ctx
        self.direction = direction
        self.break_open, self.break_close = break_open, break_close
        self.zone = zone
        self.p = float(ctx.cfg["min_out_pct"]) / 100.0
        self.next5 = None
        self.armed = False
        self.arm_open = self.arm_close = None   # the arming M5 candle
        self.top = None                          # its high (SELL) / low (BUY)
        self.top_seen = None                     # the highest high since the arming (stop safety)
        self.arm_pct = 0.0
        self.band = None                         # (open time, high, low) of the trade-side stretch candle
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

    def _higher(self, a, b):
        """a is further in the retracement direction than b (higher for SELL, lower for BUY)."""
        return a > b if self.sell else a < b

    def _forget(self):
        self.armed, self.band = False, None
        self.arm_open = self.arm_close = self.top = self.top_seen = None

    # ------------------------------------------------------------------
    def on_candle(self, idx: int, time_: int):
        ctx = self.ctx
        events, signal = [], None
        n5 = bisect_right(ctx.m5_close, time_)
        if self.next5 is None:
            j = 0
            while j < n5 and ctx.m5[j].t < self.break_close:
                j += 1
            self.next5 = j
        # --- the 5-minute candles that closed since the last call
        while self.next5 < n5:
            k = self.next5
            self.next5 += 1
            c = ctx.m5[k]
            line = ctx.up5[k] if self.sell else ctx.lo5[k]
            pct = stretch_pct(c, line, self.sell)
            if line is None or pct < self.p or pct <= 0:
                continue
            top = c.h if self.sell else c.l
            if self.armed and not self._higher(top, self.top):
                continue                          # a stretch that is not stronger than the one we follow
            if self.armed:
                events.append(("M2_STRONG", f"{self.direction} a later 5-minute candle stretched further"))
                self.debug.append(("M2_STRONG", f"{self.direction} new 5-minute stretch t={c.t}"))
            self.armed, self.band = True, None
            self.arm_open, self.arm_close, self.top, self.top_seen, self.arm_pct = c.t, c.close_time, top, top, pct
            events.append(("M2_ARMED", f"{self.direction} 5-minute candle closed with a stretch outside the channel"))
            self.debug.append(("M2_PEAK", f"{self.direction} 5-minute candle outside the channel t={c.t} "
                                          f"stretch={pct * 100:.0f}% top={top}"))
        if not self.armed:
            return events, None
        c2 = ctx.m2[idx]
        if c2.t < self.arm_close:
            return events, None
        up2, lo2 = ctx.up2[idx], ctx.lo2[idx]
        if up2 is None or lo2 is None:
            return events, None
        sell = self.sell
        retr_line, trade_line = (up2, lo2) if sell else (lo2, up2)
        # a) stronger retracement: a real stretch on M2 that also goes beyond the TOP
        beyond_top = self._higher(c2.h if sell else c2.l, self.top)
        if beyond_top and stretch_pct(c2, retr_line, sell) >= self.p and stretch_pct(c2, retr_line, sell) > 0:
            events.append(("M2_STRONG", f"{self.direction} 2-minute stretch beyond the top, start again"))
            self.debug.append(("M2_STRONG", f"{self.direction} 2-minute candle beyond the top t={c2.t}, wait for a new 5-minute candle"))
            self._forget()
            return events, None
        self.top_seen = max(self.top_seen, c2.h) if sell else min(self.top_seen, c2.l)
        # b) the band and the entry
        if self.band is not None:
            _, bh, bl = self.band
            if (c2.c < bl) if sell else (c2.c > bh):
                signal = self._entry(idx, c2)
                if signal is not None:
                    return events, signal
            elif (c2.c > bh) if sell else (c2.c < bl):
                self.debug.append(("M2_DROP", f"{self.direction} price closed back beyond the band, band dropped t={c2.t}"))
                self.band = None
        if self.band is None and stretch_pct(c2, trade_line, not sell) >= self.p and stretch_pct(c2, trade_line, not sell) > 0:
            self.band = (c2.t, c2.h, c2.l)
            self.debug.append(("M2_ARMED", f"{self.direction} band made t={c2.t} prev={self.arm_open}"))
        return events, None

    def _entry(self, idx: int, c2: Candle):
        ctx, cfg = self.ctx, self.ctx.cfg
        atr = ctx.atr[idx]
        wall = ctx.env_up[idx] if self.sell else ctx.env_lo[idx]
        if atr is None or wall is None:
            return None
        if self.sell:
            stop = max(wall, self.top_seen) + cfg["stop_buffer_atr"] * atr
            stop = max(stop, c2.c + cfg["min_risk_atr"] * atr)
        else:
            stop = min(wall, self.top_seen) - cfg["stop_buffer_atr"] * atr
            stop = min(stop, c2.c - cfg["min_risk_atr"] * atr)
        band_open, bh, bl = self.band
        info = {"mfi_peak1": self.arm_open, "mfi_peak": band_open, "signal": c2.t, "arm_pct": round(self.arm_pct * 100),
                "band_high": bh, "band_low": bl, "top": self.top_seen}
        return {"entry": c2.c, "stop": stop, "info": info}
