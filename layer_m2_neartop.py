"""
layer_m2_neartop.py - layer 3, scenario "enter near the top of the retracement" (the top of the M2 retracement).
It sits next to layer_m2_twoteeth.py, layer_m2.py, layer_m2_channel.py, layer_m2_retest.py and layer_m2_impulse.py and does
not touch them. The engine picks one with M2_LAYER in engine.py.

It starts like the two-teeth layer: the M15 layer is told (M15_RETRACE = True) to start this layer when the first M15
retracement tooth candle has closed. From then on, on 2-minute candles (SELL; BUY is the mirror):
  TOP      the highest high since the start (the top of the retracement). A new higher high moves the top.
  EXTREME  the RSI(2) of a candle is at or above extreme_rsi (80). For BUY: at or below 100 - extreme_rsi.
           The extreme must be on the top candle itself or at most extreme_window (2) candles before it.
  ENTRY    the first candle AFTER the top that closes against the retracement (entry_mode "firstdown":
           close below its own open for SELL, above for BUY). The entry is at that close.
           entry_mode "breaktop": the first candle after the top that closes below the LOW of the top candle (BUY: above its HIGH).
  The M15 cancel (made by the M15 layer) kills everything. One trade per setup.

Stop loss (MY DEFAULT, not given by the trader): behind the top plus stop_buffer_atr x ATR, never closer to the entry than
min_risk_atr x ATR. The same two numbers as in the two-teeth layer. (The test I showed you before used the stop distance of the
old two-teeth entry, which can only be known later, so this layer cannot copy it; the stop here can differ from that test.)

Report times: 1st = open time of the top candle, 2nd = open time of the entry candle, "signal" = open time of the entry candle.
Also in info: m15_retrace, top_extreme (the price of the top), top_t, extreme_t.

To go back: in engine.py set M2_LAYER to "layer_m2_twoteeth" (or any other layer).
Keep the names NEEDS_M1, M15_RETRACE, CONFIG, config, WARMUP_SECONDS, prepare, Setup.
"""
from __future__ import annotations

from typing import List, Optional

from core import Candle, merged_config
from indicators import rsi_mt5
from layer_m2_channel import atr_list

NEEDS_M1 = False
M15_RETRACE = True          # tells the engine and the M15 layer: start this layer after the first retracement tooth

CONFIG = {
    "rsi_period": 2,            # RSI on the 2-minute candles (the same as on M15)
    "extreme_rsi": 80,          # the RSI at the top must reach this (BUY: 100 minus this)
    "extreme_window": 2,        # the extreme may be on the top candle or up to this many candles before it
    "entry_mode": "firstdown",  # "firstdown" or "breaktop"
    "atr_period": 14,           # ATR on the 2-minute candles (only for the stop)
    "stop_buffer_atr": 0.3,     # MY DEFAULT: extra room behind the top, x ATR
    "min_risk_atr": 1.0,        # MY DEFAULT: the stop is never closer than this to the entry, x ATR
}

WARMUP_SECONDS = 240 * 60


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2neartop")
    if int(cfg["rsi_period"]) < 1:
        raise ValueError("M2neartop: rsi_period must be at least 1")
    if cfg["entry_mode"] not in ("firstdown", "breaktop"):
        raise ValueError("M2neartop: entry_mode must be 'firstdown' or 'breaktop'")
    return cfg


class Context:
    def __init__(self, m2: List[Candle], cfg: dict):
        self.m2, self.cfg = m2, cfg
        self.rsi = rsi_mt5([c.c for c in m2], int(cfg["rsi_period"]))
        self.atr = atr_list(m2, int(cfg["atr_period"]))


def prepare(m2: List[Candle], override=None, m1: Optional[List[Candle]] = None) -> Context:
    return Context(m2, config(override))


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        # break_open / break_close: open / close time of the M15 tooth candle that started this layer
        self.ctx = ctx
        self.direction = direction
        self.start_open, self.start_close = break_open, break_close
        self.top = None           # price of the top so far (high for SELL, low for BUY)
        self.top_i = None         # index of the top candle
        self.top_c = None         # the top candle
        self.ext_i = None         # index of the last candle whose RSI was extreme

    @property
    def sell(self):
        return self.direction == "SELL"

    @property
    def is_armed(self):
        """An extreme RSI sits on the top: the entry can come on the next candle (the scanner reads the data more often then)."""
        w = int(self.ctx.cfg["extreme_window"])
        return (self.top_i is not None and self.ext_i is not None and self.top_i - w <= self.ext_i <= self.top_i)

    def on_candle(self, idx: int, time_: int):
        ctx, cfg, sell = self.ctx, self.ctx.cfg, self.sell
        c = ctx.m2[idx]
        events = []
        if c.t < self.start_close:
            return events, None
        r = ctx.rsi[idx]
        if r is None:
            return events, None
        # the top: a new extreme price moves it
        if self.top is None or (c.h > self.top if sell else c.l < self.top):
            self.top = c.h if sell else c.l
            self.top_i, self.top_c = idx, c
            events.append(("M2_TOP", f"{self.direction} top={self.top} t={c.t}"))
        thr = float(cfg["extreme_rsi"])
        if (r >= thr) if sell else (r <= 100.0 - thr):
            self.ext_i = idx
        if idx <= self.top_i:
            return events, None
        if not self.is_armed:
            return events, None
        tc = self.top_c
        if cfg["entry_mode"] == "breaktop":
            ok = (c.c < tc.l) if sell else (c.c > tc.h)
        else:
            ok = (c.c < c.o) if sell else (c.c > c.o)
        if not ok:
            return events, None
        return events, self._entry(idx, c)

    def _entry(self, idx: int, c: Candle):
        ctx, cfg = self.ctx, self.ctx.cfg
        atr = ctx.atr[idx]
        if atr is None:
            return None
        if self.sell:
            stop = max(self.top + cfg["stop_buffer_atr"] * atr, c.c + cfg["min_risk_atr"] * atr)
        else:
            stop = min(self.top - cfg["stop_buffer_atr"] * atr, c.c - cfg["min_risk_atr"] * atr)
        info = {"mfi_peak1": self.top_c.t, "mfi_peak": c.t, "signal": c.t, "m15_retrace": self.start_open,
                "top_extreme": self.top, "top_t": self.top_c.t, "extreme_t": ctx.m2[self.ext_i].t}
        return {"entry": c.c, "stop": stop, "info": info}
