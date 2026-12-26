"""
layer_m2_impulse.py - layer 3, QUICK TEST scenario "the impulse out of the envelope". It sits next to layer_m2.py,
layer_m2_channel.py and layer_m2_retest.py and does not touch them. The engine picks one with M2_LAYER in engine.py.
Only 2-minute candles and one indicator are used.

Chart set-up: Envelopes on the 2-minute chart, period 30, deviation 0.030 %, shift 0, Smoothed, Median price (H+L)/2.

Idea (SELL; BUY is the mirror): after the M15 layer breaks down, we do not follow the retracement. We look for the moment
price pushes out of the envelope in OUR direction with a strong candle, because that is where the pressure is highest
and a retracement is about to start.
  1. IMPULSE: the first 2-minute candle (after the M15 break) that is a down candle and closes BELOW the lower band.
     Its high and low are marked: the RANGE.
  2. WAIT: price comes back into the range (a candle closes inside it). If a candle closes ABOVE the range high before
     that, the impulse is void and the layer looks for the next impulse candle.
  3. ENTRY: after it was back inside, a candle closes BELOW the range low (price slides out of the range again).
     Entry = that close. If a candle closes above the range high before the entry, the impulse is void (back to 1).
  4. STOP: small, just behind the range high: range high + stop_buffer_atr x ATR, never closer than min_risk_atr x ATR.
  5. CANCEL is made by the M15 layer. One trade per setup.

Report times: 1st = open time of the impulse candle, 2nd = open time of the candle that came back inside, "signal" =
open time of the entry candle.

To go back: in engine.py set M2_LAYER to "layer_m2_retest", "layer_m2_channel" or "layer_m2".
Keep the names NEEDS_M1, CONFIG, config, WARMUP_SECONDS, prepare, Setup.
"""
from __future__ import annotations

from typing import List, Optional

from core import Candle, merged_config
from layer_m2_channel import atr_list, smma

NEEDS_M1 = False

CONFIG = {
    "env_period": 30,            # envelope on the 2-minute candles
    "env_percent": 0.030,        # deviation in PERCENT of the price
    "atr_period": 14,            # ATR on the 2-minute candles
    "stop_buffer_atr": 0.2,      # extra room behind the range, x ATR
    "min_risk_atr": 0.5,         # the stop is never closer than this to the entry, x ATR
}

WARMUP_SECONDS = 240 * 60


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2impulse")
    if int(cfg["env_period"]) < 1:
        raise ValueError("M2impulse: env_period must be at least 1")
    return cfg


class Context:
    def __init__(self, m2: List[Candle], cfg: dict):
        self.m2, self.cfg = m2, cfg
        base = smma([(c.h + c.l) / 2.0 for c in m2], int(cfg["env_period"]))
        k = float(cfg["env_percent"]) / 100.0
        self.env_up = [None if b is None else b * (1.0 + k) for b in base]
        self.env_lo = [None if b is None else b * (1.0 - k) for b in base]
        self.atr = atr_list(m2, cfg["atr_period"])


def prepare(m2: List[Candle], override=None, m1: Optional[List[Candle]] = None) -> Context:
    return Context(m2, config(override))


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        self.ctx = ctx
        self.direction = direction
        self.break_open, self.break_close = break_open, break_close
        self.zone = zone
        self.armed = False        # an impulse range exists
        self.rng = None           # (open time, high, low) of the impulse candle
        self.inside_t = None      # open time of the candle that came back inside the range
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

    def _void(self, events, why):
        self.armed, self.rng, self.inside_t = False, None, None
        events.append(("M2_DROP", f"{self.direction} {why}"))
        self.debug.append(("M2_DROP", f"{self.direction} {why}"))

    def on_candle(self, idx: int, time_: int):
        ctx, sell = self.ctx, self.sell
        c = ctx.m2[idx]
        events = []
        if c.t < self.break_close:
            return events, None
        if self.armed:
            _, hi, lo = self.rng
            beyond_back = (c.c > hi) if sell else (c.c < lo)             # closed beyond the range, against us
            if beyond_back:
                self._void(events, "price closed beyond the impulse range, impulse void")
                # fall through: this candle may itself be a new impulse
            else:
                if self.inside_t is None:
                    if lo < c.c < hi:
                        self.inside_t = c.t
                        self.debug.append(("M2_ARMED", f"{self.direction} back inside the range t={c.t} prev={self.rng[0]}"))
                    return events, None
                slid = (c.c < lo) if sell else (c.c > hi)                 # slides out of the range again
                if slid:
                    return events, self._entry(idx, c)
                return events, None
        # --- look for the impulse candle
        band = ctx.env_lo[idx] if sell else ctx.env_up[idx]
        if band is None:
            return events, None
        body_out = (c.c < band and c.c < c.o) if sell else (c.c > band and c.c > c.o)
        if body_out:
            self.armed, self.rng, self.inside_t = True, (c.t, c.h, c.l), None
            events.append(("M2_ARMED", f"{self.direction} candle closed outside the envelope in our direction"))
            self.debug.append(("M2_PEAK", f"{self.direction} impulse candle outside the envelope t={c.t} "
                                          f"range={c.l}-{c.h}"))
        return events, None

    def _entry(self, idx: int, c: Candle):
        ctx, cfg = self.ctx, self.ctx.cfg
        atr = ctx.atr[idx]
        if atr is None:
            return None
        t0, hi, lo = self.rng
        if self.sell:
            stop = max(hi + cfg["stop_buffer_atr"] * atr, c.c + cfg["min_risk_atr"] * atr)
        else:
            stop = min(lo - cfg["stop_buffer_atr"] * atr, c.c - cfg["min_risk_atr"] * atr)
        info = {"mfi_peak1": t0, "mfi_peak": self.inside_t, "signal": c.t, "range_high": hi, "range_low": lo}
        return {"entry": c.c, "stop": stop, "info": info}
