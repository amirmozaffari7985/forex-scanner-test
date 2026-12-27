"""
layer_m2_twoteeth.py - layer 3, scenario "the M15 -> M2 step works like the H2 -> M15 step, with two teeth".
It sits next to layer_m2.py, layer_m2_channel.py, layer_m2_retest.py and layer_m2_impulse.py and does not touch them.
The engine picks one with M2_LAYER in engine.py.

The M15 layer is told (M15_RETRACE = True) not to start this layer at the M15 break. It waits for the first tooth of the
retracement on M15 (RSI(2), the same V rule). When that candle closes, THAT candle is the "direction" of this layer
(for SELL it closed up, for BUY it closed down), exactly like an H2 candle is for the M15 layer.

Here (SELL; BUY is the mirror), on 2-minute candles with RSI(2) on Close:
  stage 1  Tooth: a candle that turns the RSI up after a dip (a V). Its high/low (with wicks) is the zone. A newer tooth
           moves the zone while no candle has closed below it; only a HIGHER tooth replaces it (prefer_higher_tooth).
           A close BELOW the zone = FIRST BREAK.
  stage 2  After the first break everything starts again: the first tooth that forms after the break candle gives the
           second zone (a higher newer tooth moves it while it is not broken). A close BELOW the second zone = ENTRY, at
           that close.
           If a 2-minute candle closes ABOVE the first (broken) zone, the first break is cancelled (cancel_closes): back to
           stage 1, the best tooth of stage 1 is watched again (the cancel does not kill the direction).
  The M15 cancel (made by the M15 layer) kills everything. One trade per setup.

Stop loss (MY DEFAULT, not given by the trader): behind the higher of the two zones (lower for BUY) plus stop_buffer_atr x ATR,
never closer to the entry than min_risk_atr x ATR. Same two numbers as the "second look" layer.

Report times: 1st = open time of the first tooth candle, 2nd = open time of the second tooth candle, "signal" = open time
of the entry candle. Also in info: m15_retrace (open time of the M15 tooth candle), zone1_high/low, zone2_high/low.

To go back: in engine.py set M2_LAYER to "layer_m2_impulse", "layer_m2_retest", "layer_m2_channel" or "layer_m2".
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
    "prefer_higher_tooth": True,  # a lower tooth (SELL) / higher tooth (BUY) does not replace the one of this stage
    "cancel_closes": 1,         # 2-minute closes beyond the far side of the broken first zone that cancel the first break
    "atr_period": 14,           # ATR on the 2-minute candles (only for the stop)
    "stop_buffer_atr": 0.3,     # MY DEFAULT: extra room behind the zones, x ATR
    "min_risk_atr": 1.0,        # MY DEFAULT: the stop is never closer than this to the entry, x ATR
}

WARMUP_SECONDS = 240 * 60


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2twoteeth")
    if int(cfg["rsi_period"]) < 1:
        raise ValueError("M2twoteeth: rsi_period must be at least 1")
    return cfg


class Context:
    def __init__(self, m2: List[Candle], cfg: dict):
        self.m2, self.cfg = m2, cfg
        self.rsi = rsi_mt5([c.c for c in m2], int(cfg["rsi_period"]))
        self.atr = atr_list(m2, int(cfg["atr_period"]))


def prepare(m2: List[Candle], override=None, m1: Optional[List[Candle]] = None) -> Context:
    return Context(m2, config(override))


def is_tooth(rsi, j: int, direction: str) -> bool:
    """Same rule as the M15 layer."""
    if j < 2 or rsi[j] is None or rsi[j - 1] is None or rsi[j - 2] is None:
        return False
    if direction == "SELL":
        return rsi[j] > rsi[j - 1] and rsi[j - 1] < rsi[j - 2]
    return rsi[j] < rsi[j - 1] and rsi[j - 1] > rsi[j - 2]


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        # break_open / break_close: open / close time of the M15 tooth candle that started this layer
        self.ctx = ctx
        self.direction = direction
        self.start_open, self.start_close = break_open, break_close
        self.stage = 1
        self.zone = None          # (low, high) of the tooth being watched in the current stage
        self.zone_t = None
        self.best = None          # best tooth of the current stage
        self.best_t = None
        self.best1 = None         # best tooth of stage 1, kept for the cancel of the first break
        self.best1_t = None
        self.z1 = None            # the broken first zone
        self.t1 = None            # open time of the first tooth candle
        self.beyond = 0
        self.t2 = None

    @property
    def sell(self):
        return self.direction == "SELL"

    @property
    def is_armed(self):
        """Second zone exists: an entry can come on the next candle (the scanner reads the data more often then)."""
        return self.stage == 2 and self.zone is not None

    def _beyond_zone(self, c: Candle, zone) -> bool:
        """The candle closed through the zone in the trade direction (below for SELL, above for BUY)."""
        return c.c < zone[0] if self.sell else c.c > zone[1]

    def _tooth(self, idx: int, c: Candle):
        """A new tooth in the current stage; returns True when it was accepted."""
        if not is_tooth(self.ctx.rsi, idx, self.direction):
            return False
        new = (c.l, c.h)
        ref = self.best
        if ref is not None and self.ctx.cfg["prefer_higher_tooth"] and (
                (self.sell and new[1] <= ref[1]) or (not self.sell and new[0] >= ref[0])):
            return False
        self.zone, self.best = new, new
        self.zone_t = self.best_t = c.t
        return True

    def on_candle(self, idx: int, time_: int):
        ctx, sell = self.ctx, self.sell
        c = ctx.m2[idx]
        events = []
        if c.t < self.start_close:
            return events, None
        d = self.direction
        if self.stage == 1:
            if self.zone is not None and self._beyond_zone(c, self.zone):
                self.stage = 2
                self.z1, self.t1 = self.zone, self.zone_t
                self.best1, self.best1_t = self.best, self.best_t
                self.zone = self.zone_t = self.best = self.best_t = None
                self.beyond = 0
                events.append(("M2_BREAK1", f"{d} first zone={self.z1} t={self.t1}"))
                return events, None
            if self._tooth(idx, c):
                events.append(("M2_TOOTH1", f"{d} zone={self.zone} t={c.t}"))
            return events, None
        # ---- stage 2: after the first break
        out = (c.c > self.z1[1]) if sell else (c.c < self.z1[0])
        self.beyond = self.beyond + 1 if out else 0
        if self.beyond >= int(ctx.cfg["cancel_closes"]):
            self.stage = 1
            self.zone, self.zone_t = self.best1, self.best1_t     # the cancelled tooth is watched again
            self.best, self.best_t = self.best1, self.best1_t
            self.z1 = self.t1 = None
            self.t2 = None
            self.beyond = 0
            events.append(("M2_CANCEL1", f"{d} the first break was cancelled"))
            return events, None
        if self.zone is not None and self._beyond_zone(c, self.zone):
            return events, self._entry(idx, c)
        if self._tooth(idx, c):
            self.t2 = c.t
            events.append(("M2_TOOTH2", f"{d} zone={self.zone} t={c.t}"))
        return events, None

    def _entry(self, idx: int, c: Candle):
        ctx, cfg = self.ctx, self.ctx.cfg
        atr = ctx.atr[idx]
        if atr is None:
            return None
        z1, z2 = self.z1, self.zone
        if self.sell:
            stop = max(max(z1[1], z2[1]) + cfg["stop_buffer_atr"] * atr, c.c + cfg["min_risk_atr"] * atr)
        else:
            stop = min(min(z1[0], z2[0]) - cfg["stop_buffer_atr"] * atr, c.c - cfg["min_risk_atr"] * atr)
        info = {"mfi_peak1": self.t1, "mfi_peak": self.zone_t, "signal": c.t, "m15_retrace": self.start_open,
                "zone1_high": z1[1], "zone1_low": z1[0], "zone2_high": z2[1], "zone2_low": z2[0]}
        return {"entry": c.c, "stop": stop, "info": info}
