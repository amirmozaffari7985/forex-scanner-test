"""
layer_m2_stoch.py - layer 3, scenario "the start of the retracement: the Stochastic(100) leaves its end line".
It sits next to layer_m2_neartop.py, layer_m2_twoteeth.py, layer_m2.py and the others and does not touch them.
The engine picks one with M2_LAYER in engine.py.

The M15 layer starts this layer at the M15 break (M15_RETRACE = False), as in the first scenarios.
On 2-minute candles the Stochastic has period 100, slowing 0 (no smoothing: the raw %K line), %K only. Two levels: 0 and 100.

SELL (after an M15 break to the downside; BUY is the exact mirror: level 100, highest candle, close ABOVE the zone):
  TOUCH   %K reaches the 0 line (%K <= touch_tol). While it stays there, the LOWEST candle (lowest low, wicks included) is kept.
  LIFT    %K rises again (a value higher than the one before). That moment is the START OF THE RETRACEMENT.
          The lowest candle of the touch is the ZONE (its low and high).
          A later touch and lift gives a new zone only if its candle is LOWER than the zone of before.
  ENTRY   a candle CLOSES BELOW the low of the zone (the safest way, the first of your two ways). The entry is that close.
          The second way (an entry higher, at the end of the retracement) is NOT written here.
  The M15 cancel (made by the M15 layer) kills everything. One trade per setup.

MY DEFAULTS (not given by the trader; change them in CONFIG or tell me):
  touch_tol 5       %K at or below 5 counts as "on the 0 line" (BUY: at or above 95). With 0 the touch almost never happens,
                    because %K is exactly 0 only when the close is the lowest low of the last 100 candles.
  Stop loss         behind the highest high since the zone candle (BUY: lowest low) plus stop_buffer_atr x ATR, never closer to the
                    entry than min_risk_atr x ATR. The same two numbers as the other layers.
  Prices            the Stochastic uses High/Low and the Close (the usual MetaTrader setting "Low/High").

Report times: 1st = open time of the zone candle (the lowest candle of the touch), 2nd = open time of the lift candle,
"signal" = open time of the entry candle. Also in info: stoch_zone_high / stoch_zone_low, top (the extreme the stop is behind).

To go back: in engine.py set M2_LAYER to "layer_m2_neartop" (or any other layer).
Keep the names NEEDS_M1, M15_RETRACE, CONFIG, config, WARMUP_SECONDS, prepare, Setup.
"""
from __future__ import annotations

from collections import deque
from typing import List, Optional

from core import Candle, merged_config
from layer_m2_channel import atr_list

NEEDS_M1 = False
M15_RETRACE = False         # the engine starts this layer at the M15 break

CONFIG = {
    "stoch_period": 100,        # %K period on the 2-minute candles
    "touch_tol": 5.0,           # MY DEFAULT: how close to the 0 / 100 line counts as touching it
    "atr_period": 14,           # ATR on the 2-minute candles (only for the stop)
    "stop_buffer_atr": 0.3,     # MY DEFAULT: extra room behind the extreme, x ATR
    "min_risk_atr": 1.0,        # MY DEFAULT: the stop is never closer than this to the entry, x ATR
}

# the Stochastic needs 100 candles before its first value: the data must start well before the M15 break
WARMUP_SECONDS = 300 * 60


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2stoch")
    if int(cfg["stoch_period"]) < 2:
        raise ValueError("M2stoch: stoch_period must be at least 2")
    return cfg


def stoch_k(m2: List[Candle], period: int) -> List[Optional[float]]:
    """Raw %K (slowing 0): 100 x (Close - lowest Low) / (highest High - lowest Low) over the last `period` candles."""
    n = len(m2)
    out: List[Optional[float]] = [None] * n
    hi, lo = deque(), deque()        # indexes; the highs fall, the lows rise
    for i, c in enumerate(m2):
        while hi and m2[hi[-1]].h <= c.h:
            hi.pop()
        hi.append(i)
        while lo and m2[lo[-1]].l >= c.l:
            lo.pop()
        lo.append(i)
        if hi[0] <= i - period:
            hi.popleft()
        if lo[0] <= i - period:
            lo.popleft()
        if i >= period - 1:
            hh, ll = m2[hi[0]].h, m2[lo[0]].l
            out[i] = 50.0 if hh <= ll else 100.0 * (c.c - ll) / (hh - ll)
    return out


class Context:
    def __init__(self, m2: List[Candle], cfg: dict):
        self.m2, self.cfg = m2, cfg
        self.k = stoch_k(m2, int(cfg["stoch_period"]))
        self.atr = atr_list(m2, int(cfg["atr_period"]))


def prepare(m2: List[Candle], override=None, m1: Optional[List[Candle]] = None) -> Context:
    return Context(m2, config(override))


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        # break_open / break_close: open / close time of the M15 candle that closed beyond the M15 zone
        self.ctx = ctx
        self.direction = direction
        self.start_open, self.start_close = break_open, break_close
        self.touching = False
        self.cand_i = None        # index of the extreme candle of the touch in progress
        self.zone = None          # (low, high) of the zone candle
        self.zone_i = None        # index of the zone candle
        self.zone_t = None        # open time of the zone candle
        self.lift_t = None        # open time of the candle where %K lifted from the line

    @property
    def sell(self):
        return self.direction == "SELL"

    @property
    def is_armed(self):
        """A zone exists: an entry can come on the next candle (the scanner reads the data more often then)."""
        return self.zone is not None

    def _touch(self, k: float) -> bool:
        tol = float(self.ctx.cfg["touch_tol"])
        return k <= tol if self.sell else k >= 100.0 - tol

    def on_candle(self, idx: int, time_: int):
        ctx, sell = self.ctx, self.sell
        c = ctx.m2[idx]
        events = []
        if c.t < self.start_close or idx < 1:
            return events, None
        k, kp = ctx.k[idx], ctx.k[idx - 1]
        if k is None or kp is None:
            return events, None
        d = self.direction
        # 1) the entry: a close through the zone (decided with the zone of the earlier candles)
        if self.zone is not None and ((c.c < self.zone[0]) if sell else (c.c > self.zone[1])):
            return events, self._entry(idx, c)
        # 2) the touch of the line and the lift from it
        if self._touch(k):
            if not self.touching:
                self.touching, self.cand_i = True, idx
                events.append(("M2_STOCH_TOUCH", f"{d} %K={k:.1f} t={c.t}"))
            else:
                cand = ctx.m2[self.cand_i]
                if (c.l < cand.l) if sell else (c.h > cand.h):
                    self.cand_i = idx
        if self.touching and ((k > kp) if sell else (k < kp)):
            cand = ctx.m2[self.cand_i]
            self.touching = False
            better = (self.zone is None or ((cand.l < self.zone[0]) if sell else (cand.h > self.zone[1])))
            if better:
                self.zone, self.zone_i, self.zone_t = (cand.l, cand.h), self.cand_i, cand.t
                self.lift_t = c.t
                events.append(("M2_STOCH_ZONE", f"{d} zone={self.zone} t={cand.t} lift={c.t}"))
        return events, None

    def _entry(self, idx: int, c: Candle):
        ctx, cfg = self.ctx, self.ctx.cfg
        atr = ctx.atr[idx]
        if atr is None:
            return None
        span = ctx.m2[self.zone_i: idx + 1]
        if self.sell:
            top = max(x.h for x in span)
            stop = max(top + cfg["stop_buffer_atr"] * atr, c.c + cfg["min_risk_atr"] * atr)
        else:
            top = min(x.l for x in span)
            stop = min(top - cfg["stop_buffer_atr"] * atr, c.c - cfg["min_risk_atr"] * atr)
        info = {"mfi_peak1": self.zone_t, "mfi_peak": self.lift_t, "signal": c.t,
                "stoch_zone_high": self.zone[1], "stoch_zone_low": self.zone[0], "top": top}
        return {"entry": c.c, "stop": stop, "info": info}
