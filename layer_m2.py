"""
layer_m2.py - LAYER 3 (2-minute): the entry and the stop loss.   <- the layer you will change most

Rule (SELL; BUY is the mirror): Bollinger Bands on M2 Close (period/deviation in CONFIG).
  1. After the M15 break, wait until a candle's high reaches the upper band (touch).
  2. Then a candle that closes below the lower band is the "cross" candle. Keep its high/low.
  3. Signal when a later candle closes below the cross candle's low (and passes the optional momentum
     filter). A close above the cross candle's high drops that candle and we wait for the next cross.
  There is no cancel inside this layer; only the M15 layer cancels (close beyond the broken zone).
Stop loss: the nearest confirmed 2-minute fractal behind the entry (fallback: extreme since the touch).

To change this layer: replace this file only. Keep the names `CONFIG`, `config`, `WARMUP_SECONDS`,
`prepare`, `Setup`. Setup.on_candle(idx, time_) returns (events, signal) where events is a list of
(event, text) for the log and signal is None or {"entry", "stop", "info"} (info = candle open times
shown in the alert).
"""
from __future__ import annotations

from typing import List, Optional

from core import Candle, merged_config
from indicators import bollinger

CONFIG = {
    "bb_period": 20,
    "bb_dev": 1.0,
    "body_mult": 0.0,       # momentum filter: entry candle body >= body_mult x average body (0 = off)
    "close_frac": 0.0,      # momentum filter: entry candle closes in the last close_frac of its range (0 = off)
    "fractal_lookback": 80,
}

# 1-minute history needed before the M15 break so the bands are warmed up
WARMUP_SECONDS = 90 * 60


def config(override=None) -> dict:
    return merged_config(CONFIG, override, "M2")


class Context:
    def __init__(self, m2: List[Candle], cfg: dict):
        self.m2 = m2
        self.cfg = cfg
        _, self.up, self.lo = bollinger([c.c for c in m2], cfg["bb_period"], cfg["bb_dev"])


def prepare(m2: List[Candle], override=None) -> Context:
    return Context(m2, config(override))


def fractal_stop(m2: List[Candle], idx: int, direction: str, entry: float, lookback: int = 80) -> Optional[float]:
    """Stop level from the nearest confirmed 2-minute fractal at or before candle idx.
    BUY: low of a candle whose low is lower than the 2 candles on each side (below entry).
    SELL: high of a candle whose high is higher than the 2 candles on each side (above entry).
    A fractal needs 2 later candles, so the newest one that can be used is idx - 2."""
    for j in range(idx - 2, max(1, idx - lookback), -1):
        if j - 2 < 0:
            break
        w = m2[j - 2 : j + 3]
        if direction == "BUY":
            v = m2[j].l
            if v < entry and all(v < x.l for k, x in enumerate(w) if k != 2):
                return v
        else:
            v = m2[j].h
            if v > entry and all(v > x.h for k, x in enumerate(w) if k != 2):
                return v
    return None


def momentum_ok(m2: List[Candle], idx: int, direction: str,
                body_mult: float = 0.0, close_frac: float = 0.0, look: int = 20) -> bool:
    """Optional 'breakout with momentum' test on the entry candle m2[idx]. Both 0 = off."""
    c = m2[idx]
    if body_mult > 0:
        prev = m2[max(0, idx - look):idx]
        if not prev:
            return False
        avg = sum(abs(p.c - p.o) for p in prev) / len(prev)
        if abs(c.c - c.o) < body_mult * avg:
            return False
    if close_frac > 0:
        rng = c.h - c.l
        if rng <= 0:
            return False
        off = (c.c - c.l) if direction == "SELL" else (c.h - c.c)
        if off > close_frac * rng:
            return False
    return True


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int):
        self.ctx = ctx
        self.direction = direction
        self.break_open, self.break_close = break_open, break_close
        self.sub = "wait"            # wait -> armed (touched) -> cand (cross candle found)
        self.touch_i = self.cand_i = None
        self.cand = None

    def on_candle(self, idx: int, time_: int):
        m2, cfg = self.ctx.m2, self.ctx.cfg
        c = m2[idx]
        d = self.direction
        events = []
        up, lo = self.ctx.up[idx], self.ctx.lo[idx]
        if c.t < self.break_close or up is None:
            return events, None
        far, near = (up, lo) if d == "SELL" else (lo, up)
        touch = c.h >= far if d == "SELL" else c.l <= far
        cross = c.c < near if d == "SELL" else c.c > near
        if self.sub == "wait" and touch:
            self.sub, self.touch_i = "armed", idx
            events.append(("TOUCH", d))
        if self.sub == "armed" and cross:
            self.sub, self.cand, self.cand_i = "cand", (c.l, c.h), idx
            events.append(("CROSS", f"{d} range={self.cand}"))
            return events, None
        if self.sub == "cand" and idx != self.cand_i:
            lo_, hi_ = self.cand
            fired = c.c < lo_ if d == "SELL" else c.c > hi_
            dropped = c.c > hi_ if d == "SELL" else c.c < lo_
            if fired and momentum_ok(m2, idx, d, cfg["body_mult"], cfg["close_frac"]):
                return events, self._signal(idx)
            if dropped:
                self.sub, self.cand, self.cand_i = "armed", None, None
                events.append(("CROSS_DROPPED", d))
        return events, None

    def _signal(self, idx: int) -> dict:
        m2 = self.ctx.m2
        c = m2[idx]
        d = self.direction
        stop = fractal_stop(m2, idx, d, c.c, self.ctx.cfg["fractal_lookback"])
        if stop is None:
            seg = m2[self.touch_i : idx + 1]
            stop = max(x.h for x in seg) if d == "SELL" else min(x.l for x in seg)
        info = {
            "touch": m2[self.touch_i].t,
            "cross": m2[self.cand_i].t if self.cand_i is not None else c.t,
            "signal": c.t,
        }
        return {"entry": c.c, "stop": stop, "info": info}
