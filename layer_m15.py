"""
layer_m15.py - LAYER 2 (15-minute): the tooth, the locked zone, the break.

Rule (BUY; SELL is the mirror): RSI(2) on Close. A "tooth" is the first candle after a correction
that turns RSI back in the main direction (a V). Its high/low is the locked zone. A newer tooth
moves the zone while no M15 candle has closed beyond the old zone. When an M15 candle CLOSES beyond
the zone (above it for BUY, below it for SELL) the layer is "broken" and the 2-minute layer starts.
After the break, a close beyond the other side of the broken zone cancels the setup (M15_CANCEL).

To change this layer: replace this file only. Keep the names `CONFIG`, `config`, `prepare`, `Setup`.
Setup.on_candle(idx, time_) returns a list of (event, text); events the engine understands:
"M15_BREAK" (start the 2-minute layer) and "M15_CANCEL" (stop it). Setup also exposes
tooth_t, break_open, break_close (used in the signal info).
"""
from __future__ import annotations

from typing import List, Optional

from core import Candle, merged_config
from indicators import rsi_mt5

CONFIG = {
    "rsi_period": 2,
}


def config(override=None) -> dict:
    return merged_config(CONFIG, override, "M15")


class Context:
    def __init__(self, m15: List[Candle], cfg: dict):
        self.m15 = m15
        self.cfg = cfg
        self.rsi = rsi_mt5([c.c for c in m15], cfg["rsi_period"])


def prepare(m15: List[Candle], override=None) -> Context:
    return Context(m15, config(override))


def is_tooth(rsi: List[Optional[float]], j: int, direction: str) -> bool:
    if j < 2 or rsi[j] is None or rsi[j - 1] is None or rsi[j - 2] is None:
        return False
    if direction == "SELL":  # main move is up; correction down then RSI turns up (V)
        return rsi[j] > rsi[j - 1] and rsi[j - 1] < rsi[j - 2]
    return rsi[j] < rsi[j - 1] and rsi[j - 1] > rsi[j - 2]  # BUY: inverted V


class Setup:
    def __init__(self, ctx: Context, direction: str, reset_time: int):
        self.ctx = ctx
        self.direction = direction
        self.reset(reset_time)

    def reset(self, time_: int):
        self.reset_time = time_
        self.broken = False
        self.zone = self.bz = None
        self.zone_t = self.tooth_t = None
        self.break_open = self.break_close = 0

    def on_candle(self, idx: int, time_: int):
        c = self.ctx.m15[idx]
        d = self.direction
        if c.t < self.reset_time:
            return []
        if not self.broken:
            broke = self.zone is not None and (
                (d == "BUY" and c.c > self.zone[1]) or (d == "SELL" and c.c < self.zone[0])
            )
            if broke:
                self.broken = True
                self.bz, self.zone = self.zone, None
                self.tooth_t, self.zone_t = self.zone_t, None
                self.break_open, self.break_close = c.t, time_
                return [("M15_BREAK", f"{d} zone={self.bz}")]
            if is_tooth(self.ctx.rsi, idx, d):
                self.zone = (c.l, c.h)
                self.zone_t = c.t
                return [("TOOTH", f"{d} zone={self.zone}")]
            return []
        cancel = (d == "BUY" and c.c < self.bz[0]) or (d == "SELL" and c.c > self.bz[1])
        if cancel:
            self.reset(time_)
            return [("M15_CANCEL", d)]
        return []
