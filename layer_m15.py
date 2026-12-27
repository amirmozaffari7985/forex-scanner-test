"""
layer_m15.py - LAYER 2 (15-minute): the tooth, the locked zone, the break.

Rule (BUY; SELL is the mirror): RSI(2) on Close. A "tooth" is the first candle after a correction
that turns RSI back in the main direction (a V). Its high/low is the locked zone. A newer tooth
moves the zone while no M15 candle has closed beyond the old zone, but only when it is HIGHER
(SELL; lower for BUY): a lower newer tooth is ignored and the higher tooth stays (prefer_higher_tooth).
THE HIGHEST TOOTH IS NEVER FORGOTTEN: it is remembered (`best`) for the whole life of this setup, which is the whole
H2 wave. After a signal, a cancel or a finished 2-minute layer the zone is cleared, but a new tooth is accepted only
if it is higher than the best one (SELL; lower for BUY). A new setup (new H2 wave) starts with no memory. When an M15 candle CLOSES beyond
the zone (above it for BUY, below it for SELL) the layer is "broken" and the 2-minute layer starts.
After the break, `cancel_closes` consecutive closes beyond the other side of the broken zone cancel the
setup (M15_CANCEL); one small touch or a single close that comes back does not.
OPTION retrace_tooth (off by default; the engine switches it on for a layer 3 that asks for it, M15_RETRACE = True):
after the break the 2-minute layer does NOT start at once. The M15 layer waits for the first tooth of the retracement
(the same V rule, on a candle that opens after the break candle closed). When that candle closes the event
"M15_RETRACE" is sent, and only then the 2-minute layer starts (the tooth candle is the "direction" of the 2-minute layer,
like an H2 candle is for this layer). The cancel rule stays active the whole time.
A CANCEL DOES NOT KILL THE DIRECTION: the cancelled tooth is still the best one, so it becomes the watched zone again
(price may come back through it and break it a second time); a better tooth that forms later replaces it as usual.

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
    "cancel_closes": 1,   # consecutive M15 closes beyond the far side of the zone that cancel the setup
    "prefer_higher_tooth": True,   # a newer tooth that forms lower (SELL) / higher (BUY) than the best one of this
                                   # setup does NOT replace it (also after a signal or a cancel); only a tooth
                                   # beyond it on the far side does. False = every newer tooth replaces the zone
    "retrace_tooth": False,        # True = after the break wait for the first retracement tooth (see above)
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
        self.best_t = None        # open time of that tooth candle
        self.best = None          # the highest tooth zone (SELL; lowest for BUY) of this setup, never cleared by reset
        self.reset(reset_time)

    def reset(self, time_: int):
        self.reset_time = time_
        self.broken = False
        self.zone = self.bz = None
        self.zone_t = self.tooth_t = None
        self.break_open = self.break_close = 0
        self.beyond = 0
        self.retraced = False
        self.retrace_open = self.retrace_close = 0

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
                new = (c.l, c.h)
                ref = self.best
                if ref is not None and self.ctx.cfg["prefer_higher_tooth"] and (
                        (d == "SELL" and new[1] <= ref[1]) or (d == "BUY" and new[0] >= ref[0])):
                    return [("TOOTH_IGNORED", f"{d} lower tooth zone={new}, keeping {ref}")]
                self.zone = new
                self.best = new
                self.best_t = self.zone_t = c.t
                return [("TOOTH", f"{d} zone={self.zone}")]
            return []
        out = (d == "BUY" and c.c < self.bz[0]) or (d == "SELL" and c.c > self.bz[1])
        self.beyond = self.beyond + 1 if out else 0
        if self.beyond >= self.ctx.cfg["cancel_closes"]:
            self.reset(time_)
            # the cancel does not kill the direction: the cancelled tooth is still the best one and is watched again
            # (price may come back through it); a better tooth that forms later replaces it as usual
            self.zone, self.zone_t = self.best, self.best_t
            return [("M15_CANCEL", d)]
        if (self.ctx.cfg["retrace_tooth"] and not self.retraced and c.t >= self.break_close
                and is_tooth(self.ctx.rsi, idx, d)):
            self.retraced = True
            self.retrace_open, self.retrace_close = c.t, time_
            return [("M15_RETRACE", f"{d} tooth candle={c.t}")]
        return []
