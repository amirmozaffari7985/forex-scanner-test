"""
layer_m2.py - LAYER 3 (2-minute): the entry and the stop loss.   <- the layer you will change most

THIS VERSION: "two failed retracement attempts below the 50% line" (SELL; BUY is the mirror)
  * When the M15 layer breaks, take the M15 tooth zone (its high and low) and its middle line:
        mid = (zone high + zone low) / 2        <- a wall: price must not retrace through it
  * The retracement is measured with RSI(rsi_period) on M2 Close, sensitive to the extreme levels:
        attempt 1: the RSI reaches rsi_level (default 90) or more and turns back down (inverted V);
        attempt 2: price tries again (another inverted V of the RSI, any height unless retry_min_level
                   is set) and fails again. The signal is the close of the candle that turns down.
    (BUY: RSI <= 100 - rsi_level, then turns up; two failed attempts up-side down.)
    `attempts` = how many failed attempts are needed (2 = as above, 1 = enter after the first).
  * The middle line is never crossed by a good setup. If a 2-minute candle's high reaches the line
    (a close if invalid_on_wick=False) the attempt count is reset to zero and we wait for a NEW
    retracement after price is back below the line. Whether price keeps going and cancels the whole
    setup is decided by the M15 layer (close beyond the other side of the broken zone); if price comes
    back, the process simply starts again.
  * Stop loss: just behind the middle line (SELL: at/above it, BUY: at/below it), plus an optional
    buffer = stop_buffer_frac x zone height.
  * After a signal the engine goes back to the M15 layer for the next tooth.

To change this layer: replace this file only. Keep the names `CONFIG`, `config`, `WARMUP_SECONDS`,
`prepare`, `Setup`. Setup(ctx, direction, break_open, break_close, zone) with zone = (low, high) of the
broken M15 tooth. Setup.on_candle(idx, time_) returns (events, signal): events = list of (event, text)
for the log, signal = None or {"entry", "stop", "info"} (info = candle open times shown in the alert).
(An event "M2_INVALID" would send the engine back to the M15 layer; this version does not use it.)
The previous Bollinger version is kept in layer_m2_bollinger.py.
"""
from __future__ import annotations

from typing import List

from core import Candle, merged_config
from indicators import rsi_mt5

CONFIG = {
    "rsi_period": 2,
    "rsi_level": 90.0,         # SELL: first RSI peak >= this; BUY: first RSI trough <= 100 - this
    "attempts": 2,             # failed attempts needed before the entry
    "retry_min_level": 0.0,    # SELL: later peaks must be >= this (0 = no requirement); BUY mirrored
    "stop_buffer_frac": 0.0,   # stop = middle line +/- this fraction of the M15 zone height
    "invalid_on_wick": True,   # True: a wick reaching the middle line resets; False: only a close
}

# 1-minute history needed before the M15 break so the RSI is warmed up
WARMUP_SECONDS = 90 * 60


def config(override=None) -> dict:
    return merged_config(CONFIG, override, "M2")


class Context:
    def __init__(self, m2: List[Candle], cfg: dict):
        self.m2 = m2
        self.cfg = cfg
        self.rsi = rsi_mt5([c.c for c in m2], cfg["rsi_period"])


def prepare(m2: List[Candle], override=None) -> Context:
    return Context(m2, config(override))


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        self.ctx = ctx
        self.direction = direction
        self.break_open, self.break_close = break_open, break_close
        lo, hi = zone
        self.mid = (lo + hi) / 2.0
        self.height = hi - lo
        self.first_idx = None     # first 2-minute candle after the M15 break
        self.floor_idx = None     # peaks must come after this candle (start / last time the line was reached)
        self.attempts = 0
        self.last_turn = None     # candle where the last attempt turned back
        self.peaks = []           # candle open times of the failed attempts
        self.crossed = False

    def on_candle(self, idx: int, time_: int):
        m2, cfg, rsi = self.ctx.m2, self.ctx.cfg, self.ctx.rsi
        c = m2[idx]
        d = self.direction
        events = []
        if c.t < self.break_close:
            return events, None
        if self.first_idx is None:
            self.first_idx = self.floor_idx = idx
        sell = d == "SELL"
        # 1) the middle line is a wall: reaching it throws the attempts away
        reached = ((c.h if cfg["invalid_on_wick"] else c.c) >= self.mid) if sell else \
                  ((c.l if cfg["invalid_on_wick"] else c.c) <= self.mid)
        if reached:
            if self.attempts or not self.crossed:
                events.append(("M2_LINE_REACHED", f"{d} mid={self.mid} attempts_lost={self.attempts}"))
            self.crossed = True
            self.attempts, self.last_turn, self.peaks = 0, None, []
            self.floor_idx = idx + 1
            return events, None
        self.crossed = False
        # 2) look for a turn of the RSI (the peak candle is idx - 1)
        if idx - 2 < 0 or idx - 1 < self.floor_idx:
            return events, None
        r0, r1, r2 = rsi[idx], rsi[idx - 1], rsi[idx - 2]
        if r0 is None or r1 is None or r2 is None:
            return events, None
        if sell:
            turn = r1 > r2 and r0 < r1
            level = r1
            ok_first = level >= cfg["rsi_level"]
            ok_retry = level >= cfg["retry_min_level"]
        else:
            turn = r1 < r2 and r0 > r1
            level = 100.0 - r1
            ok_first = level >= cfg["rsi_level"]
            ok_retry = level >= cfg["retry_min_level"]
        if not turn:
            return events, None
        if self.attempts == 0:
            if not ok_first:
                return events, None
        else:
            if idx - 1 <= self.last_turn or not ok_retry:   # must be a NEW attempt after the last turn
                return events, None
        self.attempts += 1
        self.last_turn = idx
        self.peaks.append(m2[idx - 1].t)
        events.append(("M2_ATTEMPT", f"{d} #{self.attempts} peak_rsi={r1:.1f}"))
        if self.attempts < cfg["attempts"]:
            return events, None
        stop = self.mid + cfg["stop_buffer_frac"] * self.height if sell else \
            self.mid - cfg["stop_buffer_frac"] * self.height
        info = {"peak": self.peaks[-1], "signal": c.t, "mid": self.mid}
        if len(self.peaks) > 1:
            info["peak1"] = self.peaks[0]
        return events, {"entry": c.c, "stop": stop, "info": info}
