"""
layer_m2.py - LAYER 3 (2-minute): the entry and the stop loss.   <- the layer you will change most

THIS VERSION: "failed retracement attempts, the 50% line is only a reference" (SELL; BUY is the mirror)
  * When the M15 layer breaks, take the M15 tooth zone: top line = its high, bottom = its low,
    middle line mid = (high + low) / 2.
  * Price retraces up. Reaching or crossing the middle line is FINE (we have not entered yet).
    What it must not do is go well beyond the TOP line: a 2-minute candle that closes beyond the top
    line (plus a small tolerance, cancel_tolerance_frac x zone height) cancels the whole setup and
    the engine goes back to the M15 layer to wait for the next tooth (event "M2_INVALID"). A wick
    through the top line is allowed (cancel_mode "close"); "wick" makes wicks count, "none" leaves
    the cancel to the M15 layer alone (a close of an M15 candle beyond the zone).
  * Entry: RSI(rsi_period) on M2 Close. An "attempt" is an inverted V of the RSI (it rises, turns down).
    attempt 1 counts only if its peak is >= rsi_level (default 0 = no requirement; BUY: <= 100 - level);
    attempt 2 and later are any new inverted V (>= retry_min_level if set). When the number of attempts
    reaches `attempts` (default 2) the close of the candle that turned down is the signal.
    entry_below_mid=True additionally requires that candle to close back below the middle line.
  * Stop loss (stop_mode), always plus stop_buffer_frac x zone height (room for a wick that is thrown
    toward the line):
      "mid_or_peak" (default): behind the middle line, and also behind the highest high of the
              retracement (from the first attempt's peak up to the entry candle) if that went higher,
              so a wick through the middle line is inside the stop;
      "mid" : behind the middle line only (skipped when the entry is not below the line);
      "peak": behind the highest high of the retracement only.
  * After a signal the engine goes back to the M15 layer for the next tooth.

To change this layer: replace this file only. Keep the names `CONFIG`, `config`, `WARMUP_SECONDS`,
`prepare`, `Setup`. Setup(ctx, direction, break_open, break_close, zone) with zone = (low, high) of the
broken M15 tooth. Setup.on_candle(idx, time_) returns (events, signal): events = list of (event, text)
for the log ("M2_INVALID" sends the engine back to the M15 layer), signal = None or
{"entry", "stop", "info"} (info = candle open times shown in the alert).
Older versions: layer_m2_bollinger.py (Bollinger entry).
"""
from __future__ import annotations

from typing import List

from core import Candle, merged_config
from indicators import rsi_mt5

CONFIG = {
    "rsi_period": 2,
    "rsi_level": 0.0,             # attempt 1: SELL RSI peak >= this; BUY trough <= 100 - this (0 = off)
    "attempts": 2,                # failed attempts needed before the entry
    "retry_min_level": 0.0,       # later attempts: same idea (0 = off)
    "stop_mode": "mid_or_peak",   # "mid_or_peak", "mid" or "peak" (see above)
    "stop_buffer_frac": 0.05,     # stop = reference +/- this fraction of the M15 zone height
    "cancel_mode": "close",       # "close", "wick" or "none" (see above)
    "cancel_tolerance_frac": 0.1, # how far beyond the top line is still tolerated (x zone height)
    "entry_below_mid": False,     # True: the entry candle must close back below the middle line
}

# 1-minute history needed before the M15 break so the RSI is warmed up
WARMUP_SECONDS = 90 * 60


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2")
    if cfg["stop_mode"] not in ("mid_or_peak", "mid", "peak") or cfg["cancel_mode"] not in ("close", "wick", "none"):
        raise ValueError("M2: stop_mode must be 'mid_or_peak', 'mid' or 'peak'; cancel_mode must be 'close', 'wick' or 'none'")
    return cfg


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
        self.lo, self.hi = zone
        self.mid = (self.lo + self.hi) / 2.0
        self.height = self.hi - self.lo
        self.first_idx = None     # first 2-minute candle after the M15 break
        self.attempts = 0
        self.last_turn = None     # candle where the last attempt turned back
        self.peak_idx = []        # candle indexes of the attempts' peaks

    def on_candle(self, idx: int, time_: int):
        m2, cfg, rsi = self.ctx.m2, self.ctx.cfg, self.ctx.rsi
        c = m2[idx]
        d = self.direction
        events = []
        if c.t < self.break_close:
            return events, None
        if self.first_idx is None:
            self.first_idx = idx
        sell = d == "SELL"
        # 1) the TOP line must not be passed by much (the middle line may be crossed)
        if cfg["cancel_mode"] != "none":
            tol = cfg["cancel_tolerance_frac"] * self.height
            if sell:
                beyond = (c.c if cfg["cancel_mode"] == "close" else c.h) > self.hi + tol
            else:
                beyond = (c.c if cfg["cancel_mode"] == "close" else c.l) < self.lo - tol
            if beyond:
                return [("M2_INVALID", f"{d} beyond the top line")], None
        # 2) look for a turn of the RSI (the peak candle is idx - 1)
        if idx - 2 < 0 or idx - 1 < self.first_idx:
            return events, None
        r0, r1, r2 = rsi[idx], rsi[idx - 1], rsi[idx - 2]
        if r0 is None or r1 is None or r2 is None:
            return events, None
        if sell:
            turn, level = (r1 > r2 and r0 < r1), r1
        else:
            turn, level = (r1 < r2 and r0 > r1), 100.0 - r1
        if not turn:
            return events, None
        if self.attempts == 0:
            if level < cfg["rsi_level"]:
                return events, None
        elif idx - 1 <= self.last_turn or level < cfg["retry_min_level"]:
            return events, None      # must be a NEW attempt after the last turn
        self.attempts += 1
        self.last_turn = idx
        self.peak_idx.append(idx - 1)
        events.append(("M2_ATTEMPT", f"{d} #{self.attempts} rsi_peak={r1:.1f}"))
        if self.attempts < cfg["attempts"]:
            return events, None
        if cfg["entry_below_mid"] and ((sell and c.c >= self.mid) or (not sell and c.c <= self.mid)):
            return events, None
        buf = cfg["stop_buffer_frac"] * self.height
        seg = m2[self.peak_idx[0]: idx + 1]
        ref_peak = max(x.h for x in seg) if sell else min(x.l for x in seg)
        if cfg["stop_mode"] == "peak":
            ref = ref_peak
        elif cfg["stop_mode"] == "mid":
            ref = self.mid
        else:
            ref = max(self.mid, ref_peak) if sell else min(self.mid, ref_peak)
        stop = (ref + buf) if sell else (ref - buf)
        if (sell and stop <= c.c) or (not sell and stop >= c.c):
            return events, None      # the stop would not be behind the entry
        info = {"peak": m2[self.peak_idx[-1]].t, "signal": c.t, "mid": self.mid}
        if len(self.peak_idx) > 1:
            info["peak1"] = m2[self.peak_idx[0]].t
        return events, {"entry": c.c, "stop": stop, "info": info}
