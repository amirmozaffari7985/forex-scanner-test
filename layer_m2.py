"""
layer_m2.py - LAYER 3 (2-minute): the entry and the stop loss.   <- the layer you will change most

THIS VERSION: "pullback into a real impulse, rejection, volatility-sized stop"  (SELL; BUY is the mirror)
Everything is measured in units of the instrument's own volatility (ATR of the 2-minute candles), so the
same numbers work on EURUSD, USDCHF, USDCAD, EURJPY and gold.

  1. IMPULSE. After the M15 break, keep the lowest low `ext`. The leg is  top - ext  where top is the high of
     the M15 tooth zone. The leg must be at least min_leg_atr x ATR: the break must have real movement behind
     it; a tiny leg is not worth trading.
  2. PULLBACK. From `ext` price retraces up; pb_high is its highest high since `ext`. The retracement
     depth  (pb_high - ext)  must be between pb_min_frac and pb_max_frac of the leg. Too shallow = no
     correction to enter on; too deep (>= pb_max_frac, or a close beyond the zone top) = the move failed:
     the whole setup is cancelled and the engine goes back to the M15 layer (event "M2_INVALID").
     A new lower low restarts the pullback measurement. A setup older than max_age_candles is stale and cancelled.
  3. EXHAUSTION. The RSI(rsi_period) of the 2-minute candles reached rsi_hot or more somewhere in the last
     rsi_lookback candles (the pullback was stretched). BUY: <= 100 - rsi_hot.
  4. REJECTION = ENTRY. The candle closes bearish AND below the lowest low of the previous trigger_bars
     candles: buyers failed and sellers took over. The entry is its close.
  5. STOP. Above pb_high + stop_atr_buf x ATR (room for a wick), but never closer than min_risk_atr x ATR
     (a stop inside normal noise is just a gift). If the risk would be larger than max_risk_atr x ATR the
     setup is skipped (too late / too stretched); it is kept alive and may trigger later.

These numbers are a starting hypothesis built from market structure, NOT tuned on data.
To change this layer: replace this file only. Keep the names `CONFIG`, `config`, `WARMUP_SECONDS`,
`prepare`, `Setup`. Setup(ctx, direction, break_open, break_close, zone) with zone = (low, high) of the
broken M15 tooth. Setup.on_candle(idx, time_) returns (events, signal): events = list of (event, text)
for the log ("M2_INVALID" sends the engine back to the M15 layer), signal = None or
{"entry", "stop", "info"} (info = candle open times shown in the alert).
Older versions: layer_m2_50line.py (two failed RSI attempts), layer_m2_bollinger.py.
"""
from __future__ import annotations

from typing import List, Optional

from core import Candle, merged_config
from indicators import rsi_mt5

CONFIG = {
    "atr_period": 14,
    "min_leg_atr": 3.0,        # impulse leg (zone top -> lowest low) must be >= this x ATR
    "pb_min_frac": 0.25,       # pullback depth, fraction of the leg: at least
    "pb_max_frac": 0.75,       # ... and below this (otherwise the setup is cancelled)
    "rsi_period": 2,
    "rsi_hot": 80.0,           # pullback stretched: RSI >= this (BUY: <= 100 - this); 0 = off
    "rsi_lookback": 6,         # ... within the last this many candles
    "trigger_bars": 2,         # entry candle must close beyond the extreme of this many previous candles
    "stop_atr_buf": 0.3,       # stop = pullback extreme + this x ATR
    "min_risk_atr": 1.0,       # stop never closer than this x ATR
    "max_risk_atr": 3.5,       # skip when the risk would be larger than this x ATR
    "max_age_candles": 90,     # a setup older than this many 2-minute candles is cancelled
    "cancel_tolerance_frac": 0.1,  # a close beyond the zone top by more than this x zone height cancels
}

# 1-minute history needed before the M15 break so ATR and RSI are warmed up
WARMUP_SECONDS = 90 * 60


def config(override=None) -> dict:
    return merged_config(CONFIG, override, "M2")


def atr_series(m2: List[Candle], period: int) -> List[Optional[float]]:
    """Wilder ATR of the candles (None until `period` candles exist)."""
    out: List[Optional[float]] = [None] * len(m2)
    tr = []
    for i, c in enumerate(m2):
        pc = m2[i - 1].c if i else c.o
        tr.append(max(c.h - c.l, abs(c.h - pc), abs(c.l - pc)))
    if len(m2) < period:
        return out
    a = sum(tr[:period]) / period
    out[period - 1] = a
    for i in range(period, len(m2)):
        a = (a * (period - 1) + tr[i]) / period
        out[i] = a
    return out


class Context:
    def __init__(self, m2: List[Candle], cfg: dict):
        self.m2 = m2
        self.cfg = cfg
        self.rsi = rsi_mt5([c.c for c in m2], cfg["rsi_period"])
        self.atr = atr_series(m2, cfg["atr_period"])


def prepare(m2: List[Candle], override=None) -> Context:
    return Context(m2, config(override))


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        self.ctx = ctx
        self.direction = direction
        self.break_open, self.break_close = break_open, break_close
        self.lo, self.hi = zone
        self.height = self.hi - self.lo
        self.first_idx = None
        self.ext = None        # SELL: lowest low since the break; BUY: highest high
        self.ext_idx = None
        self.pb = None         # SELL: highest high since ext; BUY: lowest low

    def on_candle(self, idx: int, time_: int):
        m2, cfg, ctx = self.ctx.m2, self.ctx.cfg, self.ctx
        c = m2[idx]
        d = self.direction
        sell = d == "SELL"
        if c.t < self.break_close:
            return [], None
        if self.first_idx is None:
            self.first_idx = idx
        # --- cancels: stale, or a close well beyond the zone top
        if idx - self.first_idx > cfg["max_age_candles"]:
            return [("M2_INVALID", f"{d} stale")], None
        tol = cfg["cancel_tolerance_frac"] * self.height
        if (sell and c.c > self.hi + tol) or (not sell and c.c < self.lo - tol):
            return [("M2_INVALID", f"{d} beyond the zone top")], None
        # --- track the impulse extreme and the pullback extreme
        if self.ext is None or (sell and c.l < self.ext) or (not sell and c.h > self.ext):
            self.ext, self.ext_idx = (c.l if sell else c.h), idx
            self.pb = None
            return [], None
        self.pb = (c.h if self.pb is None else max(self.pb, c.h)) if sell else \
                  (c.l if self.pb is None else min(self.pb, c.l))
        atr = ctx.atr[idx]
        if atr is None or atr <= 0:
            return [], None
        top = self.hi if sell else self.lo
        leg = (top - self.ext) if sell else (self.ext - top)
        if leg < cfg["min_leg_atr"] * atr:
            return [], None
        depth = (self.pb - self.ext) if sell else (self.ext - self.pb)
        if depth >= cfg["pb_max_frac"] * leg:
            return [("M2_INVALID", f"{d} pullback too deep")], None
        if depth < cfg["pb_min_frac"] * leg:
            return [], None
        # --- exhaustion of the pullback
        if cfg["rsi_hot"] > 0:
            window = ctx.rsi[max(0, idx - cfg["rsi_lookback"]): idx]
            vals = [r for r in window if r is not None]
            if not vals:
                return [], None
            if sell and max(vals) < cfg["rsi_hot"]:
                return [], None
            if not sell and min(vals) > 100.0 - cfg["rsi_hot"]:
                return [], None
        # --- rejection candle
        prev = m2[max(self.ext_idx + 1, idx - cfg["trigger_bars"]): idx]
        if not prev:
            return [], None
        if sell:
            ok = c.c < c.o and c.c < min(x.l for x in prev)
        else:
            ok = c.c > c.o and c.c > max(x.h for x in prev)
        if not ok:
            return [], None
        # --- stop sized by volatility
        buf = cfg["stop_atr_buf"] * atr
        stop = (self.pb + buf) if sell else (self.pb - buf)
        risk = (stop - c.c) if sell else (c.c - stop)
        floor = cfg["min_risk_atr"] * atr
        if risk < floor:
            stop = (c.c + floor) if sell else (c.c - floor)
            risk = floor
        if risk > cfg["max_risk_atr"] * atr:
            return [], None
        info = {"signal": c.t, "peak": m2[idx - 1].t, "ext": m2[self.ext_idx].t}
        return [], {"entry": c.c, "stop": stop, "info": info}
