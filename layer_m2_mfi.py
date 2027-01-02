"""
layer_m2_mfi.py - layer 3, scenario "the MFI(1) jump candle: easy to break, hard to enter".
It sits next to layer_m2_stoch.py, layer_m2_neartop.py and the others and does not touch them.
The engine picks one with M2_LAYER in engine.py. The M15 layer starts this layer at the M15 break (M15_RETRACE = False).

The tool is the same Money Flow Index with period 1 as on the 2-hour candles, now on the 2-MINUTE candles:
typical price ((High+Low+Close)/3) above the one of the candle before = 100, below = 0, equal = the old value stays.

SELL (after an M15 break to the downside; BUY is the exact mirror: the jump 100 -> 0, the LOW of the reference candle
is the line that must not be crossed, and the entry is a close ABOVE its high plus one candle size):
  REFERENCE  the MFI jumps from 0 to 100 and the candle closes: that candle (its High and Low, wicks included) is the
             reference. H = its high, L = its low, S = H - L (the size of the whole candle).
  CANCEL     a candle whose High goes above H by more than cancel_tol x S cancels the reference at once. The layer waits for the
             next jump 0 -> 100; that candle becomes the new reference (higher in the retracement).
  MOVE       while nothing is cancelled and no entry has come, every new jump 0 -> 100 moves the reference to the new candle
             (the price is "playing in the middle").
  ENTRY      a 2-minute candle CLOSES below  L - entry_size x S  (with entry_size 1 this is H - 2S: the price went down
             by twice the candle size from the top). The entry is that close.
  The M15 cancel (made by the M15 layer) kills everything. One trade per setup.

SHADOW TEST (confirm_on): at the entry close the trade is only PRETENDED (entry E0, stop S0 as usual). The next candles decide:
  * the price reaches the stop S0           -> the pretended trade is dead: NO trade, the reference is cancelled and the layer waits
                                               for the next MFI jump;
  * the price went against it by confirm_test x risk and a candle closes back at E0 or better -> the REAL entry, at that close,
                                               with the same stop S0;
  * the price did not go against it that far within confirm_wait candles -> the REAL entry at that candle's close, same stop;
  * confirm_max candles without a decision  -> no trade.

MY DEFAULTS (not given by the trader; change them in CONFIG or tell me):
  cancel_tol 0.1    "a little above the line" = 10 % of the reference candle size.
  entry on close    the entry needs a 2-minute candle that CLOSES beyond the level (a touch with the wick is not enough).
  Stop loss         behind the highest high since the reference candle plus stop_buffer_atr x ATR, never closer to the entry than
                    min_risk_atr x ATR. The same two numbers as the other layers.
  The "lowest floor instead of the candle size" for very noisy days is NOT written (a future filter, as you said).

Report times: 1st = open time of the FIRST reference candle of this setup, 2nd = open time of the LAST reference candle
(the same when it was never moved or cancelled), "signal" = open time of the entry candle.
Also in info: flip_ref_high, flip_ref_low, flip_moves (how many times the reference changed), top.

To go back: in engine.py set M2_LAYER to "layer_m2" (or any other layer).
Keep the names NEEDS_M1, M15_RETRACE, CONFIG, config, WARMUP_SECONDS, prepare, Setup.
"""
from __future__ import annotations

from typing import List, Optional

from core import Candle, merged_config
from indicators import typical
from layer_m2_channel import atr_list

NEEDS_M1 = False
M15_RETRACE = False         # the engine starts this layer at the M15 break

CONFIG = {
    "cancel_tol": 0.05,         # MY DEFAULT: the reference is cancelled when the price passes its far line by this x S
    "entry_size": 3.0,          # the entry line is this x S beyond the near line of the reference candle (1 = twice S from the top; 3 = four S from the top)
    "atr_period": 14,           # ATR on the 2-minute candles (only for the stop)
    "stop_buffer_atr": 0.6,     # MY DEFAULT: extra room behind the extreme, x ATR
    "min_risk_atr": 1.0,        # MY DEFAULT: the stop is never closer than this to the entry, x ATR
    # THE SHADOW TEST (the entry filter): when the entry line is closed through, the trade is only PRETENDED.
    "confirm_on": False,       # the shadow test: it helped at entry_size 1, it did NOT help at entry_size 3 (December test)
    "confirm_test": 0.7,        # MY DEFAULT: an adverse move of this part of the risk (0.7 = near the stop) counts as "the retracement started"
    "confirm_wait": 5,          # MY DEFAULT: if the price does not move against the pretended trade that far within this many 2-minute candles, it enters
    "confirm_max": 15,          # MY DEFAULT: the longest the test may last (2-minute candles); after that the trade is dropped
}

WARMUP_SECONDS = 60 * 60


def config(override=None) -> dict:
    return merged_config(CONFIG, override, "M2mfi")


def mfi1_states(m2: List[Candle]) -> List[Optional[int]]:
    out: List[Optional[int]] = [None] * len(m2)
    prev = None
    for i in range(1, len(m2)):
        a, b = typical(m2[i]), typical(m2[i - 1])
        if a - b > 1e-12:
            prev = 100
        elif b - a > 1e-12:
            prev = 0
        out[i] = prev
    return out


class Context:
    def __init__(self, m2: List[Candle], cfg: dict):
        self.m2, self.cfg = m2, cfg
        self.state = mfi1_states(m2)
        self.atr = atr_list(m2, int(cfg["atr_period"]))


def prepare(m2: List[Candle], override=None, m1: Optional[List[Candle]] = None) -> Context:
    return Context(m2, config(override))


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        self.ctx = ctx
        self.direction = direction
        self.start_open, self.start_close = break_open, break_close
        self.ref_i = None         # index of the reference candle
        self.first_t = None       # open time of the first reference candle of this setup
        self.moves = 0
        self.pend = None          # the pretended trade of the shadow test

    @property
    def sell(self):
        return self.direction == "SELL"

    @property
    def is_armed(self):
        return self.ref_i is not None

    def on_candle(self, idx: int, time_: int):
        ctx, sell, cfg = self.ctx, self.sell, self.ctx.cfg
        c = ctx.m2[idx]
        events = []
        if c.t < self.start_close or idx < 1:
            return events, None
        d = self.direction
        if self.pend is not None:
            out = self._shadow(idx, c, events)
            if out is not None:
                return events, out
            if self.pend is not None:          # the test goes on: nothing else changes meanwhile
                return events, None
        elif self.ref_i is not None:
            ref = ctx.m2[self.ref_i]
            size = ref.h - ref.l
            tol = float(cfg["cancel_tol"]) * size
            # 1) cancel: the retracement went on through the far line of the reference candle
            if (c.h > ref.h + tol) if sell else (c.l < ref.l - tol):
                events.append(("M2_MFI_CANCEL", f"{d} ref={ref.t} line={(ref.h if sell else ref.l)}"))
                self.ref_i = None
            # 2) entry: a close beyond the line (candle size x entry_size past the near line of the reference)
            elif ((c.c < ref.l - float(cfg["entry_size"]) * size) if sell else (c.c > ref.h + float(cfg["entry_size"]) * size)):
                sig = self._entry(idx, c)
                if sig is None or not cfg["confirm_on"]:
                    return events, sig
                self.pend = {"sig": sig, "idx": idx, "e0": c.c, "t0": c.t, "adv": 0.0, "k": 0}
                events.append(("M2_MFI_SHADOW", f"{d} entry0={c.c} stop={sig['stop']}"))
                return events, None
        # 3) a new jump of the MFI: this candle is the (new) reference
        s, sp = ctx.state[idx], ctx.state[idx - 1]
        if s is not None and sp is not None and ((s == 100 and sp == 0) if sell else (s == 0 and sp == 100)):
            if c.h - c.l > 0:
                if self.first_t is None:
                    self.first_t = c.t
                else:
                    self.moves += 1
                self.ref_i = idx
                events.append(("M2_MFI_REF", f"{d} ref={c.t} H={c.h} L={c.l}"))
        return events, None

    def _shadow(self, idx: int, c: Candle, events):
        """One candle of the shadow test. Returns the real entry or None (the test goes on, or the trade is dropped)."""
        cfg, p, sell = self.ctx.cfg, self.pend, self.sell
        stop, e0 = p["sig"]["stop"], p["e0"]
        risk = abs(stop - e0)
        p["k"] += 1
        if (c.h >= stop) if sell else (c.l <= stop):                   # the pretended trade hit its stop: no trade
            events.append(("M2_MFI_SHADOW_STOP", f"{self.direction} t={c.t}"))
            self.pend, self.ref_i = None, None
            return None
        p["adv"] = max(p["adv"], ((c.h - e0) if sell else (e0 - c.l)) / risk)
        back = (c.c <= e0) if sell else (c.c >= e0)
        real = (p["adv"] >= float(cfg["confirm_test"]) and back) or (p["adv"] < float(cfg["confirm_test"]) and p["k"] >= int(cfg["confirm_wait"]))
        if real:
            sig = dict(p["sig"])
            sig["entry"] = c.c
            sig["info"] = dict(sig["info"], signal=c.t, shadow_entry=e0, shadow_t=p["t0"], shadow_adv=round(p["adv"], 3), shadow_candles=p["k"])
            self.pend = None
            return sig
        if p["k"] >= int(cfg["confirm_max"]):
            events.append(("M2_MFI_SHADOW_DROP", f"{self.direction} t={c.t}"))
            self.pend, self.ref_i = None, None
        return None

    def _entry(self, idx: int, c: Candle):
        ctx, cfg = self.ctx, self.ctx.cfg
        atr = ctx.atr[idx]
        if atr is None:
            return None
        ref = ctx.m2[self.ref_i]
        span = ctx.m2[self.ref_i: idx + 1]
        if self.sell:
            top = max(x.h for x in span)
            stop = max(top + cfg["stop_buffer_atr"] * atr, c.c + cfg["min_risk_atr"] * atr)
        else:
            top = min(x.l for x in span)
            stop = min(top - cfg["stop_buffer_atr"] * atr, c.c - cfg["min_risk_atr"] * atr)
        info = {"mfi_peak1": self.first_t, "mfi_peak": ref.t, "signal": c.t,
                "flip_ref_high": ref.h, "flip_ref_low": ref.l, "flip_moves": self.moves, "top": top}
        return {"entry": c.c, "stop": stop, "info": info}
