"""
layer_m2_tops.py - layer 3 (2 minutes), the MIRROR idea: count the TOPS OF THE RETRACEMENTS (SELL; BUY is the mirror).

Used only for comparison (tick "use_tops" in the Trades list workflow). The layer in use stays layer_m2.py.

Top: the MFI(mfi_period) of the 2-minute candles touches 100 (SELL) / 0 (BUY) for one or more candles and
then leaves it = the end of one retracement. The top range = the most extreme candle of that stay
(highest high for SELL), with its shadows. (Volume 1, like layer_m2.py.)

Rules (tops are counted from the opening of the M15 break candle on):
  1. The first top is the reference.
  2. Every new top is compared with the previous one:
       - LOWER (SELL) / HIGHER (BUY): the retracement got weaker -> its range is ARMED;
       - not lower: the retracement is strong -> the new top is the reference, we wait for the next top.
  3. While a range is armed: if price goes beyond the previous top (its high for SELL; a wick is enough,
     reach_mode "close" asks for a close) the armed top is dropped and we wait for the next top.
  4. ENTRY: a 2-minute candle closes beyond the armed range (below its low for SELL). Entry = that close.
  5. STOP: behind the highest high (SELL) of the armed top and the candles up to the entry, plus
     stop_buffer_atr x ATR; never closer than min_risk_atr x ATR to the entry.
  6. max_wait_min / max_lower_atr as in layer_m2.py (max_lower_atr is off here: not tested for tops).
  7. CANCEL: made by the M15 layer.

Keep the names CONFIG, config, WARMUP_SECONDS, prepare, Setup.
"""
from __future__ import annotations

from typing import List

from core import Candle, merged_config
from layer_m2 import WARMUP_SECONDS, EPS, atr_list, mfi_list  # noqa: F401  (same indicators)

CONFIG = {
    "mfi_period": 4,
    "reach_mode": "wick",
    "atr_period": 14,
    "stop_buffer_atr": 0.3,
    "min_risk_atr": 1.0,
    "max_risk_atr": 0.0,
    "max_wait_min": 50.0,
    "max_lower_atr": 0.0,
}


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2")
    if cfg["reach_mode"] not in ("wick", "close"):
        raise ValueError("M2: reach_mode must be 'wick' or 'close'")
    return cfg


class Context:
    def __init__(self, m2: List[Candle], cfg: dict):
        self.m2 = m2
        self.cfg = cfg
        self.mfi = mfi_list(m2, cfg["mfi_period"])
        self.atr = atr_list(m2, cfg["atr_period"])


def prepare(m2: List[Candle], override=None) -> Context:
    return Context(m2, config(override))


class Setup:
    def __init__(self, ctx: Context, direction: str, break_open: int, break_close: int, zone=None):
        self.ctx = ctx
        self.direction = direction
        self.break_open, self.break_close = break_open, break_close
        self.zone = zone
        self.next = None
        self.run: List[int] = []
        self.ref = None
        self.armed = None
        self.prev = None

    @property
    def expires(self):
        w = self.ctx.cfg.get("max_wait_min")
        return self.break_close + int(w * 60) + 240 if w else None

    @property
    def is_armed(self):
        return self.armed is not None

    # sell frame: a "top" is a high; "ext" = the extreme side of the top candle
    def _top(self, idx_list):
        m2 = self.ctx.m2
        sell = self.direction == "SELL"
        pick = max(idx_list, key=lambda k: m2[k].h) if sell else min(idx_list, key=lambda k: m2[k].l)
        c = m2[pick]
        return {"idx": pick, "t": c.t, "lo": c.l, "hi": c.h, "ext": c.h if sell else c.l}

    def _weaker(self, a, b):      # a is a weaker retracement end than b (lower top for SELL)
        return a < b if self.direction == "SELL" else a > b

    def on_candle(self, idx: int, time_: int):
        m2 = self.ctx.m2
        if self.next is None:
            j = idx
            while j - 1 >= 0 and m2[j - 1].t >= self.break_open:
                j -= 1
            self.next = j if m2[j].t >= self.break_open else idx
        events, signal = [], None
        while self.next <= idx:
            i = self.next
            self.next += 1
            ev, sig = self._step(i)
            events += ev
            if sig is not None and i == idx:
                signal = sig
        return events, signal

    def _step(self, i: int):
        ctx, m2, cfg = self.ctx, self.ctx.m2, self.ctx.cfg
        c = m2[i]
        sell = self.direction == "SELL"
        events = []
        live = c.t >= self.break_close
        m = ctx.mfi[i]
        at_ext = m is not None and ((m >= 100.0 - EPS) if sell else (m <= EPS))   # the retracement end

        if self.armed is not None and live and i > self.armed["idx"]:
            a = self.armed
            if self.prev is not None:
                edge = self.prev["hi"] if sell else self.prev["lo"]
                probe = c.c if cfg["reach_mode"] == "close" else (c.h if sell else c.l)
                if (probe >= edge) if sell else (probe <= edge):
                    events.append(("M2_DROP", f"{self.direction} price went beyond the previous top"))
                    self.ref, self.armed, self.prev = a, None, None
            if self.armed is not None:
                broke = c.c < a["lo"] if sell else c.c > a["hi"]
                if broke:
                    sig = self._signal(i)
                    if sig is not None:
                        return events, sig
        if at_ext:
            self.run.append(i)
            return events, None
        if not self.run:
            return events, None
        top = self._top(self.run)
        self.run = []
        events.append(("M2_PEAK", f"{self.direction} top {top['ext']}"))
        if self.ref is None:
            self.ref = top
        elif self._weaker(top["ext"], self.ref["ext"]):
            self.prev, self.armed = self.ref, top
            self.ref = top
            events.append(("M2_ARMED", f"{self.direction} weaker retracement, range armed"))
        else:
            self.ref, self.armed, self.prev = top, None, None
        return events, None

    def _signal(self, i: int):
        ctx, m2, cfg = self.ctx, self.ctx.m2, self.ctx.cfg
        c, a = m2[i], self.armed
        sell = self.direction == "SELL"
        atr = ctx.atr[i]
        if atr is None:
            return None
        seg = m2[a["idx"]: i + 1]
        ref = max(max(x.h for x in seg), a["hi"]) if sell else min(min(x.l for x in seg), a["lo"])
        stop = ref + cfg["stop_buffer_atr"] * atr if sell else ref - cfg["stop_buffer_atr"] * atr
        floor = cfg["min_risk_atr"] * atr
        if sell and stop - c.c < floor:
            stop = c.c + floor
        if not sell and c.c - stop < floor:
            stop = c.c - floor
        risk = abs(stop - c.c)
        if cfg["max_risk_atr"] and risk > cfg["max_risk_atr"] * atr:
            return None
        feat = {"risk": risk / atr, "wait": (c.t - self.break_close) / 60.0, "ret": 0.0,
                "over": ((a["lo"] - c.c) if sell else (c.c - a["hi"])) / atr}
        if self.zone:
            feat["zone"] = (self.zone[1] - self.zone[0]) / atr
        if self.prev is not None:
            feat["gap"] = (a["t"] - self.prev["t"]) / 60.0
            feat["lower"] = ((self.prev["ext"] - a["ext"]) if sell else (a["ext"] - self.prev["ext"])) / atr
            feat["p1"] = (self.prev["t"] - self.break_open) / 60.0
        if cfg["max_wait_min"] and feat["wait"] > cfg["max_wait_min"]:
            return None
        if cfg["max_lower_atr"] and feat.get("lower", 0.0) > cfg["max_lower_atr"]:
            return None
        info = {"feat": feat, "mfi_peak": a["t"], "mfi_peak_rng": (a["lo"], a["hi"]), "signal": c.t}
        if self.prev is not None:
            info["mfi_peak1"] = self.prev["t"]
            info["mfi_peak1_rng"] = (self.prev["lo"], self.prev["hi"])
        return {"entry": c.c, "stop": stop, "info": info}
