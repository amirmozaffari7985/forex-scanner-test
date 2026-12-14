"""
layer_m2.py - layer 3 (2 minutes): "weak retracement after the second peak of the MFI(4)" (SELL; BUY is the mirror).

Peak: the MFI(mfi_period) of the 2-minute candles touches 0 (SELL) / 100 (BUY) for one or more candles and then
leaves it. The peak range = the most extreme candle of that stay (lowest low for SELL), with its shadows.
There is no volume in the data, so the MFI uses volume 1 (it reaches 0/100 only when every one of the last
mfi_period changes of the typical price went the same way, so volume would not change that anyway).

Rules (peaks are counted from the opening of the M15 break candle on):
  1. The first peak is the reference.
  2. Every new peak is compared with the previous one:
       - further in the trade direction (lower for SELL): the retracement was weak -> its range is ARMED;
       - not further (higher or equal): the retracement was strong -> the new peak becomes the reference
         and we wait for the next peak.
  3. While a range is armed: if the retracement reaches the range of the previous peak (its high for SELL;
     a wick is enough, reach_mode "close" asks for a close), the armed peak is dropped, it becomes the
     reference and we wait for the next peak.
  4. ENTRY: a 2-minute candle closes beyond the armed range (below its low for SELL). Entry = that close.
  5. STOP: behind the highest high (SELL) between the armed peak and the entry candle and behind the armed
     range, plus stop_buffer_atr x ATR; never closer than min_risk_atr x ATR from the entry
     (and the signal is skipped when the risk is more than max_risk_atr x ATR, 0 = no limit).
  6. FILTERS (from the backtest analysis): no signal when the entry is more than max_wait_min minutes after the
     M15 break, or when peak 2 is more than max_lower_atr x ATR beyond peak 1. Set them to 0 to switch off.
  7. CANCEL: made by the M15 layer (a close beyond the broken M15 zone); the engine then goes back to M15.

To change this layer: replace this file only. Keep the names CONFIG, config, WARMUP_SECONDS, prepare, Setup.
Older versions: layer_m2_50line.py, layer_m2_bollinger.py, layer_m2_pullback_atr.py.
"""
from __future__ import annotations

from typing import List

from core import Candle, merged_config

CONFIG = {
    "mfi_period": 4,
    "reach_mode": "wick",        # "wick" or "close": how the retracement "reaches" the previous peak range
    "atr_period": 14,
    "stop_buffer_atr": 0.3,      # extra room behind the stop reference, x ATR
    "min_risk_atr": 1.0,         # the stop is never closer than this to the entry, x ATR
    "max_risk_atr": 0.0,         # skip the signal when the risk is bigger than this x ATR (0 = off)
    "max_wait_min": 50.0,        # FILTER: skip the signal when the entry candle opens more than this many minutes
                                 # after the M15 break closed (late entries lose; 0 = off)
    "max_lower_atr": 2.0,        # FILTER: skip the signal when the armed peak is lower than the previous peak by
                                 # more than this x ATR (an already stretched move; 0 = off)
}

WARMUP_SECONDS = 90 * 60   # 1-minute history needed before the M15 break (MFI and ATR warm-up)
EPS = 1e-9


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2")
    if cfg["reach_mode"] not in ("wick", "close"):
        raise ValueError("M2: reach_mode must be 'wick' or 'close'")
    return cfg


def mfi_list(m2: List[Candle], period: int):
    tp = [(c.h + c.l + c.c) / 3.0 for c in m2]
    out = [None] * len(m2)
    for i in range(period, len(m2)):
        pos = neg = 0.0
        for j in range(i - period + 1, i + 1):
            if tp[j] > tp[j - 1]:
                pos += tp[j]
            elif tp[j] < tp[j - 1]:
                neg += tp[j]
        out[i] = 50.0 if pos + neg == 0 else 100.0 * pos / (pos + neg)
    return out


def atr_list(m2: List[Candle], period: int):
    tr = []
    for i, c in enumerate(m2):
        prev = m2[i - 1].c if i else c.o
        tr.append(max(c.h - c.l, abs(c.h - prev), abs(c.l - prev)))
    out = [None] * len(m2)
    for i in range(period - 1, len(m2)):
        out[i] = sum(tr[i - period + 1: i + 1]) / period
    return out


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
        self.next = None          # next candle index to read (the candles inside the M15 break are replayed once)
        self.run: List[int] = []  # candle indexes of the stay on 0/100 that is going on
        self.ref = None           # reference peak
        self.armed = None         # armed peak (weak retracement before it)
        self.prev = None          # the peak the armed one was compared with
        self.after = None         # first candle index after the armed peak
        self.reject = None        # why the last _signal() returned None (for the debug report only)
        self._rej_seen = set()    # (armed peak, reason) already reported, so a reason is reported once
        self.debug = []           # richer events for the wave debug only; the engine's normal log never sees them

    def take_debug(self):
        """The richer events (peak times, rejections) collected since the last call. Report only."""
        out, self.debug = self.debug, []
        return out

    @property
    def expires(self):
        """After this moment no signal can come any more (max_wait_min filter); None = no limit."""
        w = self.ctx.cfg.get("max_wait_min")
        return self.break_close + int(w * 60) + 240 if w else None

    @property
    def is_armed(self):
        return self.armed is not None

    # --- helpers (sell frame: "far" = the trade direction side) ---
    def _far(self, c):
        return c.l if self.direction == "SELL" else c.h

    def _better(self, a, b):      # a is further in the trade direction than b
        return a < b if self.direction == "SELL" else a > b

    def _peak(self, idx_list):
        m2 = self.ctx.m2
        pick = min(idx_list, key=lambda k: m2[k].l) if self.direction == "SELL" else max(idx_list, key=lambda k: m2[k].h)
        c = m2[pick]
        return {"idx": pick, "t": c.t, "lo": c.l, "hi": c.h, "far": self._far(c)}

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
            if sig is not None and i == idx:     # a signal found while catching up on older candles is stale
                signal = sig
        return events, signal

    def _step(self, i: int):
        ctx, m2, cfg = self.ctx, self.ctx.m2, self.ctx.cfg
        c = m2[i]
        sell = self.direction == "SELL"
        events = []
        live = c.t >= self.break_close      # entries only on candles after the M15 break closed
        m = ctx.mfi[i]
        at_ext = m is not None and ((m <= EPS) if sell else (m >= 100.0 - EPS))

        # 1) entry / drop checks for an armed peak (the stay on 0/100 of a new peak is handled below)
        if self.armed is not None and live and i > self.armed["idx"]:
            a = self.armed
            if self.prev is not None:
                edge = self.prev["hi"] if sell else self.prev["lo"]
                probe = (c.c if cfg["reach_mode"] == "close" else (c.h if sell else c.l))
                if (probe >= edge) if sell else (probe <= edge):
                    events.append(("M2_DROP", f"{self.direction} retracement reached the previous peak"))
                    self.debug.append(events[-1])
                    self.ref, self.armed, self.prev = a, None, None
            if self.armed is not None:
                broke = c.c < a["lo"] if sell else c.c > a["hi"]
                if broke:
                    sig = self._signal(i)
                    if sig is not None:
                        return events, sig
                    rj = self.reject                  # report only: the decision above is unchanged
                    if rj is not None and (a["idx"], rj[0]) not in self._rej_seen:
                        self._rej_seen.add((a["idx"], rj[0]))
                        self.debug.append(("M2_REJECT", f"{rj[0]} value={rj[1]} cap={rj[2]} at={c.t}"))
        # 2) peak tracking
        if at_ext:
            self.run.append(i)
            return events, None
        if not self.run:
            return events, None
        peak = self._peak(self.run)
        self.run = []
        events.append(("M2_PEAK", f"{self.direction} peak {peak['far']}"))
        self.debug.append(("M2_PEAK", f"{self.direction} peak {peak['far']} t={peak['t']}"))
        if self.ref is None:
            self.ref = peak
        elif self._better(peak["far"], self.ref["far"]):
            self.prev, self.armed = self.ref, peak
            self.ref = peak
            events.append(("M2_ARMED", f"{self.direction} weak retracement, range armed"))
            self.debug.append(("M2_ARMED", f"{self.direction} weak retracement, range armed "
                                           f"t={peak['t']} prev={self.prev['t']}"))
        else:
            self.debug.append(("M2_STRONG", f"{self.direction} strong retracement t={peak['t']}"))
            self.ref, self.armed, self.prev = peak, None, None
        return events, None

    def _signal(self, i: int):
        ctx, m2, cfg = self.ctx, self.ctx.m2, self.ctx.cfg
        c, a = m2[i], self.armed
        sell = self.direction == "SELL"
        self.reject = None
        atr = ctx.atr[i]
        if atr is None:
            self.reject = ("atr", None, None)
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
            self.reject = ("risk", round(risk / atr, 2), cfg["max_risk_atr"])
            return None
        feat = {"risk": risk / atr, "wait": (c.t - self.break_close) / 60.0,
                "ret": 0.0, "over": 0.0}
        if sell:
            feat["over"] = (a["lo"] - c.c) / atr
        else:
            feat["over"] = (c.c - a["hi"]) / atr
        feat["ret"] = (ref - a["far"]) / atr if sell else (a["far"] - ref) / atr
        if self.zone:
            feat["zone"] = (self.zone[1] - self.zone[0]) / atr
            feat["wave"] = (self.zone[0] - a["far"]) / atr if sell else (a["far"] - self.zone[1]) / atr
        if self.prev is not None:
            feat["gap"] = (a["t"] - self.prev["t"]) / 60.0
            feat["lower"] = (self.prev["far"] - a["far"]) / atr if sell else (a["far"] - self.prev["far"]) / atr
            feat["p1"] = (self.prev["t"] - self.break_open) / 60.0
        if cfg["max_wait_min"] and feat["wait"] > cfg["max_wait_min"]:
            self.reject = ("wait", round(feat["wait"], 1), cfg["max_wait_min"])
            return None
        if cfg["max_lower_atr"] and feat.get("lower", 0.0) > cfg["max_lower_atr"]:
            self.reject = ("lower", round(feat["lower"], 2), cfg["max_lower_atr"])
            return None
        info = {"feat": feat, "mfi_peak": a["t"], "mfi_peak_rng": (a["lo"], a["hi"]), "signal": c.t}
        if self.prev is not None:
            info["mfi_peak1"] = self.prev["t"]
            info["mfi_peak1_rng"] = (self.prev["lo"], self.prev["hi"])
        return {"entry": c.c, "stop": stop, "info": info}
