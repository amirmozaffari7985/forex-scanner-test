"""
layer_m2.py - layer 3 (2 minutes): "three retracements, the first one is the BLUE range, the next two must hold below it"
(SELL; BUY is the mirror).

MFI(2) on the 2-minute candles (no volume in the data: volume 1). A RETRACEMENT is counted at its top: the MFI
touches 100 (SELL) / 0 (BUY) for one or more candles and then leaves it. Its range = the most extreme candle of
that stay (highest high for SELL) with its shadow. Its VALLEY = the lowest low (SELL) between the end of the
previous top and the start of this one, i.e. the base the retracement rose from.

Rules (retracements are counted from the opening of the M15 break candle on):
  1. The first retracement after the M15 break gives the BLUE range: its top (the high of its most extreme candle).
  2. Price must never go above the blue range (a wick is enough, reach_mode "close" asks for a close).
  3. The next `holds_needed` (2) retracements must stay below the blue range: red and green.
     A new retracement counts only after the MFI went back to the other end (0 for SELL) since the previous
     top. If it did not, the new top is the same retracement going on: it is merged into the previous one.
  4. ARMED: after the 2nd of them (green) the entry level is the lowest of the valley lows of the last two
     retracements (red, green): if the green one is weaker and its floor is higher, the floor of the red one
     is the level (BUY: the highest of the valley highs). A further retracement shifts the pair by one.
  5. STRONG: if price goes above the blue range at any time, the blue range moves to the strong retracement
     (the first retracement that completes from then on, with the highest high seen since) and the count of
     the red and green retracements starts again from zero.
  6. ENTRY: a 2-minute candle closes beyond the entry level (below the valley low for SELL). Entry = that close.
  7. STOP: behind the blue range top (+ stop_buffer_atr x ATR); never closer than min_risk_atr x ATR to the entry.
  8. CANCEL: made by the M15 layer (a close beyond the broken M15 zone); the engine then goes back to M15.
  No time limit after the M15 break, no risk cap.

To change this layer: replace this file only. Keep the names CONFIG, config, WARMUP_SECONDS, prepare, Setup.
"""
from __future__ import annotations

from typing import List

from core import Candle, merged_config

CONFIG = {
    "mfi_period": 2,
    "holds_needed": 2,           # retracements that must stay below the blue range (red, green)
    "reach_mode": "wick",        # "wick" or "close": how price "goes above" the blue range
    "atr_period": 14,
    "stop_buffer_atr": 0.3,      # extra room behind the blue range top, x ATR
    "min_risk_atr": 1.0,         # the stop is never closer than this to the entry, x ATR
}

WARMUP_SECONDS = 90 * 60   # 1-minute history needed before the M15 break (MFI and ATR warm-up)
EPS = 1e-9


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "M2")
    if cfg["reach_mode"] not in ("wick", "close"):
        raise ValueError("M2: reach_mode must be 'wick' or 'close'")
    if int(cfg["holds_needed"]) < 1:
        raise ValueError("M2: holds_needed must be at least 1")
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
        self.run: List[int] = []  # candle indexes of the stay on the retracement extreme that is going on
        self.run_valley = None    # the valley of the retracement that is going on
        self.val = None           # the valley being measured (lowest low for SELL) since the last top
        self.blue = None          # blue range top (the far side of the first retracement)
        self.blue_t = None
        self.holds: List[dict] = []   # retracements that stayed below the blue range (red, green, ...)
        self.level = None         # entry level (valley of the latest hold), set once armed
        self.since = None         # after a strong retracement: the farthest price seen since
        self.touched = False      # the MFI has been at the other end (0 for SELL) since the last retracement top
        self.debug = []           # richer events for the wave debug only; the engine's normal log never sees them

    def take_debug(self):
        """The richer events (peak times) collected since the last call. Report only."""
        out, self.debug = self.debug, []
        return out

    @property
    def is_armed(self):
        return self.level is not None

    # --- helpers (sell frame: the retracement goes UP, the trade direction is DOWN) ---
    @property
    def sell(self):
        return self.direction == "SELL"

    def _top(self, c):            # the retracement side of a candle
        return c.h if self.sell else c.l

    def _base(self, c):           # the trade-direction side of a candle
        return c.l if self.sell else c.h

    def _beyond(self, a, b):      # a is further on the retracement side than b
        return a > b if self.sell else a < b

    def _farther(self, a, b):     # the more extreme of two retracement-side prices
        return max(a, b) if self.sell else min(a, b)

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
        events = []
        live = c.t >= self.break_close      # entries only on candles after the M15 break closed
        m = ctx.mfi[i]
        at_ext = m is not None and ((m >= 100.0 - EPS) if self.sell else (m <= EPS))
        if m is not None and ((m <= EPS) if self.sell else (m >= 100.0 - EPS)):
            self.touched = True

        # 1) price went beyond the blue range: the retracement was strong, the blue range moves on
        if self.blue is not None:
            probe = c.c if cfg["reach_mode"] == "close" else self._top(c)
            if (probe >= self.blue) if self.sell else (probe <= self.blue):
                events.append(("M2_STRONG", f"{self.direction} retracement went beyond the blue range"))
                self.debug.append(("M2_STRONG", f"{self.direction} retracement went beyond the blue range t={c.t}"))
                self.blue = self.blue_t = self.level = None
                self.holds = []
                self.since = self._top(c)
        elif self.since is not None:
            self.since = self._farther(self.since, self._top(c))

        # 2) entry: a close beyond the valley of the latest hold
        if self.level is not None and live:
            sig = self._try_entry(i)
            if sig is not None:
                return events, sig

        # 3) retracement tracking
        if at_ext:
            if not self.run:
                self.run_valley = self.val
                self.val = None
            self.run.append(i)
            return events, None
        if self.run:
            events += self._complete(i)
            self.run = []
            self.val = None
        b = self._base(c)
        self.val = b if self.val is None else (min(self.val, b) if self.sell else max(self.val, b))
        if self.level is not None and live:        # armed on this very candle: it may already break the level
            sig = self._try_entry(i)
            if sig is not None:
                return events, sig
        return events, None

    def _complete(self, i: int):
        """A retracement top has just ended (the candle i is the first one off the extreme)."""
        m2 = self.ctx.m2
        cfg = self.ctx.cfg
        pick = max(self.run, key=lambda k: self._top(m2[k])) if self.sell else min(self.run, key=lambda k: self._top(m2[k]))
        pc = m2[pick]
        valley = self.run_valley
        if valley is None:
            valley = min(self._base(m2[k]) for k in self.run) if self.sell else max(self._base(m2[k]) for k in self.run)
        peak = {"idx": pick, "t": pc.t, "far": self._top(pc), "valley": valley}
        events = [("M2_PEAK", f"{self.direction} retracement top {peak['far']}")]
        if self.blue is None:
            far = peak["far"] if self.since is None else self._farther(peak["far"], self.since)
            self.blue, self.blue_t, self.since = far, pc.t, None
            self.holds, self.level = [], None
            self.touched = False
            self.debug.append(("M2_PEAK", f"{self.direction} retracement top {peak['far']} t={pc.t} blue"))
            return events
        if not self.touched:
            # the MFI never went back to the other end: this top is the same retracement still going on
            events = []
            if not self.holds:
                if self._beyond(peak["far"], self.blue):
                    self.blue, self.blue_t = peak["far"], pc.t
            else:
                last = self.holds[-1]
                if self._beyond(peak["far"], last["far"]):
                    last["far"], last["t"] = peak["far"], pc.t
            self.debug.append(("M2_MERGED", f"{self.direction} top without a return to the other end, same retracement t={pc.t}"))
            return events
        self.touched = False
        self.holds.append(peak)
        self.debug.append(("M2_PEAK", f"{self.direction} retracement top {peak['far']} t={pc.t} hold={len(self.holds)}"))
        if len(self.holds) >= cfg["holds_needed"]:
            first_time = self.level is None
            valleys = [h["valley"] for h in self.holds[-cfg["holds_needed"]:]]
            self.level = min(valleys) if self.sell else max(valleys)
            if first_time:
                events.append(("M2_ARMED", f"{self.direction} retracements held below the blue range, range armed"))
                self.debug.append(("M2_ARMED", f"{self.direction} retracements held below the blue range, range armed "
                                               f"t={pc.t} prev={self.blue_t}"))
        return events

    def _try_entry(self, i: int):
        c = self.ctx.m2[i]
        broke = c.c < self.level if self.sell else c.c > self.level
        return self._signal(i) if broke else None

    def _signal(self, i: int):
        ctx, m2, cfg = self.ctx, self.ctx.m2, self.ctx.cfg
        c = m2[i]
        atr = ctx.atr[i]
        if atr is None:       # not enough candles for the ATR yet: no signal on this candle
            return None
        if self.sell:
            stop = self.blue + cfg["stop_buffer_atr"] * atr
            stop = max(stop, c.c + cfg["min_risk_atr"] * atr)
        else:
            stop = self.blue - cfg["stop_buffer_atr"] * atr
            stop = min(stop, c.c - cfg["min_risk_atr"] * atr)
        green = self.holds[-1]
        info = {"mfi_peak1": self.blue_t, "mfi_peak": green["t"], "signal": c.t,
                "mfi_peak_rng": (green["far"], self.level)}
        if len(self.holds) >= 2:
            info["mfi_peak_mid"] = self.holds[-2]["t"]
        return {"entry": c.c, "stop": stop, "info": info}
