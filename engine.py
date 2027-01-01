"""
engine.py - the glue. It knows NO rules of its own for the three layers; it only runs them in order.

  layer_h2.py   LAYER 1  direction (MFI period 1 on 2-hour candles)
  layer_m15.py  LAYER 2  tooth, locked zone, break (RSI on 15-minute candles)
  layer_m2.py / layer_m2_channel.py   LAYER 3  entry and stop loss (two scenarios, picked by M2_LAYER below)
  core.py / indicators.py  candles, time, indicator formulas

What the engine itself decides (general rules, not layer rules):
  * the day starts at `start_time`; everything before it is forgotten, only the H2 state of the last
    candle closed before it is taken over;
  * at most one setup per direction; a new H2 state starts (or restarts) the setup of its direction;
    an H2 change never cancels a running setup;
  * the first signal wins: it restarts the setup of the opposite direction from zero.

Everything is computed from CLOSED candles, in time order, so re-running it on the same data (or the
same data plus new candles) repeats the same past events. The live scanner, the backtests and the
tests all call run_engine().

To try other settings without editing a layer file:
  run_engine(h2, m15, m2, start_time, h2_cfg={...}, m15_cfg={...}, m2_cfg={"stop_buffer_atr": 0.5})
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import importlib

import layer_h2
import layer_m15

# THE SWITCH of layer 3 (2 minutes). Change this one word to change the entry scenario; nothing else:
#   "layer_m2"          three retracements: blue range, red and green hold, entry on the break of the floor
#   "layer_m2_channel"  M5 channel + M1 fractal entry, stop behind the M2 envelope
# TWO SETUPS AT ONCE: one per direction (the last two H2 directions), independent of each other.
# A signal of one direction does NOT wipe the other one (OPPOSITE_RESET off). The OLDER direction leaves only when it is
# decisively rejected: the newer direction has already given a signal AND an M15 candle closed beyond the old best tooth
# zone, on the cancelling side, by at least REJECT_ATR x ATR(14) of M15. None = never rejected this way.
OPPOSITE_RESET_ON = False
REJECT_ATR = 3.0
M2_LAYER = "layer_m2_mfi"   # "layer_m2", "layer_m2_neartop", "layer_m2_twoteeth", "layer_m2_impulse", "layer_m2_retest" (second look), "layer_m2_channel", "layer_m2"
layer_m2 = importlib.import_module(M2_LAYER)
M15_RETRACE = getattr(layer_m2, "M15_RETRACE", False)   # True: layer 3 starts only after the first M15 retracement tooth
# re-exported so the other files can keep using `import engine as S`
from core import (H1, H2, M1, M2, M15, TEHRAN_OFFSET, Candle, _aggregate, build_m2,  # noqa: F401
                  closed_only, sofia_offset)
M2_WARMUP_SECONDS = layer_m2.WARMUP_SECONDS

build_h2 = layer_h2.build


@dataclass
class Signal:
    direction: str  # "BUY" or "SELL"
    time: int  # close time of the candle that confirmed the signal
    break_time: int  # close time of the M15 candle that confirmed the M15 layer
    entry: float = 0.0
    stop: float = 0.0
    info: dict = field(default_factory=dict)  # candle open times that led to the signal


@dataclass
class Result:
    direction: Optional[str] = None  # H2 direction right now
    mode: str = "WAIT_H2"  # WAIT_H2 / M15 / M2 (M2: at least one setup is in the 2-minute stage)
    need_m2_from: Optional[int] = None  # epoch from which 1-minute data is needed
    m2_armed: bool = False              # a 2-minute range is armed: an entry can come on the next candle
    signals: List[Signal] = field(default_factory=list)
    log: List[Tuple[int, str, str]] = field(default_factory=list)
    # one record per H2 wave that was followed (for the debug report; the strategy never reads it):
    # {"h2_t", "direction", "start", "carried", "events": [(time, kind, text)], "signals": [Signal],
    #  "end": None | (time, "REPLACED")}
    waves: List[dict] = field(default_factory=list)

    def new_wave(self, direction, h2_t, start):
        w = {"h2_t": h2_t, "direction": direction, "start": start, "carried": False,
             "events": [], "signals": [], "end": None}
        self.waves.append(w)
        return w


class Track:
    """One setup of one direction: an M15 setup and, after its break, an M2 setup."""

    def __init__(self, direction, start_time, h2_t, ctx15, ctx2, res, look_from=None, now=None, wave=None):
        self.direction, self.h2_t = direction, h2_t
        self.ctx15, self.ctx2, self.res = ctx15, ctx2, res
        self.wave = wave if wave is not None else res.new_wave(direction, h2_t, start_time)
        # look_from: the M15 layer also reads the candles from the opening of the 2-hour candle that gave the
        # direction (a tooth right before the H2 candle closed counts); they are replayed here, the ones that
        # close at `now` or later arrive live
        self.m15 = layer_m15.Setup(ctx15, direction, start_time if look_from is None else look_from)
        self.m2 = None
        if look_from is not None:
            for k, c in enumerate(ctx15.m15):
                if c.t >= look_from and c.close_time < now:
                    self.on_m15(k, c.close_time)

    @property
    def mode(self):
        return "M2" if self.m2 is not None else "M15"

    def on_m15(self, idx, time_):
        for kind, text in self.m15.on_candle(idx, time_):
            self.res.log.append((time_, kind, text))
            self.wave["events"].append((time_, kind, text))
            if kind == "M15_BREAK" and not M15_RETRACE:
                self.m2 = layer_m2.Setup(self.ctx2, self.direction, self.m15.break_open,
                                         self.m15.break_close, zone=self.m15.bz)
            elif kind == "M15_RETRACE":       # the first tooth of the retracement after the break closed
                self.m2 = layer_m2.Setup(self.ctx2, self.direction, self.m15.retrace_open,
                                         self.m15.retrace_close, zone=self.m15.bz)
            elif kind == "M15_CANCEL":
                self.m2 = None

    def on_m2(self, idx, time_) -> bool:
        """Returns True when this candle produced a signal."""
        if self.m2 is None:
            return False
        events, sig = self.m2.on_candle(idx, time_)
        # the wave debug gets the richer events when the layer has them; the normal log only the usual ones
        rich = self.m2.take_debug() if hasattr(self.m2, "take_debug") else None
        for kind, text in (events if rich is None else rich):
            self.wave["events"].append((time_, kind, text))
        for kind, text in events:
            self.res.log.append((time_, kind, text))
            if kind in ("M2_INVALID", "M2_DONE"):   # the 2-minute layer is finished: wait for the next M15 tooth
                self.m15.reset(time_)
                self.m2 = None
                return False
        if sig is None:
            return False
        info = {"h2": self.h2_t, "tooth": self.m15.tooth_t, "m15_break": self.m15.break_open, "m15_zone": self.m15.bz, **sig["info"]}
        signal = Signal(self.direction, time_, self.m15.break_close, sig["entry"], sig["stop"], info)
        self.res.signals.append(signal)
        self.res.log.append((time_, "SIGNAL", self.direction))
        self.wave["events"].append((time_, "SIGNAL", self.direction))
        self.wave["signals"].append(signal)
        if not sig.get("continue"):       # a layer may keep the setup alive for a second shot
            self.m15.reset(time_)
            self.m2 = None
        return True


M2_OVERRIDE: dict = {}      # settings for the M2 layer set from outside (the backtest sets min_out_pct here); {} = layer defaults


def run_engine(h2: List[Candle], m15: List[Candle], m2: List[Candle],
               start_time: Optional[int] = None,
               h2_cfg: Optional[dict] = None, m15_cfg: Optional[dict] = None,
               m2_cfg: Optional[dict] = None, m1: Optional[List[Candle]] = None) -> Result:
    """Replay the whole strategy over CLOSED candles, in time order.

    start_time: start of the trading day (UTC epoch). Everything before it is forgotten; only the
    H2 state of the last candle closed before it is taken over.
    m1: the 1-minute candles; used only by a layer 3 that asks for them (NEEDS_M1), ignored by the others.
    """
    res = Result()
    h2c = layer_h2.config(h2_cfg)
    states = layer_h2.states(h2, h2c)
    if M15_RETRACE:
        m15_cfg = {**(m15_cfg or {}), "retrace_tooth": True}
    ctx15 = layer_m15.prepare(m15, m15_cfg)
    if m2_cfg is None and M2_OVERRIDE:
        m2_cfg = M2_OVERRIDE
    ctx2 = layer_m2.prepare(m2, m2_cfg, m1=m1) if getattr(layer_m2, "NEEDS_M1", False) else layer_m2.prepare(m2, m2_cfg)

    events = []
    for i, c in enumerate(h2):
        if states[i] is not None:
            events.append((c.close_time, 0, i))
    for j, c in enumerate(m15):
        events.append((c.close_time, 1, j))
    for k, c in enumerate(m2):
        events.append((c.close_time, 2, k))
    events.sort()

    def state_candle(idx):
        """Open time of the H2 candle where the current state began."""
        j = idx
        while j - 1 >= 0 and states[j - 1] == states[idx]:
            j -= 1
        return h2[j].t

    def new_track(direction, time_, h2_t, replay=False, wave=None):
        if replay:
            return Track(direction, time_, h2_t, ctx15, ctx2, res, look_from=h2_t, now=time_, wave=wave)
        return Track(direction, time_, h2_t, ctx15, ctx2, res, wave=wave)

    atr15 = []
    for j, c in enumerate(m15):
        prev = m15[j - 1].c if j else c.o
        atr15.append(max(c.h - c.l, abs(c.h - prev), abs(c.l - prev)))
    atr15 = [None if j < 13 else sum(atr15[j - 13: j + 1]) / 14 for j in range(len(atr15))]

    hstate = None
    hdir = None
    slots = {"BUY": None, "SELL": None}
    anchor = {"BUY": None, "SELL": None}   # best tooth zone of an older setup at the moment the newer direction began
    started = start_time is None
    last_h2 = None

    def begin_day(now=None):
        nonlocal started, hdir
        started = True
        if hstate is not None and last_h2 is not None:
            hdir = layer_h2.direction(hstate)
            res.log.append((start_time, "DAY_START", hdir))
            h2_t = state_candle(last_h2)
            slots[hdir] = Track(hdir, start_time, h2_t, ctx15, ctx2, res, look_from=h2_t,
                                now=start_time if now is None else now)
            slots[hdir].wave["carried"] = True      # this wave began before the working window

    for time_, prio, idx in events:
        if not started and time_ >= start_time:
            begin_day(time_)
        if prio == 0:  # ---------------- H2 candle closed
            st = states[idx]
            last_h2 = idx
            if not started:
                hstate = st
                continue
            if st != hstate:
                hstate = st
                hdir = layer_h2.direction(st)
                other = "SELL" if hdir == "BUY" else "BUY"
                anchor[hdir] = None
                anchor[other] = slots[other].m15.best if slots[other] is not None else None
                if slots[hdir] is not None:
                    slots[hdir].wave["end"] = (time_, "REPLACED")   # the wave of the same direction is replaced
                slots[hdir] = new_track(hdir, time_, state_candle(idx), replay=True)
                res.log.append((time_, "H2_FLIP", hdir))
            continue
        if not started:
            continue
        order = [d for d in ((hdir,) + (("SELL" if hdir == "BUY" else "BUY"),)) if d and slots[d]]
        for d in order:
            tr = slots[d]
            if prio == 1:
                tr.on_m15(idx, time_)
            elif tr.on_m2(idx, time_):
                opp = "SELL" if d == "BUY" else "BUY"
                if OPPOSITE_RESET_ON and slots[opp] is not None:  # first signal wins (old rule, off now)
                    wave = slots[opp].wave
                    wave["events"].append((time_, "OPPOSITE_RESET", opp))
                    old = slots[opp].m15
                    slots[opp] = new_track(opp, time_, slots[opp].h2_t, wave=wave)
                    # the highest tooth of that wave is never forgotten: the reset clears only the M2 stage / broken
                    # state, the best tooth (and its zone, when it was not broken yet) stays
                    slots[opp].m15.best = old.best
                    if not old.broken and old.zone is not None:
                        slots[opp].m15.zone, slots[opp].m15.zone_t = old.zone, old.zone_t
                    res.log.append((time_, "OPPOSITE_RESET", opp))
                if OPPOSITE_RESET_ON:     # independent setups: the other direction still reads this candle
                    break
        if prio == 1 and REJECT_ATR and hdir:
            old_d = "SELL" if hdir == "BUY" else "BUY"
            old, new = slots[old_d], slots[hdir]
            if old is not None and new is not None and new.wave["signals"] and anchor[old_d] is not None \
                    and atr15[idx] is not None:
                c, (lo, hi), room = ctx15.m15[idx], anchor[old_d], REJECT_ATR * atr15[idx]
                if (old_d == "BUY" and c.c < lo - room) or (old_d == "SELL" and c.c > hi + room):
                    old.wave["end"] = (time_, "REJECTED")
                    old.wave["events"].append((time_, "OLD_REJECTED", old_d))
                    res.log.append((time_, "OLD_REJECTED", old_d))
                    slots[old_d] = None
                    anchor[old_d] = None
    if not started:
        begin_day()

    active = [t for t in slots.values() if t is not None]
    res.direction = hdir
    if not active:
        res.mode = "WAIT_H2"
    else:
        in_m2 = [t for t in active if t.mode == "M2"]
        res.mode = "M2" if in_m2 else "M15"
        if in_m2:
            res.need_m2_from = min(t.m15.break_open for t in in_m2) - M2_WARMUP_SECONDS
            res.m2_armed = any(getattr(t.m2, "is_armed", False) for t in in_m2)
    return res
