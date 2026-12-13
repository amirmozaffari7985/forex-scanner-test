"""
layer_h4.py - the H4 layer: the big picture behind a trade (long-term potential) and the "let it fly" exit.

Parabolic SAR on the 4-hour candles (step 0.02, maximum 0.2, closed candles only):
  - A trade has LONG-TERM POTENTIAL when it goes WITH the H4 SAR at the entry: BUY while the SAR dots are
    below the price (H4 up-trend), SELL while they are above it. Reports show "(پتانسیل بلندمدت)" beside the name.
  - The trade is managed as usual (stop, risk-free at +1R). Once it is STABLE (stable_r, default 3R) the take
    profit is removed and the stop is locked at floor_r (default +2R): if the price comes back to that level
    the trade is closed automatically.
  - The trade is also closed when the price touches the H4 SAR point (the H4 trend turns), or after max_days.

The layer does not change the signals, it only adds a flag (sig.info["long_term"]) and a way to judge a trade
without a take profit (simulate). Settings are in CONFIG; unknown names are refused.
"""
from __future__ import annotations

import bisect
from typing import List, Optional

from core import Candle, merged_config, sofia_offset, _aggregate

H4_SECONDS = 4 * 3600

CONFIG = {
    "sar_step": 0.02,
    "sar_max": 0.2,
    "stable_r": 3.0,       # the trade is "stable" after this many R: no take profit any more
    "floor_r": 2.0,        # ... and the stop is moved to entry + floor_r
    "max_days": 20,        # a runner is closed after this many days
    "label": "(پتانسیل بلندمدت)",
}


def config(override=None) -> dict:
    cfg = merged_config(CONFIG, override, "H4")
    if cfg["floor_r"] >= cfg["stable_r"]:
        raise ValueError("H4: floor_r must be smaller than stable_r")
    return cfg


def build_h4(h1: List[Candle]) -> List[Candle]:
    """4-hour candles (broker time) from 1-hour candles. A candle that is still forming is left out."""
    if not h1:
        return []

    def key(t):
        return (t + sofia_offset(t)) // H4_SECONDS

    def start(t):
        off = sofia_offset(t)
        return ((t + off) // H4_SECONDS) * H4_SECONDS - off

    cs = _aggregate(h1, key, start, H4_SECONDS)
    last_close = max(c.close_time for c in h1)
    return [c for c in cs if c.close_time <= last_close or c is not cs[-1]]


def sar_levels(cs: List[Candle], step: float, mx: float):
    """For every candle i (and one more for the candle that is forming) -> (SAR level during it, up-trend before it).
    The level of candle i depends only on candles before i."""
    n = len(cs)
    lvl: List[Optional[float]] = [None] * (n + 1)
    upb: List[Optional[bool]] = [None] * (n + 1)
    if n < 3:
        return lvl, upb
    up = cs[1].c >= cs[0].c
    sar = cs[0].l if up else cs[0].h
    ep = cs[0].h if up else cs[0].l
    af = step
    for i in range(1, n + 1):
        pre = sar + af * (ep - sar)
        p2 = cs[i - 2] if i >= 2 else cs[i - 1]
        if up:
            pre = min(pre, cs[i - 1].l, p2.l)
        else:
            pre = max(pre, cs[i - 1].h, p2.h)
        lvl[i], upb[i] = pre, up
        if i == n:
            break
        c = cs[i]
        if up:
            if c.l < pre:                       # the price touched the SAR: the trend turns
                up, sar, ep, af = False, ep, c.l, step
            else:
                sar = pre
                if c.h > ep:
                    ep, af = c.h, min(af + step, mx)
        else:
            if c.h > pre:
                up, sar, ep, af = True, ep, c.h, step
            else:
                sar = pre
                if c.l < ep:
                    ep, af = c.l, min(af + step, mx)
    return lvl, upb


class Context:
    def __init__(self, h1: List[Candle], cfg: dict):
        self.cfg = cfg
        self.h4 = build_h4(h1)
        self.starts = [c.t for c in self.h4]
        self.lvl, self.upb = sar_levels(self.h4, cfg["sar_step"], cfg["sar_max"])

    def index_at(self, t: float) -> int:
        """Index of the H4 candle that contains time t (len(h4) = the one that is forming now)."""
        return bisect.bisect_right(self.starts, t) - 1 if not self.h4 or t < self.h4[-1].close_time else len(self.h4)


def prepare(h1: List[Candle], override=None) -> Context:
    return Context(h1, config(override))


def potential(ctx: Context, direction: str, entry: float, t: float) -> Optional[bool]:
    """True = with the H4 SAR (long-term potential), False = against it, None = not enough H4 history."""
    if len(ctx.h4) < 10:
        return None
    j = ctx.index_at(t)
    if j < 3 or ctx.lvl[j] is None:
        return None
    if direction == "BUY":
        return bool(ctx.upb[j] and entry > ctx.lvl[j])
    return bool((not ctx.upb[j]) and entry < ctx.lvl[j])


def annotate(ctx: Context, signals) -> None:
    """Set sig.info["long_term"] (True / False / None) on every signal."""
    for g in signals:
        g.info["long_term"] = potential(ctx, g.direction, g.entry, g.time)


def simulate(ctx: Context, sig, m1: List[Candle], t_m1: List[int], day_end: int) -> dict:
    """Judge one trade with the "let it fly" rules, walking the 1-minute candles (m1 + their times t_m1).
    Until it is stable the trade is judged like report.simulate (stop -1R, risk-free at +1R, closed at the end
    of the day). After that: no take profit, stop at +floor_r, exit at the H4 SAR touch, max_days at most.
    -> {"r", "mfe", "stable", "reason", "days"}"""
    cfg = ctx.cfg
    buy = sig.direction == "BUY"
    sgn = 1 if buy else -1
    risk = abs(sig.entry - sig.stop)
    out = {"r": 0.0, "mfe": 0.0, "stable": False, "reason": "none", "days": 0.0}
    if risk <= 0:
        return out
    i0 = bisect.bisect_left(t_m1, sig.time)
    moved, runner, mfe, last, last_t = False, False, 0.0, sig.entry, sig.time
    limit = sig.time + cfg["max_days"] * 86400
    for k in range(i0, len(m1)):
        c = m1[k]
        if c.close_time > limit:
            break
        if not runner and c.close_time > day_end:           # not stable by the end of the day: closed like before
            out["reason"] = "day_end"
            out["r"] = sgn * (last - sig.entry) / risk
            return out
        fav = ((c.h - sig.entry) if buy else (sig.entry - c.l)) / risk
        adv = ((sig.entry - c.l) if buy else (c.h - sig.entry)) / risk
        last, last_t = c.c, c.close_time
        if runner:
            stop_p = sig.entry + sgn * cfg["floor_r"] * risk
            j = ctx.index_at(c.t)
            sar = ctx.lvl[j] if j < len(ctx.lvl) else None
            level, reason = stop_p, "floor"
            if sar is not None and ((buy and sar > stop_p) or (not buy and sar < stop_p)):
                level, reason = sar, "sar"           # the H4 SAR point is the closer exit
            hit = (c.l <= level) if buy else (c.h >= level)
            if hit:
                exit_p = level if ((buy and c.o >= level) or (not buy and c.o <= level)) else c.o
                out.update(r=sgn * (exit_p - sig.entry) / risk, reason=reason,
                           days=(c.close_time - sig.time) / 86400.0)
                return out
            mfe = max(mfe, fav)
            out["mfe"] = mfe
            continue
        if adv >= (0.0 if moved else 1.0):                   # stop first (pessimistic inside a candle)
            out.update(r=0.0 if moved else -1.0, reason="be" if moved else "stop", mfe=mfe)
            return out
        mfe = max(mfe, fav)
        if fav >= cfg["stable_r"]:
            runner = True
            out["stable"] = True
            moved = True
        elif fav >= 1.0:
            moved = True
        out["mfe"] = mfe
    out.update(r=sgn * (last - sig.entry) / risk, reason="end_of_data" if runner else "day_end",
               days=(last_t - sig.time) / 86400.0)
    return out
