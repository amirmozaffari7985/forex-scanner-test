"""
strategy.py - the three-layer strategy engine (H2 -> M15 -> M2).

Pure functions only: no network, no clock. Everything is computed from candle
lists, so the same code can be tested with synthetic data.

Layers (BUY case, SELL is the exact mirror):
  H2 : Money Flow Index with period 1 (typical price up -> 100, down -> 0).
       Last CLOSED H2 candle = 0   -> move in progress is DOWN -> we look for BUY.
       Last CLOSED H2 candle = 100 -> move in progress is UP   -> we look for SELL.
       A flip of that value cancels everything and restarts.
  M15: RSI(2) on Close. A "tooth" is the first candle after a correction that
       turns RSI back in the main direction (a V). Its high/low (with wicks) is
       the locked zone. A newer tooth moves the zone while no M15 candle has
       closed beyond the old zone. When an M15 candle CLOSES beyond the zone
       (above it for BUY, below it for SELL) the M15 layer is confirmed.
  M2 : Stochastic(12, 12, 3) Close/Close, SMA, MetaTrader 5 formula.
       Wait for K to cross against the move (BUY: K crosses below D).
       The most extreme candle since the M15 break gives the green zone.
       An M2 candle that CLOSES beyond the green zone in the trade direction
       is the signal. A close back through the other side cancels the setup.
"""
from __future__ import annotations

import calendar
import time
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List, Optional, Tuple

M1, M2, M15, H1, H2 = 60, 120, 900, 3600, 7200
TEHRAN_OFFSET = 3 * 3600 + 1800  # Iran has no daylight saving time

# how much 1-minute history the M2 layer needs before the break (stochastic warm-up)
M2_WARMUP_SECONDS = 90 * 60


@dataclass(frozen=True)
class Candle:
    t: int  # open time, UTC epoch seconds
    o: float
    h: float
    l: float
    c: float
    dur: int  # seconds

    @property
    def close_time(self) -> int:
        return self.t + self.dur


# --------------------------------------------------------------------------
# time helpers
# --------------------------------------------------------------------------
def _last_sunday(year: int, month: int) -> date:
    d = date(year, month, 31)
    while d.weekday() != 6:
        d -= timedelta(days=1)
    return d


def sofia_offset(epoch: int) -> int:
    """Seconds Europe/Sofia is ahead of UTC (EET +2h, EEST +3h; EU rule)."""
    y = time.gmtime(epoch).tm_year
    s = _last_sunday(y, 3)
    e = _last_sunday(y, 10)
    start = calendar.timegm((y, s.month, s.day, 1, 0, 0))
    end = calendar.timegm((y, e.month, e.day, 1, 0, 0))
    return 3 * 3600 if start <= epoch < end else 2 * 3600


# --------------------------------------------------------------------------
# candle building
# --------------------------------------------------------------------------
def _aggregate(candles: List[Candle], key_fn, start_fn, dur: int) -> List[Candle]:
    groups = {}
    order = []
    for c in sorted(candles, key=lambda x: x.t):
        k = key_fn(c.t)
        g = groups.get(k)
        if g is None:
            groups[k] = [start_fn(c.t), c.o, c.h, c.l, c.c]
            order.append(k)
        else:
            g[2] = max(g[2], c.h)
            g[3] = min(g[3], c.l)
            g[4] = c.c
    return [Candle(g[0], g[1], g[2], g[3], g[4], dur) for g in (groups[k] for k in order)]


def build_h2(h1_candles: List[Candle]) -> List[Candle]:
    """2-hour candles from 1-hour candles, aligned to Sofia (broker) time."""

    def key(t):
        return (t + sofia_offset(t)) // H2

    def start(t):
        off = sofia_offset(t)
        return ((t + off) // H2) * H2 - off

    return _aggregate(h1_candles, key, start, H2)


def build_m2(m1_candles: List[Candle]) -> List[Candle]:
    """2-minute candles from 1-minute candles (aligned to even minutes)."""
    return _aggregate(m1_candles, lambda t: t // M2, lambda t: (t // M2) * M2, M2)


def closed_only(candles: List[Candle], now: float) -> List[Candle]:
    return [c for c in candles if c.close_time <= now]


# --------------------------------------------------------------------------
# indicators
# --------------------------------------------------------------------------
def typical(c: Candle) -> float:
    return (c.h + c.l + c.c) / 3.0


def mfi1_states(h2: List[Candle]) -> List[Optional[int]]:
    """MFI with period 1: 100 if typical price rose vs previous candle, 0 if it
    fell. If unchanged, the previous value is kept. Volume cancels out at
    period 1, so it is not needed."""
    out: List[Optional[int]] = [None] * len(h2)
    prev = None
    for i in range(1, len(h2)):
        a, b = typical(h2[i]), typical(h2[i - 1])
        if a - b > 1e-12:
            prev = 100
        elif b - a > 1e-12:
            prev = 0
        out[i] = prev
    return out


def _rsi_value(avg_pos: float, avg_neg: float) -> float:
    if avg_neg != 0:
        return 100.0 - 100.0 / (1.0 + avg_pos / avg_neg)
    return 100.0 if avg_pos != 0 else 50.0


def rsi_mt5(closes: List[float], period: int = 2) -> List[Optional[float]]:
    """RSI as MetaTrader 5 computes it (simple average first, then Wilder smoothing)."""
    n = len(closes)
    out: List[Optional[float]] = [None] * n
    if n <= period:
        return out
    sp = sn = 0.0
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        sp += max(d, 0.0)
        sn += max(-d, 0.0)
    ap, an = sp / period, sn / period
    out[period] = _rsi_value(ap, an)
    for i in range(period + 1, n):
        d = closes[i] - closes[i - 1]
        ap = (ap * (period - 1) + max(d, 0.0)) / period
        an = (an * (period - 1) + max(-d, 0.0)) / period
        out[i] = _rsi_value(ap, an)
    return out


def stochastic_mt5(
    closes: List[float], k_period: int = 12, slowing: int = 12, d_period: int = 3
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """Stochastic as MetaTrader 5 computes it with price field Close/Close and
    SMA smoothing. Returns (main %K line, signal %D line)."""
    n = len(closes)
    lo: List[Optional[float]] = [None] * n
    hi: List[Optional[float]] = [None] * n
    for i in range(k_period - 1, n):
        w = closes[i - k_period + 1 : i + 1]
        lo[i], hi[i] = min(w), max(w)
    main: List[Optional[float]] = [None] * n
    first = k_period - 1 + slowing - 1
    for i in range(first, n):
        sum_low = sum_range = 0.0
        for j in range(i - slowing + 1, i + 1):
            sum_low += closes[j] - lo[j]
            sum_range += hi[j] - lo[j]
        main[i] = 100.0 if sum_range == 0 else sum_low / sum_range * 100.0
    sig: List[Optional[float]] = [None] * n
    for i in range(first + d_period - 1, n):
        sig[i] = sum(main[i - d_period + 1 : i + 1]) / d_period
    return main, sig


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------
@dataclass
class Signal:
    direction: str  # "BUY" or "SELL"
    time: int  # close time of the M2 candle that confirmed the signal
    break_time: int  # close time of the M15 candle that confirmed the M15 layer
    entry: float = 0.0  # close of the signal candle
    stop: float = 0.0  # nearest 2-minute fractal (fallback: opposite edge of the green zone)


@dataclass
class Result:
    direction: Optional[str] = None  # allowed direction from the H2 layer
    mode: str = "WAIT_H2"  # WAIT_H2 / M15 / M2_CROSS / M2_BREAK
    need_m2_from: Optional[int] = None  # epoch from which 1-minute data is needed
    signals: List[Signal] = field(default_factory=list)
    log: List[Tuple[int, str, str]] = field(default_factory=list)


def fractal_stop(m2: List[Candle], idx: int, direction: str, entry: float, lookback: int = 80) -> Optional[float]:
    """Stop level from the nearest confirmed 2-minute fractal at or before candle idx.
    BUY: low of a candle whose low is lower than the 2 candles on each side (below entry).
    SELL: high of a candle whose high is higher than the 2 candles on each side (above entry).
    A fractal needs 2 later candles, so the newest one that can be used is idx - 2."""
    for j in range(idx - 2, max(1, idx - lookback), -1):
        if j - 2 < 0:
            break
        w = m2[j - 2 : j + 3]
        if direction == "BUY":
            v = m2[j].l
            if v < entry and all(v < x.l for k, x in enumerate(w) if k != 2):
                return v
        else:
            v = m2[j].h
            if v > entry and all(v > x.h for k, x in enumerate(w) if k != 2):
                return v
    return None


def _is_tooth(rsi: List[Optional[float]], j: int, direction: str) -> bool:
    if j < 2 or rsi[j] is None or rsi[j - 1] is None or rsi[j - 2] is None:
        return False
    if direction == "SELL":  # main move is up; correction down then RSI turns up (V)
        return rsi[j] > rsi[j - 1] and rsi[j - 1] < rsi[j - 2]
    return rsi[j] < rsi[j - 1] and rsi[j - 1] > rsi[j - 2]  # BUY: inverted V


def run_engine(h2: List[Candle], m15: List[Candle], m2: List[Candle]) -> Result:
    """Replay the whole strategy over CLOSED candles, in time order.

    The replay is deterministic: running it again on the same data (or on the
    same data plus new candles) gives the same past events, so the scanner can
    simply re-run it every cycle.
    """
    res = Result()
    states = mfi1_states(h2)
    rsi = rsi_mt5([c.c for c in m15], 2)
    if m2:
        kline, dline = stochastic_mt5([c.c for c in m2], 12, 12, 3)
    else:
        kline, dline = [], []
    m2_times = [c.t for c in m2]

    events = []
    for i, c in enumerate(h2):
        if states[i] is not None:
            events.append((c.close_time, 0, i))
    for j, c in enumerate(m15):
        events.append((c.close_time, 1, j))
    for k, c in enumerate(m2):
        events.append((c.close_time, 2, k))
    events.sort()

    hstate = None
    direction = None
    mode = None  # None / "M15" / "M2"
    sub = None  # "cross" / "break" while mode == "M2"
    reset_time = 0
    zone = None  # (low, high) of the current tooth candle
    bz = None  # zone that was broken (low, high)
    break_open = break_close = 0
    ext: Optional[Candle] = None
    green = None

    def update_ext(c: Candle):
        nonlocal ext
        if ext is None:
            ext = c
        elif direction == "BUY" and c.h > ext.h:
            ext = c
        elif direction == "SELL" and c.l < ext.l:
            ext = c

    for time_, prio, idx in events:
        if prio == 0:  # ---------------- H2 candle closed
            s = states[idx]
            if s != hstate:
                hstate = s
                direction = "SELL" if s == 100 else "BUY"
                mode, sub, zone, bz, green, ext = "M15", None, None, None, None, None
                reset_time = time_
                res.log.append((time_, "H2_FLIP", direction))
            continue

        if mode is None:
            continue

        if prio == 1:  # ---------------- M15 candle closed
            c = m15[idx]
            if c.t < reset_time:
                continue
            if mode == "M15":
                broke = zone is not None and (
                    (direction == "BUY" and c.c > zone[1])
                    or (direction == "SELL" and c.c < zone[0])
                )
                if broke:
                    mode, sub = "M2", "cross"
                    bz, zone = zone, None
                    break_open, break_close = c.t, time_
                    ext, green = None, None
                    lo_i = bisect_left(m2_times, break_open)
                    hi_i = bisect_left(m2_times, break_close)
                    for q in range(lo_i, hi_i):
                        update_ext(m2[q])
                    res.log.append((time_, "M15_BREAK", f"{direction} zone={bz}"))
                elif _is_tooth(rsi, idx, direction):
                    zone = (c.l, c.h)
                    res.log.append((time_, "TOOTH", f"zone={zone}"))
            else:  # mode == "M2": M15 layer can be cancelled
                cancel = (direction == "BUY" and c.c < bz[0]) or (
                    direction == "SELL" and c.c > bz[1]
                )
                if cancel:
                    mode, sub, zone, bz, green, ext = "M15", None, None, None, None, None
                    reset_time = time_
                    res.log.append((time_, "M15_CANCEL", direction))
            continue

        # ---------------- M2 candle closed
        if mode != "M2":
            continue
        c = m2[idx]
        if c.t < break_close:
            continue
        if sub == "cross":
            update_ext(c)
            if idx >= 1 and None not in (kline[idx], dline[idx], kline[idx - 1], dline[idx - 1]):
                if direction == "BUY":
                    crossed = kline[idx - 1] >= dline[idx - 1] and kline[idx] < dline[idx]
                else:
                    crossed = kline[idx - 1] <= dline[idx - 1] and kline[idx] > dline[idx]
                if crossed and ext is not None:
                    green = (ext.l, ext.h)
                    sub = "break"
                    res.log.append((time_, "CROSS", f"green={green}"))
        elif sub == "break":
            if direction == "BUY":
                fired, dead = c.c > green[1], c.c < green[0]
            else:
                fired, dead = c.c < green[0], c.c > green[1]
            if fired:
                fb = green[0] if direction == "BUY" else green[1]
                fs = fractal_stop(m2, idx, direction, c.c)
                res.signals.append(Signal(direction, time_, break_close, c.c,
                                          fs if fs is not None else fb))
                res.log.append((time_, "SIGNAL", direction))
            elif dead:
                res.log.append((time_, "M2_INVALID", direction))
            if fired or dead:
                mode, sub, zone, bz, green, ext = "M15", None, None, None, None, None
                reset_time = time_

    res.direction = direction
    if mode is None:
        res.mode = "WAIT_H2"
    elif mode == "M15":
        res.mode = "M15"
    else:
        res.mode = "M2_CROSS" if sub == "cross" else "M2_BREAK"
        res.need_m2_from = break_open - M2_WARMUP_SECONDS
    return res
