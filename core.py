"""
core.py - shared basics: candles, time helpers, building candles. No strategy rules here.
"""
from __future__ import annotations

import calendar
import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import List

M1, M2, M15, H1, H2 = 60, 120, 900, 3600, 7200
TEHRAN_OFFSET = 3 * 3600 + 1800  # Iran has no daylight saving time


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


def _last_sunday(year: int, month: int) -> date:
    d = date(year, month, 31)
    while d.weekday() != 6:
        d -= timedelta(days=1)
    return d


def sofia_offset(epoch: int) -> int:
    """Seconds Europe/Sofia (broker time) is ahead of UTC (EET +2h, EEST +3h; EU rule)."""
    y = time.gmtime(epoch).tm_year
    s = _last_sunday(y, 3)
    e = _last_sunday(y, 10)
    start = calendar.timegm((y, s.month, s.day, 1, 0, 0))
    end = calendar.timegm((y, e.month, e.day, 1, 0, 0))
    return 3 * 3600 if start <= epoch < end else 2 * 3600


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


def build_m2(m1_candles: List[Candle]) -> List[Candle]:
    """2-minute candles from 1-minute candles (aligned to even minutes)."""
    return _aggregate(m1_candles, lambda t: t // M2, lambda t: (t // M2) * M2, M2)


def closed_only(candles: List[Candle], now: float) -> List[Candle]:
    return [c for c in candles if c.close_time <= now]


def merged_config(defaults: dict, override, layer: str) -> dict:
    """defaults + the values you pass in. Unknown names are refused (catches typos)."""
    cfg = dict(defaults)
    for k, v in (override or {}).items():
        if k not in defaults:
            raise ValueError(f"{layer}: unknown setting '{k}' (known: {', '.join(defaults)})")
        cfg[k] = v
    return cfg
