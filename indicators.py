"""
indicators.py - indicator formulas exactly as MetaTrader 5 computes them. No strategy rules here.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from core import Candle


def typical(c: Candle) -> float:
    return (c.h + c.l + c.c) / 3.0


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
    SMA smoothing. Returns (main %K line, signal %D line). (Not used by the current rules.)"""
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


def bollinger(closes: List[float], period: int = 20, dev: float = 1.0):
    """Bollinger Bands as MetaTrader 5 draws them: simple average of Close and
    population standard deviation. Returns (middle, upper, lower)."""
    n = len(closes)
    mid: List[Optional[float]] = [None] * n
    up: List[Optional[float]] = [None] * n
    lo: List[Optional[float]] = [None] * n
    for i in range(period - 1, n):
        w = closes[i - period + 1 : i + 1]
        m = sum(w) / period
        sd = (sum((x - m) ** 2 for x in w) / period) ** 0.5
        mid[i], up[i], lo[i] = m, m + dev * sd, m - dev * sd
    return mid, up, lo
