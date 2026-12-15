"""
indicators.py - indicator formulas exactly as MetaTrader 5 computes them. No strategy rules here.
"""
from __future__ import annotations

from typing import List, Optional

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
