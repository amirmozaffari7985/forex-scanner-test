"""
layer_h2.py - LAYER 1 (2-hour): which direction are we looking for?

Rule: Money Flow Index with period 1 on 2-hour candles (broker/MT5 time).
  typical price rose vs the previous candle -> 100 (move in progress is UP   -> we look for SELL)
  typical price fell                        -> 0   (move in progress is DOWN -> we look for BUY)
An H2 change never cancels a setup that is already running (the engine handles that).

To change this layer: replace this file only. Keep the names `CONFIG`, `config`, `build`,
`states`, `direction`.
"""
from __future__ import annotations

from typing import List, Optional

from core import H2, Candle, _aggregate, merged_config, sofia_offset
from indicators import typical

CONFIG = {
    # (the MFI period is fixed at 1; volume cancels out, so no volume is used)
}


def config(override=None) -> dict:
    return merged_config(CONFIG, override, "H2")


def build(h1_candles: List[Candle]) -> List[Candle]:
    """2-hour candles from 1-hour candles, aligned to Sofia (broker) time."""

    def key(t):
        return (t + sofia_offset(t)) // H2

    def start(t):
        off = sofia_offset(t)
        return ((t + off) // H2) * H2 - off

    return _aggregate(h1_candles, key, start, H2)


def mfi1_states(h2: List[Candle]) -> List[Optional[int]]:
    """MFI with period 1: 100 if typical price rose vs previous candle, 0 if it fell.
    If unchanged, the previous value is kept."""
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


def states(h2: List[Candle], cfg: Optional[dict] = None) -> List[Optional[int]]:
    return mfi1_states(h2)


def direction(state: int) -> str:
    """The direction we look for after a closed H2 candle with this state."""
    return "SELL" if state == 100 else "BUY"
