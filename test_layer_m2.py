"""Tests for the current layer_m2.py (impulse, pullback, exhaustion, rejection, volatility-sized stop)."""
import unittest

import layer_m2 as L
from core import Candle


def mk(seq, base=1000, w=1.0):
    out, p = [], seq[0]
    for i, c in enumerate(seq):
        o = p
        out.append(Candle(base + i * 120, o, max(o, c) + w * 0.5, min(o, c) - w * 0.5, c, 120))
        p = c
    return out


PRE = [100 + ((-1) ** i) * 0.5 for i in range(30)]
IMPULSE = [98, 96, 94, 92, 90, 88, 86, 84, 82, 80]
PULLBACK = [82, 84, 86, 87, 89, 91, 90, 88]          # up to 91, then a bearish rejection candle
BREAK_CLOSE = 1000 + 30 * 120
ZONE = (100, 110)


def run(seq, direction="SELL", zone=ZONE, **cfg):
    m2 = mk(seq)
    ctx = L.prepare(m2, cfg)
    st = L.Setup(ctx, direction, 0, BREAK_CLOSE, zone)
    events, sigs = [], []
    for i in range(len(m2)):
        ev, sig = st.on_candle(i, m2[i].close_time)
        events += ev
        if any(e[0] == "M2_INVALID" for e in ev):   # the engine drops the setup here
            break
        if sig:
            sigs.append((i, sig))
    return events, sigs, ctx


class FreeHandM2Layer(unittest.TestCase):
    def test_sell_signal_on_the_rejection_candle(self):
        _, sigs, ctx = run(PRE + IMPULSE + PULLBACK)
        self.assertEqual(len(sigs), 1)
        i, s = sigs[0]
        self.assertEqual(i, len(PRE + IMPULSE + PULLBACK) - 1)
        self.assertEqual(s["entry"], 88)
        atr = ctx.atr[i]
        self.assertAlmostEqual(s["stop"], 91.5 + 0.3 * atr)       # pullback high + buffer
        self.assertGreater(s["stop"] - s["entry"], 1.0 * atr)     # not closer than the minimum risk

    def test_buy_is_the_mirror(self):
        mirror = [200 - p for p in PRE + IMPULSE + PULLBACK]
        _, sigs, _ = run(mirror, "BUY", zone=(90, 100))
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0][1]["entry"], 112)
        self.assertLess(sigs[0][1]["stop"], 112)

    def test_shallow_pullback_gives_no_signal(self):
        _, sigs, _ = run(PRE + IMPULSE + [82, 83, 84, 83, 82, 81])
        self.assertEqual(sigs, [])

    def test_too_deep_pullback_cancels_the_setup(self):
        ev, sigs, _ = run(PRE + IMPULSE + [84, 90, 96, 102, 104, 100])
        self.assertIn("M2_INVALID", [e[0] for e in ev])
        self.assertEqual(sigs, [])

    def test_close_beyond_the_zone_top_cancels(self):
        ev, _, _ = run(PRE + IMPULSE + [90, 100, 112])
        self.assertIn("M2_INVALID", [e[0] for e in ev])

    def test_stale_setup_is_cancelled(self):
        ev, sigs, _ = run(PRE + IMPULSE + PULLBACK, max_age_candles=5)
        self.assertIn("M2_INVALID", [e[0] for e in ev])
        self.assertEqual(sigs, [])

    def test_rsi_exhaustion_is_required(self):
        _, sigs, _ = run(PRE + IMPULSE + PULLBACK, rsi_hot=101.0)
        self.assertEqual(sigs, [])
        _, sigs, _ = run(PRE + IMPULSE + PULLBACK, rsi_hot=0)       # filter off
        self.assertEqual(len(sigs), 1)

    def test_minimum_risk_widens_the_stop(self):
        _, sigs, ctx = run(PRE + IMPULSE + PULLBACK, min_risk_atr=3.0)
        s = sigs[0][1]
        self.assertAlmostEqual(s["stop"] - s["entry"], 3.0 * ctx.atr[sigs[0][0]])

    def test_too_large_risk_is_skipped(self):
        _, sigs, _ = run(PRE + IMPULSE + PULLBACK, max_risk_atr=1.0)
        self.assertEqual(sigs, [])

    def test_small_impulse_is_ignored(self):
        _, sigs, _ = run(PRE + IMPULSE + PULLBACK, min_leg_atr=50.0)
        self.assertEqual(sigs, [])

    def test_atr_series(self):
        m2 = mk([1, 2, 3, 2, 3, 4], w=0.0)
        a = L.atr_series(m2, 3)
        self.assertIsNone(a[1])
        self.assertIsNotNone(a[2])

    def test_unknown_setting_is_refused(self):
        with self.assertRaises(ValueError):
            L.config({"bb_period": 20})


if __name__ == "__main__":
    unittest.main()
