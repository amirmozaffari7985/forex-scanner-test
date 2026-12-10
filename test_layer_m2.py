"""Tests for the current layer_m2.py (two failed retracement attempts below the 50% line)."""
import unittest

import layer_m2 as L
from core import Candle


def mk(prices, hi_extra=0.2, base=1000, spikes=None):
    spikes = spikes or {}
    out, p = [], prices[0]
    for i, c in enumerate(prices):
        o = p
        hi = max(o, c) + hi_extra + spikes.get(i, 0.0)
        out.append(Candle(base + i * 120, o, hi, min(o, c) - hi_extra, c, 120))
        p = c
    return out


def run(m2, direction, zone, **cfg):
    ctx = L.prepare(m2, cfg)
    st = L.Setup(ctx, direction, 0, 1000, zone)
    events, sigs = [], []
    for i in range(len(m2)):
        ev, sig = st.on_candle(i, m2[i].close_time)
        events += ev
        if any(e[0] == "M2_INVALID" for e in ev):   # the engine drops the setup here
            break
        if sig:
            sigs.append((i, sig))
    return events, sigs


SELL = [96, 95, 94, 93, 94, 96, 98, 97, 97.5, 99, 98.5, 98, 97, 96]   # zone (100,110) -> mid 105


class NewM2Layer(unittest.TestCase):
    def test_sell_signal_on_second_attempt(self):
        ev, sigs = run(mk(SELL), "SELL", (100, 110), stop_mode="mid")
        self.assertEqual(len(sigs), 1)
        i, s = sigs[0]
        self.assertEqual(i, 10)
        self.assertEqual(s["stop"], 105.0)          # behind the middle line
        self.assertEqual(s["entry"], 98.5)
        self.assertEqual([e[0] for e in ev].count("M2_ATTEMPT"), 2)

    def test_default_stop_is_behind_the_attempt_peaks(self):
        _, sigs = run(mk(SELL), "SELL", (100, 110))
        s = sigs[0][1]
        self.assertAlmostEqual(s["stop"], 99.2)     # highest high from the first peak up to the entry
        self.assertGreater(s["stop"], s["entry"])

    def test_one_attempt_setting_enters_earlier(self):
        _, sigs = run(mk(SELL), "SELL", (100, 110), attempts=1)
        self.assertEqual(sigs[0][0], 7)

    def test_crossing_the_middle_line_is_allowed(self):
        m2 = mk(SELL, spikes={8: 8.0})              # wick up to ~105.7, above the middle line (105)
        _, sigs = run(m2, "SELL", (100, 110))
        self.assertEqual(len(sigs), 1)
        self.assertAlmostEqual(sigs[0][1]["stop"], 105.7)   # the wick is inside the stop

    def test_close_beyond_the_top_line_cancels(self):
        prices = list(SELL)
        prices[8] = 112.0                           # a candle closes beyond the top line (110)
        ev, sigs = run(mk(prices), "SELL", (100, 110))
        self.assertIn("M2_INVALID", [e[0] for e in ev])
        self.assertEqual(sigs, [])

    def test_wick_beyond_the_top_line_is_tolerated_in_close_mode(self):
        m2 = mk(SELL, spikes={8: 14.0})             # wick to ~111.7, but the close stays low
        ev, _ = run(m2, "SELL", (100, 110))
        self.assertNotIn("M2_INVALID", [e[0] for e in ev])
        ev, _ = run(m2, "SELL", (100, 110), cancel_mode="wick")
        self.assertIn("M2_INVALID", [e[0] for e in ev])

    def test_entry_below_mid_option(self):
        _, sigs = run(mk(SELL), "SELL", (90, 110), entry_below_mid=True)    # mid 100, entry 98.5 -> allowed
        self.assertEqual(len(sigs), 1)
        _, sigs = run(mk(SELL), "SELL", (80, 100), entry_below_mid=True)    # mid 90, entry 98.5 -> refused
        self.assertEqual(sigs, [])

    def test_buy_is_the_mirror(self):
        mirror = [200 - p for p in SELL]
        _, sigs = run(mk(mirror), "BUY", (90, 100), stop_mode="mid")
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0][0], 10)
        self.assertEqual(sigs[0][1]["stop"], 95.0)
        self.assertGreater(sigs[0][1]["entry"], sigs[0][1]["stop"])

    def test_first_attempt_level_option(self):
        _, sigs = run(mk(SELL), "SELL", (100, 110), rsi_level=99.0)
        self.assertEqual(sigs, [])

    def test_unknown_setting_is_refused(self):
        with self.assertRaises(ValueError):
            L.config({"bb_period": 20})


if __name__ == "__main__":
    unittest.main()
