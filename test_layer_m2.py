"""Tests for layer_m2.py (second MFI(4) peak lower -> armed range -> close beyond it)."""
import unittest

import layer_m2 as L
from core import Candle


def mk(prices, base=1000, w=0.2):
    out, p = [], prices[0]
    for i, c in enumerate(prices):
        o = p
        out.append(Candle(base + i * 120, o, max(o, c) + w, min(o, c) - w, c, 120))
        p = c
    return out


def run(m2, direction, break_idx=4, **cfg):
    cfg.setdefault("atr_period", 3)
    cfg.setdefault("max_wait_min", 0)       # the filters have their own tests below
    cfg.setdefault("max_lower_atr", 0)
    ctx = L.prepare(m2, cfg)
    st = L.Setup(ctx, direction, 1000, 1000 + 120 * break_idx)
    events, sig = [], None
    for i in range(break_idx - 1, len(m2)):      # the engine calls it from the candle closing at the break
        ev, s = st.on_candle(i, m2[i].close_time)
        events += [e[0] for e in ev]
        if s:
            sig = (i, s)
            break
    return events, sig


WEAK = [120, 119, 118, 117, 116, 115, 116, 118, 119, 118, 117, 116, 115, 114, 113, 114, 115, 114, 113, 111, 109]
STRONG = [120, 119, 118, 117, 116, 115, 116, 118, 119, 118, 117, 116, 115.5, 116, 118, 117, 116, 114, 112, 110]
REACH = WEAK[:16] + [117, 119, 118, 117, 116, 115, 113, 111, 109]


class Mfi(unittest.TestCase):
    def test_mfi_zero_when_only_falls(self):
        ctx = L.prepare(mk(WEAK), {"atr_period": 3})
        self.assertEqual(ctx.mfi[4], 0.0)
        self.assertEqual(ctx.mfi[5], 0.0)
        self.assertGreater(ctx.mfi[6], 0.0)


class Peaks(unittest.TestCase):
    def test_sell_signal_after_weak_retracement(self):
        ev, sig = run(mk(WEAK), "SELL")
        self.assertIn("M2_ARMED", ev)
        i, s = sig
        self.assertEqual(i, 19)
        self.assertEqual(s["entry"], 111)
        self.assertGreater(s["stop"], s["entry"])
        self.assertIn("mfi_peak1", s["info"])

    def test_buy_is_the_mirror(self):
        mirror = [240 - p for p in WEAK]
        ev, sig = run(mk(mirror), "BUY")
        self.assertIn("M2_ARMED", ev)
        self.assertEqual(sig[0], 19)
        self.assertLess(sig[1]["stop"], sig[1]["entry"])

    def test_second_peak_higher_means_strong_retracement_no_signal(self):
        ev, sig = run(mk(STRONG), "SELL")
        self.assertNotIn("M2_ARMED", ev)
        self.assertIsNone(sig)

    def test_retracement_reaching_previous_peak_drops_the_armed_range(self):
        ev, sig = run(mk(REACH), "SELL")
        self.assertIn("M2_ARMED", ev)
        self.assertIn("M2_DROP", ev)
        self.assertIsNone(sig)

    def test_close_reach_mode_ignores_a_wick(self):
        prices = WEAK[:16] + [115.5, 115.2, 114, 113, 111, 109]
        m2 = mk(prices)
        m2[17] = Candle(m2[17].t, 115.2, 119.0, 115.0, 115.2, 120)   # a long wick above the previous peak range
        ev, sig = run(m2, "SELL", reach_mode="close")
        self.assertNotIn("M2_DROP", ev)
        ev2, sig2 = run(m2, "SELL", reach_mode="wick")
        self.assertIn("M2_DROP", ev2)

    def test_stop_is_at_least_min_risk_from_entry(self):
        ev, sig = run(mk(WEAK), "SELL", min_risk_atr=5.0)
        atr = L.prepare(mk(WEAK), {"atr_period": 3}).atr[sig[0]]
        self.assertAlmostEqual(sig[1]["stop"] - sig[1]["entry"], 5.0 * atr, places=6)

    def test_max_risk_skips_signal(self):
        ev, sig = run(mk(WEAK), "SELL", min_risk_atr=5.0, max_risk_atr=1.0)
        self.assertIsNone(sig)

    def test_wait_filter_skips_late_entries(self):
        ev, sig = run(mk(WEAK), "SELL", max_wait_min=60)      # the entry is 30 minutes after the break
        self.assertIsNotNone(sig)
        ev, sig = run(mk(WEAK), "SELL", max_wait_min=20)
        self.assertIsNone(sig)

    def test_lower_filter_skips_stretched_moves(self):
        ev, sig = run(mk(WEAK), "SELL")
        lower = sig[1]["info"]["feat"]["lower"]
        ev, sig = run(mk(WEAK), "SELL", max_lower_atr=lower + 0.5)
        self.assertIsNotNone(sig)
        ev, sig = run(mk(WEAK), "SELL", max_lower_atr=lower - 0.5)
        self.assertIsNone(sig)

    def test_default_filters_are_on(self):
        self.assertEqual(L.config()["max_wait_min"], 50.0)
        self.assertEqual(L.config()["max_lower_atr"], 2.0)

    def test_unknown_setting_is_refused(self):
        with self.assertRaises(ValueError):
            L.config({"nope": 1})


if __name__ == "__main__":
    unittest.main()
