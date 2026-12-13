"""Tests for layer_h4.py (H4 parabolic SAR, long-term potential flag, the "let it fly" judgement)."""
import random
import unittest

import layer_h4 as H
import report as R
from core import Candle
from engine import Signal


def trend_h1(n=500, drift=0.0004, noise=0.0002, seed=1, start=1.1):
    random.seed(seed)
    out, p = [], start
    for i in range(n):
        o = p
        c = o + drift + random.gauss(0, noise)
        out.append(Candle(i * 3600, o, max(o, c) + 0.0002, min(o, c) - 0.0002, c, 3600))
        p = c
    return out


def m1_path(t0, entry, moves, step=0.00001):
    """1-minute candles that walk through the price targets in `moves` (each target in price)."""
    out, p, t = [], entry, t0
    for tgt in moves:
        while abs(tgt - p) > 1e-12:
            q = p + step if tgt > p else p - step
            if abs(tgt - p) < step:
                q = tgt
            out.append(Candle(t, p, max(p, q), min(p, q), q, 60))
            p, t = q, t + 60
    return out


class Sar(unittest.TestCase):
    def test_up_trend_sar_below_and_flip_above(self):
        up = H.prepare(trend_h1(400, drift=0.0005))
        n = len(up.h4)
        self.assertTrue(up.upb[n - 5])
        self.assertLess(up.lvl[n - 5], up.h4[n - 6].l + 1e-12)
        down = H.prepare(trend_h1(400, drift=-0.0005))
        n = len(down.h4)
        self.assertFalse(down.upb[n - 5])
        self.assertGreater(down.lvl[n - 5], down.h4[n - 6].h - 1e-12)

    def test_potential_follows_the_h4_side(self):
        up = H.prepare(trend_h1(400, drift=0.0005))
        t = up.h4[-1].close_time + 1800
        price = up.h4[-1].c
        self.assertTrue(H.potential(up, "BUY", price, t))
        self.assertFalse(H.potential(up, "SELL", price, t))
        self.assertIsNone(H.potential(H.prepare(trend_h1(20)), "BUY", 1.1, 20 * 3600))

    def test_annotate_sets_the_flag(self):
        up = H.prepare(trend_h1(400, drift=0.0005))
        g = Signal("BUY", up.h4[-1].close_time + 600, 0, up.h4[-1].c, up.h4[-1].c - 0.001)
        H.annotate(up, [g])
        self.assertIs(g.info["long_term"], True)

    def test_no_look_ahead_in_the_level_of_a_candle(self):
        a = H.prepare(trend_h1(400, drift=0.0005))
        b = H.prepare(trend_h1(450, drift=0.0005))        # same start, more candles after
        for i in range(10, len(a.h4) - 1):
            self.assertAlmostEqual(a.lvl[i], b.lvl[i], places=12)

    def test_unfinished_h4_candle_is_left_out(self):
        h1 = trend_h1(10)
        cs = H.build_h4(h1[:9])
        self.assertTrue(all(c.close_time <= h1[8].close_time for c in cs))


class Judge(unittest.TestCase):
    def setUp(self):
        self.ctx = H.prepare(trend_h1(400, drift=0.0005))
        self.t0 = self.ctx.h4[-1].close_time + 60
        self.day_end = self.t0 + 8 * 3600
        self.entry = self.ctx.lvl[len(self.ctx.h4)] + 0.002    # above the SAR level of the forming candle
        self.risk = 0.001
        self.sig = Signal("BUY", self.t0, 0, self.entry, self.entry - self.risk)

    def run_path(self, moves, sig=None):
        m1 = m1_path(self.t0, self.entry, moves)
        return H.simulate(self.ctx, sig or self.sig, m1, [c.t for c in m1], self.day_end), m1

    def test_stop_first(self):
        r, _ = self.run_path([self.entry - self.risk - 0.0001])
        self.assertEqual((r["reason"], r["r"], r["stable"]), ("stop", -1.0, False))

    def test_risk_free_after_one_r(self):
        r, _ = self.run_path([self.entry + 1.2 * self.risk, self.entry - 0.0001])
        self.assertEqual((r["reason"], r["r"]), ("be", 0.0))

    def test_not_stable_by_the_end_of_the_day_is_closed_there(self):
        r, _ = self.run_path([self.entry + 2.0 * self.risk] + [self.entry + 2.0 * self.risk] * 1)
        self.assertEqual(r["reason"], "day_end")
        self.assertFalse(r["stable"])

    def test_floor_exit_after_a_big_run(self):
        r, _ = self.run_path([self.entry + 6 * self.risk, self.entry + 1.5 * self.risk])
        self.assertTrue(r["stable"])
        self.assertEqual(r["reason"], "floor")
        self.assertAlmostEqual(r["r"], 2.0, places=3)
        self.assertGreaterEqual(r["mfe"], 6.0 - 1e-6)

    def test_runner_keeps_going_after_the_old_take_profit(self):
        r, _ = self.run_path([self.entry + 15 * self.risk, self.entry + 14 * self.risk])
        self.assertEqual(r["reason"], "end_of_data")
        self.assertAlmostEqual(r["r"], 14.0, places=2)

    def test_exit_at_the_h4_sar_point(self):
        ctx = H.prepare(trend_h1(400, drift=0.0005))
        risk, entry = 0.001, 1.2
        ctx.lvl[len(ctx.h4)] = entry + 2.5 * risk     # the SAR has climbed to +2.5R (above the +2R lock)
        t0 = ctx.h4[-1].close_time + 60
        sig = Signal("BUY", t0, 0, entry, entry - risk)
        m1 = m1_path(t0, entry, [entry + 6 * risk, entry + 1 * risk])
        r = H.simulate(ctx, sig, m1, [c.t for c in m1], t0 + 8 * 3600)
        self.assertEqual(r["reason"], "sar")
        self.assertAlmostEqual(r["r"], 2.5, places=2)

    def test_h4_trend_already_turned_when_it_becomes_stable_closes_at_once(self):
        ctx = H.prepare(trend_h1(400, drift=0.0005))
        risk, entry = 0.001, 1.2
        ctx.lvl[len(ctx.h4)] = entry + 10 * risk      # the SAR is above the price: the H4 trend has turned
        t0 = ctx.h4[-1].close_time + 60
        sig = Signal("BUY", t0, 0, entry, entry - risk)
        m1 = m1_path(t0, entry, [entry + 6 * risk])
        r = H.simulate(ctx, sig, m1, [c.t for c in m1], t0 + 8 * 3600)
        self.assertEqual(r["reason"], "sar")
        self.assertLess(r["r"], 3.5)

    def test_sell_is_the_mirror(self):
        ctx = H.prepare(trend_h1(400, drift=-0.0005))
        t0 = ctx.h4[-1].close_time + 60
        entry = ctx.lvl[len(ctx.h4)] - 0.002             # below the SAR level (a down-trend)
        sig = Signal("SELL", t0, 0, entry, entry + self.risk)
        m1 = m1_path(t0, entry, [entry - 6 * self.risk, entry - 1.5 * self.risk])
        r = H.simulate(ctx, sig, m1, [c.t for c in m1], t0 + 8 * 3600)
        self.assertEqual(r["reason"], "floor")
        self.assertAlmostEqual(r["r"], 2.0, places=3)

    def test_same_as_the_old_judgement_until_stable(self):
        random.seed(11)
        n = 0
        for _ in range(200):
            d = random.choice(["BUY", "SELL"])
            risk = 0.001
            sig = Signal(d, self.t0, 0, 1.1, 1.1 - risk if d == "BUY" else 1.1 + risk)
            p, m1 = 1.1, []
            for i in range(900):
                o = p
                c = o + random.gauss(0, 0.00012)
                m1.append(Candle(self.t0 + 60 * i, o, max(o, c) + 0.00004, min(o, c) - 0.00004, c, 60))
                p = c
            r = H.simulate(self.ctx, sig, m1, [c.t for c in m1], self.day_end)
            if r["stable"]:
                continue
            n += 1
            old = R.simulate(sig, [c for c in m1 if c.close_time <= self.day_end], self.day_end, 0.0001)
            self.assertAlmostEqual(old, r["r"], places=9)
        self.assertGreater(n, 100)

    def test_max_days_closes_the_runner(self):
        ctx = H.prepare(trend_h1(400, drift=0.0005), {"max_days": 1})
        sig = Signal("BUY", self.t0, 0, self.entry, self.entry - self.risk)
        m1 = m1_path(self.t0, self.entry, [self.entry + 10 * self.risk], step=0.00001)
        m1 += [Candle(m1[-1].t + 60 * (i + 1), m1[-1].c, m1[-1].c, m1[-1].c, m1[-1].c, 60) for i in range(3 * 1440)]
        r = H.simulate(ctx, sig, m1, [c.t for c in m1], self.day_end)
        self.assertTrue(r["stable"])
        self.assertIn(r["reason"], ("end_of_data", "sar", "floor"))
        self.assertLessEqual(r["days"], 1.01)

    def test_config_is_checked(self):
        with self.assertRaises(ValueError):
            H.config({"floor_r": 3.0, "stable_r": 3.0})
        with self.assertRaises(ValueError):
            H.config({"typo": 1})


class Labels(unittest.TestCase):
    def test_label_beside_the_name(self):
        g = Signal("BUY", 1000, 0, 1.0, 0.99)
        self.assertEqual(R.name_with_label("USDCAD", g), "USDCAD")
        g.info["long_term"] = False
        self.assertEqual(R.name_with_label("USDCAD", g), "USDCAD")
        g.info["long_term"] = True
        self.assertEqual(R.name_with_label("USDCAD", g), "USDCAD (پتانسیل بلندمدت)")


if __name__ == "__main__":
    unittest.main()
