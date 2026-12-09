"""Tests for strategy.py using synthetic candles. Run: python -m unittest -v"""
import calendar
import unittest

import strategy as S
from strategy import Candle


def ts(y, mo, d, h=0, mi=0):
    return calendar.timegm((y, mo, d, h, mi, 0))


def from_closes(start, dur, closes, pad=0.1, first_open=None):
    out = []
    prev = closes[0] if first_open is None else first_open
    for i, c in enumerate(closes):
        o = prev
        out.append(Candle(start + i * dur, o, max(o, c) + pad, min(o, c) - pad, c, dur))
        prev = c
    return out


def mirror(cs, center=200.0):
    return [Candle(c.t, center - c.o, center - c.l, center - c.h, center - c.c, c.dur) for c in cs]


T0 = ts(2026, 12, 7, 6, 0)  # Monday 06:00 UTC (08:00 Sofia)

# M15 closes: steady fall, bounce, a tooth (RSI falls after rising), small rise, break above the tooth zone
M15_CLOSES = [100, 99.5, 99, 98.5, 98, 97.5, 98.0, 98.6, 98.2, 98.0, 98.15, 99.0]


def base_h2_down():
    # five falling H2 candles -> MFI(1) = 0 -> BUY allowed. Last one closes at T0.
    return from_closes(T0 - 5 * S.H2, S.H2, [100, 99, 98, 97, 96])


def base_m15():
    return from_closes(T0, S.M15, M15_CLOSES)


def buy_m2_closes(tail=None):
    """M2 closes for the BUY scenario. Flat noisy candles until the M15 break close
    (T0 + 3 h = 90 candles), then: a rally above the bands, a pullback that reaches the
    lower band (touch), then a jump that closes above the upper band (entry candle,
    index 102), then one more rise (index 103)."""
    pre = [100 + 0.3 * (1 if i % 2 else -1) for i in range(90)]
    post = [100.8, 101.4, 101.9, 101.8, 101.3, 100.7, 100.0, 99.4, 99.0, 98.9, 99.3, 100.2,
            101.2, 102.4]
    return pre + post + (tail or [])


def buy_scenario(upto=None, tail=None):
    cs = from_closes(T0, S.M2, buy_m2_closes(tail))
    return base_h2_down(), base_m15(), cs if upto is None else cs[:upto]


ENTRY_A = T0 + 103 * S.M2  # close time of the entry candle in mode A (index 102)
ENTRY_B = T0 + 104 * S.M2  # close time of the signal candle in mode B (index 103)


class IndicatorTests(unittest.TestCase):
    def test_bollinger_matches_hand_values(self):
        mid, up, lo = S.bollinger([1, 2, 3, 4], 3, 1.0)
        self.assertEqual(mid[:2], [None, None])
        self.assertAlmostEqual(mid[2], 2.0)
        sd = (2.0 / 3.0) ** 0.5  # population standard deviation, like MetaTrader 5
        self.assertAlmostEqual(up[2], 2.0 + sd)
        self.assertAlmostEqual(lo[3], 3.0 - sd)

    def test_mfi_period_one(self):
        h2 = from_closes(0, S.H2, [10, 11, 12, 11, 10, 12])
        self.assertEqual(S.mfi1_states(h2), [None, 100, 100, 0, 0, 100])

    def test_rsi_period_two_hand_values(self):
        r = S.rsi_mt5([100, 99.5, 99, 98.5, 98, 97.5, 98.0, 98.6, 98.2], 2)
        self.assertEqual(r[:2], [None, None])
        self.assertAlmostEqual(r[2], 0.0)
        self.assertAlmostEqual(r[6], 50.0)
        self.assertAlmostEqual(r[7], 100 - 100 / (1 + 0.425 / 0.125), places=6)

    def test_stochastic_small_case(self):
        # K period 3, slowing 1, D period 1 -> classic fast stochastic on closes
        k, d = S.stochastic_mt5([1, 2, 3, 2, 1, 2], 3, 1, 1)
        self.assertEqual(k[:2], [None, None])
        self.assertAlmostEqual(k[2], 100.0)
        self.assertAlmostEqual(k[3], 0.0)
        self.assertAlmostEqual(k[4], 0.0)
        self.assertAlmostEqual(k[5], 100.0)
        self.assertEqual(d, k)

    def test_stochastic_slowing_uses_sums(self):
        closes = [1, 2, 4, 3, 5, 4]
        k, _ = S.stochastic_mt5(closes, 3, 2, 1)
        # bar 3: (3-2)+(4-... ) use brute force
        def lo(i): return min(closes[i - 2 : i + 1])
        def hi(i): return max(closes[i - 2 : i + 1])
        exp = (sum(closes[j] - lo(j) for j in (4, 5))) / (sum(hi(j) - lo(j) for j in (4, 5))) * 100
        self.assertAlmostEqual(k[5], exp)


class TimeTests(unittest.TestCase):
    def test_sofia_offset_winter_summer(self):
        self.assertEqual(S.sofia_offset(ts(2026, 12, 7, 12)), 7200)
        self.assertEqual(S.sofia_offset(ts(2026, 7, 7, 12)), 10800)
        self.assertEqual(S.sofia_offset(ts(2026, 3, 29, 0, 59)), 7200)  # last Sunday of March 2026
        self.assertEqual(S.sofia_offset(ts(2026, 3, 29, 1, 0)), 10800)
        self.assertEqual(S.sofia_offset(ts(2026, 10, 25, 0, 59)), 10800)
        self.assertEqual(S.sofia_offset(ts(2026, 10, 25, 1, 0)), 7200)

    def test_h2_winter_opens_on_even_utc_hours(self):
        # winter: Sofia = UTC+2, so H2 opens at even UTC hours (= 01:30, 03:30 ... Tehran)
        h1 = from_closes(ts(2026, 12, 7, 5), S.H1, [1, 2, 3, 4, 5, 6])
        h2 = S.build_h2(h1)
        self.assertEqual([c.t for c in h2], [ts(2026, 12, 7, 4), ts(2026, 12, 7, 6), ts(2026, 12, 7, 8), ts(2026, 12, 7, 10)])
        self.assertEqual(h2[1].o, h1[1].o)
        self.assertEqual(h2[1].c, h1[2].c)
        self.assertEqual(h2[1].h, max(h1[1].h, h1[2].h))

    def test_h2_summer_opens_on_odd_utc_hours(self):
        h1 = from_closes(ts(2026, 7, 7, 5), S.H1, [1, 2, 3, 4, 5, 6])
        h2 = S.build_h2(h1)
        self.assertEqual([c.t for c in h2], [ts(2026, 7, 7, 5), ts(2026, 7, 7, 7), ts(2026, 7, 7, 9)])

    def test_m2_aggregation(self):
        m1 = from_closes(ts(2026, 12, 7, 6), S.M1, [1, 2, 3, 4, 5])
        m2 = S.build_m2(m1)
        self.assertEqual([c.t for c in m2], [ts(2026, 12, 7, 6), ts(2026, 12, 7, 6, 2), ts(2026, 12, 7, 6, 4)])
        self.assertEqual(m2[0].c, 2)
        self.assertEqual(m2[2].c, 5)

    def test_closed_only(self):
        m1 = from_closes(100 * 60, S.M1, [1, 2, 3])
        self.assertEqual(len(S.closed_only(m1, 100 * 60 + 61)), 1)


class EngineTests(unittest.TestCase):
    def kinds(self, r):
        return [e[1] for e in r.log]

    def test_h2_direction(self):
        r = S.run_engine(base_h2_down(), [], [])
        self.assertEqual((r.direction, r.mode), ("BUY", "M15"))
        up = from_closes(T0 - 5 * S.H2, S.H2, [96, 97, 98, 99, 100])
        self.assertEqual(S.run_engine(up, [], []).direction, "SELL")

    def test_waits_for_h2(self):
        self.assertEqual(S.run_engine([], base_m15(), []).mode, "WAIT_H2")

    def test_tooth_and_break_enter_m2(self):
        r = S.run_engine(base_h2_down(), base_m15(), [])
        self.assertIn("TOOTH", self.kinds(r))
        self.assertEqual(self.kinds(r).count("M15_BREAK"), 1)
        self.assertEqual(r.mode, "M2")
        self.assertEqual(r.need_m2_from, T0 + 11 * S.M15 - S.M2_WARMUP_SECONDS)

    def test_no_break_when_close_stays_inside(self):
        m15 = from_closes(T0, S.M15, M15_CLOSES[:11])
        r = S.run_engine(base_h2_down(), m15, [])
        self.assertEqual(r.mode, "M15")

    def test_zone_moves_to_newer_tooth(self):
        closes = [100, 99.5, 99, 98.5, 98, 97.5, 98.0, 98.6, 98.2, 98.0, 98.4, 98.1]
        r = S.run_engine(base_h2_down(), from_closes(T0, S.M15, closes), [])
        self.assertGreaterEqual(self.kinds(r).count("TOOTH"), 2)

    def test_m15_cancel(self):
        h2, m15, cs = buy_scenario(upto=95)
        bad = from_closes(T0 + 12 * S.M15, S.M15, [97.0], first_open=99.0)
        r = S.run_engine(h2, m15 + bad, cs)
        self.assertIn("M15_CANCEL", self.kinds(r))
        self.assertEqual(r.mode, "M15")
        self.assertIsNone(r.need_m2_from)

    def test_no_signal_before_touch(self):
        h2, m15, cs = buy_scenario(upto=97)  # rally and pullback not yet at the lower band
        r = S.run_engine(h2, m15, cs)
        self.assertEqual(r.signals, [])
        self.assertNotIn("TOUCH", self.kinds(r))

    def test_signal_on_break_of_entry_candle_range(self):
        h2, m15, cs = buy_scenario()
        r = S.run_engine(h2, m15, cs)
        self.assertEqual([s.time for s in r.signals], [ENTRY_B])
        sig = r.signals[0]
        self.assertEqual(sig.direction, "BUY")
        self.assertLess(sig.stop, sig.entry)
        for key in ("h2", "tooth", "touch", "cross", "signal"):
            self.assertIn(key, sig.info)
        self.assertEqual(sig.info["signal"], ENTRY_B - S.M2)
        self.assertEqual(sig.info["cross"], ENTRY_A - S.M2)
        self.assertEqual(r.mode, "M15")
        self.assertIsNone(r.need_m2_from)

    def test_waits_for_break_of_entry_candle_range(self):
        h2, m15, cs = buy_scenario(upto=103)  # entry candle (index 102) is the last one
        r = S.run_engine(h2, m15, cs)
        self.assertEqual(r.signals, [])
        self.assertIn("CROSS", self.kinds(r))
        h2, m15, cs = buy_scenario()
        r = S.run_engine(h2, m15, cs)
        self.assertEqual([s.time for s in r.signals], [ENTRY_B])

    def test_drops_entry_candle_when_the_other_side_breaks(self):
        # after the entry candle (101.2) a candle closes below its low -> dropped; later a new
        # entry candle appears and its high is finally broken
        h2, m15, cs = buy_scenario(upto=103)
        tail = [99.9, 101.6, 102.9]
        cs = from_closes(T0, S.M2, buy_m2_closes()[:103] + tail)
        r = S.run_engine(h2, m15, cs)
        self.assertIn("CROSS_DROPPED", self.kinds(r))
        self.assertEqual(len(r.signals), 1)
        self.assertEqual(r.signals[0].time, T0 + 106 * S.M2)

    def test_sell_is_exact_mirror_of_buy(self):
        h2, m15, cs = buy_scenario()
        buy = S.run_engine(h2, m15, cs)
        sell = S.run_engine(mirror(h2), mirror(m15), mirror(cs))
        self.assertEqual(len(buy.signals), 1)
        self.assertEqual(len(sell.signals), 1)
        self.assertEqual(sell.signals[0].direction, "SELL")
        self.assertEqual(sell.signals[0].time, buy.signals[0].time)
        self.assertEqual([(e[0], e[1]) for e in buy.log], [(e[0], e[1]) for e in sell.log])

    def test_no_lookahead_and_deterministic(self):
        h2, m15, cs = buy_scenario()
        full = S.run_engine(h2, m15, cs)
        self.assertEqual([s.time for s in full.signals], [s.time for s in S.run_engine(h2, m15, cs).signals])
        cut = S.run_engine(h2, m15, cs[:103])  # the signal candle is not there yet
        self.assertEqual(cut.signals, [])
        self.assertEqual([e for e in cut.log if e[0] <= cs[102].close_time],
                         [e for e in full.log if e[0] <= cs[102].close_time])

    FLIP_UP = lambda self, start: Candle(start, 96, 101.1, 95.9, 101, S.H2)
    FLIP_DOWN = lambda self, start: Candle(start, 101, 101.1, 94.9, 95, S.H2)

    def test_h2_flip_keeps_running_setup_and_adds_opposite(self):
        h2, m15, cs = buy_scenario()
        # H2 candle closing at T0 + 3.2 h: after the M15 break (3 h), before the entry (3.43 h)
        r = S.run_engine(h2 + [self.FLIP_UP(T0 + 4320)], m15, cs)
        self.assertEqual(r.direction, "SELL")  # live direction now
        self.assertIn("H2_FLIP", self.kinds(r))
        self.assertEqual([s.direction for s in r.signals], ["BUY"])  # the running setup finished
        self.assertIn("OPPOSITE_RESET", self.kinds(r))  # first signal wins

    def test_returning_to_a_direction_restarts_its_setup(self):
        h2, m15, cs = buy_scenario()
        up = self.FLIP_UP(T0 - 3600)  # closes T0 + 1 h
        down = self.FLIP_DOWN(T0 + 4680)  # closes T0 + 3.3 h, before the entry candle
        r = S.run_engine(h2 + [up, down], m15, cs)
        self.assertEqual(r.direction, "BUY")
        self.assertEqual(r.signals, [])  # the BUY setup was restarted from zero at 3.3 h

    def test_day_start_forgets_everything_before(self):
        h2, m15, cs = buy_scenario()
        r = S.run_engine(h2, m15, cs, start_time=T0 + 4 * 3600)
        self.assertEqual(r.signals, [])
        self.assertEqual(r.direction, "BUY")
        self.assertEqual(r.mode, "M15")
        self.assertIn("DAY_START", self.kinds(r))
        self.assertNotIn("M15_BREAK", self.kinds(r))

    def test_day_start_before_everything_changes_nothing(self):
        h2, m15, cs = buy_scenario()
        a = S.run_engine(h2, m15, cs)
        b = S.run_engine(h2, m15, cs, start_time=T0)
        self.assertEqual([x.time for x in a.signals], [x.time for x in b.signals])
        self.assertEqual(len(b.signals), 1)


class MomentumFilterTests(unittest.TestCase):
    def _c(self, t, o, h, l, c):
        return S.Candle(t, o, h, l, c, 120)

    def test_filter_off_always_true(self):
        m2 = [self._c(i * 120, 1, 1.1, 0.9, 1) for i in range(3)]
        self.assertTrue(S.momentum_ok(m2, 2, "SELL"))

    def test_body_and_close_rules_sell(self):
        base = [self._c(i * 120, 1.0, 1.01, 0.99, 1.001) for i in range(20)]   # body 0.001
        big = self._c(2400, 1.0, 1.0, 0.95, 0.951)       # body 0.049, closes near the low
        self.assertTrue(S.momentum_ok(base + [big], 20, "SELL", body_mult=2, close_frac=0.2))
        small = self._c(2400, 1.0, 1.0, 0.99, 0.9995)    # tiny body
        self.assertFalse(S.momentum_ok(base + [small], 20, "SELL", body_mult=2))
        far = self._c(2400, 1.0, 1.0, 0.95, 0.98)        # closes far from the low
        self.assertFalse(S.momentum_ok(base + [far], 20, "SELL", close_frac=0.2))
        self.assertTrue(S.momentum_ok(base + [far], 20, "BUY", close_frac=0.7))


if __name__ == "__main__":
    unittest.main()
