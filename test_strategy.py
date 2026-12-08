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


def base_m2_until_cross():
    """M2 candles: fall (K=0), rise, then slow fall until K crosses below D.
    Returns (candles, index_of_cross_candle)."""
    n_pre = 90  # up to the M15 break close = T0 + 12 * 900 = T0 + 90 * 120
    closes = [100 - 0.02 * i for i in range(n_pre)]
    last = closes[-1]
    closes += [last + 0.05 * (i + 1) for i in range(30)]
    peak = closes[-1]
    closes += [peak - 0.01 * (i + 1) for i in range(40)]
    cs = from_closes(T0, S.M2, closes)
    k, d = S.stochastic_mt5([c.c for c in cs])
    break_close = T0 + 12 * S.M15
    cross = None
    for i in range(1, len(cs)):
        if cs[i].t < break_close or None in (k[i], d[i], k[i - 1], d[i - 1]):
            continue
        if k[i - 1] >= d[i - 1] and k[i] < d[i]:
            cross = i
            break
    return cs, cross


def extreme_zone_buy(cs, upto):
    break_open = T0 + 11 * S.M15
    best = None
    for c in cs[: upto + 1]:
        if c.t >= break_open and (best is None or c.h > best.h):
            best = c
    return best.l, best.h


class IndicatorTests(unittest.TestCase):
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
    def full_buy(self, extra=None):
        h2, m15 = base_h2_down(), base_m15()
        m2, cross = base_m2_until_cross()
        self.assertIsNotNone(cross, "test data must contain a cross")
        cs = m2[: cross + 1]
        if extra:
            cs = cs + extra(cs, cross)
        return h2, m15, cs, cross

    def tail(self, cs, closes):
        start = cs[-1].t + S.M2
        return from_closes(start, S.M2, closes, first_open=cs[-1].c)

    def test_h2_direction(self):
        r = S.run_engine(base_h2_down(), [], [])
        self.assertEqual((r.direction, r.mode), ("BUY", "M15"))
        up = from_closes(T0 - 5 * S.H2, S.H2, [96, 97, 98, 99, 100])
        r = S.run_engine(up, [], [])
        self.assertEqual(r.direction, "SELL")

    def test_waits_for_h2(self):
        r = S.run_engine([], base_m15(), [])
        self.assertEqual(r.mode, "WAIT_H2")

    def test_tooth_and_break_enter_m2(self):
        r = S.run_engine(base_h2_down(), base_m15(), [])
        kinds = [e[1] for e in r.log]
        self.assertIn("TOOTH", kinds)
        self.assertEqual(kinds.count("M15_BREAK"), 1)
        self.assertEqual(r.mode, "M2_CROSS")
        self.assertEqual(r.need_m2_from, T0 + 11 * S.M15 - S.M2_WARMUP_SECONDS)

    def test_no_break_when_close_stays_inside(self):
        m15 = from_closes(T0, S.M15, M15_CLOSES[:11])  # without the last breaking candle
        r = S.run_engine(base_h2_down(), m15, [])
        self.assertEqual(r.mode, "M15")

    def test_zone_moves_to_newer_tooth(self):
        closes = [100, 99.5, 99, 98.5, 98, 97.5, 98.0, 98.6, 98.2, 98.0, 98.4, 98.1]
        r = S.run_engine(base_h2_down(), from_closes(T0, S.M15, closes), [])
        teeth = [e for e in r.log if e[1] == "TOOTH"]
        self.assertGreaterEqual(len(teeth), 2)

    def test_cross_found_and_green_zone(self):
        h2, m15, cs, cross = self.full_buy()
        r = S.run_engine(h2, m15, cs)
        crosses = [e for e in r.log if e[1] == "CROSS"]
        self.assertEqual(len(crosses), 1)
        self.assertEqual(crosses[0][0], cs[cross].close_time)
        lo, hi = extreme_zone_buy(cs, cross)
        self.assertIn(f"green=({lo}, {hi})", crosses[0][2])
        self.assertEqual(r.mode, "M2_BREAK")
        self.assertEqual(r.signals, [])

    def test_signal_when_m2_closes_above_green(self):
        def extra(cs, cross):
            lo, hi = extreme_zone_buy(cs, cross)
            mid = (lo + hi) / 2
            return self.tail(cs, [mid, mid, hi + 0.2])

        h2, m15, cs, cross = self.full_buy(extra)
        r = S.run_engine(h2, m15, cs)
        self.assertEqual(len(r.signals), 1)
        sig = r.signals[0]
        self.assertEqual((sig.direction, sig.time), ("BUY", cs[-1].close_time))
        self.assertEqual(r.mode, "M15")  # back to waiting for a new break: no repeated alerts

    def test_m2_invalid_when_close_below_green(self):
        def extra(cs, cross):
            lo, hi = extreme_zone_buy(cs, cross)
            return self.tail(cs, [(lo + hi) / 2, lo - 0.2, hi + 1.0])

        h2, m15, cs, cross = self.full_buy(extra)
        r = S.run_engine(h2, m15, cs)
        kinds = [e[1] for e in r.log]
        self.assertIn("M2_INVALID", kinds)
        self.assertEqual(r.signals, [])  # the later strong candle must not give a signal
        self.assertEqual(r.mode, "M15")

    def test_only_close_counts_not_wick(self):
        def extra(cs, cross):
            lo, hi = extreme_zone_buy(cs, cross)
            mid = (lo + hi) / 2
            tail = self.tail(cs, [mid])
            c = tail[0]
            tail[0] = Candle(c.t, c.o, hi + 5, lo - 5, mid, c.dur)  # huge wicks, close inside
            return tail

        h2, m15, cs, cross = self.full_buy(extra)
        r = S.run_engine(h2, m15, cs)
        self.assertEqual(r.signals, [])
        self.assertEqual(r.mode, "M2_BREAK")

    def test_m15_cancel_cancels_m2(self):
        h2, m15, cs, cross = self.full_buy()
        # M15 candle closing below the broken zone's low (98.1) cancels the M15 layer
        bad = from_closes(T0 + 12 * S.M15, S.M15, [97.0], first_open=99.0)
        r = S.run_engine(h2, m15 + bad, cs)
        self.assertIn("M15_CANCEL", [e[1] for e in r.log])
        self.assertEqual(r.mode, "M15")
        self.assertIsNone(r.need_m2_from)

    def test_one_flip_does_not_reset_older_setup(self):
        h2, m15, cs, cross = self.full_buy()
        flip = from_closes(T0, S.H2, [101], first_open=96)  # typical price up -> MFI 100
        r = S.run_engine(h2 + flip, m15, cs)
        self.assertEqual(r.direction, "SELL")  # newest setup follows the new direction
        self.assertIsNotNone(r.need_m2_from)  # the older BUY setup is still alive and reached M2

    def test_previous_setup_survives_one_flip_and_flags_signal(self):
        def extra(cs, cross):
            lo, hi = extreme_zone_buy(cs, cross)
            return self.tail(cs, [(lo + hi) / 2, hi + 0.2])

        h2, m15, cs, cross = self.full_buy(extra)
        # an H2 candle closing at T0 + 3.5 h, after the M15 break (T0 + 3 h) but before the signal
        flip = [Candle(T0 + 5400, 96, 101.1, 95.9, 101, S.H2)]
        r = S.run_engine(h2 + flip, m15, cs)
        kinds = [e[1] for e in r.log]
        self.assertEqual(kinds.count("H2_FLIP"), 2)
        self.assertEqual(len(r.signals), 1)
        self.assertEqual(r.signals[0].direction, "BUY")
        self.assertTrue(r.signals[0].h2_changed)
        self.assertEqual(r.direction, "SELL")
        self.assertEqual(r.mode, "M15")
        self.assertIsNone(r.need_m2_from)  # the kept setup has ended

    def test_previous_setup_survives_one_flip_while_waiting(self):
        h2, m15, cs, cross = self.full_buy()
        flip = [Candle(T0 + 5400, 96, 101.1, 95.9, 101, S.H2)]
        r = S.run_engine(h2 + flip, m15, cs)
        self.assertEqual(r.direction, "SELL")
        self.assertIsNotNone(r.need_m2_from)  # scanner keeps fetching 1-minute data
        self.assertEqual(r.signals, [])

    def test_second_flip_drops_old_setup(self):
        h2, m15, cs, cross = self.full_buy()
        up = Candle(T0 + 5400, 96, 101.1, 95.9, 101, S.H2)       # flip 1 (closes T0+3.5h)
        down = Candle(T0 + 5400 + S.H2, 101, 101.1, 94.9, 95, S.H2)  # flip 2 (closes T0+5.5h)
        r = S.run_engine(h2 + [up, down], m15, cs)
        self.assertEqual(r.direction, "BUY")
        self.assertIsNone(r.need_m2_from)  # the first BUY setup was dropped at the 2nd change
        self.assertEqual(r.signals, [])

    def test_both_directions_can_be_alive(self):
        h2, m15, cs, cross = self.full_buy()
        up = Candle(T0 + 5400, 96, 101.1, 95.9, 101, S.H2)
        r = S.run_engine(h2 + [up], m15, cs)
        self.assertIn("SELL", [e[2][:4] for e in r.log if e[1] == "H2_FLIP"])
        self.assertIsNotNone(r.need_m2_from)

    def test_day_start_forgets_everything_before(self):
        h2, m15, cs, cross = self.full_buy()
        # the whole setup happens after T0, so a day that starts after the M15 break forgets it
        r = S.run_engine(h2, m15, cs, start_time=T0 + 4 * 3600)
        self.assertEqual(r.signals, [])
        self.assertEqual(r.direction, "BUY")  # direction is taken from the last closed H2 candle
        self.assertEqual(r.mode, "M15")
        self.assertIn("DAY_START", [e[1] for e in r.log])
        self.assertNotIn("M15_BREAK", [e[1] for e in r.log])

    def test_day_start_before_everything_changes_nothing(self):
        def extra(cs, cross):
            lo, hi = extreme_zone_buy(cs, cross)
            return self.tail(cs, [(lo + hi) / 2, hi + 0.2])

        h2, m15, cs, cross = self.full_buy(extra)
        a = S.run_engine(h2, m15, cs)
        b = S.run_engine(h2, m15, cs, start_time=T0)
        self.assertEqual([x.time for x in a.signals], [x.time for x in b.signals])
        self.assertEqual(len(b.signals), 1)

    def test_day_start_drops_previous_night_setup(self):
        h2, m15, cs, cross = self.full_buy()
        # the setup began at T0 + 11 * M15 (tooth), the day starts at T0 + 5 * M15: the tooth belongs to the past
        r = S.run_engine(h2, m15, cs, start_time=T0 + 12 * S.M15 - 600)
        self.assertEqual(r.signals, [])
        self.assertNotIn("M15_BREAK", [e[1] for e in r.log])

    def test_sell_is_exact_mirror_of_buy(self):
        def extra(cs, cross):
            lo, hi = extreme_zone_buy(cs, cross)
            return self.tail(cs, [(lo + hi) / 2, hi + 0.2])

        h2, m15, cs, cross = self.full_buy(extra)
        buy = S.run_engine(h2, m15, cs)
        sell = S.run_engine(mirror(h2), mirror(m15), mirror(cs))
        self.assertEqual(len(buy.signals), 1)
        self.assertEqual(len(sell.signals), 1)
        self.assertEqual(sell.signals[0].direction, "SELL")
        self.assertEqual(sell.signals[0].time, buy.signals[0].time)
        self.assertEqual([(e[0], e[1]) for e in buy.log], [(e[0], e[1]) for e in sell.log])

    def test_no_lookahead(self):
        """Cutting the data at any moment must give the same past signals."""

        def extra(cs, cross):
            lo, hi = extreme_zone_buy(cs, cross)
            return self.tail(cs, [(lo + hi) / 2, hi + 0.2])

        h2, m15, cs, cross = self.full_buy(extra)
        full = S.run_engine(h2, m15, cs)
        self.assertEqual(len(full.signals), 1)
        end = cs[-1].close_time
        for cut in range(T0, end + 1, 120):
            part = S.run_engine(
                S.closed_only(h2, cut), S.closed_only(m15, cut), S.closed_only(cs, cut)
            )
            expected = [s.time for s in full.signals if s.time <= cut]
            self.assertEqual([s.time for s in part.signals], expected, f"cut={cut}")
            # the log of the cut run is a prefix of the full log
            self.assertEqual(part.log, full.log[: len(part.log)], f"cut={cut}")

    def test_rerun_is_deterministic(self):
        h2, m15, cs, cross = self.full_buy()
        a = S.run_engine(h2, m15, cs)
        b = S.run_engine(h2, m15, cs)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
