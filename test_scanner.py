"""End-to-end simulation of scanner.py with fake time, fake data and fake Telegram."""
import unittest

import scanner as SC
import strategy as S
import test_strategy as TS
from strategy import Candle


class FakeClock:
    def __init__(self, t):
        self.t = float(t)

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeTG:
    def __init__(self):
        self.msgs = []

    def send(self, text):
        self.msgs.append(text)
        return True


def split(c, dur):
    h = dur // 2
    return [Candle(c.t, c.o, c.h, c.l, c.o, h), Candle(c.t + h, c.o, c.h, c.l, c.c, h)]


class FakeAPI:
    def __init__(self, clock, h2, m15, m2, broken=None):
        self.clock, self.credits, self.calls = clock, 0, []
        self.data = {
            "1h": [x for c in h2 for x in split(c, S.H2)],
            "15min": m15,
            "1min": [x for c in m2 for x in split(c, S.M2)],
        }
        for k, lst in self.data.items():  # flat candles after the scripted data, like a calm market
            d = lst[-1].dur
            last = lst[-1]
            lst.extend(Candle(last.t + d * (i + 1), last.c, last.c, last.c, last.c, d) for i in range(5000 if k == "1min" else 400 if k == "15min" else 100))
        self.broken = broken or (lambda sym, interval, now: False)

    def candles(self, symbol, interval, size):
        now = self.clock.time()
        self.credits += 1
        self.calls.append((now, symbol, interval))
        if self.broken(symbol, interval, now):
            raise RuntimeError("simulated outage")
        return [c for c in self.data[interval] if c.t <= now][-size:]


def build_data(with_signal=True):
    t = TS.EngineTests()
    t.assertIsNotNone = lambda x, m=None: None
    extra = None
    if with_signal:
        def extra(cs, cross):
            lo, hi = TS.extreme_zone_buy(cs, cross)
            mid = (lo + hi) / 2
            return t.tail(cs, [mid, mid, hi + 0.2])
    h2, m15, cs, cross = t.full_buy(extra)
    return h2, m15, cs


class ScannerSimulation(unittest.TestCase):
    def run_sim(self, with_signal=True, broken=None, origin_shift=2.5 * 3600, length=3 * 3600):
        h2, m15, cs = build_data(with_signal)
        start = TS.T0 + origin_shift
        clock = FakeClock(start)
        api = FakeAPI(clock, h2, m15, cs, broken)
        tg = FakeTG()
        sc = SC.Scanner(api, tg, clock, int(start), int(start + 10 * 3600), int(start + length))
        sc.run()
        return sc, api, tg

    def test_one_alert_per_symbol_and_no_repeat(self):
        sc, api, tg = self.run_sim()
        alerts = [m for m in tg.msgs if "آماده باش" in m]
        self.assertEqual(len(alerts), 5, tg.msgs)
        self.assertTrue(all("خرید" in m for m in alerts))
        self.assertTrue(any("EURUSD" in m for m in alerts) and any("XAUUSD" in m for m in alerts))
        self.assertTrue(tg.msgs[0].startswith("✅ اسکنر روشن شد"))

    def test_no_signal_no_alert(self):
        sc, api, tg = self.run_sim(with_signal=False)
        self.assertFalse([m for m in tg.msgs if "آماده باش" in m])

    def test_old_signal_before_origin_not_alerted(self):
        # scanner starts after the signal already happened
        sc, api, tg = self.run_sim(origin_shift=5 * 3600, length=3600)
        self.assertFalse([m for m in tg.msgs if "آماده باش" in m])

    def test_rate_limit_respected(self):
        clock = FakeClock(1_800_000_000)
        td = SC.TwelveData("k", clock)
        stamps = []
        orig = SC._http
        SC._http = lambda url, **kw: (stamps.append(clock.time()) or {"values": []})
        try:
            for _ in range(40):
                td.candles("EUR/USD", "1min", 5)
        finally:
            SC._http = orig
        for t in stamps:
            self.assertLessEqual(len([x for x in stamps if t - 60 < x <= t]), SC.RATE_PER_MIN)

    def test_outage_warning_and_recovery(self):
        out = lambda sym, itv, now: sym == "EUR/USD" and TS.T0 + 2.5 * 3600 + 400 < now < TS.T0 + 2.5 * 3600 + 2500
        sc, api, tg = self.run_sim(broken=out)
        self.assertTrue(any("مشکل در دریافت داده EURUSD" in m for m in tg.msgs), tg.msgs)
        self.assertTrue(any("دوباره برقرار" in m for m in tg.msgs))

    def test_credit_budget(self):
        sc, api, tg = self.run_sim()
        print("credits used in 3 hours:", api.credits)
        self.assertLess(api.credits, 300)

    def test_end_message_on_last_shift(self):
        h2, m15, cs = build_data()
        start = TS.T0 + 2.5 * 3600
        clock = FakeClock(start)
        api = FakeAPI(clock, h2, m15, cs)
        tg = FakeTG()
        sc = SC.Scanner(api, tg, clock, int(start), int(start + 3 * 3600), int(start + 3 * 3600))
        sc.run()
        self.assertTrue(tg.msgs[-1].startswith("🏁"))
        self.assertIn("5", tg.msgs[-1])


class TimeWindow(unittest.TestCase):
    def test_tehran_window(self):
        now = TS.ts(2026, 12, 7, 5, 0)  # Monday 08:30 Tehran
        s, e = SC.tehran_day_bounds(now)
        self.assertEqual(SC.tehran_hm(s), "06:00")
        self.assertEqual(SC.tehran_hm(e), "18:00")
        self.assertEqual(SC.tehran_weekday(now), 0)
        self.assertEqual(SC.tehran_weekday(TS.ts(2026, 12, 12, 12)), 5)  # Saturday


if __name__ == "__main__":
    unittest.main()
