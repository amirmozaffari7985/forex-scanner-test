"""End-to-end simulation of scanner.py with fake time, fake data and fake Telegram."""
import unittest

import scanner as SC
import engine as S
import layer_m2_bollinger as B

S.layer_m2 = B  # these tests describe the previous Bollinger rules of layer 3 (new layer: test_layer_m2.py)
import test_strategy as TS
from engine import Candle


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

    def candles(self, symbol, interval, size, end=None):
        now = self.clock.time() if end is None else end
        self.credits += 1
        self.calls.append((self.clock.time(), symbol, interval))
        if self.broken(symbol, interval, now):
            raise RuntimeError("simulated outage")
        return [c for c in self.data[interval] if c.t <= now][-size:]


def build_data(with_signal=True):
    """BUY scenario of test_strategy: the entry candle closes at T0 + 3 h 26 min."""
    h2, m15, cs = TS.buy_scenario(upto=None if with_signal else 97)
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
        alerts = [m for m in tg.msgs if "ستاپ خرید" in m]
        self.assertEqual(len(alerts), 5, tg.msgs)
        self.assertTrue(all(m.startswith("ستاپ خرید ↗️") for m in alerts))
        self.assertTrue(any("EURUSD" in m for m in alerts) and any("XAUUSD" in m for m in alerts))
        self.assertTrue(tg.msgs[0].startswith("✅ اسکنر روشن شد"))
        self.assertNotIn("آماده باش", " ".join(tg.msgs))

    def test_no_signal_no_alert(self):
        sc, api, tg = self.run_sim(with_signal=False)
        self.assertFalse([m for m in tg.msgs if "ستاپ خرید" in m])

    def test_old_signal_before_origin_not_alerted(self):
        # scanner starts after the signal already happened
        sc, api, tg = self.run_sim(origin_shift=5 * 3600, length=3600)
        self.assertFalse([m for m in tg.msgs if "ستاپ خرید" in m])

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
        end_msgs = [m for m in tg.msgs if m.startswith("🏁")]
        self.assertTrue(end_msgs)
        self.assertIn("5", end_msgs[0])


class StatusAndCredits(unittest.TestCase):
    def run_day(self, shift_len):
        h2, m15, cs = build_data()
        start = TS.T0 + 2.5 * 3600
        end = start + 4 * 3600
        clock = FakeClock(start)
        api = FakeAPI(clock, h2, m15, cs)
        tg = FakeTG()
        sc = SC.Scanner(api, tg, clock, int(start), int(end), int(end))
        sc.run()
        return sc, api, tg

    def test_status_message_before_the_end(self):
        sc, api, tg = self.run_day(4 * 3600)
        st = [m for m in tg.msgs if m.startswith("📋")]
        self.assertEqual(len(st), 1, tg.msgs)
        self.assertIn("EURUSD", st[0])
        self.assertIn("باز", st[0])
        # the status comes before the final report
        self.assertLess(tg.msgs.index(st[0]), max(i for i, m in enumerate(tg.msgs) if m.startswith("📊")))

    def test_status_text_cases(self):
        import report as R
        sig = S.Signal("SELL", 1000, 0, 1.1000, 1.1010)
        base = {"risk_pips": 10, "candles": 5, "mfe_r": 0.0, "end_r": 0.0, "realized_r": 0.0}
        self.assertIn("حد ضرر خورد", R.status_text("X", sig, {**base, "cls": "FAIL", "trade": "SL", "realized_r": -1.0}))
        self.assertIn("به هدف ۳R", R.status_text("X", sig, {**base, "cls": "USEFUL", "trade": "TP", "realized_r": 3.0}))
        self.assertIn("برگشت", R.status_text("X", sig, {**base, "cls": "NEUTRAL", "trade": "BE", "mfe_r": 1.4}))
        self.assertIn("الان در سود", R.status_text("X", sig, {**base, "cls": "OPEN", "trade": "OPEN", "end_r": 0.4}))
        self.assertIn("الان در ضرر", R.status_text("X", sig, {**base, "cls": "OPEN", "trade": "OPEN", "end_r": -0.4}))
        self.assertIn("حد ضرر روی ورود", R.status_text("X", sig, {**base, "cls": "NEUTRAL", "trade": "OPEN", "mfe_r": 1.5, "end_r": 1.2}))

    def test_credits_reserve_keeps_the_final_report(self):
        h2, m15, cs = build_data()
        start = TS.T0 + 2.5 * 3600
        end = start + 4 * 3600
        clock = FakeClock(start)
        api = FakeAPI(clock, h2, m15, cs)
        api.credits = SC.DAILY_LIMIT - SC.CREDIT_RESERVE - 3   # almost at the reserve already
        tg = FakeTG()
        SC.Scanner(api, tg, clock, int(start), int(end), int(end)).run()
        self.assertTrue(any("رو به پایان" in m for m in tg.msgs), tg.msgs)
        self.assertTrue(any(m.startswith("📊") for m in tg.msgs))
        self.assertLessEqual(api.credits, SC.DAILY_LIMIT)

    def test_credits_are_carried_to_the_next_shift(self):
        calls = []
        orig = SC.github_api
        SC.github_api = lambda path, method="GET", body=None: calls.append(body)
        try:
            h2, m15, cs = build_data()
            start = TS.T0 + 2.5 * 3600
            clock = FakeClock(start)
            api = FakeAPI(clock, h2, m15, cs)
            api.credits = 100
            SC.Scanner(api, FakeTG(), clock, int(start), int(start + 10 * 3600), int(start + 600)).run()
        finally:
            SC.github_api = orig
        self.assertTrue(calls and int(calls[0]["inputs"]["credits"]) >= 100)


class TimeWindow(unittest.TestCase):
    def test_tehran_window(self):
        now = TS.ts(2026, 12, 7, 5, 0)  # Monday 08:30 Tehran
        s, e = SC.tehran_day_bounds(now)
        self.assertEqual(SC.tehran_hm(s), "08:00")
        self.assertEqual(SC.tehran_hm(e), "21:30")
        self.assertEqual(SC.tehran_weekday(now), 0)
        self.assertEqual(SC.tehran_weekday(TS.ts(2026, 12, 12, 12)), 5)  # Saturday


if __name__ == "__main__":
    unittest.main()


class ReportTests(unittest.TestCase):
    def sig(self, d, entry, stop):
        return S.Signal(d, 1000, 0, entry, stop)

    def m1(self, rows):
        return [Candle(1000 + 60 * i, o, h, l, c, 60) for i, (o, h, l, c) in enumerate(rows)]

    def J(self, d, entry, stop, rows):
        import report as R
        return R.judge(self.sig(d, entry, stop), self.m1(rows), 10**6, 0.0001)

    def test_fail_when_stop_first(self):
        j = self.J("BUY", 1.1000, 1.0990, [(1.1, 1.1004, 1.0989, 1.0990), (1.1, 1.1050, 1.1, 1.1050)])
        self.assertEqual((j["cls"], j["trade"], j["realized_r"]), ("FAIL", "SL", -1.0))
        self.assertAlmostEqual(j["risk_pips"], 10.0)

    def test_neutral_after_one_r_then_back_to_entry(self):
        j = self.J("BUY", 1.1000, 1.0990, [(1.1, 1.1012, 1.0995, 1.1010), (1.1010, 1.1011, 1.0999, 1.1000), (1.1, 1.1100, 1.1, 1.11)])
        self.assertEqual((j["cls"], j["trade"], j["realized_r"]), ("NEUTRAL", "BE", 0.0))

    def test_useful_two_r_and_tp_three_r(self):
        j = self.J("SELL", 1.1000, 1.1010, [(1.1, 1.1001, 1.0979, 1.0980), (1.098, 1.0985, 1.0968, 1.0970)])
        self.assertEqual((j["cls"], j["trade"], j["realized_r"]), ("USEFUL", "TP", 3.0))

    def test_excellent_four_r(self):
        j = self.J("BUY", 1.1000, 1.0990, [(1.1, 1.1045, 1.0999, 1.1040), (1.104, 1.1050, 1.1030, 1.1040)])
        self.assertEqual((j["cls"], j["trade"], j["realized_r"]), ("EXCELLENT", "TP", 3.0))

    def test_open_and_pip_sizes(self):
        import report as R
        j = self.J("BUY", 1.1000, 1.0990, [(1.1, 1.1003, 1.0996, 1.1001)])
        self.assertEqual(j["cls"], "OPEN")
        self.assertEqual((R.pip_size("EURJPY"), R.pip_size("XAUUSD"), R.pip_size("EURUSD")), (0.01, 0.1, 0.0001))

    def test_fractal_stop(self):
        lows = [5, 4, 3, 4, 5, 6, 7]
        cs = [Candle(i * 120, l + 1, l + 2, l, l + 1, 120) for i, l in enumerate(lows)]
        self.assertEqual(B.fractal_stop(cs, 6, "BUY", 8.0), 3)
        self.assertIsNone(B.fractal_stop(cs, 3, "BUY", 8.0))  # fractal not confirmed yet
        highs = [5, 6, 7, 6, 5, 4, 3]
        cs = [Candle(i * 120, h - 1, h, h - 2, h - 1, 120) for i, h in enumerate(highs)]
        self.assertEqual(B.fractal_stop(cs, 6, "SELL", 2.0), 7)

    def test_final_report_sent(self):
        h2, m15, cs = build_data()
        start = TS.T0 + 2.5 * 3600
        end = TS.T0 + 6 * 3600
        clock = FakeClock(start)
        api = FakeAPI(clock, h2, m15, cs)
        tg = FakeTG()
        sc = SC.Scanner(api, tg, clock, int(start), int(end), int(end))
        sc.run()
        rep = [m for m in tg.msgs if m.startswith("📊")]
        self.assertTrue(rep, tg.msgs)
        self.assertIn("EURUSD", rep[0])
        self.assertIn("(H2) - ↘️", rep[0])
        self.assertIn("(M15) -", rep[0])
        self.assertIn("(M2) -", rep[0])
        self.assertIn("کل معامله‌ها: 5", rep[0])
        self.assertIn("2026/12/07" + "-" * 50, rep[0])
        self.assertNotIn("ارزیابی:", rep[0])


class LongTermLabel(unittest.TestCase):
    def test_alert_and_report_show_the_label_for_h4_aligned_trades(self):
        import layer_h4
        orig = layer_h4.potential
        layer_h4.potential = lambda ctx, d, e, t: True
        try:
            h2, m15, cs = build_data()
            start = TS.T0 + 2.5 * 3600
            end = start + 4 * 3600
            clock = FakeClock(start)
            tg = FakeTG()
            SC.Scanner(FakeAPI(clock, h2, m15, cs), tg, clock, int(start), int(end), int(end)).run()
        finally:
            layer_h4.potential = orig
        alert = [m for m in tg.msgs if "ستاپ خرید" in m or "ستاپ فروش" in m][0]
        self.assertIn("EURUSD (پتانسیل بلندمدت)", alert)
        rep = [m for m in tg.msgs if m.startswith("📊")][0]
        self.assertIn("EURUSD (پتانسیل بلندمدت)", rep)

    def test_no_label_when_the_trade_goes_against_h4(self):
        import layer_h4
        orig = layer_h4.potential
        layer_h4.potential = lambda ctx, d, e, t: False
        try:
            h2, m15, cs = build_data()
            start = TS.T0 + 2.5 * 3600
            clock = FakeClock(start)
            tg = FakeTG()
            SC.Scanner(FakeAPI(clock, h2, m15, cs), tg, clock, int(start), int(start + 4 * 3600),
                       int(start + 4 * 3600)).run()
        finally:
            layer_h4.potential = orig
        self.assertFalse(any("پتانسیل بلندمدت" in m for m in tg.msgs))


class DetailsAndBacktest(unittest.TestCase):
    def test_alert_contains_candle_details(self):
        h2, m15, cs = build_data()
        start = TS.T0 + 2.5 * 3600
        clock = FakeClock(start)
        tg = FakeTG()
        SC.Scanner(FakeAPI(clock, h2, m15, cs), tg, clock, int(start), int(start + 10 * 3600),
                   int(start + 3 * 3600)).run()
        alert = [m for m in tg.msgs if "ستاپ خرید" in m][0]
        for part in ("(H2) - ↘️ 00:00", "(M15) - 10:00", "(M2) -", "(ورود) -"):
            self.assertIn(part, alert)
        self.assertNotIn("🔎", alert)
        for part in ("ناحیه سبز", "استوکاستیک", "ستاپ قبلی"):
            self.assertNotIn(part, alert)

    def test_server_time_only(self):
        import report as R
        # 2026-12-08 06:00 UTC = 08:00 on the MetaTrader chart (Sofia UTC+2); no date, no Tehran time
        self.assertEqual(R.server_hm(TS.ts(2026, 12, 8, 6, 0)), "08:00")
        self.assertEqual(R.server_hm(TS.ts(2026, 7, 8, 6, 0)), "09:00")

    def test_backtest_day_finds_the_signals(self):
        import backtest as BT
        h2, m15, cs = build_data()
        clock = FakeClock(TS.T0)
        api = FakeAPI(clock, h2, m15, cs)
        day = BT.parse_days("2026-12-07")
        self.assertEqual(len(day), 1)
        ds, de = SC.tehran_day_bounds(day[0])
        out, res = BT.backtest_day(api, "EURUSD", "EUR/USD", ds, de)
        self.assertEqual(len(out), 1)
        sig, j = out[0]
        self.assertEqual(sig.direction, "BUY")
        self.assertIn("signal", sig.info)
        self.assertIn("EURUSD", BT.format_signal("EURUSD", sig, j))

    def test_parse_range(self):
        import backtest as BT
        self.assertEqual(len(BT.parse_days("2026-12-01..2026-12-05")), 5)
