"""Tests for the wave debug: what the engine records per wave (engine.py) and how it is written (debug_report.py)."""
import calendar
import unittest
from types import SimpleNamespace

import debug_report as D
import engine as S
import report as R
import test_strategy as T     # synthetic candles for the engine tests (it also selects the old layer 3 there)
from engine import Candle

BASE = calendar.timegm((2026, 12, 7, 0, 0, 0)) - 7200      # 00:00 MetaTrader time (winter: Sofia = UTC+2)


def mt(h, m=0):
    """Epoch of a MetaTrader clock time of 2026-12-07."""
    return BASE + h * 3600 + m * 60


DS, DE = mt(6, 30), mt(20, 0)


def wave(direction, h2_t, events, signals=(), end=None, carried=False):
    return {"h2_t": h2_t, "direction": direction, "start": h2_t, "carried": carried,
            "events": list(events), "signals": list(signals), "end": end}


def day(waves, judged=None, h2=(), settings=None):
    res = SimpleNamespace(waves=waves)
    return D.build_day("2026-12-07", "USDCAD", res, judged or {}, DS, DE, list(h2), settings)


TRADE_EVENTS = [
    (mt(2, 30), "TOOTH", "SELL zone=(1.3694, 1.3702)"),
    (mt(2, 45), "M15_BREAK", "SELL zone=(1.3694, 1.3702)"),
    (mt(3, 0), "M2_PEAK", f"SELL peak 1.3680 t={mt(2, 38)}"),
    (mt(3, 6), "M2_PEAK", f"SELL peak 1.3670 t={mt(2, 55)}"),
    (mt(3, 6), "M2_ARMED", f"SELL weak retracement, range armed t={mt(2, 55)} prev={mt(2, 38)}"),
    (mt(3, 6), "SIGNAL", "SELL"),
]


def trade_signal():
    return SimpleNamespace(direction="SELL", time=mt(3, 6), entry=1.3688, stop=1.3699,
                           info={"signal": mt(3, 5), "mfi_peak1": mt(2, 38), "mfi_peak": mt(2, 55),
                                 "tooth": mt(2, 15), "h2": mt(0, 0)})


class Format(unittest.TestCase):
    def test_trade_wave_in_the_trader_layout(self):
        sig = trade_signal()
        w = wave("SELL", mt(0, 0), TRADE_EVENTS, [sig])
        lines, stats = day([w], {id(sig): {"cls": "EXCELLENT", "realized_r": 3.0, "mfe_r": 4.2}})
        self.assertEqual(lines[1], "2026/12/07 - USDCAD")
        self.assertEqual(lines[3:10], ["P1: ✅", "H2: ↗️ 00:00", "M15: 〽️ 02:15",
                                      "M2:   02:38 - 02:55    Entry: 03:05",
                                      "Result: ✅✅ - 3R", "Highest possible TP: 4.2R", ""])
        self.assertTrue(stats[0]["trade"])

    def test_losing_trade_shows_the_loss_in_parentheses(self):
        sig = trade_signal()
        w = wave("SELL", mt(0, 0), TRADE_EVENTS, [sig])
        lines, _ = day([w], {id(sig): {"cls": "FAIL", "realized_r": -1.0, "mfe_r": 0.4}})
        self.assertIn("Result: ❌ - (-1R)", lines)
        self.assertIn("Highest possible TP: 0.4R", lines)

    def test_buy_wave_shows_a_falling_h2_arrow(self):
        w = wave("BUY", mt(4, 0), [])
        lines, _ = day([w])
        self.assertIn("H2: ↘️ 04:00", lines)

    def test_wave_without_a_tooth(self):
        lines, stats = day([wave("BUY", mt(8, 0), [])])
        self.assertIn("P1: ⛔", lines)
        self.assertIn("Result: M15: دندانه پیدا نشد — تا پایان پنجره", lines)
        self.assertNotIn("M15: 〽️", " ".join(lines))
        self.assertEqual(stats[0]["code"], "NO_TOOTH")

    def test_wave_with_a_tooth_but_no_break(self):
        w = wave("BUY", mt(8, 0), [(mt(10, 45), "TOOTH", "BUY zone=(1.0, 2.0)")])
        lines, stats = day([w])
        self.assertIn("M15: 〽️ 10:30", lines)
        self.assertIn("Result: M15: شکست نخورد — تا پایان پنجره", lines)
        self.assertEqual(stats[0]["code"], "NO_BREAK")

    def test_replaced_wave_says_so(self):
        w = wave("BUY", mt(8, 0), [(mt(10, 45), "TOOTH", "BUY zone=(1.0, 2.0)")], end=(mt(12, 0), "REPLACED"))
        lines, _ = day([w])
        self.assertIn("Result: M15: شکست نخورد — موج با موج بعدی جایگزین شد", lines)

    def test_wait_filter_reason_with_the_numbers(self):
        ev = TRADE_EVENTS[:-1] + [(mt(4, 0), "M2_REJECT", f"wait value=63.0 cap=50.0 at={mt(3, 50)}")]
        lines, stats = day([wave("SELL", mt(0, 0), ev)])
        self.assertIn("M2:   02:38 - 02:55", lines)
        self.assertIn("Result: رد با سقف انتظار (63 دقیقه از 50) — تا پایان پنجره", lines)
        self.assertEqual(stats[0]["code"], "REJ_WAIT")

    def test_second_peak_higher(self):
        ev = [(mt(2, 30), "TOOTH", "SELL zone=(1.0, 2.0)"), (mt(2, 45), "M15_BREAK", "SELL zone=(1.0, 2.0)"),
              (mt(3, 0), "M2_PEAK", f"SELL peak 1.0 t={mt(2, 40)}"),
              (mt(3, 20), "M2_PEAK", f"SELL peak 1.1 t={mt(3, 10)}"),
              (mt(3, 20), "M2_STRONG", f"SELL strong retracement t={mt(3, 10)}")]
        lines, stats = day([wave("SELL", mt(0, 0), ev)])
        self.assertIn("M2:   02:40 - 03:10", lines)
        self.assertEqual(stats[0]["code"], "STRONG")

    def test_attempts_each_get_their_own_result(self):
        ev = [(mt(2, 30), "TOOTH", "SELL zone=(1.0, 2.0)"), (mt(2, 45), "M15_BREAK", "SELL zone=(1.0, 2.0)"),
              (mt(3, 0), "M2_PEAK", f"SELL peak 1.0 t={mt(2, 40)}"), (mt(3, 10), "M15_CANCEL", "SELL"),
              (mt(4, 30), "TOOTH", "SELL zone=(1.0, 2.0)")]
        lines, stats = day([wave("SELL", mt(0, 0), ev)])
        results = [x for x in lines if x.startswith("Result:")]
        self.assertEqual(results, ["Result: M2: قله دوم شکل نگرفت — سپس M15 لغو شد",
                                   "Result: M15: شکست نخورد — تا پایان پنجره"])
        self.assertEqual(stats[0]["code"], "NO_BREAK")       # the last attempt decides the wave's reason

    def test_opposite_signal_reason(self):
        ev = [(mt(2, 30), "TOOTH", "SELL zone=(1.0, 2.0)"), (mt(3, 0), "OPPOSITE_RESET", "SELL")]
        lines, _ = day([wave("SELL", mt(0, 0), ev)])
        self.assertIn("Result: M15: شکست نخورد — سیگنال موج مخالف زودتر آمد و موج از صفر شروع شد", lines)

    def test_a_trade_after_failed_attempts_makes_the_wave_a_trade(self):
        sig = trade_signal()
        ev = [(mt(1, 30), "TOOTH", "SELL zone=(1.0, 2.0)"), (mt(1, 45), "M15_BREAK", "SELL zone=(1.0, 2.0)"),
              (mt(1, 50), "M15_CANCEL", "SELL")] + TRADE_EVENTS
        lines, stats = day([wave("SELL", mt(0, 0), ev, [sig])],
                           {id(sig): {"cls": "USEFUL", "realized_r": 0.0, "mfe_r": 2.5}})
        self.assertEqual(lines[3], "P1: ✅")
        self.assertEqual(sum(1 for x in lines if x.startswith("Result:")), 2)
        self.assertTrue(stats[0]["trade"] and stats[0]["code"] is None)

    def test_dates_shown_for_a_wave_of_the_day_before(self):
        w = wave("BUY", mt(-2, 0), [], carried=True)         # 22:00 of the previous day
        lines, _ = day([w])
        self.assertIn("H2: ↘️ 12-06 22:00", lines)

    def test_prices_and_break_line_are_optional(self):
        sig = trade_signal()
        w = wave("SELL", mt(0, 0), TRADE_EVENTS, [sig])
        j = {id(sig): {"cls": "FAIL", "realized_r": -1.0, "mfe_r": 0.2}}
        lines, _ = day([w], j, settings={"show_prices": True, "show_break": True})
        text = "\n".join(lines)
        self.assertIn("M15 break: 02:30", text)
        self.assertIn("(1.3694 - 1.3702)", text)
        self.assertIn("(1.3688 | stop 1.3699)", text)
        plain = "\n".join(day([w], j)[0])
        self.assertNotIn("M15 break", plain)
        self.assertNotIn("stop 1.3699", plain)


def h2_day():
    """2-hour candles from 22:00 of the day before to 24:00: flips at 00:00 (up), 04:00 (down), 08:00 (up),
    20:00 (down) and 22:00 (up)."""
    closes = {-2: 100, 0: 101, 2: 102, 4: 101, 6: 100, 8: 101, 10: 102, 12: 103, 14: 104, 16: 105, 18: 106,
              20: 105, 22: 106}
    out, prev = [], 99.0
    for h, c in closes.items():
        out.append(Candle(mt(h), prev, max(prev, c) + 0.1, min(prev, c) - 0.1, c, 7200))
        prev = c
    return out


class Outside(unittest.TestCase):
    def waves(self):
        return [wave("BUY", mt(4, 0), [], carried=True), wave("SELL", mt(8, 0), [])]

    def test_waves_the_engine_never_followed_are_listed_with_the_reason(self):
        lines, stats = day(self.waves(), h2=h2_day())
        heads = [x for x in lines if x.startswith(("P", "H2:", "Result:"))]
        self.assertEqual([x for x in heads if x.startswith("H2:")],
                         ["H2: ↗️ 00:00", "H2: ↘️ 04:00", "H2: ↗️ 08:00", "H2: ↘️ 20:00", "H2: ↗️ 22:00"])
        results = {lines[i - 1][4:]: lines[i] for i, x in enumerate(lines) if x.startswith("Result:")}
        self.assertEqual(results["↗️ 00:00"], "Result: " + D.REASONS["OUT_BEFORE"])
        self.assertEqual(results["↘️ 20:00"], "Result: " + D.REASONS["OUT_AFTER"])
        self.assertEqual(results["↗️ 22:00"], "Result: " + D.REASONS["OUT_AFTER"])
        self.assertEqual([s["code"] for s in stats].count("OUT_AFTER"), 2)

    def test_the_followed_waves_are_not_listed_twice(self):
        lines, _ = day(self.waves(), h2=h2_day())
        self.assertEqual(sum(1 for x in lines if x == "H2: ↘️ 04:00"), 1)
        self.assertEqual(sum(1 for x in lines if x == "H2: ↗️ 08:00"), 1)

    def test_outside_waves_can_be_hidden_and_numbers_stay(self):
        lines, stats = day(self.waves(), h2=h2_day(), settings={"show_outside": False})
        self.assertEqual([x for x in lines if x.startswith("P")], ["P1: ⛔", "P2: ⛔"])
        self.assertEqual(len(stats), 2)

    def test_only_filter(self):
        sig = trade_signal()
        w = wave("SELL", mt(0, 0), TRADE_EVENTS, [sig])
        j = {id(sig): {"cls": "USEFUL", "realized_r": 0.0, "mfe_r": 2.5}}
        other = wave("BUY", mt(8, 0), [])
        both = day([w, other], j)[0]
        self.assertEqual([x for x in both if x.startswith("P")], ["P1: ✅", "P2: ⛔"])
        only_trade = day([w, other], j, settings={"only": "trade"})[0]
        self.assertEqual([x for x in only_trade if x.startswith("P")], ["P1: ✅"])
        only_none = day([w, other], j, settings={"only": "no_trade"})[0]
        self.assertEqual([x for x in only_none if x.startswith("P")], ["P2: ⛔"])

    def test_no_waves_no_output(self):
        self.assertEqual(day([])[0], [])


class Summary(unittest.TestCase):
    def test_funnel_and_reasons(self):
        stats = [{"tooth": True, "break": True, "armed": True, "trade": True, "code": None},
                 {"tooth": True, "break": True, "armed": False, "trade": False, "code": "STRONG"},
                 {"tooth": True, "break": False, "armed": False, "trade": False, "code": "NO_BREAK"},
                 {"tooth": False, "break": False, "armed": False, "trade": False, "code": "OUT_AFTER"}]
        text = "\n".join(D.summary_lines(stats))
        self.assertIn("موج‌ها: 4 | به معامله رسید: 1 | بی‌معامله: 3", text)
        self.assertIn("قیف: موج 4 → دندانه 3 → شکست 2 → محدوده آماده 1 → معامله 1", text)
        self.assertIn("M2: قله دوم بالاتر از اول: 1", text)
        self.assertIn("خارج از پنجره (بعد از پایان): 1", text)

    def test_every_reason_has_a_text_and_a_summary_label(self):
        for code in D.LABELS:
            self.assertIn(code, D.REASONS)
        for code in D.REASONS:
            if code not in ("OPPOSITE", "REPLACED", "WINDOW_END"):
                self.assertIn(code, D.LABELS)


class EngineWaves(unittest.TestCase):
    """The engine records one wave per H2 state it followed; the strategy itself does not read it."""

    def test_one_wave_with_its_events_and_the_signal(self):
        h2, m15, cs = T.buy_scenario()
        r = S.run_engine(h2, m15, cs)
        self.assertEqual(len(r.waves), 1)
        w = r.waves[0]
        self.assertEqual(w["direction"], "BUY")
        self.assertFalse(w["carried"])
        self.assertIsNone(w["end"])
        kinds = [e[1] for e in w["events"]]
        self.assertIn("TOOTH", kinds)
        self.assertIn("M15_BREAK", kinds)
        self.assertIn("SIGNAL", kinds)
        self.assertEqual(w["signals"], r.signals)
        self.assertEqual(w["h2_t"], h2[1].t)        # the wave starts at the first candle of the state

    def test_a_new_wave_of_the_same_direction_replaces_the_old_one(self):
        h2 = T.from_closes(T.T0 - 6 * S.H2, S.H2, [100, 99, 98, 99, 100, 99])
        r = S.run_engine(h2, [], [])
        self.assertEqual([w["direction"] for w in r.waves], ["BUY", "SELL", "BUY"])
        self.assertEqual(r.waves[0]["end"][1], "REPLACED")
        self.assertIsNone(r.waves[1]["end"])
        self.assertIsNone(r.waves[2]["end"])

    def test_the_wave_taken_over_at_the_start_of_the_day_is_marked(self):
        h2, m15, _ = T.buy_scenario()
        r = S.run_engine(h2, m15, [], T.T0)
        self.assertEqual(len(r.waves), 1)
        self.assertTrue(r.waves[0]["carried"])

    def test_the_log_is_not_changed_by_the_wave_record(self):
        h2, m15, cs = T.buy_scenario()
        r = S.run_engine(h2, m15, cs)
        self.assertEqual([e[1] for e in r.log if e[1] != "H2_FLIP"], [e[1] for e in r.waves[0]["events"]])

    def test_the_log_never_holds_the_richer_debug_events(self):
        import layer_m2 as L2
        old = S.layer_m2
        S.layer_m2 = L2           # the new layer 3 (the other tests here select the old one)
        try:
            h2, m15, cs = T.buy_scenario()
            r = S.run_engine(h2, m15, cs)
        finally:
            S.layer_m2 = old
        kinds = {e[1] for e in r.log}
        self.assertFalse(kinds & {"M2_REJECT", "M2_STRONG"})
        for _, kind, text in r.log:
            self.assertNotIn(" t=", text)
        self.assertEqual([k for w in r.waves for _, k, _ in w["events"] if k in ("M2_PEAK",)] != [], True)


if __name__ == "__main__":
    unittest.main()
