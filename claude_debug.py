"""
claude_debug.py - the LONG debug, written for Claude (not for the trader).

For every day and symbol it prints, in MetaTrader (broker) time, the real numbers behind every decision, so that a
case ("USDCAD 2026-12-14, the BUY wave of 04:00 was missed") can be found by searching the header and then checked
candle by candle against the chart:

  [موج‌ها]  the waves of the day (the same blocks as the short debug, with prices and the break line)
  [H2]      2-hour candles with MFI(1): which candle made 0 or 100
  [M15]     15-minute candles with RSI(2), tooth candidates (tS / tB) and every engine event at the moment it happened
  [M2]      2-minute candles with MFI(4) and ATR, only while a setup is in its 2-minute stage, with the peaks,
            the armed range, the drop / strong retracement, the signal and the cancel
  [معامله]  after each entry: the stop, when 1R was reached, when the stop was hit, the best move, the worst move against the entry before 1R, and the 1-minute price path (high / low / close, for offline tests)

Header to search:   ######## 2026-12-14 | USDCAD
It only READS what the engine recorded; it never decides anything. Switched on by the "claude_debug" tick.
"""
from __future__ import annotations

import re
from typing import Dict, List

import debug_report as DR
import engine as S
import layer_h2
import layer_m15
import layer_m2
import report as R

M2_PAD = 600          # seconds of extra 2-minute candles shown before the break and after the end of a stage
M15_BEFORE = 6 * 3600  # how much before the working window the 15-minute and 2-hour tables start

WAVE_SETTINGS = {"only": "all", "show_outside": True, "show_direction": True, "show_break": True,
                 "show_prices": True, "show_summary": False}


def _hm(t):
    return R.server_hm(t)


def _day_hm(t):
    """Time with the date (MetaTrader time)."""
    d = R._time.gmtime(t + S.sofia_offset(t))
    return f"{d.tm_mon:02d}-{d.tm_mday:02d} {d.tm_hour:02d}:{d.tm_min:02d}"


def _num(text: str) -> str:
    """Shorten the long floats inside an event text."""
    return re.sub(r"\d+\.\d{6,}", lambda m: f"{float(m.group(0)):.6g}", text)


def _fmt(x, digits):
    return "-" if x is None else f"{x:.{digits}f}"


def _digits(name: str) -> int:
    return {"EURUSD": 5, "USDCHF": 5, "USDCAD": 5, "EURJPY": 3, "XAUUSD": 2}.get(name, 5)


def _ev_text(text: str) -> str:
    """Turn the epoch numbers (t=..., prev=...) into MetaTrader times."""
    return re.sub(r"\b(t|prev|at)=(\d{9,})", lambda m: f"{m.group(1)}={_hm(int(m.group(2)))}", _num(text))


def _all_events(res) -> List[tuple]:
    """Every event of the day with its time: the engine log plus the richer events of the waves
    (peak times, strong retracement). One (time, kind, text) per event, without doubles."""
    seen, out = set(), []
    for tm, kind, text in list(res.log) + [e for w in res.waves for e in w["events"]]:
        key = (tm, kind, text)
        if key not in seen:
            seen.add(key)
            out.append(key)
    out.sort(key=lambda e: e[0])
    return out


def _h2_table(entry, digits) -> List[str]:
    h2 = entry["h2"]
    st = layer_h2.mfi1_states(h2)
    lo, hi = entry["ds"] - M15_BEFORE, entry["de"]
    out = ["[H2] کندل‌های دو ساعته (ساعت باز شدن) | باز | بالا | پایین | بسته | MFI(1)"]
    for c, s in zip(h2, st):
        if lo <= c.t and c.close_time <= hi:
            out.append(f"  {_day_hm(c.t)} | {_fmt(c.o, digits)} | {_fmt(c.h, digits)} | {_fmt(c.l, digits)} | "
                       f"{_fmt(c.c, digits)} | {'-' if s is None else s}")
    return out


def _m15_table(entry, events, digits) -> List[str]:
    m15 = entry["m15"]
    cx = layer_m15.prepare(m15)
    by_close: Dict[int, List[tuple]] = {}
    for tm, kind, text in events:
        if kind.startswith("M2_"):
            continue
        by_close.setdefault(tm, []).append((kind, text))
    lo, hi = entry["ds"] - M15_BEFORE, entry["de"]
    out = ["[M15] کندل‌های ۱۵ دقیقه (ساعت باز شدن) | باز | بالا | پایین | بسته | RSI(2) | دندانه‌ی ممکن | رویدادهای موتور "
           "(ساعت بسته شدن همین کندل)",
           "      tS = RSI بالا برگشته (دندانه برای ستاپ فروش) | tB = RSI پایین برگشته (دندانه برای ستاپ خرید)"]
    for k, c in enumerate(m15):
        if not (lo <= c.t and c.close_time <= hi):
            continue
        flags = ("tS " if layer_m15.is_tooth(cx.rsi, k, "SELL") else "") + \
                ("tB" if layer_m15.is_tooth(cx.rsi, k, "BUY") else "")
        evs = "; ".join(f"{kind} {_ev_text(text)}" for kind, text in by_close.get(c.close_time, []))
        out.append(f"  {_day_hm(c.t)} | {_fmt(c.o, digits)} | {_fmt(c.h, digits)} | {_fmt(c.l, digits)} | "
                   f"{_fmt(c.c, digits)} | {_fmt(cx.rsi[k], 1)} | {flags.strip() or '-'} | {evs}"[:260])
    return out


def _m2_windows(res, entry) -> List[tuple]:
    """Time ranges (open times) in which a setup is in its 2-minute stage: from the M15 break to the signal,
    the cancel, the reset by the opposite direction, or the end of the day."""
    wins = []
    ds, de = entry["ds"], entry["de"]
    for w in res.waves:
        brk = [e for e in w["events"] if e[1] == "M15_BREAK"]
        for n, b in enumerate(brk):
            start = b[0] - 900
            ends = [e[0] for e in w["events"] if e[0] > b[0] and e[1] in ("SIGNAL", "M15_CANCEL", "OPPOSITE_RESET")]
            nxt = [x[0] for x in brk[n + 1:]]
            end = min(ends + nxt + [w["end"][0] if w.get("end") else de, de])
            wins.append((start - M2_PAD, end + M2_PAD))
    wins.sort()
    merged: List[list] = []
    for a, b in wins:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _m2_table(entry, events, digits) -> List[str]:
    res, m2 = entry["res"], entry["m2"]
    wins = _m2_windows(res, entry)
    out = ["[M2] کندل‌های ۲ دقیقه فقط وقتی ستاپی در مرحله M2 است (ساعت باز شدن) | باز | بالا | پایین | بسته | MFI(4) | ATR "
           "| رویدادها (ساعتِ لحظه‌ای که موتور فهمید؛ t= ساعت کندل قله)"]
    if not wins:
        return out + ["  (هیچ شکست M15 در این روز نبود، پس مرحله M2 هم شروع نشد)"]
    cx = layer_m2.prepare(m2)
    by_close: Dict[int, List[tuple]] = {}
    for tm, kind, text in events:
        if kind.startswith("M2_") or kind in ("SIGNAL", "M15_CANCEL", "M15_BREAK", "OPPOSITE_RESET"):
            by_close.setdefault(tm, []).append((kind, text))
    for a, b in wins:
        out.append(f"  --- از {_day_hm(a)} تا {_day_hm(b)} ---")
        for k, c in enumerate(m2):
            if not (a <= c.t <= b):
                continue
            evs = "; ".join(f"{kind} {_ev_text(text)}" for kind, text in by_close.get(c.close_time, []))
            out.append(f"  {_hm(c.t)} | {_fmt(c.o, digits)} | {_fmt(c.h, digits)} | {_fmt(c.l, digits)} | "
                       f"{_fmt(c.c, digits)} | {_fmt(cx.mfi[k], 0)} | {_fmt(cx.atr[k], digits + 1)} | {evs}"[:250])
    return out


def _after_entry(sig, m1, end, pip, digits) -> List[str]:
    """What price did after the entry: when 1R, 3R and the stop were reached and the best move."""
    sgn = 1 if sig.direction == "BUY" else -1
    risk = abs(sig.entry - sig.stop)
    if risk <= 0:
        return ["  (ریسک صفر)"]
    t_1r = t_3r = t_stop = t_best = None
    best = 0.0
    moved = False
    alive = True
    path, path_open, mae_1r, seen_1r = [], True, 0.0, False
    for c in (c for c in m1 if c.t >= sig.time and c.close_time <= end):
        fav = ((c.h - sig.entry) if sgn == 1 else (sig.entry - c.l)) / risk
        adv = ((sig.entry - c.l) if sgn == 1 else (c.h - sig.entry)) / risk
        if path_open:                      # price path for offline tests: stops at the first touch of the original stop
            cls_r = sgn * (c.c - sig.entry) / risk
            path.append(f"{round(fav * 100)}/{round(adv * 100)}/{round(cls_r * 100)}")
            if not seen_1r:
                mae_1r = max(mae_1r, adv)
                if fav >= 1.0:
                    seen_1r = True
            if adv >= 1.0:
                path_open = False
        if alive:
            if adv >= (-R.BE_R if moved else 1.0):
                t_stop = c.t
                alive = False
                continue
            if fav > best:
                best, t_best = fav, c.t
            if fav >= 1.0 and not moved:
                moved, t_1r = True, c.t
            if fav >= R.TP_R and t_3r is None:
                t_3r = c.t
    f = lambda t: "-" if t is None else _day_hm(t)       # noqa: E731
    return [f"  ورود {_fmt(sig.entry, digits)} | حد ضرر {_fmt(sig.stop, digits)} | ریسک {risk / pip:.1f} پیپ",
            f"  به ۱R رسید: {f(t_1r)} | به ۳R رسید: {f(t_3r)} | حد ضرر (یا ریسک‌فری) خورد: {f(t_stop)}",
            f"  بیشترین حرکت تا قبل از خوردن حد ضرر: {best:.1f}R در {f(t_best)}",
            f"  بیشترین حرکت برعکس قبل از رسیدن به ۱R: {mae_1r:.2f}R" + ("" if seen_1r else " (به ۱R نرسید)"),
            "  مسیر (هر کندل ۱ دقیقه: بالاترین/پایین‌ترین/قیمت بسته‌شدن نسبت به ورود، به صدم R، مثبت = به نفع معامله؛ "
            "تا اولین برخورد با حد ضرر اولیه):",
            "  " + " ".join(path)]


def build_entry(entry: dict) -> List[str]:
    name, res = entry["name"], entry["res"]
    digits = _digits(name)
    pip = R.pip_size(name)
    events = _all_events(res)
    head = f"######## {entry['label']} | {name} | پنجره {_hm(entry['ds'])} تا {_hm(entry['de'])} (ساعت متاتریدر)"
    out = [head, ""]
    lines, _ = DR.build_day(entry["label"], name, res, entry["judged"], entry["ds"], entry["de"], entry["h2"],
                            WAVE_SETTINGS)
    out += ["[موج‌ها]"] + lines + [""]
    out += _h2_table(entry, digits) + [""]
    out += _m15_table(entry, events, digits) + [""]
    out += _m2_table(entry, events, digits) + [""]
    sigs = [g for g in res.signals if entry["ds"] <= g.time <= entry["de"]]
    out.append("[معامله‌ها]" if sigs else "[معامله‌ها] (بدون معامله)")
    for g in sigs:
        j = entry["judged"][id(g)]
        out.append(f" {g.direction} کندل ورود {_hm(g.time - 120)} | نتیجه {R.NAMES[j['cls']]} | واقعی {j['realized_r']:+.1f}R "
                   f"| بیشترین حرکت {j['mfe_r']:.1f}R")
        out += _after_entry(g, entry["m1"], int(entry["de"]), pip, digits)
    out.append("")
    return out


def render(entries: List[dict], first_label: str, last_label: str, n_days: int) -> List[str]:
    out = [f"دیباگ برای Claude {first_label} تا {last_label} ({n_days} روز کاری)",
           "همه ساعت‌ها به وقت متاتریدر. جستجو: «######## تاریخ | نماد». هر بخش: [موج‌ها] [H2] [M15] [M2] [معامله‌ها].",
           "رویدادها: TOOTH دندانه | TOOTH_IGNORED دندانه رد شد | M15_BREAK شکست | M15_CANCEL لغو | M2_PEAK قله | "
           "M2_ARMED محدوده آماده | M2_DROP محدوده حذف | M2_STRONG اصلاح قوی | SIGNAL ورود | OPPOSITE_RESET موج مخالف",
           ""]
    for e in entries:
        out += build_entry(e)
    return out
