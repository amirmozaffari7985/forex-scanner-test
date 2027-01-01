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
from bisect import bisect_right
from typing import Dict, List

import debug_report as DR
import engine as S
import layer_h2
import layer_m15
import layer_m2
import layer_m2_channel as LC
import layer_m2_retest as LR
import layer_m2_impulse as LI
from indicators import rsi_mt5
import report as R
from core import _aggregate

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


_CH_CACHE: dict = {}
POST_STOP_SECONDS = 3 * 3600


def _channel_of(m1):
    """The M5 channel (smoothed MA 3 of High and of Low) built from the 1-minute candles, cached per day."""
    key = id(m1)
    if key not in _CH_CACHE:
        _CH_CACHE.clear()
        m5 = _aggregate(m1, lambda t: t // 300, lambda t: (t // 300) * 300, 300)
        _CH_CACHE[key] = ([c.close_time for c in m5], LC.smma([c.h for c in m5], 3), LC.smma([c.l for c in m5], 3), m5)
    return _CH_CACHE[key]


def _nature(sig, m1, end) -> List[str]:
    """Why does a trade lose? (1) does price touch the M5 channel line again, how soon, and how far had it gone in
    our favour before; (2) after the ORIGINAL stop was hit, did price come back and how far did it go (in R of the
    original risk, from the entry)."""
    risk = abs(sig.entry - sig.stop)
    if risk <= 0:
        return []
    buy = sig.direction == "BUY"
    closes, up, lo, _m5 = _channel_of(m1)
    fav_of = (lambda c: (c.h - sig.entry) / risk) if buy else (lambda c: (sig.entry - c.l) / risk)
    adv_of = (lambda c: (sig.entry - c.l) / risk) if buy else (lambda c: (c.h - sig.entry) / risk)
    after = [c for c in m1 if c.t >= sig.time and c.close_time <= end]
    fav_max = 0.0
    touch_t = touch_fav = None
    stop_i = None
    for i, c in enumerate(after):
        k = bisect_right(closes, c.t) - 1                     # the last 5-minute candle closed when this one opened
        line = None if k < 0 else (lo[k] if buy else up[k])
        hit = line is not None and ((c.l <= line) if buy else (c.h >= line))
        if hit and touch_t is None:
            touch_t, touch_fav = c.t, fav_max
        if adv_of(c) >= 1.0:
            stop_i = i
            break
        fav_max = max(fav_max, fav_of(c))
    f = lambda t: "-" if t is None else _day_hm(t)            # noqa: E731
    if touch_t is None:
        l1 = "  کانال: بعد از ورود دوباره به خط کانال نخورد (تا حد ضرر یا پایان پنجره)"
    else:
        mins = (touch_t - sig.time) // 60
        before = "بله" if stop_i is not None and after[stop_i].t >= touch_t else "خیر"
        l1 = (f"  کانال: لمس دوباره خط کانال {f(touch_t)} ({mins} دقیقه بعد از ورود) | بیشترین حرکت به نفع قبل از لمس: "
              f"{touch_fav:.2f}R | قبل از خوردن حد ضرر بود: {before}")
    if stop_i is None:
        return [l1, "  بعد از حد ضرر: حد ضرر نخورد"]
    t_stop = after[stop_i].t
    t0 = t1 = t3 = None
    best_3h = best_end = 0.0
    for c in m1:
        if c.t <= t_stop or c.close_time > end:
            continue
        fv = fav_of(c)
        best_end = max(best_end, fv)
        if c.t <= t_stop + POST_STOP_SECONDS:
            best_3h = max(best_3h, fv)
        if fv >= 0.0 and t0 is None:
            t0 = c.t
        if fv >= 1.0 and t1 is None:
            t1 = c.t
        if fv >= 3.0 and t3 is None:
            t3 = c.t
    l2 = (f"  بعد از حد ضرر ({f(t_stop)}): به قیمت ورود برگشت: {f(t0)} | به ۱R رسید: {f(t1)} | به ۳R رسید: {f(t3)} | "
          f"بیشترین حرکت به نفع تا ۳ ساعت بعد: {best_3h:.2f}R | تا پایان پنجره: {best_end:.2f}R")
    return [l1, l2]


def _context_impulse(sig, entry, digits, risk) -> List[str]:
    """The trade of the envelope-impulse test: the range, the 2-minute candles with the envelope, and the path after
    the stop (same path format as the other scenarios)."""
    m1, m2 = entry["m1"], entry["m2"]
    info = sig.info
    buy = sig.direction == "BUY"
    f = lambda x: _fmt(x, digits)                                   # noqa: E731
    fav_of = (lambda c: (c.h - sig.entry) / risk) if buy else (lambda c: (sig.entry - c.l) / risk)
    adv_of = (lambda c: (sig.entry - c.l) / risk) if buy else (lambda c: (c.h - sig.entry) / risk)
    cx = LI.prepare(m2, None)
    out = [f"  [سناریوی کندل فشار] کندل فشار: {_hm(info['mfi_peak1'])} | برگشت به داخل محدوده: {_hm(info['mfi_peak'])} | "
           f"محدوده: {f(info['range_high'])} - {f(info['range_low'])} | کندل ورود: {_hm(info['signal'])}"]
    out.append("  [M2] ساعت | باز | بالا | پایین | بسته | پاکت بالا | پاکت پایین | علامت")
    t_from, t_to = info["mfi_peak1"] - 600, sig.time + 1200
    for k, c in enumerate(m2):
        if t_from <= c.t <= t_to:
            tag = [lab for t, lab in ((info["mfi_peak1"], "کندل فشار"), (info["mfi_peak"], "برگشت به داخل"),
                                      (info["signal"], "کندل ورود")) if c.t == t]
            out.append(f"  {_hm(c.t)} | {f(c.o)} | {f(c.h)} | {f(c.l)} | {f(c.c)} | {f(cx.env_up[k])} | "
                       f"{f(cx.env_lo[k])} | {'; '.join(tag)}")
    return out + _stop_path(sig, entry, risk)


def _stop_path(sig, entry, risk) -> List[str]:
    """The price path after the ORIGINAL stop was hit (1-minute candles, up to 3 hours): highest / lowest / close against the
    entry price, in hundredths of R, positive = the trade direction. Empty when the stop was not hit."""
    m1 = entry["m1"]
    buy = sig.direction == "BUY"
    fav_of = (lambda c: (c.h - sig.entry) / risk) if buy else (lambda c: (sig.entry - c.l) / risk)
    adv_of = (lambda c: (sig.entry - c.l) / risk) if buy else (lambda c: (c.h - sig.entry) / risk)
    t_stop = None
    for c in m1:
        if c.t >= sig.time and c.close_time <= int(entry["de"]) and adv_of(c) >= 1.0:
            t_stop = c.t
            break
    if t_stop is None:
        return []
    path = []
    for c in m1:
        if t_stop < c.t <= t_stop + POST_STOP_SECONDS and c.close_time <= int(entry["de"]):
            path.append(f"{round(fav_of(c) * 100)}/{round(adv_of(c) * 100)}/"
                        f"{round((c.c - sig.entry) / risk * 100 * (1 if buy else -1))}")
    return ["  مسیر بعد از حد ضرر (هر کندل ۱ دقیقه تا ۳ ساعت: بالاترین/پایین‌ترین/بسته‌شدن نسبت به قیمت ورود، به صدم R، "
            "مثبت = در جهت معامله):", "  " + " ".join(path)]


def _context_twoteeth(sig, entry, digits, risk) -> List[str]:
    """The trade of the two-teeth scenario: the zones, the 2-minute candles with the RSI, and the path after the stop."""
    m2 = entry["m2"]
    info = sig.info
    f = lambda x: _fmt(x, digits)                                   # noqa: E731
    rsi = rsi_mt5([c.c for c in m2], 2)
    out = [f"  [سناریوی دو دندانه] کندل اصلاحی M15 (شروع M2): {_hm(info['m15_retrace'])} | دندانه ۱ M2: {_hm(info['mfi_peak1'])} "
           f"محدوده {f(info['zone1_high'])} - {f(info['zone1_low'])} | دندانه ۲ M2: {_hm(info['mfi_peak'])} "
           f"محدوده {f(info['zone2_high'])} - {f(info['zone2_low'])} | کندل ورود: {_hm(info['signal'])}",
           "  [M2] ساعت | باز | بالا | پایین | بسته | RSI | علامت"]
    t_from, t_to = info["m15_retrace"] - 300, sig.time + 1200
    first_after = next((c.t for c in m2 if c.t >= info["m15_retrace"] + 900), None)    # M2 starts when the M15 candle has closed
    for k, c in enumerate(m2):
        if t_from <= c.t <= t_to:
            tag = [lab for t, lab in ((first_after, "اولین کندل M2 بعد از کندل اصلاحی M15"),
                                      (info["mfi_peak1"], "دندانه ۱"), (info["mfi_peak"], "دندانه ۲"),
                                      (info["signal"], "کندل ورود")) if c.t == t]
            out.append(f"  {_hm(c.t)} | {f(c.o)} | {f(c.h)} | {f(c.l)} | {f(c.c)} | {_fmt(rsi[k], 0)} | {'; '.join(tag)}")
    return out + _stop_path(sig, entry, risk)


def _context_neartop(sig, entry, digits, risk) -> List[str]:
    """The trade of the near-the-top scenario: the top, the 2-minute candles with the RSI, and the path after the stop."""
    m2 = entry["m2"]
    info = sig.info
    f = lambda x: _fmt(x, digits)                                   # noqa: E731
    rsi = rsi_mt5([c.c for c in m2], 2)
    out = [f"  [سناریوی ورود نزدیک بالا] کندل اصلاحی M15 (شروع M2): {_hm(info['m15_retrace'])} | کندل بالای ریتریسمنت: "
           f"{_hm(info['top_t'])} قیمت {f(info['top_extreme'])} | RSI حدی: {_hm(info['extreme_t'])} | کندل ورود: {_hm(info['signal'])}",
           "  [M2] ساعت | باز | بالا | پایین | بسته | RSI | علامت"]
    t_from, t_to = info["m15_retrace"] - 300, sig.time + 1200
    first_after = next((c.t for c in m2 if c.t >= info["m15_retrace"] + 900), None)
    for k, c in enumerate(m2):
        if t_from <= c.t <= t_to:
            tag = [lab for t, lab in ((first_after, "اولین کندل M2 بعد از کندل اصلاحی M15"),
                                      (info["top_t"], "بالای ریتریسمنت"), (info["extreme_t"], "RSI حدی"),
                                      (info["signal"], "کندل ورود")) if c.t == t]
            out.append(f"  {_hm(c.t)} | {f(c.o)} | {f(c.h)} | {f(c.l)} | {f(c.c)} | {_fmt(rsi[k], 0)} | {'; '.join(tag)}")
    return out + _stop_path(sig, entry, risk)


def _context_stoch(sig, entry, digits, risk) -> List[str]:
    """The trade of the Stochastic scenario: the zone, the 2-minute candles with the %K, and the path after the stop."""
    import layer_m2_stoch as LS
    m2 = entry["m2"]
    info = sig.info
    f = lambda x: _fmt(x, digits)                                   # noqa: E731
    kk = LS.stoch_k(m2, int(LS.CONFIG["stoch_period"]))
    out = [f"  [سناریوی استوکاستیک] کندل ناحیه (پایین‌ترین/بالاترین کندل برخورد): {_hm(info['mfi_peak1'])} محدوده "
           f"{f(info['stoch_zone_high'])} - {f(info['stoch_zone_low'])} | کندل بلند شدن از خط: {_hm(info['mfi_peak'])} | "
           f"بالاترین/پایین‌ترین قیمت پشت حد ضرر: {f(info['top'])} | کندل ورود: {_hm(info['signal'])}",
           "  [M2] ساعت | باز | بالا | پایین | بسته | %K | علامت"]
    t_from, t_to = info["mfi_peak1"] - 1200, sig.time + 1200
    for i, c in enumerate(m2):
        if t_from <= c.t <= t_to:
            tag = [lab for t, lab in ((info["mfi_peak1"], "کندل ناحیه"), (info["mfi_peak"], "بلند شدن از خط"),
                                      (info["signal"], "کندل ورود")) if c.t == t]
            out.append(f"  {_hm(c.t)} | {f(c.o)} | {f(c.h)} | {f(c.l)} | {f(c.c)} | {_fmt(kk[i], 0)} | {'; '.join(tag)}")
    return out + _stop_path(sig, entry, risk)


def _context_flip(sig, entry, digits, risk) -> List[str]:
    """The trade of the MFI jump scenario: the reference candle, the 2-minute candles around it and the path after the stop."""
    import layer_m2_mfi as LM
    m2 = entry["m2"]
    info = sig.info
    f = lambda x: _fmt(x, digits)                                   # noqa: E731
    st = LM.mfi1_states(m2)
    out = [f"  [سناریوی کندل جهش MFI] اولین کندل مرجع: {_hm(info['mfi_peak1'])} | آخرین کندل مرجع: {_hm(info['mfi_peak'])} محدوده "
           f"{f(info['flip_ref_high'])} - {f(info['flip_ref_low'])} | تعداد جابه‌جایی مرجع: {info['flip_moves']} | "
           f"بالاترین/پایین‌ترین قیمت پشت حد ضرر: {f(info['top'])} | کندل ورود: {_hm(info['signal'])}",
           "  [M2] ساعت | باز | بالا | پایین | بسته | MFI | علامت"]
    t_from, t_to = info["mfi_peak"] - 1200, sig.time + 1200
    for i, c in enumerate(m2):
        if t_from <= c.t <= t_to:
            tag = [lab for t, lab in ((info["mfi_peak"], "کندل مرجع"), (info["signal"], "کندل ورود")) if c.t == t]
            out.append(f"  {_hm(c.t)} | {f(c.o)} | {f(c.h)} | {f(c.l)} | {f(c.c)} | {_fmt(st[i], 0)} | {'; '.join(tag)}")
    return out + _stop_path(sig, entry, risk)


def _context(sig, entry, pip, digits) -> List[str]:
    """Everything around ONE trade of the channel scenario, so the trade can be read against the market price:
    the entry facts, the 1-minute candles around the entry with the channel line, the 5-minute candles of the whole
    story with both channel lines, and the price path after the stop was hit."""
    m1, m2 = entry["m1"], entry["m2"]
    risk = abs(sig.entry - sig.stop)
    if risk <= 0:
        return []
    if "range_high" in (sig.info or {}):                            # the quick-test layer (layer_m2_impulse)
        return _context_impulse(sig, entry, digits, risk)
    if "flip_ref_high" in (sig.info or {}):                         # the MFI jump layer (layer_m2_mfi)
        return _context_flip(sig, entry, digits, risk)
    if "stoch_zone_high" in (sig.info or {}):                       # the Stochastic layer (layer_m2_stoch)
        return _context_stoch(sig, entry, digits, risk)
    if "top_extreme" in (sig.info or {}):                           # the near-the-top layer (layer_m2_neartop)
        return _context_neartop(sig, entry, digits, risk)
    if "zone2_high" in (sig.info or {}):                            # the two-teeth layer (layer_m2_twoteeth)
        return _context_twoteeth(sig, entry, digits, risk)
    buy = sig.direction == "BUY"
    closes, up, lo, m5 = _channel_of(m1)
    info = sig.info or {}
    f = lambda x: _fmt(x, digits)                                   # noqa: E731
    line_of = lambda k: None if k < 0 else (lo[k] if buy else up[k])  # noqa: E731  (the line on the trade's retracement side)
    fav_of = (lambda c: (c.h - sig.entry) / risk) if buy else (lambda c: (sig.entry - c.l) / risk)
    adv_of = (lambda c: (sig.entry - c.l) / risk) if buy else (lambda c: (c.h - sig.entry) / risk)
    # first 5-minute candle that closed outside the channel after the M15 break (what armed the layer)
    brk_close = (info.get("m15_break") or 0) + 900
    first_out = None
    for k, c in enumerate(m5):
        if c.t >= brk_close and c.close_time <= sig.time and line_of(k) is not None:
            if (c.l < lo[k]) if buy else (c.h > up[k]):
                first_out = c
                break
    new = "arm_pct" in info                                          # the "second look" layer (layer_m2_retest)
    if new:
        first_out = next((c for c in m5 if c.t == info.get("mfi_peak1")), first_out)
    start = first_out.t if first_out else sig.time - 1800
    stretch = [c for c in m1 if start <= c.t < sig.time]
    top = (min(c.l for c in stretch) if buy else max(c.h for c in stretch)) if stretch else None
    k_in = bisect_right(closes, sig.time) - 1
    line_in = line_of(k_in)
    wall = atr = None
    try:
        key = "_lc"
        if key not in entry:
            entry[key] = LC.prepare(m2, None, m1)
        cx = entry[key]
        ci = next((i for i, c in enumerate(m2) if c.close_time == sig.time), None)
        if ci is not None:
            wall = cx.env_lo[ci] if buy else cx.env_up[ci]
            atr = cx.atr[ci]
    except Exception:                                               # the debug must never stop a backtest
        pass
    if new:
        out = [f"  [سناریوی دومین نگاه] کندل M5 مسلح‌کننده: {_hm(first_out.t) if first_out else '-'} (کشش {info['arm_pct']}٪ از اندازهٔ کندل) | "
               f"نوک: {f(info.get('top'))} | کندل باند M2: {_hm(info['mfi_peak'])} | باند: {f(info.get('band_high'))} - {f(info.get('band_low'))} | "
               f"دیوار پاکت M2: {f(wall)} | ATR(M2): {_fmt(atr, digits + 1)}"]
    else:
      out = [f"  [سناریوی کانال] اولین کندل M5 بیرون از کانال: {_hm(first_out.t) if first_out else '-'} | "
           f"قله فرکتال M1: {_hm(info['mfi_peak']) if info.get('mfi_peak') is not None else '-'} | نوک کشیدگی: {f(top)} | "
           f"خط کانال لحظهٔ ورود: {f(line_in)} (فاصله تا ورود {abs(line_in - sig.entry) / risk:.2f}R) | "
           f"دیوار پاکت M2: {f(wall)} | ATR(M2): {_fmt(atr, digits + 1)}" if line_in is not None else
           "  [سناریوی کانال] (خط کانال در لحظهٔ ورود حساب نشد)"]
    # --- walk the price after the entry: the events that mark the tables
    marks = {}                                                      # M1 open time -> label
    after = [c for c in m1 if c.t >= sig.time and c.close_time <= int(entry["de"])]
    fav_max, t_stop, seen = 0.0, None, set()
    for c in after:
        k = bisect_right(closes, c.t) - 1
        line = line_of(k)
        if line is not None and "touch" not in seen and ((c.l <= line) if buy else (c.h >= line)):
            seen.add("touch")
            marks.setdefault(c.t, []).append(f"لمس خط کانال (حرکت به نفع قبلی {fav_max:.2f}R)")
        if adv_of(c) >= 1.0:
            marks.setdefault(c.t, []).append("حد ضرر اصلی")
            t_stop = c.t
            break
        fav_max = max(fav_max, fav_of(c))
        for lvl, lab in ((1.0, "۱R"), (3.0, "۳R")):
            if lab not in seen and fav_of(c) >= lvl:
                seen.add(lab)
                marks.setdefault(c.t, []).append(f"رسید به {lab}")
    if info.get("mfi_peak") is not None:
        marks.setdefault(info["mfi_peak"], []).append("کندل باند M2" if new else "قله فرکتال")
    marks.setdefault(sig.time - 60, []).append("کندل ورود (بسته شدنش = قیمت ورود)")
    end_view = (t_stop + 3600) if t_stop else sig.time + 3 * 3600
    # --- 1-minute candles: from before the fractal to 25 minutes after the entry (or the stop)
    t_from = (info["mfi_peak"] if info.get("mfi_peak") is not None else sig.time - 600) - 300
    if new and info.get("mfi_peak1") is not None:
        t_from = info["mfi_peak1"] - 300
    t_to = min(sig.time + 1500, (t_stop + 300) if t_stop else sig.time + 1500)
    out.append("  [M1 اطراف ورود] ساعت | باز | بالا | پایین | بسته | خط کانال | علامت")
    for c in m1:
        if t_from <= c.t <= t_to:
            ln = line_of(bisect_right(closes, c.t) - 1)
            out.append(f"  {_hm(c.t)} | {f(c.o)} | {f(c.h)} | {f(c.l)} | {f(c.c)} | {f(ln)} | {'; '.join(marks.get(c.t, []))}")
    if new:
        try:
            if "_lr" not in entry:
                entry["_lr"] = LR.prepare(m2, None, m1)
            lr = entry["_lr"]
            out.append("  [M2 کانال] ساعت | باز | بالا | پایین | بسته | خط بالا | خط پایین | علامت")
            for k, c in enumerate(m2):
                if t_from <= c.t <= t_to:
                    tag = []
                    if c.t == info.get("mfi_peak"):
                        tag.append("کندل باند")
                    if c.t == info.get("signal"):
                        tag.append("کندل ورود M2")
                    out.append(f"  {_hm(c.t)} | {f(c.o)} | {f(c.h)} | {f(c.l)} | {f(c.c)} | {f(lr.up2[k])} | {f(lr.lo2[k])} | {'; '.join(tag)}")
        except Exception:                                           # the debug must never stop a backtest
            pass
    # --- 5-minute candles of the whole story
    out.append("  [M5 کانال] ساعت | باز | بالا | پایین | بسته | خط بالا | خط پایین | علامت")
    rows = 0
    for k, c in enumerate(m5):
        if start - 1200 <= c.t <= end_view and c.close_time <= int(entry["de"]) + 3600 and rows < 90:
            tags = []
            for t5, labs in marks.items():
                if c.t <= t5 < c.t + 300:
                    tags += labs
            if first_out is not None and c.t == first_out.t:
                tags.insert(0, "اولین کندل بیرون از کانال")
            out.append(f"  {_hm(c.t)} | {f(c.o)} | {f(c.h)} | {f(c.l)} | {f(c.c)} | {f(up[k])} | {f(lo[k])} | {'; '.join(tags)}")
            rows += 1
    # --- the path after the original stop (R from the entry, positive = the trade's direction, up to 3 hours)
    if t_stop is not None:
        path = []
        for c in m1:
            if t_stop < c.t <= t_stop + POST_STOP_SECONDS and c.close_time <= int(entry["de"]):
                path.append(f"{round(fav_of(c) * 100)}/{round(adv_of(c) * 100)}/{round(sig.direction == 'BUY' and (c.c - sig.entry) / risk * 100 or (sig.entry - c.c) / risk * 100)}")
        out.append("  مسیر بعد از حد ضرر (هر کندل ۱ دقیقه تا ۳ ساعت: بالاترین/پایین‌ترین/بسته‌شدن نسبت به قیمت ورود، به صدم R، "
                   "مثبت = در جهت معامله):")
        out.append("  " + " ".join(path))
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
            *_nature(sig, m1, end),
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
        out += _context(g, entry, pip, digits)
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
