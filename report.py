"""report.py - end-of-day review of the signals (pure functions, no network).

Rules (from the trader):
  * Stop loss = nearest 2-minute fractal behind the entry (stored in Signal.stop).
    Risk R = |entry - stop|.
  * Price hits the stop first                         -> failure (-1R).
  * Price moves +1R, so the stop can go to entry      -> at least neutral.
  * Best move reaches >= 2R                           -> useful trade.
  * Best move reaches >= 4R                           -> excellent trade.
  * Normal take profit = 3R. After +1R the stop is moved to the entry (risk free).
"""
from __future__ import annotations

from typing import List

import time as _time

import engine as S

BE_R = 0.5   # after 1R the stop moves to the entry plus this many R (0 = exactly the entry)
TP_R = 3.0


def pip_size(name: str) -> float:
    if name.endswith("JPY"):
        return 0.01
    if name.startswith("XAU"):
        return 0.1
    return 0.0001


def judge(sig, m1: List[S.Candle], end: int, pip: float) -> dict:
    sgn = 1 if sig.direction == "BUY" else -1
    risk = abs(sig.entry - sig.stop)
    cs = [c for c in m1 if c.t >= sig.time and c.close_time <= end]
    base = {"risk_pips": risk / pip, "candles": len(cs)}
    if risk <= 0:
        return {**base, "cls": "OPEN", "realized_r": 0.0, "mfe_r": 0.0, "end_r": 0.0, "trade": "OPEN"}
    moved = False       # stop moved to the entry (risk free)
    exc_alive = True    # price excursion is followed until the (moved) stop is touched
    trade_done, realized, trade = False, 0.0, "OPEN"
    mfe = 0.0
    failed = False
    last = sig.entry
    for c in cs:
        fav = ((c.h - sig.entry) if sgn == 1 else (sig.entry - c.l)) / risk
        adv = ((sig.entry - c.l) if sgn == 1 else (c.h - sig.entry)) / risk
        last = c.c
        if exc_alive:
            stop_adv = -BE_R if moved else 1.0
            if adv >= stop_adv:       # stop touched first (pessimistic inside one candle)
                if not trade_done:
                    trade_done = True
                    realized, trade = (BE_R, "BE") if moved else (-1.0, "SL")
                failed = not moved
                exc_alive = False
                continue
            mfe = max(mfe, fav)
            if fav >= 1.0:
                moved = True
            if fav >= TP_R and not trade_done:
                trade_done, realized, trade = True, TP_R, "TP"
    if failed:
        cls = "FAIL"
    elif mfe >= 4.0:
        cls = "EXCELLENT"
    elif mfe >= 2.0:
        cls = "USEFUL"
    elif mfe >= 1.0:
        cls = "NEUTRAL"
    else:
        cls = "OPEN"
    end_r = sgn * (last - sig.entry) / risk
    if not trade_done:
        realized = end_r
    return {**base, "cls": cls, "trade": trade, "realized_r": realized, "mfe_r": mfe, "end_r": end_r}


NAMES = {"FAIL": "شکست ❌", "NEUTRAL": "خنثی ⚪", "USEFUL": "مفید ✅", "EXCELLENT": "عالی 🌟", "OPEN": "نامشخص ⏳"}
TRADE = {"SL": "حد ضرر خورد", "BE": "ریسک‌فری شد و روی حد ریسک‌فری بسته شد", "TP": "به هدف ۳ برابر رسید",
         "OPEN": "تا پایان روز باز ماند"}


def format_report(items, day_label: str, tehran_hm) -> List[str]:
    if not items:
        return [f"📊 گزارش {day_label}\nامروز سیگنالی صادر نشد."]
    lines = [f"📊 گزارش {day_label}"]
    counts = {k: 0 for k in NAMES}
    total_r = 0.0
    for name, sig, j in sorted(items, key=lambda x: x[1].time):
        d = "خرید" if sig.direction == "BUY" else "فروش"
        lines.append(
            f"\n{name} | {tehran_hm(sig.time)} | {d}" + "\n"
            f"ارزیابی: {NAMES[j['cls']]}\n"
            f"حد ضرر (فراکتال): {j['risk_pips']:.1f} پیپ | بیشترین حرکت به نفع ما: {j['mfe_r']:.1f} برابر\n"
            f"با هدف ۳ برابر: {TRADE[j['trade']]} ({j['realized_r']:+.1f} برابر ریسک)")
        counts[j["cls"]] += 1
        total_r += j["realized_r"]
    lines.append(
        f"\nجمع‌بندی: {len(items)} سیگنال | عالی {counts['EXCELLENT']} | مفید {counts['USEFUL']} | "
        f"خنثی {counts['NEUTRAL']} | شکست {counts['FAIL']} | نامشخص {counts['OPEN']}\n"
        f"مجموع نتیجه با هدف ۳ برابر: {total_r:+.1f} برابر ریسک")
    lines.append("نتیجه تقریبی است (بدون اسپرد). داخل یک کندل یک‌دقیقه‌ای اگر هم حد ضرر و هم هدف لمس شود، حد ضرر حساب می‌شود.")
    text, out = "", []
    for ln in lines:
        if len(text) + len(ln) > 3500:
            out.append(text)
            text = ""
        text += ln + "\n"
    out.append(text)
    return out


def _hm(epoch):
    t = _time.gmtime(epoch)
    return f"{t.tm_hour:02d}:{t.tm_min:02d}"


def server_hm(t):
    """Opening time of a candle on the MetaTrader chart (broker time, Sofia)."""
    return _hm(t + S.sofia_offset(t))


def details_text(sig) -> str:
    """The candles behind a signal: only the opening time on the MetaTrader chart."""
    i = sig.info or {}
    out = ["🔎 کندل‌ها (ساعت متاتریدر):"]
    if i.get("h2") is not None:
        out.append(f"• دو ساعته: {server_hm(i['h2'])}")
    if i.get("tooth") is not None:
        out.append(f"• دندانه ۱۵ دقیقه: {server_hm(i['tooth'])}")
    if i.get("peak") is not None:
        out.append(f"• اوج اصلاح ۲ دقیقه (RSI): {server_hm(i['peak'])}")
    if i.get("mfi_peak1") is not None:
        out.append(f"• قله اول ۲ دقیقه (MFI): {server_hm(i['mfi_peak1'])}")
    if i.get("mfi_peak") is not None:
        out.append(f"• قله دوم ۲ دقیقه (MFI): {server_hm(i['mfi_peak'])}")
    if i.get("touch") is not None:
        out.append(f"• لمس خط سوم بولینگر ۲ دقیقه: {server_hm(i['touch'])}")
    if i.get("cross") is not None and i.get("cross") != i.get("signal"):
        out.append(f"• کندل عبور از خط اول: {server_hm(i['cross'])}")
    if i.get("signal") is not None:
        out.append(f"• کندل ورود: {server_hm(i['signal'])}")
    return "\n".join(out)
