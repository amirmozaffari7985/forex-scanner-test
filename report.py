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
import layer_h4

BE_R = 0.0   # after 1R the stop moves to the entry plus this many R (0 = exactly the entry)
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


def simulate(sig, m1: List[S.Candle], end: int, pip: float, be_trigger: float = 1.0, be_lock: float = 0.0,
             stop_frac: float = 1.0, time_min: float = 0.0, time_need: float = 0.0, tp: float = TP_R) -> float:
    """Realized R of one trade with other management rules (same 1-minute walk as judge()).
    be_trigger/be_lock: after +be_trigger R the stop moves to the entry + be_lock R.
    stop_frac: the stop is this part of the planned risk away (1.0 = the planned stop).
    time_min/time_need: after time_min minutes, if the best move is still below time_need R (and the stop has not
    moved), close at that minute's close. tp: take profit in R."""
    sgn = 1 if sig.direction == "BUY" else -1
    risk = abs(sig.entry - sig.stop)
    cs = [c for c in m1 if c.t >= sig.time and c.close_time <= end]
    if risk <= 0 or not cs:
        return 0.0
    moved, mfe, last = False, 0.0, sig.entry
    for c in cs:
        fav = ((c.h - sig.entry) if sgn == 1 else (sig.entry - c.l)) / risk
        adv = ((sig.entry - c.l) if sgn == 1 else (c.h - sig.entry)) / risk
        last = c.c
        if adv >= (-be_lock if moved else stop_frac):       # stop touched first (pessimistic inside a candle)
            return be_lock if moved else -stop_frac
        mfe = max(mfe, fav)
        if fav >= tp:
            return tp
        if fav >= be_trigger:
            moved = True
        if time_min and not moved and (c.close_time - sig.time) >= time_min * 60 and mfe < time_need:
            return sgn * (c.c - sig.entry) / risk
    return sgn * (last - sig.entry) / risk


NAMES = {"FAIL": "شکست ❌", "NEUTRAL": "خنثی ⚪", "USEFUL": "مفید ✅", "EXCELLENT": "عالی 🌟", "OPEN": "نامشخص ⏳"}
TRADE = {"SL": "حد ضرر خورد", "BE": "ریسک‌فری شد و به نقطه ورود برگشت", "TP": "به هدف ۳ برابر رسید",
         "OPEN": "تا پایان روز باز ماند"}


SEP = "-" * 50
MARKS = {"FAIL": "❌", "NEUTRAL": "⚪", "USEFUL": "✅", "EXCELLENT": "✅✅", "OPEN": "⏳"}


def _r(x):
    return f"{x:g}R" if abs(x) > 1e-9 else "0R"


def _t(t, ref):
    """MetaTrader time of a candle; with the date when it is not on the signal's day."""
    if t is None:
        return "-"
    off = S.sofia_offset(t)
    d = _time.gmtime(t + off)
    dr = _time.gmtime(ref + S.sofia_offset(ref))
    hm = f"{d.tm_hour:02d}:{d.tm_min:02d}"
    return hm if (d.tm_mon, d.tm_mday) == (dr.tm_mon, dr.tm_mday) else f"{d.tm_mon:02d}-{d.tm_mday:02d} {hm}"


def candle_lines(sig) -> List[str]:
    """The three layer lines (H2 / M15 / M2) of a signal, the same in alerts, reports and backtests."""
    info = sig.info or {}
    t = info.get("signal", sig.time)
    h2_arrow = "↘️" if sig.direction == "BUY" else "↗️"   # the finished H2 candle = the current trend
    lines = [f"(H2) - {h2_arrow} {_t(info.get('h2'), t)}", f"(M15) - {_t(info.get('tooth'), t)}"]
    if info.get("mfi_peak") is not None:
        parts = []
        if info.get("mfi_peak1") is not None:
            parts.append(f"{_t(info['mfi_peak1'], t)} 1️⃣")
        parts.append(f"{_t(info['mfi_peak'], t)} 2️⃣")
        lines.append("(M2) - " + " - ".join(parts))
    else:
        lines.append(f"(M2) - ▶️ {_t(t, t)}")
    return lines


def name_with_label(name, sig) -> str:
    """The symbol, with "(پتانسیل بلندمدت)" beside it when the trade goes with the H4 SAR."""
    if (sig.info or {}).get("long_term") is True:
        return f"{name} {layer_h4.CONFIG['label']}"
    return name


def trade_block(name, sig, j) -> str:
    """One trade block in the trader's format (used by the backtest list and the daily report)."""
    info = sig.info or {}
    t = info.get("signal", sig.time)
    direction = "BUY↗️" if sig.direction == "BUY" else "SELL↘️"
    mark = MARKS[j["cls"]]
    if j["cls"] == "EXCELLENT" and j["mfe_r"] >= 6.0:   # an even bigger move: three ticks
        mark = "✅✅✅"
    head = f"{server_hm(t)} - {name_with_label(name, sig)} - {direction} - {mark} {_r(round(j['realized_r'], 1))}"
    return "\n".join([head] + candle_lines(sig))


def totals_lines(items) -> List[str]:
    counts = {k: sum(1 for _, _, j in items if j["cls"] == k) for k in NAMES}
    total = sum(j["realized_r"] for _, _, j in items)
    buys = sum(1 for _, g, _ in items if g.direction == "BUY")
    out = [f"کل معامله‌ها: {len(items)} (خرید {buys} | فروش {len(items) - buys})"]
    out += [f"{NAMES[k]}: {v}" for k, v in counts.items() if k != "OPEN" or v]
    out.append(f"مجموع نتیجه با هدف ۳R و ریسک‌فری: {total:+.1f}R")
    return out


def _chunks(lines: List[str], limit: int = 3500) -> List[str]:
    out, text = [], ""
    for ln in lines:
        if text and len(text) + len(ln) + 1 > limit:
            out.append(text.rstrip("\n"))
            text = ""
        text += ln + "\n"
    out.append(text.rstrip("\n"))
    return out


def format_report(items, day_label: str, tehran_hm) -> List[str]:
    """End-of-day report, in the same style as the backtest list."""
    head = f"📊 گزارش روزانه {day_label}"
    if not items:
        return [f"{head}\nامروز سیگنالی صادر نشد."]
    lines = [head, "ساعت‌ها به وقت متاتریدر (کندل ورود). R = برابر ریسک.", "",
             day_label.replace("-", "/") + SEP, ""]
    for name, sig, j in sorted(items, key=lambda x: x[1].time):
        lines += [trade_block(name, sig, j), ""]
    lines += ["═══ جمع‌بندی ═══"] + totals_lines(items)
    return _chunks(lines)


def status_text(name, sig, j) -> str:
    """One short line: how a signal of the day is doing right now."""
    t = (sig.info or {}).get("signal", sig.time)
    d = "BUY↗️" if sig.direction == "BUY" else "SELL↘️"
    head = f"{server_hm(t)} - {name_with_label(name, sig)} - {d} - "
    tr = j["trade"]
    if tr == "SL":
        return head + "❌ حد ضرر خورد (-1R)"
    if tr == "TP":
        return head + "✅ به هدف ۳R رسید (+3R)"
    if tr == "BE":
        return head + f"⚪ تا {j['mfe_r']:.1f}R رفت و به نقطه ورود برگشت (0R)"
    if j["mfe_r"] >= 1.0:
        return head + f"⏳ باز است | تا {j['mfe_r']:.1f}R رفته، حد ضرر روی ورود | الان {j['end_r']:+.1f}R"
    if j["end_r"] >= 0:
        return head + f"⏳ باز است | الان در سود ({j['end_r']:+.1f}R) | بیشترین {j['mfe_r']:.1f}R"
    return head + f"⏳ باز است | الان در ضرر ({j['end_r']:+.1f}R) | بیشترین {j['mfe_r']:.1f}R"


def format_status(items, label: str) -> List[str]:
    head = f"📋 وضعیت سیگنال‌های امروز تا ساعت {label} (ایران)"
    if not items:
        return [f"{head}\nتا الان سیگنالی صادر نشده است."]
    lines = [head, "ساعت‌ها به وقت متاتریدر (کندل ورود).", ""]
    for name, sig, j in sorted(items, key=lambda x: x[1].time):
        lines.append(status_text(name, sig, j))
    still = sum(1 for _, _, j in items if j["trade"] == "OPEN")
    total = sum(j["realized_r"] for _, _, j in items)
    lines += ["", f"باز: {still} | بسته: {len(items) - still} | جمع تا الان: {total:+.1f}R"]
    return _chunks(lines)


def _hm(epoch):
    t = _time.gmtime(epoch)
    return f"{t.tm_hour:02d}:{t.tm_min:02d}"


def server_day(epoch):
    d = _time.gmtime(epoch + S.sofia_offset(epoch))
    return f"{d.tm_mon:02d}-{d.tm_mday:02d}"


def server_hm(t):
    """Opening time of a candle on the MetaTrader chart (broker time, Sofia)."""
    return _hm(t + S.sofia_offset(t))


def details_text(sig) -> str:
    """The candles behind a signal, in the same style as the backtest list (MetaTrader time)."""
    t = (sig.info or {}).get("signal", sig.time)
    return "\n".join(candle_lines(sig) + [f"(ورود) - {_t(t, t)}"])
