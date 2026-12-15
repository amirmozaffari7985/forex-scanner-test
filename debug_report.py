"""
debug_report.py - the "wave debug": every H2 wave of a day, and what became of it.

For every day and symbol it lists the H2 waves of the whole MetaTrader day (00:00 to 24:00) in time order:
  P1: ✅  the wave ended in a trade         P2: ⛔  the wave ended without a trade (with the reason, in Persian)
and, under each wave, the candles the three layers used (H2 / M15 / M2), the entry and the result.

It only READS what the engine recorded (Result.waves); it never decides anything. Switch the run on with the
"full_debug" tick of the "Trades list" workflow. It is added after the trade list and holds everything:
the waves, the prices, every engine event of the day with its time, and the 15-minute candles with RSI(2).

To personalize it: edit SETTINGS (what is shown) and REASONS (the wording of every reason) below.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import engine as S
import layer_h2
import report as R

SETTINGS = {
    "only": "all",             # "all" | "trade" (waves that ended in a trade) | "no_trade"
    "show_outside": True,      # also the waves whose H2 candle closed before / after the working window
    "show_direction": True,    # add "-> ستاپ فروش / ستاپ خرید" to the H2 line
    "show_break": True,        # extra line: the M15 candle that broke the zone
    "show_prices": True,       # M15 zone, entry and stop prices
    "show_summary": True,      # counts and the funnel at the end
    "show_events": True,       # every event the engine recorded for each wave, with its time
    "show_m15_table": True,    # the 15-minute candles with RSI(2) of each day
}

REASONS = {
    "OUT_BEFORE": "خارج از پنجره (قبل از شروع پنجره با موج بعدی جایگزین شد)",
    "OUT_AFTER": "خارج از پنجره (کندل H2 بعد از پایان پنجره بسته شد)",
    "NO_TOOTH": "M15: دندانه پیدا نشد",
    "NO_BREAK": "M15: شکست نخورد",
    "M15_CANCEL": "M15 لغو شد",
    "NO_PEAK": "M2: قله اول شکل نگرفت",
    "ONE_PEAK": "M2: قله دوم شکل نگرفت",
    "STRONG": "M2: قله دوم بالاتر از اول (اصلاح قوی)",
    "DROPPED": "M2: اصلاح به قله قبلی رسید و محدوده حذف شد",
    "ARMED_NO_ENTRY": "M2: محدوده آماده شد ولی ورود نیامد",
    "OPPOSITE": "سیگنال موج مخالف زودتر آمد و موج از صفر شروع شد",
    "REPLACED": "موج با موج بعدی جایگزین شد",
    "WINDOW_END": "تا پایان پنجره",
}

# short names used in the summary at the end (one line per reason)
LABELS = {
    "OUT_BEFORE": "خارج از پنجره (قبل از شروع)",
    "OUT_AFTER": "خارج از پنجره (بعد از پایان)",
    "NO_TOOTH": "M15: دندانه پیدا نشد",
    "NO_BREAK": "M15: شکست نخورد",
    "M15_CANCEL": "M15 لغو شد",
    "NO_PEAK": "M2: قله اول شکل نگرفت",
    "ONE_PEAK": "M2: قله دوم شکل نگرفت",
    "STRONG": "M2: قله دوم بالاتر از اول",
    "DROPPED": "M2: اصلاح به قله قبلی رسید",
    "ARMED_NO_ENTRY": "M2: محدوده آماده شد ولی ورود نیامد",
}

_RX_T = re.compile(r"\bt=(\d+)")
_RX_PREV = re.compile(r"\bprev=(\d+)")
_RX_ZONE = re.compile(r"zone=\(([-\d.eE+]+), ([-\d.eE+]+)\)")


def _num(rx, text) -> Optional[int]:
    m = rx.search(text or "")
    return int(m.group(1)) if m else None


def _g(x) -> str:
    try:
        return f"{float(x):g}"
    except (TypeError, ValueError):
        return str(x)


def _arrow(setup_direction: str) -> str:
    """The finished H2 candle = the move in progress, which is the opposite of the setup we look for."""
    return "↘️" if setup_direction == "BUY" else "↗️"


# ------------------------------------------------------------------ attempts of one wave
def new_attempt() -> dict:
    return {"tooth": None, "zone": None, "break_open": None, "break_close": None, "peaks": [], "armed": None,
            "armed_now": False, "dropped": False, "strong": False, "signal": None,
            "cancel": False, "opposite": False}


def attempts_of(wave: dict) -> List[dict]:
    """Split the recorded events of a wave into attempts: tooth -> break -> 2-minute stage -> (signal | cancel)."""
    out: List[dict] = []
    cur: Optional[dict] = None
    sigs = iter(wave["signals"])

    def close(**flags):
        nonlocal cur
        if cur is not None:
            cur.update(flags)
            out.append(cur)
        cur = None

    for time_, kind, text in wave["events"]:
        if kind == "TOOTH":
            if cur is None or cur["break_open"] is not None:   # a tooth after a break would be a new attempt
                close()
                cur = new_attempt()
            cur["tooth"] = time_ - S.M15
            m = _RX_ZONE.search(text)
            cur["zone"] = (float(m.group(1)), float(m.group(2))) if m else None
        elif kind == "M15_BREAK":
            if cur is None:
                cur = new_attempt()
            cur["break_open"], cur["break_close"] = time_ - S.M15, time_
            m = _RX_ZONE.search(text)
            if m:
                cur["zone"] = (float(m.group(1)), float(m.group(2)))
        elif cur is None:
            continue
        elif kind == "M2_PEAK":
            cur["peaks"].append(_num(_RX_T, text))
        elif kind == "M2_ARMED":
            cur["armed"] = (_num(_RX_PREV, text), _num(_RX_T, text))
            cur["armed_now"] = True
        elif kind == "M2_STRONG":
            cur["strong"], cur["armed_now"] = True, False
        elif kind == "M2_DROP":
            cur["dropped"], cur["armed_now"] = True, False
        elif kind == "SIGNAL":
            close(signal=next(sigs, None))
        elif kind == "M15_CANCEL":
            close(cancel=True)
        elif kind == "OPPOSITE_RESET":
            close(opposite=True)
    if cur is not None:
        out.append(cur)
    return out


def reason_of(att: dict) -> Tuple[str, str]:
    """(code, text) of an attempt that did not end in a trade."""
    if att["break_open"] is None:
        code = "NO_BREAK" if att["tooth"] is not None else "NO_TOOTH"
        return code, REASONS[code]
    if att["armed_now"]:
        code = "ARMED_NO_ENTRY"
    elif att["dropped"]:
        code = "DROPPED"
    elif att["strong"]:
        code = "STRONG"
    elif att["peaks"]:
        code = "ONE_PEAK" if len(att["peaks"]) == 1 else "STRONG"
    elif att["cancel"]:
        return "M15_CANCEL", REASONS["M15_CANCEL"]
    else:
        code = "NO_PEAK"
    return code, REASONS[code]


def full_reason(att: dict, wave: dict, last: bool) -> Tuple[str, str]:
    code, text = reason_of(att)
    if att["cancel"] and code != "M15_CANCEL":
        text += " — سپس " + REASONS["M15_CANCEL"]
    if att["opposite"]:
        text += " — " + REASONS["OPPOSITE"]
    if last and not att["cancel"] and not att["opposite"]:
        text += " — " + (REASONS["REPLACED"] if wave.get("end") else REASONS["WINDOW_END"])
    return code, text


# ------------------------------------------------------------------ formatting
def _m2_times(att: dict) -> List[Optional[int]]:
    if att["armed"] is not None:
        return list(att["armed"])
    return att["peaks"][-2:]


def _result_text(j: dict) -> str:
    mark = R.MARKS[j["cls"]]
    if j["cls"] == "EXCELLENT" and j["mfe_r"] >= 6.0:
        mark = "✅✅✅"
    r = round(j["realized_r"], 1)
    val = R._r(r)
    return f"{mark} - ({val})" if r < 0 else f"{mark} - {val}"


def _wave_lines(n: int, wave: dict, judged: dict, ref: int, cfg: dict) -> Tuple[List[str], dict]:
    """The lines of one tracked wave and its statistics."""
    atts = attempts_of(wave)
    if not atts:
        atts = [new_attempt()]
    stats = {"tooth": False, "break": False, "armed": False, "trade": False, "code": None}
    body: List[str] = []
    for k, att in enumerate(atts):
        last = k == len(atts) - 1
        sig = att["signal"]
        stats["tooth"] |= att["tooth"] is not None
        stats["break"] |= att["break_open"] is not None
        stats["armed"] |= att["armed"] is not None or sig is not None
        if att["tooth"] is not None:
            zone = f" ({_g(att['zone'][0])} - {_g(att['zone'][1])})" if cfg["show_prices"] and att["zone"] else ""
            body.append(f"M15: 〽️ {R._t(att['tooth'], ref)}{zone}")
        if cfg["show_break"] and att["break_open"] is not None:
            body.append(f"M15 break: {R._t(att['break_open'], ref)}")
        if sig is not None:
            info = sig.info or {}
            times = [info.get("mfi_peak1"), info.get("mfi_peak")]
        else:
            times = _m2_times(att)
        line = ""
        if any(t is not None for t in times):
            line = "M2:   " + " - ".join(R._t(t, ref) for t in times if t is not None)
        if sig is not None:
            info = sig.info or {}
            extra = f"Entry: {R._t(info.get('signal', sig.time), ref)}"
            if cfg["show_prices"]:
                extra += f" ({_g(sig.entry)} | stop {_g(sig.stop)})"
            body.append((line + "    " if line else "M2:   ") + extra)
            j = judged.get(id(sig))
            if j is not None:
                body.append(f"Result: {_result_text(j)}")
                body.append(f"Highest possible TP: {j['mfe_r']:.1f}R")
            stats["trade"] = True
        else:
            if line:
                body.append(line)
            code, text = full_reason(att, wave, last)
            body.append(f"Result: {text}")
            if last and not stats["trade"]:
                stats["code"] = code
    head = f"H2: {_arrow(wave['direction'])} {R._t(wave['h2_t'], ref)}"
    if cfg["show_direction"]:
        head += "  → ستاپ " + ("فروش" if wave["direction"] == "SELL" else "خرید")
    lines = [f"P{n}: {'✅' if stats['trade'] else '⛔'}", head] + body
    if stats["trade"]:
        stats["code"] = None
    return lines, stats


def _outside_waves(h2_full: List[S.Candle], known: set, ds: int, de: int) -> List[Tuple[int, str, str]]:
    """H2 waves of the MetaTrader day that the engine never followed: (h2_t, setup direction, code)."""
    off = S.sofia_offset(ds)
    mid = ((ds + off) // 86400) * 86400 - off
    states = layer_h2.states(h2_full)
    out, prev = [], None
    for i, st in enumerate(states):
        if st is None or st == prev:
            continue
        prev = st
        c = h2_full[i]
        if c.t in known or not (mid <= c.t < mid + 86400):
            continue
        direction = layer_h2.direction(st)
        if c.close_time <= ds:
            out.append((c.t, direction, "OUT_BEFORE"))
        elif c.close_time > de:
            out.append((c.t, direction, "OUT_AFTER"))
    return out


def build_day(label: str, name: str, res, judged: dict, ds: int, de: int, h2_full: List[S.Candle],
              settings: Optional[dict] = None) -> Tuple[List[str], List[dict]]:
    """Lines of one day and symbol, plus one stats record per wave."""
    cfg = {**SETTINGS, **(settings or {})}
    items = [(w["h2_t"], "wave", w) for w in res.waves]
    known = {w["h2_t"] for w in res.waves}
    if cfg["show_outside"]:
        for t, direction, code in _outside_waves(h2_full, known, ds, de):
            items.append((t, "out", (direction, code)))
    items.sort(key=lambda x: x[0])
    lines: List[str] = []
    stats: List[dict] = []
    for n, (h2_t, kind, payload) in enumerate(items, 1):
        if kind == "wave":
            block, st = _wave_lines(n, payload, judged, ds, cfg)
        else:
            direction, code = payload
            block = [f"P{n}: ⛔", f"H2: {_arrow(direction)} {R._t(h2_t, ds)}"]
            if cfg["show_direction"]:
                block[1] += "  → ستاپ " + ("فروش" if direction == "SELL" else "خرید")
            block.append(f"Result: {REASONS[code]}")
            st = {"tooth": False, "break": False, "armed": False, "trade": False, "code": code}
        stats.append(st)
        if (cfg["only"] == "trade" and not st["trade"]) or (cfg["only"] == "no_trade" and st["trade"]):
            continue
        lines += block + [""]
    if not lines:
        return [], stats
    return [R.SEP, label.replace("-", "/") + " - " + name, ""] + lines, stats


def summary_lines(stats: List[dict]) -> List[str]:
    n = len(stats)
    if not n:
        return []
    tooth = sum(1 for s in stats if s["tooth"])
    brk = sum(1 for s in stats if s["break"])
    armed = sum(1 for s in stats if s["armed"])
    trade = sum(1 for s in stats if s["trade"])
    out = ["═══ جمع‌بندی دیباگ ═══",
           f"موج‌ها: {n} | به معامله رسید: {trade} | بی‌معامله: {n - trade}",
           f"قیف: موج {n} → دندانه {tooth} → شکست {brk} → محدوده آماده {armed} → معامله {trade}",
           "آخرین دلیل هر موجِ بی‌معامله:"]
    counts: Dict[str, int] = {}
    for s in stats:
        if not s["trade"] and s["code"]:
            counts[s["code"]] = counts.get(s["code"], 0) + 1
    for code, c in sorted(counts.items(), key=lambda x: -x[1]):
        out.append(f"  {LABELS.get(code, code)}: {c}")
    return out


def _ev_text(text: str) -> str:
    """Turn the epoch numbers in an event text into MetaTrader times."""
    return re.sub(r"\b(t|prev)=(\d+)", lambda m: f"{m.group(1)}={R.server_hm(int(m.group(2)))}", text)


def events_lines(res) -> List[str]:
    out = ["-- رویدادهای هر موج (ساعت بسته‌شدن کندل) --"]
    for w in res.waves:
        out.append(f"موج H2 {_arrow(w['direction'])} {R.server_hm(w['h2_t'])}" + (" (از قبل از پنجره)" if w["carried"] else ""))
        for tm, kind, text in w["events"]:
            out.append(f"  {R.server_hm(tm)} {kind} {_ev_text(text)}"[:170])
    return out


def m15_table_lines(tab) -> List[str]:
    out = ["-- کندل‌های ۱۵ دقیقه: ساعت | بالا | پایین | بسته | RSI(2) --"]
    for tm, o, h, l, c, r in tab:
        out.append(f"{R.server_hm(tm)} | {h:g} | {l:g} | {c:g} | " + ("-" if r is None else f"{r:.1f}"))
    return out


def render(entries: List[dict], first_label: str, last_label: str, n_days: int,
           settings: Optional[dict] = None) -> List[str]:
    """The whole report. Each entry: {label, name, res, judged, ds, de, h2, tab}."""
    cfg = {**SETTINGS, **(settings or {})}
    out = [f"🔍 دیباگ کامل {first_label} تا {last_label} ({n_days} روز کاری)",
           "ساعت‌ها به وقت متاتریدر. P ✅ = موج به معامله رسید | P ⛔ = موج بی‌معامله ماند", ""]
    stats: List[dict] = []
    for e in entries:
        lines, st = build_day(e["label"], e["name"], e["res"], e["judged"], e["ds"], e["de"], e["h2"], cfg)
        stats += st
        out += lines
        if cfg["show_events"] or cfg["show_m15_table"]:
            out += ["", f"═══ {e['label'].replace('-', '/')} - {e['name']} (گزارش موتور) ═══"]
            if cfg["show_events"]:
                out += events_lines(e["res"])
            if cfg["show_m15_table"] and e.get("tab"):
                out += m15_table_lines(e["tab"])
            out.append("")
    if cfg["show_summary"]:
        out += [""] + summary_lines(stats)
    return out
