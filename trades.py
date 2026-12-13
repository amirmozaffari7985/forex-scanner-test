"""
trades.py - offline backtest that lists EVERY trade on one line, then the totals.

Uses the 1-minute CSV files in DATA_DIR (same as sweep.py) and the current strategy rules.
Environment variables
  DATA_DIR    default "data"
  SW_FROM, SW_TO   Tehran days "2026-09-01" (default: all data)
  SW_SYMBOLS  e.g. "EURUSD,XAUUSD" (default all five)
  SC_ON       scenarios to switch on, e.g. "momentum" (see scenarios.py)
  TG_TOKEN, TG_CHAT   if set, the list is also sent to Telegram
Output: trades_result.txt
"""
from __future__ import annotations

import os
import sys
import time

import report as R
import scanner as SC
import scenarios as SCN
import engine as S
import sweep as W


SEP = R.SEP


def one_line(day, name, sig, j):
    """One trade block in the trader's format."""
    return R.trade_block(name, sig, j)


LAB_RULES = [
    ("فعلی (ریسک‌فری در ۱R، هدف ۳R)", {}),
    ("بستن بعد از ۲۰ دقیقه اگر کمتر از ۰٫۳R رفته", {"time_min": 20, "time_need": 0.3}),
    ("بستن بعد از ۳۰ دقیقه اگر کمتر از ۰٫۳R رفته", {"time_min": 30, "time_need": 0.3}),
    ("بستن بعد از ۴۵ دقیقه اگر کمتر از ۰٫۳R رفته", {"time_min": 45, "time_need": 0.3}),
    ("بستن بعد از ۳۰ دقیقه اگر کمتر از ۰٫۵R رفته", {"time_min": 30, "time_need": 0.5}),
    ("ریسک‌فری در ۰٫۷R", {"be_trigger": 0.7}),
    ("ریسک‌فری در ۰٫۵R", {"be_trigger": 0.5}),
    ("حد ضرر در ۰٫۸ ریسک", {"stop_frac": 0.8}),
    ("ریسک‌فری ۰٫۷R + بستن ۳۰ دقیقه/۰٫۳R", {"be_trigger": 0.7, "time_min": 30, "time_need": 0.3}),
]


def collect(data, days, kwargs):
    """Run the engine over every day and symbol -> (rows, lab, debug)."""
    debug = []  # (day label, engine log, 15-minute candles with RSI) of the symbol asked for in DEBUG_SYMBOL
    rows = []   # (day label, time, name, sig, judged)
    lab = []    # (name, sig, 1-minute candles of the day, end of the day) for the management lab
    for label, ds, de in days:
        for n in data:
            h1, m15, m1 = W.slice_day(data[n], de)
            if len(m1) < 200 or not h1 or not m15:
                continue
            res = S.run_engine(S.build_h2(h1), m15, S.build_m2(m1), ds, **kwargs)
            if n == os.environ.get("DEBUG_SYMBOL", "").strip().upper():
                import layer_m15 as L15
                cx = L15.prepare(m15)
                tab = [(c.t, c.o, c.h, c.l, c.c, cx.rsi[k]) for k, c in enumerate(m15) if ds - 3 * 3600 <= c.t < de]
                debug.append((label, res.log, tab))
            for sig in res.signals:
                if ds <= sig.time <= de:
                    rows.append((label, sig.time, n, sig, R.judge(sig, m1, int(de), R.pip_size(n))))
                    lab.append((n, sig, m1, int(de)))
    return rows, lab, debug


def compare_table(data, days):
    """One run per prepared scenario (scenarios.SUITE) -> a comparison table."""
    out = ["", "═══ مقایسه سناریوهای ضرر (همه معامله‌ها، همین بازه) ═══",
           "سناریو | معامله | جمع R | میانگین | نیمه اول | نیمه دوم | افت | ضرر | صفر | سود کوچک | سود",
           "(فقط سناریویی که در هر دو نیمه از «فعلی» بهتر باشد قابل اعتماد است)"]
    for name, cfg, mg in SCN.SUITE:
        kw = {"h2_cfg": cfg.get("h2", {}), "m15_cfg": cfg.get("m15", {}), "m2_cfg": cfg.get("m2", {})}
        try:
            _, lab, _ = collect(data, days, kw)
        except Exception as e:  # noqa: BLE001
            out.append(f"{name} | خطا: {e}")
            continue
        lab.sort(key=lambda x: x[1].time)
        rs = [R.simulate(g, m1, end, R.pip_size(n), **mg) for n, g, m1, end in lab]
        if not rs:
            out.append(f"{name} | 0")
            continue
        half = len(rs) // 2
        peak = run = dd = 0.0
        for x in rs:
            run += x
            peak = max(peak, run)
            dd = max(dd, peak - run)
        loss = sum(1 for x in rs if x <= -0.5)
        zero = sum(1 for x in rs if abs(x) < 0.15)
        win = sum(1 for x in rs if x >= 0.5)
        out.append(f"{name} | {len(rs)} | {sum(rs):+.1f} | {sum(rs) / len(rs):+.2f} | {sum(rs[:half]):+.1f} | "
                   f"{sum(rs[half:]):+.1f} | {dd:.1f} | {loss} ({100 * loss // len(rs)}٪) | {zero} | "
                   f"{len(rs) - loss - zero - win} | {win}")
    return out


def main():
    data_dir = os.environ.get("DATA_DIR", "data")
    names = [x.strip().upper() for x in os.environ.get("SW_SYMBOLS", "").split(",") if x.strip()] or W.NAMES
    data = {}
    for n in names:
        d = W.load_symbol(data_dir, n)
        if d is not None:
            data[n] = d
    if not data:
        print("ERROR: no data files found")
        sys.exit(1)
    lo = max(d["m1"][0].t for d in data.values())
    hi = min(d["m1"][-1].t for d in data.values())
    first = W.parse_day(os.environ["SW_FROM"]) if os.environ.get("SW_FROM") else lo + 86400
    last = W.parse_day(os.environ["SW_TO"]) if os.environ.get("SW_TO") else hi - 86400
    days = W.tehran_days(first, last)
    selected = [x.strip() for x in os.environ.get("SC_ON", "").split(",") if x.strip()]
    kwargs, desc = SCN.build(selected)
    if os.environ.get("M2_LAYER", "").strip().lower() == "tops":   # comparison: tops of the retracements
        import layer_m2_tops
        S.layer_m2 = layer_m2_tops
        desc = "لایه ۲ دقیقه: سقف‌های اصلاح (MFI روی ۱۰۰ برای فروش) - آزمایشی"
    W._DATA.update(data)

    rows, lab, debug = collect(data, days, kwargs)
    rows.sort(key=lambda r: r[1])

    # which results to show (checkboxes): SHOW_FLAGS = "fail,neutral,profit" as true/false; none ticked = all
    flags = [x.strip().lower() == "true" for x in os.environ.get("SHOW_FLAGS", "").split(",")]
    flags += [False] * (3 - len(flags))
    want, want_names = set(), []
    for on, classes, label in ((flags[0], {"FAIL"}, "ضررها"), (flags[1], {"NEUTRAL"}, "خنثی‌ها"),
                               (flags[2], {"USEFUL", "EXCELLENT"}, "سودها")):
        if on:
            want |= classes
            want_names.append(label)
    all_count = len(rows)
    if want:
        rows = [r for r in rows if r[4]["cls"] in want]

    out = [f"📈 بک‌تست {days[0][0]} تا {days[-1][0]} ({len(days)} روز کاری)",
           f"سناریو: {desc}",
           ("نمایش: فقط " + " و ".join(want_names)) if want else "نمایش: همه معامله‌ها",
           "ساعت‌ها به وقت متاتریدر (کندل ورود). R = برابر ریسک.", ""]
    day = None
    for label, _, n, sig, j in rows:
        if label != day:
            day = label
            out.append(label.replace("-", "/") + SEP)
        out.append(one_line(label, n, sig, j))
        out.append("")
    cnt = {k: sum(1 for r in rows if r[4]["cls"] == k) for k in R.NAMES}
    total = sum(r[4]["realized_r"] for r in rows)
    buys = sum(1 for r in rows if r[3].direction == "BUY")
    out += ["", "═══ جمع‌بندی ═══", f"معامله‌های نمایش‌داده‌شده: {len(rows)}"
                    + (f" از کل {all_count}" if want else "") + f" (خرید {buys} | فروش {len(rows) - buys})"]
    out += [f"{R.NAMES[k]}: {v}" for k, v in cnt.items() if k != "OPEN" or v]
    out.append(f"مجموع نتیجه با هدف ۳R و ریسک‌فری: {total:+.1f}R")
    if os.environ.get("LAB", "").lower() == "true" and lab:
        out += ["", "═══ مقایسه قانون‌های مدیریت معامله (همه معامله‌ها، همین بازه) ═══",
                "قانون | جمع R | میانگین | ضرر (≤ -0.5R) | صفر (±0.15R) | سود کوچک | سود (≥ 0.5R)"]
        for name, kw in LAB_RULES:
            rs = [R.simulate(g, m1, end, R.pip_size(n), **kw) for n, g, m1, end in lab]
            loss = sum(1 for x in rs if x <= -0.5)
            zero = sum(1 for x in rs if abs(x) < 0.15)
            win = sum(1 for x in rs if x >= 0.5)
            small = len(rs) - loss - zero - win
            out.append(f"{name} | {sum(rs):+.1f} | {sum(rs) / len(rs):+.2f} | {loss} ({100 * loss // len(rs)}٪) | {zero} | {small} | {win}")
    if os.environ.get("COMPARE", "").lower() == "true":
        out += compare_table(data, days)
    if debug:
        out += ["", "═══ گزارش تشخیصی " + os.environ["DEBUG_SYMBOL"].upper() + " (ساعت متاتریدر، لحظه بسته شدن کندل) ═══"]
        for label, log, tab in debug:
            out.append(label.replace("-", "/") + SEP)
            for tm, kind, text in log:
                out.append(f"{R.server_hm(tm)} {kind} {text}"[:160])
            out.append("-- کندل‌های ۱۵ دقیقه: ساعت | بالا | پایین | بسته | RSI(2) --")
            for tm, o, h, l, c, r in tab:
                out.append(f"{R.server_hm(tm)} | {h:g} | {l:g} | {c:g} | " + ("-" if r is None else f"{r:.1f}"))
    if os.environ.get("FEATURES", "").lower() == "true":
        cols = ["risk", "zone", "wave", "gap", "lower", "ret", "over", "wait", "p1"]
        out += ["", "═══ جدول ویژگی‌ها (برای تحلیل) ═══", "نماد,جهت,ساعت,نتیجه,mfe,R," + ",".join(cols)]
        for _, _, n, sig, j in rows:
            f = (sig.info or {}).get("feat")
            if not f:
                continue
            t0 = (sig.info or {}).get("signal", sig.time)
            vals = ",".join("" if f.get(k) is None else f"{f[k]:.2f}" for k in cols)
            out.append(f"{n},{sig.direction[0]},{R.server_hm(t0)[:2]},{j['cls'][0]},{j['mfe_r']:.1f},"
                       f"{j['realized_r']:.1f},{vals}")
    text = "\n".join(out)
    print(text)
    with open("trades_result.txt", "w", encoding="utf-8") as f:
        f.write(text)
    if os.environ.get("TG_TOKEN") and os.environ.get("TG_CHAT"):
        tg = SC.Telegram(os.environ["TG_TOKEN"], os.environ["TG_CHAT"])
        msg = ""
        for line in out:
            if len(msg) + len(line) > 3500:
                tg.send(msg)
                time.sleep(1.1)
                msg = ""
            msg += line + "\n"
        tg.send(msg)


if __name__ == "__main__":
    main()
