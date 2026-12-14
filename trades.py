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
import layer_h4 as H4
import debug_report as DR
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
            if n in H4CTX:
                H4.annotate(H4CTX[n], res.signals)
            want = os.environ.get("DEBUG_SYMBOL", "").strip().upper()
            if want and (want in ("ALL", "*") or n == want):
                import layer_m15 as L15
                cx = L15.prepare(m15)
                tab = [(c.t, c.o, c.h, c.l, c.c, cx.rsi[k]) for k, c in enumerate(m15) if ds - 3 * 3600 <= c.t < de]
                if n not in H2FULL:
                    H2FULL[n] = S.build_h2(data[n]["h1"])
                judged = {id(g): R.judge(g, m1, int(de), R.pip_size(n)) for g in res.signals}
                debug.append({"label": label, "name": n, "res": res, "judged": judged, "ds": ds, "de": de,
                              "h2": H2FULL[n], "tab": tab})
            for sig in res.signals:
                if ds <= sig.time <= de:
                    rows.append((label, sig.time, n, sig, R.judge(sig, m1, int(de), R.pip_size(n))))
                    lab.append((n, sig, m1, int(de)))
    return rows, lab, debug


H2FULL = {}  # symbol -> 2-hour candles of ALL the data (the wave debug also lists waves outside the window)
H4CTX = {}   # symbol -> layer_h4 context built from ALL the 1-hour data (the SAR levels never look ahead)

H4_VARIANTS = [
    ("پایه: پایدار ۳R، کف ۲R", {}),
    ("پایدار ۲R، کف ۱R", {"stable_r": 2.0, "floor_r": 1.0}),
    ("پایدار ۳R، کف ۱٫۵R", {"floor_r": 1.5}),
    ("پایدار ۴R، کف ۳R", {"stable_r": 4.0, "floor_r": 3.0}),
    ("SAR کندتر (۰٫۰۱ / ۰٫۱)", {"sar_step": 0.01, "sar_max": 0.1}),
    ("SAR تندتر (۰٫۰۳ / ۰٫۳)", {"sar_step": 0.03, "sar_max": 0.3}),
]


def _stats(xs):
    if not xs:
        return "0"
    loss = sum(1 for x in xs if x <= -0.5)
    return f"{len(xs)} | {sum(xs):+.1f} | {sum(xs) / len(xs):+.2f} | {loss} ({100 * loss // len(xs)}٪)"


def h4_tables(data, days):
    """The H4 layer: how many trades go with the H4 SAR, and what happens if they are let to fly."""
    out = ["", "═══ لایه H4: پارابولیک SAR (گام ۰٫۰۲، سقف ۰٫۲) ═══"]
    _, lab, _ = collect(data, days, {})
    lab.sort(key=lambda x: x[1].time)
    base = [R.simulate(g, m1, end, R.pip_size(n)) for n, g, m1, end in lab]
    out.append("گروه | معامله | جمع R | میانگین | ضرر")
    for label, want in (("هم‌جهت با H4 (پتانسیل بلندمدت)", True), ("خلاف جهت H4", False), ("بدون داده H4", None)):
        xs = [x for (n, g, m1, end), x in zip(lab, base) if g.info.get("long_term") is want]
        if xs:
            out.append(f"{label} | {_stats(xs)}")
    out += ["", "اگر معامله‌های هم‌جهت با H4 بعد از «پایداری» بدون هدف بمانند (فقط همین معامله‌ها عوض می‌شوند):",
            "سناریو | هم‌جهت | رسیده به پایداری | ≥۵R | ≥۱۰R | ≥۲۰R | جمع R پایه | جمع R با H4 | "
            "با نیمی از معامله در ۳R | تفاوت نیمه اول | تفاوت نیمه دوم | میانگین روز | بیشترین روز"]
    detail = []
    for name, ov in H4_VARIANTS:
        ctxs = {n: H4.prepare(d["h1"], ov) for n, d in data.items()}
        half = len(lab) // 2
        stable = n5 = n10 = n20 = 0
        b_tot = v_tot = split_tot = 0.0
        d1 = d2 = 0.0
        days_held, cnt = [], 0
        rows = []
        for idx, ((n, g, m1, end), b) in enumerate(zip(lab, base)):
            if H4.potential(ctxs[n], g.direction, g.entry, g.time) is not True:
                continue
            cnt += 1
            res = H4.simulate(ctxs[n], g, data[n]["m1"], data[n]["t_m1"], end)
            b_tot += b
            v_tot += res["r"]
            sr = ctxs[n].cfg["stable_r"]
            split_tot += (0.5 * sr + 0.5 * res["r"]) if res["stable"] else res["r"]
            if idx < half:
                d1 += res["r"] - b
            else:
                d2 += res["r"] - b
            if res["stable"]:
                stable += 1
                n5 += res["mfe"] >= 5
                n10 += res["mfe"] >= 10
                n20 += res["mfe"] >= 20
                days_held.append(res["days"])
                rows.append((g.time, n, g, b, res))
        avg_d = sum(days_held) / len(days_held) if days_held else 0.0
        out.append(f"{name} | {cnt} | {stable} | {n5} | {n10} | {n20} | {b_tot:+.1f} | {v_tot:+.1f} | "
                   f"{split_tot:+.1f} | {d1:+.1f} | {d2:+.1f} | {avg_d:.1f} | {max(days_held, default=0.0):.1f}")
        if not ov:
            detail = rows
    out += ["", "═══ معامله‌های بلندمدت (حالت پایه): آن‌هایی که به پایداری رسیدند ═══",
            "ساعت‌ها به وقت متاتریدر. R پایه = با هدف ۳R، R با H4 = بدون هدف."]
    for tm, n, g, b, res in detail:
        d = "BUY↗️" if g.direction == "BUY" else "SELL↘️"
        why = {"floor": "کف +۲R", "sar": "برخورد SAR", "end_of_data": "پایان داده"}.get(res["reason"], res["reason"])
        out.append(f"{R.server_hm(tm)} ({R.server_day(tm)}) - {n} - {d} - پایه {b:+.1f}R | با H4 {res['r']:+.1f}R | "
                   f"بیشترین {res['mfe']:.1f}R | {res['days']:.1f} روز | خروج: {why}")
    return out


def compare_table(data, days):
    """One run per prepared scenario (scenarios.SUITE) -> a comparison table."""
    out = ["", "═══ مقایسه سناریوهای ضرر (همه معامله‌ها، همین بازه) ═══",
           "سناریو | معامله | جمع R | میانگین | نیمه اول | نیمه دوم | افت | ضرر | صفر | سود کوچک | سود | به تفکیک نماد",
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
        per = {}
        for (n, _, _, _), x in zip(lab, rs):
            per[n] = per.get(n, 0.0) + x
        sym = " ".join(f"{k[:6]} {v:+.0f}" for k, v in sorted(per.items()))
        out.append(f"{name} | {len(rs)} | {sum(rs):+.1f} | {sum(rs) / len(rs):+.2f} | {sum(rs[:half]):+.1f} | "
                   f"{sum(rs[half:]):+.1f} | {dd:.1f} | {loss} ({100 * loss // len(rs)}٪) | {zero} | "
                   f"{len(rs) - loss - zero - win} | {win} | {sym}")
    return out


def finish(out):
    """Print the result, save it to trades_result.txt and (if the secrets are set) send it to Telegram."""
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
    for n, d in data.items():
        H4CTX[n] = H4.prepare(d["h1"])

    rows, lab, debug = collect(data, days, kwargs)
    rows.sort(key=lambda r: r[1])
    if debug and DR.SETTINGS["only_debug"]:      # the wave debug alone (what happened to every H2 wave)
        finish(DR.render(debug, days[0][0].replace("-", "/"), days[-1][0].replace("-", "/"), len(days), desc))
        return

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
        out += h4_tables(data, days)
    if debug:
        out += [""] + DR.render(debug, days[0][0].replace("-", "/"), days[-1][0].replace("-", "/"), len(days), desc)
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
    finish(out)


if __name__ == "__main__":
    main()
