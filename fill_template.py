"""
fill_template.py - Claude's tool: fills the FIXED analysis report from the analysis_* files of ONE run.
  python3 fill_template.py DIR [--low 0.0] [--high 0.6] [--jpy-high 0.9] [--news file] [--symbols EURUSD,USDCHF,USDCAD,EURJPY]
DIR holds analysis_header.txt, analysis_trades.csv, analysis_paths.txt.gz, analysis_days.csv.
Everything is in R (risk multiples). The exits are simulated on the 1-minute path with the rules of report.judge
(the stop first inside a candle, risk free at +1R, target 3R); "the official result" is the one of the backtest list.
"""
import argparse, csv, gzip, os, statistics as st, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--low", type=float, default=0.0)
ap.add_argument("--high", type=float, default=0.6)
ap.add_argument("--jpy-high", type=float, default=0.9)
ap.add_argument("--news", default="")
ap.add_argument("--symbols", default="EURUSD,USDCHF,USDCAD,EURJPY")
ap.add_argument("--min-n", type=int, default=150)
A = ap.parse_args()
SYMS = A.symbols.split(",")

# ------------------------------------------------------------------ load
D = A.dir
header = open(os.path.join(D, "analysis_header.txt"), encoding="utf-8").read()
T = [r for r in csv.DictReader(open(os.path.join(D, "analysis_trades.csv"), encoding="utf-8")) if r["symbol"] in SYMS]
paths = {}
for line in gzip.open(os.path.join(D, "analysis_paths.txt.gz"), "rt", encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    tid, pre, fut = line.split("|")

    def parse(s):
        fav, adv, cl, mins, m, gap = [], [], [], [], 0, 0
        for tok in s[2:].split():
            if tok.startswith("~"):
                gap += int(tok[1:])
                continue
            a, b, c = tok.split("/")
            fav.append(int(a) / 100); adv.append(int(b) / 100); cl.append(int(c) / 100)
            mins.append(len(fav) - 1 + gap)
        return np.array(fav), np.array(adv), np.array(cl), np.array(mins)
    paths[tid] = parse(fut)
DAYS = list(csv.DictReader(open(os.path.join(D, "analysis_days.csv"), encoding="utf-8")))
for r in T:
    for k in ("risk_pips", "r", "mfe_r", "end_r", "entry_epoch", "hour", "weekday", "month", "dom"):
        r[k] = float(r[k])
    for k in ("risk_atr", "tooth_zone_atr", "h2_range_atr", "m15_max_range_atr4", "m15_last_range_atr", "m2_max_range_atr30",
              "m2_wick_frac30", "m2_flips30", "m2_big_candles30", "stretch_atr", "min_h2_to_entry", "min_break_to_entry",
              "min_m2stage_to_entry"):
        r[k] = float(r[k]) if r[k] != "" else None
T.sort(key=lambda r: r["entry_epoch"])
labels = sorted(set(r["day"] for r in T))
MID = labels[len(labels) // 2]
for r in T:
    r["half"] = 0 if r["day"] < MID else 1
N = len(T)
med = {s: st.median(r["risk_pips"] for r in T if r["symbol"] == s) for s in SYMS if any(r["symbol"] == s for r in T)}


def spread_of(sym, level):
    if level == "low":
        return A.low
    return A.jpy_high if sym.endswith("JPY") else A.high


# ------------------------------------------------------------------ exit simulation (vectorised, report.judge rules)
def first(mask, start=0):
    if start >= len(mask):
        return None
    sub = mask[start:]
    return start + int(np.argmax(sub)) if sub.any() else None


def sim(p, S=1.0, tp=3.0, rf=1.0, be=0.0, cancel=None):
    """p = (fav, adv, close, minutes) in ORIGINAL R. S = stop distance in original R. Result in NEW R (risk = S).
    cancel = (minutes, fav_needed): at that minute, if the best point so far < fav_needed, leave at the close.
    returns (r, kind, exit_minute)"""
    fav, adv, cl, mins = p
    if len(fav) == 0:
        return 0.0, "OPEN", 0
    ev = []
    i_sl = first(adv >= S)
    i_rf = first(fav >= rf * S) if rf is not None else None
    i_tp = first(fav >= tp * S) if tp is not None else None
    if i_sl is not None and (i_rf is None or i_sl <= i_rf):
        ev.append((i_sl, 0, -1.0, "SL"))
    if i_rf is not None:
        j = first(adv >= -be * S, i_rf + 1)
        if j is not None:
            ev.append((j, 0, be, "BE"))
    if i_tp is not None:
        ev.append((i_tp, 1, float(tp), "TP"))
    if cancel is not None:
        i_c = first(mins >= cancel[0])
        if i_c is not None and fav[:i_c + 1].max() < cancel[1] * S:
            ev.append((i_c, 0.5, cl[i_c] / S, "CANCEL"))
    if not ev:
        return cl[-1] / S, "OPEN", int(mins[-1])
    i, _, r, k = min(ev)
    return r, k, int(mins[i])


def sim_limit(p, Y, Nmin, S=1.0, tp=3.0, rf=1.0):
    """A limit entry Y R BETTER than the signal price, valid Nmin minutes, same stop price. None = not filled."""
    fav, adv, cl, mins = p
    i = first((adv >= Y) & (mins <= Nmin))
    if i is None or i + 1 >= len(fav):
        return None
    dist = S - Y
    if dist <= 0.05:
        return None
    q = ((fav[i + 1:] + Y) / dist, (adv[i + 1:] - Y) / dist, (cl[i + 1:] + Y) / dist, mins[i + 1:])
    r, k, m = sim(q, S=1.0, tp=tp, rf=rf)
    return r, k, m, dist


def spread_cost(sym, level, risk_pips, mult=1.0):
    return spread_of(sym, level) / (risk_pips * mult)


# ------------------------------------------------------------------ result of a rule over a set of trades
class Res:
    def __init__(self):
        self.rows = []      # (trade, r, kind, minute, risk_mult)

    def add(self, t, r, k, m, mult=1.0):
        self.rows.append((t, r, k, m, mult))

    def n(self):
        return len(self.rows)

    def total(self, level=None):
        s = 0.0
        for t, r, k, m, mult in self.rows:
            s += r
            if level:
                s -= spread_cost(t["symbol"], level, t["risk_pips"], mult)
        return s

    def half(self, h, level=None):
        s = 0.0
        for t, r, k, m, mult in self.rows:
            if t["half"] == h:
                s += r - (spread_cost(t["symbol"], level, t["risk_pips"], mult) if level else 0)
        return s

    def loss_pct(self):
        return 100 * sum(1 for x in self.rows if x[2] == "SL") / max(len(self.rows), 1)

    def instant_pct(self, minutes=10):
        return 100 * sum(1 for x in self.rows if x[2] == "SL" and x[3] <= minutes) / max(len(self.rows), 1)

    def be_pct(self):
        return 100 * sum(1 for x in self.rows if x[2] == "BE") / max(len(self.rows), 1)

    def win_pct(self):
        return 100 * sum(1 for x in self.rows if x[1] > 0.5) / max(len(self.rows), 1)

    def dd(self, level=None):
        peak = cur = worst = 0.0
        for t, r, k, m, mult in sorted(self.rows, key=lambda x: x[0]["entry_epoch"]):
            cur += r - (spread_cost(t["symbol"], level, t["risk_pips"], mult) if level else 0)
            peak = max(peak, cur)
            worst = max(worst, peak - cur)
        return worst

    def breakeven(self):
        tot = self.total()
        cost01 = sum(0.1 / (t["risk_pips"] * mult) for t, r, k, m, mult in self.rows)
        return (tot / cost01 * 0.1) if tot > 0 and cost01 > 0 else 0.0


def run(sel, **kw):
    out = Res()
    for t in sel:
        r, k, m = sim(paths[t["id"]], **kw)
        out.add(t, r, k, m, kw.get("S", 1.0))
    return out


def official(sel):
    out = Res()
    for t in sel:
        kind = {"SL": "SL", "BE": "BE", "TP": "TP"}.get(t["trade"], "OPEN")
        mins = 0
        out.add(t, t["r"], kind, mins)
    return out


# ------------------------------------------------------------------ text helpers
def f1(x):
    return f"{x:+.1f}R"


def table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


OUT = []


def P(s=""):
    OUT.append(s)


def cfg_row(name, value, res, extra=""):
    return [name, value, res.n(), f"{res.loss_pct():.0f}٪", f"{res.instant_pct():.0f}٪", f1(res.half(0)), f1(res.half(1)),
            f1(res.total()), f1(res.total("low")), f1(res.total("high"))]


HEAD_TECH = ["مشخصه", "مقدار", "معامله", "ضرر٪", "ضرر آنی٪", "نیمه اول", "نیمه دوم", "مجموع", "اسپرد کم", "اسپرد زیاد"]

# ------------------------------------------------------------------ 0 header
base_off = official(T)
P("# گزارش ثابت تحلیل سناریو")
P()
P("## ۰. سربرگ")
hl = {l.split(":", 1)[0]: l.split(":", 1)[1].strip() for l in header.split("\n") if ":" in l}
P(table(["مورد", "مقدار"], [["سناریو", hl.get("layer_m2", "")], ["بازه", hl.get("period", "")],
                            ["نیمه اول", f"{labels[0]} تا {MID} (بدون خودش)"], ["نیمه دوم", f"{MID} تا {labels[-1]}"],
                            ["نمادها", ", ".join(SYMS)], ["اسپرد کم / زیاد", f"{A.low} / {A.high} پیپ (EURJPY: {A.jpy_high})"],
                            ["معامله‌ها", N]]))
P("## ۱. قوانین فعال")
P(table(["مورد", "مقدار"], [["تنظیم‌های لایه سوم", hl.get("layer_m2 CONFIG (merged)", "")], ["لغو M15 قاطع", hl.get("REJECT_ATR", "")],
                            ["هدف / ریسک‌فری", f"{hl.get('report.TP_R', '')}R / {hl.get('report.BE_R', '')}"],
                            ["فیلتر فعال", "هیچ"], ["اسپرد در داده", "ندارد (Dukascopy bid)"]]))

# ------------------------------------------------------------------ 2 losses
P("## ۲. ضررها")
L = [t for t in T if t["cls"] == "FAIL"]
Lstats = []
for t in L:
    fav, adv, cl, mins = paths[t["id"]]
    i = first(adv >= 1.0)
    if i is None:
        continue
    Lstats.append((t, int(mins[i]), float(fav[:i + 1].max())))
Rloss = lambda sel: sum(t["r"] for t in sel)
inst = [x for x in Lstats if x[1] <= 10]
nomove = [x for x in Lstats if x[2] < 0.3]
cris = [x for x in Lstats if 0.5 <= x[2] < 1.0]
late = [x for x in Lstats if x[1] > 60]
P("### ۲-الف. ترکیب ضررها (گروه‌ها هم‌پوشانی دارن)")
P(table(["نوع ضرر", "تعریف", "تعداد", "درصد از همه معامله‌ها", "مجموع"],
        [["ضرر آنی", "استاپ تا ۱۰ دقیقه", len(inst), f"{100 * len(inst) / N:.0f}٪", f1(-len(inst))],
         ["ضرر بدون حرکت", "هیچ‌وقت به ‎+0.3R نرسید", len(nomove), f"{100 * len(nomove) / N:.0f}٪", f1(-len(nomove))],
         ["ضرر بعد از حرکت", "قبل از استاپ به ‎+0.5R تا 1R رسید", len(cris), f"{100 * len(cris) / N:.0f}٪", f1(-len(cris))],
         ["ضرر دیرهنگام", "استاپ بعد از ۶۰ دقیقه", len(late), f"{100 * len(late) / N:.0f}٪", f1(-len(late))],
         ["همه ضررها", "", len(L), f"{100 * len(L) / N:.0f}٪", f1(-len(L))]]))
P("### ۲-ب. رفتار قیمت بعد از ضرر (تا پایان روز)")
ret = r1 = r3 = 0
for t, m, mf in Lstats:
    fav, adv, cl, mins = paths[t["id"]]
    i = first(adv >= 1.0)
    rest_f, rest_c = fav[i + 1:], cl[i + 1:]
    if len(rest_f):
        ret += int((rest_c >= 0).any()); r1 += int(rest_f.max() >= 1.0); r3 += int(rest_f.max() >= 3.0)
nL = max(len(Lstats), 1)
adv_w = []
for t in T:
    if t["mfe_r"] >= 1.0:
        fav, adv, cl, mins = paths[t["id"]]
        i = first(fav >= 1.0)
        if i is not None:
            adv_w.append(float(adv[:i + 1].max()))
P(table(["معیار", "مقدار"],
        [["میانه دقیقه تا استاپ", f"{st.median(m for _, m, _ in Lstats):.0f}" if Lstats else "-"],
         ["بعد از استاپ به قیمت ورود برگشت", f"{100 * ret / nL:.0f}٪"],
         ["بعد از استاپ به ‎+1R رسید", f"{100 * r1 / nL:.0f}٪"],
         ["بعد از استاپ به ‎+3R رسید", f"{100 * r3 / nL:.0f}٪"],
         ["بیشترین حرکت منفی معامله‌های سودده قبل از ‎+1R (میانه / ۹۰٪)",
          f"{st.median(adv_w):.2f}R / {np.percentile(adv_w, 90):.2f}R" if adv_w else "-"]]))
P("### ۲-پ. تأثیر انتظار و فیلتر روی ضرر آنی")
base_run = run(T)
rows = [["بدون فیلتر", f"{base_run.instant_pct():.0f}٪", f"{base_run.loss_pct():.0f}٪", 0, "0R", f1(base_run.total()),
         f"{f1(base_run.half(0))} / {f1(base_run.half(1))}"]]


def compare(name, res, sel_full=T):
    kept = {x[0]["id"] for x in res.rows}
    removed = [t for t in sel_full if t["id"] not in kept]
    rem_r = sum(sim(paths[t["id"]])[0] for t in removed)
    rows.append([name, f"{res.instant_pct():.0f}٪", f"{res.loss_pct():.0f}٪", len(removed), f1(rem_r), f1(res.total()),
                 f"{f1(res.half(0))} / {f1(res.half(1))}"])


for (n_, x_) in ((5, 0.3), (10, 0.5), (20, 0.5)):
    compare(f"کنسل اگر تا {n_} دقیقه به ‎+{x_}R نرسید", run(T, cancel=(n_, x_)))
for (y_, n_) in ((0.3, 10), (0.5, 20)):
    res = Res()
    for t in T:
        o = sim_limit(paths[t["id"]], y_, n_)
        if o is not None:
            res.add(t, o[0], o[1], o[2], o[3])
    compare(f"ورود بهتر ‎{y_}R با صبر {n_} دقیقه (معامله‌ای که پر نشه حذف)", res)
compare("حد ضرر ×۱.۵", run(T, S=1.5))
P(table(["روش", "ضرر آنی٪", "ضرر کل٪", "معامله حذف‌شده", "سود حذف‌شده", "مجموع کل", "نیمه اول / دوم"], rows))

# ------------------------------------------------------------------ 3 abnormal
P("## ۳. معامله‌های غیرعادی")
TYPES = [
    ("کندل خبری", "بزرگ‌ترین کندل M15 از ۴ کندل آخر ≥ ۳ برابر ATR", lambda t: (t["m15_max_range_atr4"] or 0) >= 3.0),
    ("گذشت زمان", "ورود بیش از ۴ ساعت بعد از H2 یا ۲ ساعت بعد از شکست M15",
     lambda t: (t["min_h2_to_entry"] or 0) > 240 or (t["min_break_to_entry"] or 0) > 120),
    ("بازار شادویی", "سایه‌ها بیش از دو برابر بدنه (۳۰ کندل M2)", lambda t: (t["m2_wick_frac30"] or 0) > 2 / 3),
    ("بازار بهم‌ریخته", "بیش از ۱۸ تغییر جهت کندل در ۳۰ کندل M2", lambda t: (t["m2_flips30"] or 0) > 18),
    ("کندل بزرگ M2", "حداقل ۳ کندل M2 بزرگ‌تر از ۲ برابر ATR در ۳۰ کندل", lambda t: (t["m2_big_candles30"] or 0) >= 3),
    ("ساعت کم‌حجم", "ورود قبل از ۰۸:۰۰ یا بعد از ۱۸:۰۰ (متاتریدر)", lambda t: t["hour"] < 8 or t["hour"] >= 18)]
P(table(["نوع", "تعریف"], [[a, b] for a, b, _ in TYPES]))
rows, dec = [], []
tot_all = base_run.total()
for name, defn, fn in TYPES + [("سالم (هیچ‌کدام)", "", None)]:
    sel = [t for t in T if (fn is None and not any(f(t) for _, _, f in TYPES)) or (fn is not None and fn(t))]
    if not sel:
        continue
    r = run(sel)
    rows.append([name, len(sel), f"{r.loss_pct():.0f}٪", f"{r.instant_pct():.0f}٪", f1(r.total()), f1(r.half(0)), f1(r.half(1)),
                 f1(tot_all - r.total()) if fn is not None else "-"])
    if fn is not None:
        dec.append((name, len(sel), r.half(0) < 0 and r.half(1) < 0))
P(table(["نوع", "معامله", "ضرر٪", "ضرر آنی٪", "مجموع", "نیمه اول", "نیمه دوم", "اگر حذف بشه: مجموع کل"], rows))
P(table(["نوع", "فیلتر بشه؟", "چرا"],
        [[n, "بله" if neg and n_ >= A.min_n else "خیر",
          ("هر دو نیمه منفی و ≥ %d معامله" % A.min_n) if neg and n_ >= A.min_n else "هر دو نیمه منفی نیست یا کم‌نمونه"]
         for n, n_, neg in dec]))

# ------------------------------------------------------------------ 4 technical (offline)
P("## ۴. مشخصه‌های فنی")
P("همه ردیف‌ها با قانون خروج رسمی (حد ضرر ×۱، هدف ۳R، ریسک‌فری ۱R) روی معامله‌های همین اجرا حساب شدن. "
  "مشخصه‌هایی که خود موتور رو عوض می‌کنن (اندازه ناحیه، شکست با سایه یا بسته‌شدن، تنظیم‌های M15 و M2) نیاز به اجرای دوباره موتور دارن.")
rows = [cfg_row("بدون فیلتر", "همه", base_run)]
qs = np.percentile([t["tooth_zone_atr"] for t in T if t["tooth_zone_atr"] is not None], [25, 50, 75])
for lab, fn in (("ناحیه M15 ≥ میانه", lambda t: (t["tooth_zone_atr"] or 0) >= qs[1]), ("ناحیه M15 < میانه", lambda t: (t["tooth_zone_atr"] or 0) < qs[1]),
                ("ناحیه M15 ≥ ربع بالا", lambda t: (t["tooth_zone_atr"] or 0) >= qs[2])):
    sel = [t for t in T if fn(t)]
    rows.append(cfg_row("اندازه ناحیه M15 (فیلتر)", lab, run(sel)))
for lab, fn in (("تا ۱۲۰ دقیقه بعد از H2", lambda t: (t["min_h2_to_entry"] or 0) <= 120), ("تا ۲۴۰ دقیقه بعد از H2", lambda t: (t["min_h2_to_entry"] or 0) <= 240),
                ("تا ۶۰ دقیقه بعد از شکست M15", lambda t: (t["min_break_to_entry"] or 0) <= 60),
                ("تا ۱۲۰ دقیقه بعد از شکست M15", lambda t: (t["min_break_to_entry"] or 0) <= 120)):
    rows.append(cfg_row("فاصله مراحل", lab, run([t for t in T if fn(t)])))
for lab, fn in (("۰۸ تا ۱۸", lambda t: 8 <= t["hour"] < 18), ("۰۹ تا ۱۷", lambda t: 9 <= t["hour"] < 17), ("۱۰ تا ۱۶", lambda t: 10 <= t["hour"] < 16)):
    rows.append(cfg_row("ساعت (متاتریدر)", lab, run([t for t in T if fn(t)])))
for s in med:
    rows.append(cfg_row("نماد", f"بدون {s}", run([t for t in T if t["symbol"] != s])))
for th in (0.7, 1.0, 1.3):
    rows.append(cfg_row("اندازه ریسک نسبت به میانه نماد", f"≥ ×{th}", run([t for t in T if t["risk_pips"] / med[t["symbol"]] >= th])))
for (n_, x_) in ((5, 0.3), (10, 0.5)):
    rows.append(cfg_row("کنسل زمانی", f"اگر تا {n_} دقیقه به ‎+{x_}R نرسید", run(T, cancel=(n_, x_))))
for (y_, n_) in ((0.3, 10), (0.5, 20)):
    res = Res()
    for t in T:
        o = sim_limit(paths[t["id"]], y_, n_)
        if o is not None:
            res.add(t, o[0], o[1], o[2], o[3])
    rows.append(cfg_row("معامله فرضی (ورود بهتر)", f"‎{y_}R، {n_} دقیقه", res))
P(table(HEAD_TECH, rows))
tech_best = sorted(rows[1:], key=lambda r: -min(float(r[5][:-1]), float(r[6][:-1])))[:3]
P("**بهترین‌ها (بر اساس ضعیف‌ترین نیمه):**")
P(table(HEAD_TECH, tech_best))

# ------------------------------------------------------------------ 5 risk
P("## ۵. مدیریت ریسک")
P("ریسک پولی هر معامله ثابت (حجم با فاصله حد ضرر عوض می‌شه). هدف و ریسک‌فری به R جدید.")
grid = []
rows = []
for S in (1.0, 1.5, 2.0):
    for tp in (3.0, 4.0, 6.0, None):
        for rf in (None, 0.5, 1.0):
            if tp is not None and rf is not None and rf >= tp:
                continue
            res = run(T, S=S, tp=tp, rf=rf)
            grid.append((S, tp, rf, res))
            rows.append([f"×{S:g}", "آزاد" if tp is None else f"{tp:g}R", "بدون" if rf is None else f"{rf:g}R",
                         f"{res.loss_pct():.0f}٪", f"{res.be_pct():.0f}٪", f"{res.win_pct():.0f}٪", f1(res.total()),
                         f1(res.half(0)), f1(res.half(1)), f1(res.total("low")), f1(res.total("high")),
                         f"{res.dd():.0f}R", f"{res.breakeven():.2f}"])
P(table(["حد ضرر", "هدف", "ریسک‌فری", "ضرر٪", "ریسک‌فری٪", "سود٪", "مجموع", "نیمه اول", "نیمه دوم", "اسپرد کم", "اسپرد زیاد",
         "بزرگ‌ترین افت", "اسپرد سربه‌سر (پیپ)"], rows))
robust = sorted(grid, key=lambda g: -min(g[3].half(0, "low"), g[3].half(1, "low")))[:3]
P("**سه ترکیب با بهترین ضعیف‌ترین نیمه:**")
P(table(["حد ضرر", "هدف", "ریسک‌فری", "مجموع", "نیمه اول", "نیمه دوم", "اسپرد زیاد", "اسپرد سربه‌سر"],
        [[f"×{s:g}", "آزاد" if tp is None else f"{tp:g}R", "بدون" if rf is None else f"{rf:g}R", f1(r.total()), f1(r.half(0)),
          f1(r.half(1)), f1(r.total("high")), f"{r.breakeven():.2f}"] for s, tp, rf, r in robust]))

# ------------------------------------------------------------------ 6 psychology
P("## ۶. مدیریت روانی")


def day_stats(res, label):
    byday = {}
    for t, r, k, m, mult in res.rows:
        byday.setdefault(t["day"], []).append(r)
    all_days = sorted(set(d["day"] for d in DAYS if d["symbol"] in SYMS))
    dsum = [(d, sum(byday.get(d, []))) for d in all_days]
    pos = sum(1 for _, v in dsum if v > 1e-9)
    neg = sum(1 for _, v in dsum if v < -1e-9)
    zero = len(dsum) - pos - neg
    run_w = run_l = best_w = best_l = 0
    ws, ls = [], []
    for _, v in dsum:
        if v > 1e-9:
            run_w += 1
            if run_l:
                ls.append(run_l)
            run_l = 0
        elif v < -1e-9:
            run_l += 1
            if run_w:
                ws.append(run_w)
            run_w = 0
        else:
            if run_w:
                ws.append(run_w)
            if run_l:
                ls.append(run_l)
            run_w = run_l = 0
        best_w, best_l = max(best_w, run_w), max(best_l, run_l)
    ws += [run_w] if run_w else []
    ls += [run_l] if run_l else []
    trade_seq = [r for t, r, k, m, mult in sorted(res.rows, key=lambda x: x[0]["entry_epoch"])]
    streak = cur = 0
    for r in trade_seq:
        cur = cur + 1 if r < -0.5 else 0
        streak = max(streak, cur)
    cnt = [len(byday.get(d, [])) for d in all_days]
    pos_v = [v for _, v in dsum if v > 1e-9]
    neg_v = [v for _, v in dsum if v < -1e-9]
    dd = res.dd()
    acct = {}
    for risk in (1.0, 2.0):
        for lvl in ("low", "high"):
            bal, dead = 100.0, False
            for t, r, k, m, mult in sorted(res.rows, key=lambda x: x[0]["entry_epoch"]):
                bal += risk * (r - spread_cost(t["symbol"], lvl, t["risk_pips"], mult) if lvl == "high" else risk * r)
                if bal <= 0:
                    dead = True
                    break
            acct[(risk, lvl)] = "صفر شد" if dead else f"{bal:.0f} دلار"
    return [["میانگین سیگنال در روز / بیشترین", f"{st.mean(cnt):.1f} / {max(cnt)}"],
            ["میانگین سود روز", f1(st.mean(pos_v)) if pos_v else "-"], ["میانگین ضرر روز", f1(st.mean(neg_v)) if neg_v else "-"],
            ["روز مثبت / منفی / صفر", f"{100 * pos / len(dsum):.0f}٪ / {100 * neg / len(dsum):.0f}٪ / {100 * zero / len(dsum):.0f}٪"],
            ["بهترین روز", f1(max(v for _, v in dsum))], ["بدترین روز", f1(min(v for _, v in dsum))],
            ["روزهای سودده پیاپی: بیشترین / میانگین", f"{best_w} / {st.mean(ws):.1f}" if ws else f"{best_w} / -"],
            ["روزهای ضررده پیاپی: بیشترین / میانگین", f"{best_l} / {st.mean(ls):.1f}" if ls else f"{best_l} / -"],
            ["ضرر معامله‌ای پیاپی: بیشترین", streak],
            ["بزرگ‌ترین افت", f"{dd:.0f}R = {dd:.0f} دلار (ریسک ۱) / {2 * dd:.0f} دلار (ریسک ۲)"],
            ["پایان اکانت ۱۰۰ دلاری، ریسک ۱ دلار (اسپرد کم / زیاد)", f"{acct[(1.0, 'low')]} / {acct[(1.0, 'high')]}"],
            ["پایان اکانت ۱۰۰ دلاری، ریسک ۲ دلار (اسپرد کم / زیاد)", f"{acct[(2.0, 'low')]} / {acct[(2.0, 'high')]}"]], dsum


P("### قانون خروج فعلی (حد ضرر ×۱، هدف ۳R، ریسک‌فری ۱R)")
rows, _ = day_stats(base_run, "now")
P(table(["معیار", "مقدار"], rows))
s_, tp_, rf_, r_ = robust[0]
P(f"### بهترین ترکیب ریسک (حد ضرر ×{s_:g}، هدف {'آزاد' if tp_ is None else str(tp_) + 'R'}، ریسک‌فری {'بدون' if rf_ is None else str(rf_) + 'R'})")
rows, dsum = day_stats(r_, "best")
P(table(["معیار", "مقدار"], rows))
P("### جدول ماهانه (قانون خروج فعلی)")
bym = {}
for t, r, k, m, mult in base_run.rows:
    key = t["day"][:7]
    d = bym.setdefault(key, [0, 0.0, set(), set()])
    d[0] += 1
    d[1] += r
P(table(["ماه", "معامله", "مجموع"], [[k, v[0], f1(v[1])] for k, v in sorted(bym.items())]))

# ------------------------------------------------------------------ 7 calendar
P("## ۷. تقویم و کم‌حجمی")
rows = []
wd_names = ["دوشنبه", "سه‌شنبه", "چهارشنبه", "پنجشنبه", "جمعه"]
ndays_wd = {}
for d in DAYS:
    if d["symbol"] in SYMS:
        ndays_wd.setdefault(d["day"], int(d["weekday"]))
cal = []
for w in range(5):
    sel = [t for t in T if int(t["weekday"]) == w]
    nd = sum(1 for d_, wd in ndays_wd.items() if wd == w)
    if sel:
        cal.append((wd_names[w], nd, sel))
cal.append(("ابتدای ماه (روز ۱ تا ۳)", len({t["day"] for t in T if t["dom"] <= 3}), [t for t in T if t["dom"] <= 3]))
cal.append(("پایان ماه (روز ۲۸ به بعد)", len({t["day"] for t in T if t["dom"] >= 28}), [t for t in T if t["dom"] >= 28]))
cal.append(("هفته تعطیلات (۲۲ دسامبر تا ۲ ژانویه)", len({t["day"] for t in T if (t["month"] == 12 and t["dom"] >= 22) or (t["month"] == 1 and t["dom"] <= 2)}),
            [t for t in T if (t["month"] == 12 and t["dom"] >= 22) or (t["month"] == 1 and t["dom"] <= 2)]))
rng = {}
for d in DAYS:
    if d["symbol"] in SYMS:
        rng.setdefault(d["symbol"], []).append(float(d["day_range_pips"]))
q25 = {s: np.percentile(v, 25) for s, v in rng.items()}
dr = {(d["day"], d["symbol"]): float(d["day_range_pips"]) for d in DAYS}
cal.append(("روز کم‌حجم (ربع پایین دامنه روز نماد)", "-", [t for t in T if dr.get((t["day"], t["symbol"]), 1e9) <= q25[t["symbol"]]]))
cal.append(("روز پرنوسان (ربع بالای دامنه روز نماد)", "-", [t for t in T if dr.get((t["day"], t["symbol"]), 0) >= np.percentile(rng[t["symbol"]], 75)]))
if A.news and os.path.exists(A.news):
    nd_set = {l.strip() for l in open(A.news) if l.strip() and not l.startswith("#")}
    cal.append(("روز خبری (فهرست تو)", len(nd_set), [t for t in T if t["day"] in nd_set]))
else:
    cal.append(("روز خبری", "فهرست تاریخ‌ها لازمه", []))
for name, nd, sel in cal:
    if not sel:
        rows.append([name, nd, 0, "-", "-", "-"])
        continue
    r = run(sel)
    rows.append([name, nd, len(sel), f"{r.total() / len(sel):+.3f}R", f"{r.loss_pct():.0f}٪", f1(r.total())])
P(table(["نوع روز", "تعداد روز", "معامله", "میانگین هر معامله", "ضرر٪", "مجموع"], rows))

# ------------------------------------------------------------------ 8 summary
P("## ۸. جمع‌بندی این سناریو")
P(table(["مورد", "مقدار"],
        [["قانون خروج فعلی (مجموع / نیمه اول / نیمه دوم)", f"{f1(base_run.total())} / {f1(base_run.half(0))} / {f1(base_run.half(1))}"],
         ["مجموع با اسپرد کم / زیاد", f"{f1(base_run.total('low'))} / {f1(base_run.total('high'))}"],
         ["بهترین ترکیب ریسک", f"×{s_:g}، {'آزاد' if tp_ is None else str(tp_) + 'R'}، ریسک‌فری {'بدون' if rf_ is None else str(rf_) + 'R'}: {f1(r_.total())} "
          f"({f1(r_.half(0))} / {f1(r_.half(1))})"],
         ["اسپرد سربه‌سر بهترین ترکیب", f"{r_.breakeven():.2f} پیپ"]]))
# how well the simulation reproduces the official list
mis = sum(1 for t, r, k, m, mult in base_run.rows if abs(r - t["r"]) > 0.15)
P(f"*صحت شبیه‌سازی: مجموع رسمی لیست {f1(sum(t['r'] for t in T))} در برابر شبیه‌سازی {f1(base_run.total())}؛ {mis} معامله از {N} نتیجه‌ی متفاوت داشتن.*")

text = "\n".join(OUT)
open(os.path.join(D, "report.md"), "w", encoding="utf-8").write(text)
print(text)
