#!/usr/bin/env python3
"""Clean fixed report v2 (dollars + percents only).
Usage: python3 fill_clean.py DIR [DIR2 ...] [--spread 1.4] [--pip-usd 0.10] [--symbols A,B] [--instant 10]
DIR = folder with analysis_trades.csv and analysis_paths.txt.gz (several DIRs are merged).
Money model: fixed 0.01 lot -> pip-usd dollars per pip; spread paid on every trade."""
import csv, gzip, os, sys, statistics as st, collections

args = sys.argv[1:]
def opt(name, default):
    if name in args:
        i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
    return default
SP = float(opt("--spread", 1.4)); PIPUSD = float(opt("--pip-usd", 0.10))
SYMS = opt("--symbols", "EURUSD,USDCHF,USDCAD,EURJPY").split(",")
INST = int(opt("--instant", 10))
dirs = args

rows, paths = [], {}
for d in dirs:
    for r in csv.DictReader(open(os.path.join(d, "analysis_trades.csv"), encoding="utf-8")):
        if r["symbol"] in SYMS:
            r["_d"] = d; rows.append(r)
    with gzip.open(os.path.join(d, "analysis_paths.txt.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            k, _, rest = line.rstrip("\n").partition("|")
            fpart = rest.split("|F:", 1)[1] if "|F:" in rest else ""
            paths[(d, k)] = fpart

def f(r, k):
    try: return float(r[k])
    except Exception: return None

days = sorted({r["day"] for r in rows}); half_cut = days[len(days) // 2]
for r in rows:
    r["half"] = 1 if r["day"] < half_cut else 2
    risk_usd = f(r, "risk_pips") * PIPUSD
    r["risk_usd"] = risk_usd
    r["gross"] = f(r, "r") * risk_usd
    r["net"] = r["gross"] - SP * PIPUSD
    r["mfe_usd"] = (f(r, "mfe_r") or 0) * risk_usd
    # minutes to stop and best move before the stop
    mins, best = None, 0.0
    if r["cls"] == "FAIL":
        m = 0; mx = -9
        for tok in paths[(r["_d"], r["id"])].split():
            if tok.startswith("~"):
                m += int(tok[1:]); continue
            fv, av = tok.split("/")[:2]
            if int(av) >= 100:
                mins = m; best = max(mx, 0) / 100; break
            mx = max(mx, int(fv)); m += 1
    r["mins"] = mins; r["best_before_stop"] = best

N = len(rows)
def pct(a, b): return f"{100 * a / b:.0f}٪" if b else "-"
def usd(x): return f"{x:+.0f} دلار" if abs(x) >= 10 else f"{x:+.2f} دلار"
def tot(rs, k="net"): return sum(r[k] for r in rs)
SPU = SP * PIPUSD
fails = [r for r in rows if r["cls"] == "FAIL"]
out = []; P = out.append
P("# گزارش ثابت (دلار و درصد)")
P(f"\nحجم ثابت ۰.۰۱ لات (هر پیپ {PIPUSD:.2f} دلار). اسپرد {SP} پیپ = {SPU:.2f} دلار روی هر معامله. "
  f"{N} معامله، {days[0]} تا {days[-1]}. نمادها: {', '.join(SYMS)}.")

# ---------- 1 losses
P(f"\n## ۱. ضررها: {len(fails)} معامله از {N} = {pct(len(fails), N)}")
P("\n**چه زمانی استاپ خورد:**\n| زمان بعد از ورود | تعداد | درصد از ضررها | درصد از کل معامله‌ها | ضرر با اسپرد |\n|---|---|---|---|---|")
for lo, hi, lab in ((0, INST, f"ضرر آنی (تا {INST} دقیقه)"), (INST + 1, 30, f"{INST+1} تا ۳۰ دقیقه"), (31, 60, "۳۱ تا ۶۰ دقیقه"), (61, 120, "۶۱ تا ۱۲۰ دقیقه"), (121, 10**9, "بیش از ۱۲۰ دقیقه")):
    rs = [r for r in fails if r["mins"] is not None and lo <= r["mins"] <= hi]
    P(f"| {lab} | {len(rs)} | {pct(len(rs), len(fails))} | {pct(len(rs), N)} | {usd(tot(rs))} |")
P("\n**قبل از استاپ تا کجا به نفع رفته بود (برحسب دلار سود شناور):**\n| بیشترین سود شناور قبل از استاپ | تعداد | درصد از ضررها | درصد از کل معامله‌ها |\n|---|---|---|---|")
for lo, hi, lab in ((-1, 0.3, "اصلاً نرفت (کمتر از ۳۰٪ ریسک)"), (0.3, 0.5, "۳۰٪ تا ۵۰٪ ریسک"), (0.5, 0.8, "۵۰٪ تا ۸۰٪ ریسک"), (0.8, 2, "۸۰٪ تا ۱۰۰٪ ریسک")):
    rs = [r for r in fails if lo <= r["best_before_stop"] < hi]
    P(f"| {lab} | {len(rs)} | {pct(len(rs), len(fails))} | {pct(len(rs), N)} |")
P("\n**پایان معامله‌های غیرضرر:**")
P("| نتیجه | تعداد | درصد از کل | میانگین هر معامله با اسپرد |\n|---|---|---|---|")
for k, nm in (("NEUTRAL", "خنثی ⚪ (به قیمت ورود برگشت)"), ("USEFUL", "مفید ✅ (حداقل ۲ برابر ریسک)"), ("EXCELLENT", "عالی 🌟 (حداقل ۴ برابر ریسک)"), ("OPEN", "نامشخص ⏳ (آخر روز معلوم نشد)")):
    rs = [r for r in rows if r["cls"] == k]
    if rs: P(f"| {nm} | {len(rs)} | {pct(len(rs), N)} | {usd(tot(rs)/len(rs))} |")

# ---------- 2 profits
avg_risk = st.mean(r["risk_usd"] for r in rows)
P(f"\n## ۲. سودها: چقدر حرکت می‌کنن (ریسک میانگین هر معامله {avg_risk:.2f} دلار)")
P("| رسیدن به | تعداد | درصد از کل معامله‌ها | حدود دلار |\n|---|---|---|---|")
for lim in (0.3, 0.5, 1, 2, 3, 4, 6):
    c = sum(1 for r in rows if (f(r, "mfe_r") or 0) >= lim)
    P(f"| {int(lim*100)}٪ ریسک | {c} | {pct(c, N)} | {lim*avg_risk:.2f} |")
mf = [f(r, "mfe_r") or 0 for r in rows]
P(f"\nمیانه بیشترین حرکت: {st.median(mf)*avg_risk:.2f} دلار. میانگین: {st.mean(mf)*avg_risk:.2f} دلار.")
P("\n**نتیجه نهایی با قانون فعلی:**\n| نتیجه | تعداد | درصد | بدون اسپرد | با اسپرد |\n|---|---|---|---|---|")
for k, nm in (("FAIL", "ضرر ❌"), ("NEUTRAL", "خنثی ⚪"), ("USEFUL", "مفید ✅"), ("EXCELLENT", "عالی 🌟"), ("OPEN", "نامشخص ⏳")):
    rs = [r for r in rows if r["cls"] == k]
    if rs: P(f"| {nm} | {len(rs)} | {pct(len(rs), N)} | {usd(tot(rs,'gross'))} | {usd(tot(rs))} |")
P(f"| **جمع** | {N} | ۱۰۰٪ | **{usd(tot(rows,'gross'))}** | **{usd(tot(rows))}** |")
h1 = [r for r in rows if r["half"] == 1]; h2 = [r for r in rows if r["half"] == 2]
P(f"\nنیمه اول سال: {usd(tot(h1))} ({len(h1)} معامله). نیمه دوم: {usd(tot(h2))} ({len(h2)} معامله).")

# ---------- 3 late / far
P("\n## ۳. معامله‌های دور یا دیررس (چهار گروه مساوی، از کمترین تا بیشترین)")
instset = set(id(r) for r in fails if r["mins"] is not None and r["mins"] <= INST)
def quart_table(title, key, unit, dec=0):
    vals = [(f(r, key), r) for r in rows if f(r, key) is not None]
    if len(vals) < 40: return
    vals.sort(key=lambda x: x[0]); n = len(vals)
    P(f"\n**{title}**\n| گروه | محدوده | معامله | درصد ضرر | ضرر آنی | نتیجه نهایی | نیمه اول / دوم |\n|---|---|---|---|---|---|---|")
    for i in range(4):
        seg = vals[i * n // 4:(i + 1) * n // 4]; rs = [r for _, r in seg]
        lf = sum(1 for r in rs if r["cls"] == "FAIL"); ii = sum(1 for r in rs if id(r) in instset)
        a = [r for r in rs if r["half"] == 1]; b = [r for r in rs if r["half"] == 2]
        P(f"| {i+1} | {seg[0][0]:.{dec}f} تا {seg[-1][0]:.{dec}f} {unit} | {len(rs)} | {pct(lf, len(rs))} | {pct(ii, len(rs))} | {usd(tot(rs))} | {usd(tot(a))} / {usd(tot(b))} |")
quart_table("فاصله ورود از لبه ناحیه M15 (مثبت = ورود بیرون ناحیه در جهت معامله، منفی = داخل ناحیه؛ برحسب ATR پانزده دقیقه)", "entry_vs_zone_atr15", "ATR", 1)
quart_table("زمان از شروع جهت دو ساعته تا ورود", "min_h2_to_entry", "دقیقه")
quart_table("زمان از شکست M15 تا ورود", "min_break_to_entry", "دقیقه")
quart_table("طول مرحله دو دقیقه تا ورود", "min_m2stage_to_entry", "دقیقه")
quart_table("اندازه حد ضرر", "risk_pips", "پیپ", 1)

# ---------- 4 spread
P(f"\n## ۴. اسپرد {SP} پیپ: چه چیزی باید درست بشه")
gross = tot(rows, "gross"); cost = N * SPU; net = gross - cost
af = st.mean(r["net"] for r in fails) if fails else 0
P("| مورد | مقدار |\n|---|---|")
P(f"| سود خام کل (بدون اسپرد) | {usd(gross)} |")
P(f"| هزینه اسپرد کل ({N} × {SPU:.2f}) | {usd(-cost)} |")
P(f"| نتیجه نهایی | {usd(net)} |")
P(f"| سود خام لازم هر معامله برای سربه‌سر | {SPU:.2f} دلار (الان {gross/N:.3f}) |")
P(f"| سود خام هر معامله، برابر چند برابر الان | {SPU/(gross/N):.1f} برابر |" if gross > 0 else "| سود خام هر معامله | منفی است |")
P(f"\n**اگه ضررها کم بشن (ضرر حذف می‌شه و معامله اصلاً گرفته نمی‌شه)**\n| درصد ضرر از معامله‌های باقی‌مانده | ضرر حذف‌شده | معامله باقی‌مانده | نتیجه نهایی |\n|---|---|---|---|")
L = len(fails); now = L / N
for t in (now, 0.40, 0.30, 0.20, 0.10):
    if t > now + 1e-9: continue
    k = (L - t * N) / (1 - t) if t < 1 else 0
    P(f"| {100*t:.0f}٪ | {k:.0f} | {N-k:.0f} | {usd(net + k*(-af))} |")
P(f"\n**اگه ضررهای آنی کامل به خنثی تبدیل بشن (فقط اسپرد می‌دن):** {usd(net + sum(-r['net'] for r in rows if id(r) in instset) - len(instset)*SPU)}")

# ---------- 5 psychology
P("\n## ۵. روانی")
dd = collections.defaultdict(list)
for r in rows: dd[r["day"]].append(r)
dl = sorted(dd); dn = [tot(dd[d]) for d in dl]
ps = sum(1 for x in dn if x > 0); ng = sum(1 for x in dn if x < 0)
def streak(sign):
    best = cur = 0; runs = []
    for x in dn:
        if (x > 0) == sign and x != 0: cur += 1
        else:
            if cur: runs.append(cur)
            cur = 0
    if cur: runs.append(cur)
    return (max(runs) if runs else 0, st.mean(runs) if runs else 0)
P("| مورد | مقدار |\n|---|---|")
P(f"| تعداد روز | {len(dl)} |")
P(f"| سیگنال در روز (میانگین / بیشترین) | {N/len(dl):.1f} / {max(len(v) for v in dd.values())} |")
P(f"| روز سودده / ضررده | {pct(ps, len(dn))} / {pct(ng, len(dn))} |")
P(f"| میانگین هر روز | {usd(st.mean(dn))} |")
P(f"| میانگین روز سودده / روز ضررده | {usd(st.mean([x for x in dn if x>0]) if ps else 0)} / {usd(st.mean([x for x in dn if x<0]) if ng else 0)} |")
P(f"| بهترین / بدترین روز | {usd(max(dn))} / {usd(min(dn))} |")
a, b = streak(True), streak(False)
P(f"| روز سودده پیاپی (بیشترین / میانگین) | {a[0]} / {a[1]:.1f} |")
P(f"| روز ضررده پیاپی (بیشترین / میانگین) | {b[0]} / {b[1]:.1f} |")
seq = sorted(rows, key=lambda r: float(r["entry_epoch"]))
cur = mx = 0; bal = 100.0; peak = 100.0; ddm = 0.0; zero = None
for i, r in enumerate(seq, 1):
    cur = cur + 1 if r["net"] <= 0 else 0; mx = max(mx, cur)
    bal += r["net"]; peak = max(peak, bal); ddm = max(ddm, peak - bal)
    if bal <= 0 and zero is None: zero = i
P(f"| ضرر پیاپی معامله‌ها (بیشترین) | {mx} معامله |")
P(f"| بزرگ‌ترین افت اکانت | {ddm:.0f} دلار |")
P(f"| اکانت ۱۰۰ دلاری در پایان | {bal:.0f} دلار" + (f" (در معامله {zero} صفر می‌شه)" if zero else "") + " |")
mo = collections.defaultdict(float); mc = collections.defaultdict(int)
for r in rows: mo[r["day"][:7]] += r["net"]; mc[r["day"][:7]] += 1
P("\n| ماه | معامله | نتیجه نهایی |\n|---|---|---|")
for m in sorted(mo): P(f"| {m} | {mc[m]} | {usd(mo[m])} |")

print("\n".join(out))
open(os.path.join(dirs[0], "clean_report.txt"), "w", encoding="utf-8").write("\n".join(out))
