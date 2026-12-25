"""
sweep.py - OFFLINE backtest of the M2 layer over many days and many parameter sets.

No API is used here. It reads 1-minute candle files (CSV) from the folder DATA_DIR
(default "data"), one or more files per symbol, named like  eurusd-m1-bid-....csv
(the output of dukascopy-node: columns timestamp(ms,UTC), open, high, low, close).

For every weekday (Tehran) and every symbol the same data slice that the live scanner
would see at the end of that day (08:00-18:00 Tehran) is replayed with each parameter
set, and every signal is judged with the normal result rules (stop = 2-min fractal,
1R / 2R / 4R, take profit 3R).

Environment variables (all optional)
  DATA_DIR     folder of CSV files                       default "data"
  SW_FROM      first Tehran day "2026-09-01"              default = first day in data
  SW_TO        last Tehran day                            default = last day in data
  SW_SYMBOLS   e.g. "EURUSD,XAUUSD"                       default all five
  SW_PERIOD    Bollinger periods,   e.g. "14,20,30"       default "20"
  SW_DEV       Bollinger deviations, e.g. "1,1.5,2"       default "1"
  SW_BODY      min body vs avg body (0 = off) "0,1.5,2"   default "0"
  SW_CLOSE     close-near-extreme fraction (0 = off)      default "0"
  SW_TRAIN     share of days used as the first (train) half, default 0.5
  SW_WORKERS   processes                                  default = cpu count
  TG_TOKEN, TG_CHAT   if set, the summary is sent to Telegram
Output: sweep_result.csv and sweep_summary.txt
"""
from __future__ import annotations

import bisect
import calendar
import csv
import glob
import itertools
import multiprocessing as mp
import os
import sys
import time

import report as R
import scanner as SC
import engine as S

NAMES = [n for n, _ in SC.SYMBOLS]
FILE_KEY = {"EURUSD": "eurusd", "USDCHF": "usdchf", "USDCAD": "usdcad",
            "EURJPY": "eurjpy", "XAUUSD": "xauusd"}

_DATA = {}   # symbol -> dict(m1, h1, m15, t_m1, t_h1, t_m15)  (filled once, shared by workers)


# ---------------------------------------------------------------- loading
def _num(x):
    return float(x)


def load_csv(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        cols = {k.strip().lower(): k for k in (rd.fieldnames or [])}
        tcol = cols.get("timestamp") or cols.get("time") or cols.get("date")
        need = [cols.get(k) for k in ("open", "high", "low", "close")]
        if tcol is None or None in need:
            raise ValueError(f"{path}: need columns timestamp, open, high, low, close (got {rd.fieldnames})")
        for row in rd:
            raw = row[tcol].strip()
            try:
                t = float(raw)
                if t > 1e11:
                    t /= 1000.0
                t = int(t)
            except ValueError:
                t = calendar.timegm(time.strptime(raw[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S"))
            o, h, l, c = (_num(row[k]) for k in need)
            out.append(S.Candle(t - t % 60, o, h, l, c, 60))
    return out


def load_symbol(data_dir, name):
    files = sorted(glob.glob(os.path.join(data_dir, "**", FILE_KEY[name] + "*.csv"), recursive=True))
    if not files:
        return None
    by_t = {}
    for p in files:
        for c in load_csv(p):
            by_t[c.t] = c
    m1 = [by_t[t] for t in sorted(by_t)]
    h1 = S._aggregate(m1, lambda t: t // 3600, lambda t: (t // 3600) * 3600, 3600)
    m15 = S._aggregate(m1, lambda t: t // 900, lambda t: (t // 900) * 900, 900)
    return {"m1": m1, "h1": h1, "m15": m15,
            "t_m1": [c.t for c in m1], "t_h1": [c.t for c in h1], "t_m15": [c.t for c in m15]}


def slice_day(d, day_end):
    """The candles the live scanner would hold at day_end (same history sizes)."""
    def last(lst, ts, dur, n):
        i = bisect.bisect_right(ts, day_end - dur)   # candles with close_time <= day_end
        return lst[max(0, i - n):i]
    return (last(d["h1"], d["t_h1"], 3600, SC.H1_HISTORY),
            last(d["m15"], d["t_m15"], 900, SC.M15_HISTORY),
            last(d["m1"], d["t_m1"], 60, SC.M1_HISTORY))


# ---------------------------------------------------------------- one job
def run_one(job):
    name, day_start, day_end, params = job
    data = _DATA[name]
    h1, m15, m1 = slice_day(data, day_end)
    if len(m1) < 200 or not h1 or not m15:
        return []
    m2 = S.build_m2(m1)
    res = S.run_engine(S.build_h2(h1), m15, m2, day_start,
                       m2_cfg={"bb_period": params[0], "bb_dev": params[1],
                                "body_mult": params[2], "close_frac": params[3]})
    out = []
    for sig in res.signals:
        if day_start <= sig.time <= day_end:
            j = R.judge(sig, m1, int(day_end), R.pip_size(name))
            out.append((sig.time, sig.direction, j["cls"], j["realized_r"], j["mfe_r"], j["risk_pips"]))
    return out


def _init(data):
    _DATA.update(data)


# ---------------------------------------------------------------- helpers
def env_list(key, default, cast=float):
    return [cast(x) for x in os.environ.get(key, default).split(",") if x.strip() != ""]


def tehran_days(first_epoch, last_epoch):
    """Tehran weekday dates between two instants -> list of (label, day_start, day_end)."""
    days, t = [], first_epoch
    while t <= last_epoch:
        if SC.tehran_weekday(t) <= 4:
            ds, de = SC.tehran_day_bounds(t)
            label = time.strftime("%Y-%m-%d", time.gmtime(t + S.TEHRAN_OFFSET))
            if not days or days[-1][0] != label:
                days.append((label, ds, de))
        t += 86400
    return days


def parse_day(text):
    y, m, d = (int(p) for p in text.split("-"))
    return calendar.timegm((y, m, d, 12, 0, 0)) - S.TEHRAN_OFFSET


def summarize(rows):
    n = len(rows)
    cnt = {k.lower(): sum(1 for r in rows if r[2] == k) for k in R.NAMES}
    total = sum(r[3] for r in rows)
    reach1 = sum(1 for r in rows if r[4] >= 1.0)
    return {"n": n, **cnt, "total_r": total, "avg_r": (total / n) if n else 0.0,
            "reach1_pct": (100.0 * reach1 / n) if n else 0.0}


def main():
    data_dir = os.environ.get("DATA_DIR", "data")
    names = [x.strip().upper() for x in os.environ.get("SW_SYMBOLS", "").split(",") if x.strip()] or NAMES
    data = {}
    for n in names:
        d = load_symbol(data_dir, n)
        if d is None:
            print(f"{n}: no file in {data_dir}, skipped")
            continue
        data[n] = d
        print(f"{n}: {len(d['m1'])} one-minute candles")
    if not data:
        print("ERROR: no data files found")
        sys.exit(1)
    lo = max(d["m1"][0].t for d in data.values())
    hi = min(d["m1"][-1].t for d in data.values())
    first = parse_day(os.environ["SW_FROM"]) if os.environ.get("SW_FROM") else lo + 86400
    last = parse_day(os.environ["SW_TO"]) if os.environ.get("SW_TO") else hi - 86400
    days = tehran_days(first, last)
    if not days:
        print("ERROR: no weekdays in the chosen range")
        sys.exit(1)
    ntrain = max(1, int(len(days) * float(os.environ.get("SW_TRAIN", "0.5"))))
    train_labels = {d[0] for d in days[:ntrain]}

    grid = list(itertools.product(env_list("SW_PERIOD", "20", int), env_list("SW_DEV", "1"),
                                  env_list("SW_BODY", "0"), env_list("SW_CLOSE", "0")))
    print(f"{len(days)} days ({days[0][0]} .. {days[-1][0]}), train = first {ntrain}; "
          f"{len(grid)} parameter sets x {len(data)} symbols = {len(grid) * len(days) * len(data)} runs")

    workers = int(os.environ.get("SW_WORKERS", "0")) or os.cpu_count() or 2
    t0 = time.time()
    results = {}
    with mp.Pool(workers, initializer=_init, initargs=(data,)) as pool:
        for params in grid:
            jobs = [(n, ds, de, params) for (_, ds, de) in days for n in data]
            outs = pool.map(run_one, jobs, chunksize=8)
            tr, te = [], []
            for job, out in zip(jobs, outs):
                label = time.strftime("%Y-%m-%d", time.gmtime(job[1] + S.TEHRAN_OFFSET))
                (tr if label in train_labels else te).extend(out)
            results[params] = (summarize(tr), summarize(te))
    print(f"done in {time.time() - t0:.0f}s")

    keys = ["n", "fail", "neutral", "useful", "excellent", "total_r", "avg_r", "reach1_pct"]
    rowsout = []
    for params, (a, b) in results.items():
        rowsout.append((params, a, b))
    rowsout.sort(key=lambda x: x[1]["total_r"], reverse=True)   # chosen on the TRAIN half only

    with open("sweep_result.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["period", "dev", "body_mult", "close_frac"]
                   + [f"train_{k}" for k in keys] + [f"test_{k}" for k in keys])
        for params, a, b in rowsout:
            w.writerow(list(params) + [round(a[k], 3) if isinstance(a[k], float) else a[k] for k in keys]
                       + [round(b[k], 3) if isinstance(b[k], float) else b[k] for k in keys])

    def line(params, a, b):
        return (f"BB({params[0]},{params[1]}) بدنه≥{params[2]} بسته‌شدن≤{params[3]}\n"
                f"  اول: {a['n']} سیگنال | شکست {a['fail']} | خنثی {a['neutral']} | مفید+عالی {a['useful'] + a['excellent']} "
                f"| مجموع {a['total_r']:+.1f}R | به 1R رسید {a['reach1_pct']:.0f}%\n"
                f"  دوم: {b['n']} سیگنال | شکست {b['fail']} | خنثی {b['neutral']} | مفید+عالی {b['useful'] + b['excellent']} "
                f"| مجموع {b['total_r']:+.1f}R | به 1R رسید {b['reach1_pct']:.0f}%")

    out = [f"📈 بک‌تست آفلاین {days[0][0]} تا {days[-1][0]} ({len(days)} روز کاری)",
           f"نیمه اول (انتخاب): {ntrain} روز | نیمه دوم (آزمون دیده‌نشده): {len(days) - ntrain} روز",
           f"{len(grid)} ترکیب | نمادها: {', '.join(data)}", ""]
    out.append("بهترین‌ها (انتخاب از روی نیمه اول، قضاوت از روی نیمه دوم):")
    for params, a, b in rowsout[:8]:
        out.append(line(params, a, b))
    base = results.get((20, 1.0, 0.0, 0.0))
    if base:
        out += ["", "پایه (تنظیم فعلی اسکنر):", line((20, 1.0, 0.0, 0.0), *base)]
    text = "\n".join(out)
    print(text)
    with open("sweep_summary.txt", "w", encoding="utf-8") as f:
        f.write(text)
    if os.environ.get("TG_TOKEN") and os.environ.get("TG_CHAT"):
        tg = SC.Telegram(os.environ["TG_TOKEN"], os.environ["TG_CHAT"])
        tg.send(text[:3900])


if __name__ == "__main__":
    main()
