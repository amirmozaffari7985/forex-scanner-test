"""
scanner.py - runs on GitHub Actions, watches 5 symbols with the 3-layer strategy
(engine.py + layer_h2.py, layer_m15.py, layer_m2.py) and sends a Telegram alert when a signal appears.

Environment variables
  TWELVE_DATA_KEY, TG_TOKEN, TG_CHAT      (GitHub Secrets)
  GITHUB_TOKEN, GITHUB_REPOSITORY, GITHUB_REF_NAME, GITHUB_RUN_ID, GITHUB_EVENT_NAME
                                          (provided by GitHub Actions)
  INPUT_ORIGIN, INPUT_COUNT, INPUT_SEEN   (carried from one shift to the next)
  INPUT_TEST_MINUTES                      (manual test run: ignore the time window)

Only the Python standard library is used.
"""
from __future__ import annotations

import calendar
import collections
import dataclasses
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import report as R
import engine as S
from engine import Candle

SYMBOLS = [  # (name shown, Twelve Data symbol)
    ("EURUSD", "EUR/USD"),
    ("USDCHF", "USD/CHF"),
    ("USDCAD", "USD/CAD"),
    ("EURJPY", "EUR/JPY"),
    ("XAUUSD", "XAU/USD"),
]

WINDOW_START_H = 8   # Tehran time (engine forgets everything before this)
WINDOW_END_H = 21.5   # Tehran time: 21:30
SHIFT_SECONDS = 4 * 3600
MAX_ALERT_AGE = 20 * 60
RATE_PER_MIN = 7          # free plan allows 8
DAILY_LIMIT = 800         # free plan allows 800 requests a day
DAILY_WARN = 700          # warn the trader here
CREDIT_RESERVE = 40       # kept for the status message and the end-of-day report (about 10 requests)
M1_GAP_IDLE = 6 * 60      # 1-minute data is read this often while a setup is in its 2-minute stage but no M5 candle has
                          # stretched yet (the stage has no time limit, so this keeps the day inside 800 requests)
M1_GAP_ARMED = 4 * 60     # ... and this often once an M5 candle has armed the setup: one request brings two 2-minute
                          # candles (every pair), the entry can come on any of them
STATUS_BEFORE_END = 30 * 60   # the "how are the signals doing" message goes out this long before the end
M15_HISTORY = 480      # 5 days: waves of earlier days are followed too (one request, same cost)
H1_HISTORY = 240       # 10 days of 1-hour candles (one request, same cost)
M1_HISTORY = 3000      # 2 days of 1-minute candles


def chosen_symbols():
    """The symbols ticked in the workflow (SYM_EURUSD ... = "true" / "false"). Empty or none ticked = all five."""
    pick = [(n, t) for n, t in SYMBOLS if os.environ.get("SYM_" + n, "").strip().lower() != "false"]
    return pick or list(SYMBOLS)


def tehran_hm(epoch):
    t = time.gmtime(epoch + S.TEHRAN_OFFSET)
    return f"{t.tm_hour:02d}:{t.tm_min:02d}"


def tehran_day_bounds(epoch):
    """(start, end) of the working window of the Tehran day that contains epoch."""
    local = epoch + S.TEHRAN_OFFSET
    midnight = (local // 86400) * 86400 - S.TEHRAN_OFFSET
    return midnight + WINDOW_START_H * 3600, midnight + WINDOW_END_H * 3600


def tehran_weekday(epoch):  # Monday = 0
    return time.gmtime(epoch + S.TEHRAN_OFFSET).tm_wday


# --------------------------------------------------------------------------
# real world: clock, Twelve Data, Telegram, GitHub
# --------------------------------------------------------------------------
class Clock:
    def time(self):
        return time.time()

    def sleep(self, s):
        time.sleep(s)


def _http(url, data=None, headers=None, timeout=30):
    req = urllib.request.Request(url, data=data, headers=headers or {"User-Agent": "scanner"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8") or "{}")


class TwelveData:
    def __init__(self, key, clock):
        self.key = key
        self.clock = clock
        self.sent = collections.deque()
        self.credits = 0

    def _throttle(self):
        while True:
            now = self.clock.time()
            while self.sent and now - self.sent[0] >= 60:
                self.sent.popleft()
            if len(self.sent) < RATE_PER_MIN:
                break
            self.clock.sleep(max(1.0, 60 - (now - self.sent[0]) + 0.5))
        self.sent.append(self.clock.time())
        self.credits += 1

    def candles(self, symbol, interval, size, end=None):
        """Returns list of Candle (sorted, may include the still-forming one).
        `end` (UTC epoch) asks for the candles that finished before that moment (backtest)."""
        self._throttle()
        dur = {"1min": 60, "15min": 900, "1h": 3600}[interval]
        q = urllib.parse.urlencode({
            "symbol": symbol, "interval": interval, "outputsize": size,
            "timezone": "UTC", "order": "ASC", "apikey": self.key,
        })
        if end is not None:
            q += "&" + urllib.parse.urlencode({"end_date": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(end))})
        res = _http("https://api.twelvedata.com/time_series?" + q, timeout=40)
        if res.get("status") == "error" or "values" not in res:
            raise RuntimeError(str(res.get("message", res))[:200])
        out = []
        for v in res["values"]:
            t = calendar.timegm(time.strptime(v["datetime"][:19].replace("T", " "),
                                              "%Y-%m-%d %H:%M:%S"))
            out.append(Candle(t, float(v["open"]), float(v["high"]), float(v["low"]),
                              float(v["close"]), dur))
        out.sort(key=lambda c: c.t)
        return out


class Telegram:
    def __init__(self, token, chat):
        self.token, self.chat = token, chat

    def send(self, text):
        if not self.token or not self.chat:
            print("[telegram skipped]", text.replace("\n", " | "))
            return False
        data = urllib.parse.urlencode({"chat_id": self.chat, "text": text}).encode()
        for attempt in range(3):
            try:
                _http(f"https://api.telegram.org/bot{self.token}/sendMessage", data=data)
                return True
            except Exception as e:  # noqa: BLE001
                print("telegram error:", e)
                time.sleep(3)
        return False


def github_api(path, method="GET", body=None):
    token = os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not token or not repo:
        return None
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "User-Agent": "scanner", "Content-Type": "application/json"}
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/{path}",
                                 data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def another_scan_running():
    try:
        me = os.environ.get("GITHUB_RUN_ID", "")
        for status in ("in_progress", "queued"):
            res = github_api(f"actions/workflows/scanner.yml/runs?status={status}&per_page=20")
            for r in (res or {}).get("workflow_runs", []):
                if str(r["id"]) != me:
                    return True
    except Exception as e:  # noqa: BLE001
        print("could not check running scans:", e)
    return False


def pack_sigs(sigs):
    """Every signal of the day as short JSON text, so the next shift still has it for the report."""
    return json.dumps([[name, dataclasses.asdict(g)] for name, g in sigs.values()], separators=(",", ":"))


def unpack_sigs(text):
    out = {}
    try:
        for name, d in json.loads(text or "[]"):
            g = S.Signal(**d)
            out[f"{name}:{g.direction}:{g.time}"] = (name, g)
    except Exception as e:  # noqa: BLE001
        print("could not read the earlier signals:", e)
    return out


def dispatch_next(origin, count, seen, credits=0, sigs=None, names=None):
    ref = os.environ.get("GITHUB_REF_NAME", "main")
    inputs = {"origin": str(origin), "count": str(count), "credits": str(int(credits)),
              "seen": ";".join(sorted(seen))[-20000:], "sigs": pack_sigs(sigs or {})[-30000:]}
    for n, _ in SYMBOLS:       # the same ticked symbols in the next shift
        inputs["sym_" + n.lower()] = "true" if names is None or n in names else "false"
    github_api("actions/workflows/scanner.yml/dispatches", "POST", {"ref": ref, "inputs": inputs})


# --------------------------------------------------------------------------
# scanner
# --------------------------------------------------------------------------
class SymState:
    def __init__(self, name, td):
        self.name, self.td = name, td
        self.h1, self.m15, self.m1 = [], [], []
        self.next_h1 = self.next_m15 = self.next_m1 = 0.0
        self.tries = {"h1": 0, "m15": 0, "m1": 0}
        self.need_m1 = False
        self.m1_gap = M1_GAP_IDLE
        self.fail_since = None
        self.warned = False
        self.logged = set()
        self.result = None
        self.ready_h1 = self.ready_m15 = False


class Scanner:
    def __init__(self, api, tg, clock, origin, day_end, shift_end, count=0, seen=None,
                 continuation=False, test=False, symbols=SYMBOLS, day_start=None, sigs=None):
        self.api, self.tg, self.clock = api, tg, clock
        self.sigs = dict(sigs or {})   # key -> (symbol, Signal): every signal of the day, also from earlier shifts
        self.origin, self.day_end, self.shift_end = origin, day_end, shift_end
        self.count = count
        self.seen = set(seen or [])
        self.continuation, self.test = continuation, test
        self.day_start = day_start  # None: waves of earlier days are followed too (nothing is forgotten)
        self.syms = [SymState(n, t) for n, t in symbols]
        self.started_msg = continuation
        self.begin = clock.time()
        self.credit_warned = False
        self.reserve_warned = False
        self.status_sent = False
        self.tag = "🧪 (آزمایشی)\n" if test else ""

    # ---- data refresh -----------------------------------------------------
    def _ok(self, s):
        if s.fail_since is not None and s.warned:
            self.tg.send(f"{self.tag}✅ دریافت داده {s.name} دوباره برقرار شد.")
        s.fail_since, s.warned = None, False

    def _fail(self, s, what, e):
        now = self.clock.time()
        print(f"[{s.name}] {what} failed: {e}")
        if s.fail_since is None:
            s.fail_since = now
        self._check_outage(s, now)

    def _check_outage(self, s, now):
        if s.fail_since is not None and now - s.fail_since > 600 and not s.warned:
            s.warned = True
            self.tg.send(f"{self.tag}⚠️ مشکل در دریافت داده {s.name} (بیش از ۱۰ دقیقه). "
                         f"اسکنر ادامه می‌دهد و دوباره تلاش می‌کند.")

    def refresh_h1(self, s, now):
        try:
            data = self.api.candles(s.td, "1h", H1_HISTORY)
            self._ok(s)
        except Exception as e:  # noqa: BLE001
            self._fail(s, "1h", e)
            s.next_h1 = now + 30
            return False
        s.h1 = data
        s.ready_h1 = True
        off = S.sofia_offset(int(now))
        last_h1_open = (int(now) // 3600) * 3600 - 3600
        got_last = bool(data) and data[-1].t >= last_h1_open
        s.tries["h1"] += 1
        if not got_last and s.tries["h1"] < 6:
            s.next_h1 = now + 30
        else:
            s.tries["h1"] = 0
            b = ((int(now) + off) // S.H2 + 1) * S.H2 - off
            s.next_h1 = b + 20
        return True

    def refresh_m15(self, s, now):
        try:
            data = self.api.candles(s.td, "15min", M15_HISTORY)
            self._ok(s)
        except Exception as e:  # noqa: BLE001
            self._fail(s, "15min", e)
            s.next_m15 = now + 30
            return False
        s.m15 = data
        s.ready_m15 = True
        b = (int(now) // S.M15) * S.M15
        got_last = bool(data) and data[-1].t >= b - S.M15
        s.tries["m15"] += 1
        if not got_last and s.tries["m15"] < 6:
            s.next_m15 = now + 20
        else:
            s.tries["m15"] = 0
            s.next_m15 = b + S.M15 + 12
        return True

    def refresh_m1(self, s, now):
        try:
            data = self.api.candles(s.td, "1min", M1_HISTORY)
            self._ok(s)
        except Exception as e:  # noqa: BLE001
            self._fail(s, "1min", e)
            s.next_m1 = now + 20
            return False
        s.m1 = data
        e = (int(now) // S.M2) * S.M2
        got_last = bool(data) and data[-1].t + 60 >= e
        s.tries["m1"] += 1
        if not got_last and s.tries["m1"] < 6:
            s.next_m1 = now + 10
        else:
            s.tries["m1"] = 0
            s.next_m1 = e + s.m1_gap + 10
        return True

    # ---- evaluation --------------------------------------------------------
    def evaluate(self, s, now):
        h2 = S.closed_only(S.build_h2(s.h1), now)
        m15 = S.closed_only(s.m15, now)
        m2 = []
        if s.m1:
            latest = s.m1[-1].t + 60
            m2 = [c for c in S.build_m2(s.m1) if c.close_time <= min(now, latest)]
        m1c = [c for c in s.m1 if c.close_time <= min(now, s.m1[-1].t + 60)] if s.m1 else []
        res = S.run_engine(h2, m15, m2, self.day_start, m1=m1c)
        was_m2 = s.need_m1
        s.result = res
        # 1-minute data only while a setup is in its 2-minute stage
        s.need_m1 = res.need_m2_from is not None
        s.m1_gap = M1_GAP_ARMED if res.m2_armed else M1_GAP_IDLE
        if s.need_m1 and not was_m2:
            s.next_m1 = now  # fetch the 1-minute data right away
        elif s.need_m1:
            s.next_m1 = min(s.next_m1, (int(now) // S.M2) * S.M2 + s.m1_gap + 10)
        for ev in res.log:
            key = (ev[0], ev[1])
            if key not in s.logged:
                s.logged.add(key)
                if ev[0] >= self.origin - 3 * 3600:
                    print(f"[{s.name}] {tehran_hm(ev[0])} {ev[1]} {ev[2]}")
        for sig in res.signals:
            key = f"{s.name}:{sig.direction}:{sig.time}"
            self.sigs[key] = (s.name, sig)
            if key in self.seen:
                continue
            if sig.time <= self.origin or now - sig.time > MAX_ALERT_AGE:
                self.seen.add(key)
                continue
            self.seen.add(key)
            self.count += 1
            title = "ستاپ خرید ↗️" if sig.direction == "BUY" else "ستاپ فروش ↘️"
            hm = tehran_hm(sig.time).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))
            self.tg.send(f"{self.tag}{title}\n{s.name}\n{hm} (ایران)\n\n{R.details_text(sig)}")
            print(f"[{s.name}] ALERT {sig.direction} at {tehran_hm(sig.time)}")

    # ---- main loop ---------------------------------------------------------
    def tick(self):
        now = self.clock.time()
        used = self.api.credits
        for s in self.syms:
            changed = False
            if used < DAILY_LIMIT - 10:
                if now >= s.next_h1:
                    changed |= self.refresh_h1(s, now)
                if now >= s.next_m15:
                    changed |= self.refresh_m15(s, now)
            if changed:
                self.evaluate(s, now)
            if s.need_m1 and now >= s.next_m1 and self.api.credits < DAILY_LIMIT - CREDIT_RESERVE:
                if self.refresh_m1(s, now):
                    self.evaluate(s, now)
        if self.api.credits >= DAILY_LIMIT - CREDIT_RESERVE and not self.reserve_warned:
            self.reserve_warned = True
            self.tg.send(f"{self.tag}⚠️ درخواست‌های امروز رو به پایان است ({self.api.credits} از {DAILY_LIMIT}). "
                         f"دریافت داده ۲ دقیقه‌ای متوقف شد تا گزارش پایان روز ممکن باشد.")
        if (not self.test and not self.status_sent
                and 0 <= now - (self.day_end - STATUS_BEFORE_END) < 600 and now < self.day_end - 60):
            self.status_sent = True
            self.send_status(now)
        for s in self.syms:
            self._check_outage(s, now)
        self.maybe_start_message(now)
        if self.api.credits >= DAILY_WARN and not self.credit_warned:
            self.credit_warned = True
            self.tg.send(f"{self.tag}⚠️ مصرف درخواست‌های امروز به سقف نزدیک شده ({self.api.credits}).")

    def maybe_start_message(self, now):
        if self.started_msg:
            return
        ready = [s for s in self.syms if s.ready_h1 and s.ready_m15]
        if len(ready) == len(self.syms) or (now - self.begin > 240 and ready):
            bad = [s.name for s in self.syms if s not in ready]
            self.started_msg = True
            text = (f"{self.tag}✅ اسکنر روشن شد و به داده‌ها وصل است.\n"
                    f"شروع: {tehran_hm(self.begin)} | پایان امروز: {tehran_hm(self.day_end)} (وقت تهران)\n"
                    f"نمادها: {', '.join(s.name for s in self.syms)}")
            if bad:
                text += f"\n⚠️ هنوز داده نیامده: {', '.join(bad)}"
            self.tg.send(text)

    def run(self):
        while self.clock.time() < self.shift_end:
            self.tick()
            self.clock.sleep(3)
        now = self.clock.time()
        if self.test:
            self.tg.send(f"{self.tag}🏁 آزمایش تمام شد. هشدارها: {self.count}")
        elif now < self.day_end - 60:
            try:
                dispatch_next(self.origin, self.count, self.seen, self.api.credits, self.sigs, [x.name for x in self.syms])
                print("next shift dispatched")
            except Exception as e:  # noqa: BLE001
                print("dispatch failed:", e)
                self.tg.send("⚠️ اجرای نوبت بعدی اسکنر شروع نشد. لطفاً از بخش Actions دستی اجرا کنید.")
        else:
            self.tg.send(f"🏁 اسکنر امروز پایان یافت.\nتعداد هشدارهای امروز: {self.count}")
            self.final_report()
        return self.count

    def day_items(self, end, fresh=True):
        """(name, signal, judged) of every signal of the day, judged up to `end`.
        Uses the data already in memory; only the 1-minute data of symbols with signals is read again
        (one request each, and only while the daily budget allows it)."""
        lo = tehran_day_bounds(self.day_end - 3600)[0]
        items = []
        for s in self.syms:
            res = s.result
            mine = {f"{s.name}:{g.direction}:{g.time}": g for g in (res.signals if res else [])}
            for key, (name, g) in self.sigs.items():
                if name == s.name:
                    mine.setdefault(key, g)
            sigs = [g for g in mine.values() if lo <= g.time <= end]
            if not sigs:
                continue
            if fresh and self.api.credits < DAILY_LIMIT:
                try:
                    s.m1 = self.api.candles(s.td, "1min", M1_HISTORY)
                except Exception as e:  # noqa: BLE001
                    print(f"[{s.name}] 1min for the report failed (old data used):", e)
            for g in sigs:
                items.append((s.name, g, R.judge(g, s.m1, int(end), R.pip_size(s.name))))
        return items

    def send_status(self, now):
        try:
            for text in R.format_status(self.day_items(now), tehran_hm(now)):
                self.tg.send(f"{self.tag}{text}")
        except Exception as e:  # noqa: BLE001
            print("status failed:", e)

    def final_report(self):
        """Judge every signal of the day (from the data already in memory) and send the report."""
        try:
            label = time.strftime("%Y-%m-%d", time.gmtime(self.day_end + S.TEHRAN_OFFSET))
            for text in R.format_report(self.day_items(int(self.day_end)), label, tehran_hm):
                self.tg.send(text)
        except Exception as e:  # noqa: BLE001
            print("report failed:", e)
            self.tg.send("⚠️ تهیه گزارش پایان روز انجام نشد.")


def main():
    key = os.environ.get("TWELVE_DATA_KEY")
    if not key:
        print("ERROR: TWELVE_DATA_KEY is not set")
        sys.exit(1)
    clock = Clock()
    tg = Telegram(os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT"))
    now = clock.time()
    test_minutes = os.environ.get("INPUT_TEST_MINUTES", "").strip()
    origin_in = os.environ.get("INPUT_ORIGIN", "").strip()
    api = TwelveData(key, clock)
    api.credits = int(os.environ.get("INPUT_CREDITS") or 0)   # requests already used today (earlier shifts)

    if test_minutes:
        end = now + float(test_minutes) * 60
        Scanner(api, tg, clock, int(now), end, end, test=True, symbols=chosen_symbols()).run()
        return

    start, day_end = tehran_day_bounds(now)
    if origin_in:  # continuation shift of the same day
        origin = int(origin_in)
        start, day_end = tehran_day_bounds(origin)
    else:
        if tehran_weekday(now) > 4:
            print("Weekend in Tehran - nothing to do")
            return
        if now < start - 20 * 60 or now >= day_end - 5 * 60:
            print("Outside the working window - nothing to do")
            return
        if os.environ.get("GITHUB_EVENT_NAME") == "schedule" and another_scan_running():
            print("Another scanner run is active - exiting")
            return
        origin = int(now)
    shift_end = min(day_end, now + SHIFT_SECONDS)
    Scanner(api, tg, clock, origin, day_end, shift_end, symbols=chosen_symbols(),
            count=int(os.environ.get("INPUT_COUNT") or 0),
            seen=[x for x in os.environ.get("INPUT_SEEN", "").split(";") if x],
            sigs=unpack_sigs(os.environ.get("INPUT_SIGS", "")),
            continuation=bool(origin_in)).run()


if __name__ == "__main__":
    main()
