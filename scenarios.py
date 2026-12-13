"""scenarios.py - scenarios you can switch on or off (checkboxes in the workflow).

Each entry is a name and the layer settings it turns on: {"h2": {...}, "m15": {...}, "m2": {...}}
(the setting names are the CONFIG names inside layer_h2.py / layer_m15.py / layer_m2.py).
To add a scenario, add a line here and a checkbox with the same name in trades.yml. Selected
scenarios are merged. With nothing selected the run uses the layer files exactly as they are.
"""

SCENARIOS = {
    # example (switch it on with a checkbox of the same name in trades.yml):
    # "one_attempt": {"m2": {"attempts": 1}},
}

DESCRIPTION = {
    # "one_attempt": "ورود بعد از اولین تلاش",
}


# The prepared comparison (tick "compare" in the Trades list): each line = name, layer settings, management rule.
# Management rule keys: be_trigger, be_lock, stop_frac, time_min, time_need (see report.simulate).
SUITE = [
    ("فعلی (پایه)", {}, {}),
    # --- fewer stop-outs by noise: a stop farther from the entry ---
    ("حد ضرر حداقل ۱٫۵ نوسان", {"m2": {"min_risk_atr": 1.5}}, {}),
    ("حد ضرر حداقل ۲ نوسان", {"m2": {"min_risk_atr": 2.0}}, {}),
    ("فاصله پشت قله ۰٫۶ نوسان", {"m2": {"stop_buffer_atr": 0.6}}, {}),
    # --- setups that are dropped / cancelled less easily ---
    ("اصلاح فقط با بسته‌شدن کندل به قله قبلی برسد", {"m2": {"reach_mode": "close"}}, {}),
    ("لغو M15 با دو بسته‌شدن پشت سر هم", {"m15": {"cancel_closes": 2}}, {}),
    # --- entry quality filters ---
    ("حداکثر انتظار ۴۰ دقیقه", {"m2": {"max_wait_min": 40.0}}, {}),
    ("قله دوم حداکثر ۱٫۵ نوسان پایین‌تر", {"m2": {"max_lower_atr": 1.5}}, {}),
    # --- trade management: close the slow ones early / risk-free earlier ---
    ("بستن بعد از ۲۰ دقیقه اگر کمتر از ۰٫۳R رفته", {}, {"time_min": 20, "time_need": 0.3}),
    ("بستن بعد از ۳۰ دقیقه اگر کمتر از ۰٫۳R رفته", {}, {"time_min": 30, "time_need": 0.3}),
    ("ریسک‌فری در ۰٫۷R", {}, {"be_trigger": 0.7}),
    ("حد ضرر در ۰٫۸ ریسک", {}, {"stop_frac": 0.8}),
    # --- combinations ---
    ("حد ضرر ۱٫۵ نوسان + بستن ۳۰ دقیقه/۰٫۳R", {"m2": {"min_risk_atr": 1.5}}, {"time_min": 30, "time_need": 0.3}),
    ("حد ضرر ۱٫۵ نوسان + ریسک‌فری ۰٫۷R", {"m2": {"min_risk_atr": 1.5}}, {"be_trigger": 0.7}),
]


def build(selected):
    """selected: iterable of names -> (run_engine keyword arguments, Persian description)"""
    cfg = {"h2": {}, "m15": {}, "m2": {}}
    names = []
    for name in selected:
        if name in SCENARIOS:
            for layer, values in SCENARIOS[name].items():
                cfg[layer].update(values)
            names.append(DESCRIPTION.get(name, name))
    kwargs = {"h2_cfg": cfg["h2"], "m15_cfg": cfg["m15"], "m2_cfg": cfg["m2"]}
    return kwargs, (" + ".join(names) if names else "پایه (قوانین فعلی اسکنر)")
