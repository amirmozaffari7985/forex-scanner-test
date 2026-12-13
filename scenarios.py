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
    # --- setups that are dropped / cancelled less easily ---
    ("اصلاح فقط با بسته‌شدن کندل به قله قبلی برسد", {"m2": {"reach_mode": "close"}}, {}),
    ("لغو M15 با دو بسته‌شدن پشت سر هم", {"m15": {"cancel_closes": 2}}, {}),
    # --- entry quality filters ---
    # --- trade management: close the slow ones early / risk-free earlier ---
    ("ریسک‌فری در ۰٫۷R", {}, {"be_trigger": 0.7}),
    # --- combinations (round 2: built from what worked in round 1) ---
    ("اصلاح با بسته‌شدن + حد ضرر ۱٫۵ نوسان", {"m2": {"reach_mode": "close", "min_risk_atr": 1.5}}, {}),
    ("اصلاح با بسته‌شدن + لغو M15 با دو بسته‌شدن", {"m2": {"reach_mode": "close"}, "m15": {"cancel_closes": 2}}, {}),
    ("هر سه: بسته‌شدن + لغو دوتایی + حد ضرر ۱٫۵", {"m2": {"reach_mode": "close", "min_risk_atr": 1.5}, "m15": {"cancel_closes": 2}}, {}),
    ("اصلاح با بسته‌شدن + ریسک‌فری ۰٫۷R", {"m2": {"reach_mode": "close"}}, {"be_trigger": 0.7}),
    ("هر سه + ریسک‌فری ۰٫۷R", {"m2": {"reach_mode": "close", "min_risk_atr": 1.5}, "m15": {"cancel_closes": 2}}, {"be_trigger": 0.7}),
    ("ریسک‌فری ۰٫۶R", {}, {"be_trigger": 0.6}),
    ("ریسک‌فری ۰٫۸R", {}, {"be_trigger": 0.8}),
    ("اصلاح با بسته‌شدن + ریسک‌فری ۰٫۸R", {"m2": {"reach_mode": "close"}}, {"be_trigger": 0.8}),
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
