"""scenarios.py - scenarios you can switch on or off (checkboxes in the workflow).

Each entry is a name and the layer settings it turns on: {"h2": {...}, "m15": {...}, "m2": {...}}
(the setting names are the CONFIG names inside layer_h2.py / layer_m15.py / layer_m2.py).
To add a scenario, add a line here and a checkbox with the same name in trades.yml. Selected
scenarios are merged. With nothing selected the run uses the layer files exactly as they are.
"""

SCENARIOS = {
    # breakout with momentum: entry candle body >= 2x the average body of the previous 20 candles
    # and it closes in the last 30% of its range (near the low for sell, near the high for buy)
    "momentum": {"m2": {"body_mult": 2.0, "close_frac": 0.3}},
}

DESCRIPTION = {
    "momentum": "فیلتر شتاب (بدنه بزرگ و بسته شدن نزدیک انتها)",
}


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
