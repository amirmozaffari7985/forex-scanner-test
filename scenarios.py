"""scenarios.py - the M2 scenarios you can switch on or off (checkboxes in the workflow).

Each entry is a name and the engine settings it turns on. To add a scenario later, add a line
here (and a checkbox with the same name in trades.yml). Selected scenarios are merged.
With nothing selected the run uses the current scanner rules (the "base" scenario).
"""

SCENARIOS = {
    # breakout with momentum: entry candle body >= 2x the average body of the previous 20 candles
    # and it closes in the last 30% of its range (near the low for sell, near the high for buy)
    "momentum": {"body_mult": 2.0, "close_frac": 0.3},
}

DESCRIPTION = {
    "momentum": "فیلتر شتاب (بدنه بزرگ و بسته شدن نزدیک انتها)",
}


def build(selected):
    """selected: iterable of names -> (engine kwargs, Persian description)"""
    kwargs, names = {}, []
    for name in selected:
        if name in SCENARIOS:
            kwargs.update(SCENARIOS[name])
            names.append(DESCRIPTION.get(name, name))
    return kwargs, (" + ".join(names) if names else "پایه (قوانین فعلی اسکنر)")
