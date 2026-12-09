"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI)."""
import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def psi_from_shares(expected, actual):
    """PSI = sum over bins of (actual share - expected share) * ln(actual share / expected share); 1e-4 added to empty bins."""
    e = np.asarray(expected, dtype=float).copy()
    a = np.asarray(actual, dtype=float).copy()
    e[e == 0] += EPS
    a[a == 0] += EPS
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, cur, n_bins=10):
    """10 bins with the reference quantiles as edges; duplicate edges are dropped (discrete features), so the bins actually used
    can be fewer. The outer bins are open-ended so that shifted values outside the reference range still count. Returns (psi, bins_used)."""
    ref = pd.Series(ref).dropna().to_numpy(dtype=float)
    cur = pd.Series(cur).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    inner = edges[1:-1]
    bins_used = len(edges) - 1
    if bins_used <= 1:
        return 0.0, 1                                  # a single bin: both shares are 1, PSI is 0 by definition
    e = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=bins_used) / len(ref)
    a = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=bins_used) / len(cur)
    return psi_from_shares(e, a), bins_used


def psi_weather(ref_weather, cur_weather):
    def shares(s):
        s = pd.Series(s).fillna("missing")
        return np.array([(s == c).mean() for c in WEATHER_CATEGORIES])
    return psi_from_shares(shares(ref_weather), shares(cur_weather))


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(ref, cur, model_features):
    rows = []
    for c in NUMERIC_INPUTS:
        ks = stats.ks_2samp(ref[c].dropna(), cur[c].dropna())
        p, nb = psi_numeric(ref[c], cur[c])
        rows.append({"feature": c, "model feature": "yes" if c in model_features else "not a model feature", "bins used": nb,
                     "KS statistic": float(ks.statistic), "KS p-value": float(ks.pvalue), "PSI": p, "flag": flag(p)})
    p = psi_weather(ref["weather"], cur["weather"])
    rows.append({"feature": "weather (clear / rain / heavy_rain / missing)", "model feature": "yes" if "weather" in model_features else "not a model feature",
                 "bins used": 4, "KS statistic": np.nan, "KS p-value": np.nan, "PSI": p, "flag": flag(p)})
    return pd.DataFrame(rows)


def shift_test_set(test, seed=42):
    """Shifted copy: distance_km + 4, and rows of every other weather value (missing included) relabelled heavy_rain at random
    until heavy_rain is exactly 25 % of the rows (rounded to the nearest whole row)."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    have = int((s["weather"] == "heavy_rain").sum())
    others = np.where(s["weather"].ne("heavy_rain").to_numpy())[0]            # includes missing weather
    rng = np.random.default_rng(seed)
    pick = rng.choice(others, size=target - have, replace=False)
    s["weather"] = s["weather"].astype(object)
    s.iloc[pick, s.columns.get_loc("weather")] = "heavy_rain"
    assert int((s["weather"] == "heavy_rain").sum()) == target
    return s, have, target, target - have
