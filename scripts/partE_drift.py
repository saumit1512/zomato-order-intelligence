"""Part E - drift detection: reference data/train.csv versus (a) data/test.csv and (b) a shifted copy of the test set.
Run from the repository root:  PYTHONPATH=. python scripts/partE_drift.py
"""
import pandas as pd

from mlops.drift import drift_table, shift_test_set
from src.features import CATEGORICAL, NUMERIC, md_table
from src.reporting import write_fragment_e

ref = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
shifted, have, target, relabelled = shift_test_set(test)
feats = set(NUMERIC) | set(CATEGORICAL)
ta, tb = drift_table(ref, test, feats), drift_table(ref, shifted, feats)
print("(a) test vs train"); print(ta.round(4).to_string(index=False))
print("(b) shifted test vs train"); print(tb.round(4).to_string(index=False))
assert ta.loc[ta.feature == "distance_km", "PSI"].iloc[0] < 0.2 and tb.loc[tb.feature == "distance_km", "PSI"].iloc[0] > 0.2
assert (ta["PSI"] <= 0.2).all()
miss_ref, miss_te = int(ref.weather.isna().sum()), int(test.weather.isna().sum())
lines = ["## Drift detection", "",
         "Reference: `data/train.csv` (%d rows). For each of the six numeric inputs the two-sample Kolmogorov-Smirnov test and the Population Stability Index are computed "
         "(10 bins whose edges are the reference quantiles; duplicate edges dropped, so the bins used are reported; 1e-4 added to empty bins; PSI = sum of (actual share - expected share) x ln(actual share / expected share); missing values ignored). "
         "For `weather` the PSI is over four categories: clear, rain, heavy_rain and missing (a missing value is its own category; %d of %d reference rows and %d of %d test rows have missing weather). "
         "Every one of the six inputs is a model feature in my Part B design (`prep_time_min` and `rider_load` were kept because they are known when the estimate is shown); a column excluded from the model would be marked \"not a model feature\" but still monitored. "
         "Flags: PSI below 0.1 = no drift, 0.1 to 0.2 = monitor, above 0.2 = significant drift." % (len(ref), miss_ref, len(ref), miss_te, len(test)), "",
         "### (a) Reference (train) versus the unshifted test set", "", md_table(ta, "{:.4f}"), "",
         f"### (b) Reference versus the shifted test set (`distance_km` + 4; other weather values, missing included, relabelled `heavy_rain` at random with seed 42 until it is exactly 25 %: {have} -> {target} of {len(test)} rows, {relabelled} rows relabelled)", "",
         md_table(tb, "{:.4f}"), "",
         f"Result: in (a) no feature exceeds PSI 0.2 (largest {ta['PSI'].max():.4f}); in (b) `distance_km` has PSI {tb.loc[tb.feature == 'distance_km', 'PSI'].iloc[0]:.3f} and weather {tb.iloc[-1]['PSI']:.3f}, both significant, "
         "which is exactly the covariate shift the monitor is meant to catch.", "",
         "### Retraining rule", "",
         "Retrain and re-run the release gates when any model input shows PSI above 0.2 for two consecutive weekly checks, or when the weekly cancel-risk PR-AUC / ETA RMSE measured on freshly labelled orders falls below the release-gate limits. "
         "A PSI between 0.1 and 0.2 triggers investigation only (a data bug or a genuine change), and a retrained model is released only if it passes all three gates and beats the live model on a recent hold-out.", ""]
write_fragment_e("01_drift", "\n".join(lines))
print("Wrote fragment 01_drift")
