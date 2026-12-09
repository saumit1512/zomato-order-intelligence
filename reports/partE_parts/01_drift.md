## Drift detection

Reference: `data/train.csv` (9568 rows). For each of the six numeric inputs the two-sample Kolmogorov-Smirnov test and the Population Stability Index are computed (10 bins whose edges are the reference quantiles; duplicate edges dropped, so the bins used are reported; 1e-4 added to empty bins; PSI = sum of (actual share - expected share) x ln(actual share / expected share); missing values ignored). For `weather` the PSI is over four categories: clear, rain, heavy_rain and missing (a missing value is its own category; 193 of 9568 reference rows and 46 of 2392 test rows have missing weather). Every one of the six inputs is a model feature in my Part B design (`prep_time_min` and `rider_load` were kept because they are known when the estimate is shown); a column excluded from the model would be marked "not a model feature" but still monitored. Flags: PSI below 0.1 = no drift, 0.1 to 0.2 = monitor, above 0.2 = significant drift.

### (a) Reference (train) versus the unshifted test set

| feature | model feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | yes | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear / rain / heavy_rain / missing) | yes | 4 | nan | nan | 0.0007 | no drift |

### (b) Reference versus the shifted test set (`distance_km` + 4; other weather values, missing included, relabelled `heavy_rain` at random with seed 42 until it is exactly 25 %: 184 -> 598 of 2392 rows, 414 rows relabelled)

| feature | model feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | yes | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear / rain / heavy_rain / missing) | yes | 4 | nan | nan | 0.2326 | significant drift |

Result: in (a) no feature exceeds PSI 0.2 (largest 0.0031); in (b) `distance_km` has PSI 4.895 and weather 0.233, both significant, which is exactly the covariate shift the monitor is meant to catch.

### Retraining rule

Retrain and re-run the release gates when any model input shows PSI above 0.2 for two consecutive weekly checks, or when the weekly cancel-risk PR-AUC / ETA RMSE measured on freshly labelled orders falls below the release-gate limits. A PSI between 0.1 and 0.2 triggers investigation only (a data bug or a genuine change), and a retrained model is released only if it passes all three gates and beats the live model on a recent hold-out.
