# Part B, Stage 1 - Delivery-time (ETA) regression

All numbers come from `scripts/partB_eta.py` (seed 42). The test set is used only for reporting figures and for the single FINAL model.

## 1. Problem framing

- Business brief: show customers a delivery time they can trust.
- ML problem: supervised **regression**, target `delivery_time_min` (minutes), one prediction per order at the moment the estimate is shown.
- Success metric: **RMSE in minutes** (it penalises large misses, which are what customers remember); MAE and R-squared are secondary.
- Baseline: predict the training mean (53.92 min) for every order. Baseline **test RMSE = 14.750 min** (reporting figure only).
- Success criterion: the final model must cut test RMSE by at least 30 %, i.e. test RMSE <= 10.325 min.

## 2. Feature engineering and leakage register

`src/features.py::build_features(df, freq_counts)` is the first step of every saved pipeline (`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`). It (a) joins `restaurants.csv`, (b) extracts hour and a peak flag (19-21), (c) adds sine/cosine of the hour, (d) frequency-encodes `restaurant_id` from a dictionary of training-order counts, (e) adds the interaction `dist_x_rain` (distance times a rain/heavy-rain indicator) and the binned feature `dist_band` (short <= 3 km, medium 3-6 km, long > 6 km, `unknown` when distance is missing). The frequency counts use no target, so computing them once on the whole training set is acceptable; they are stored inside the pipeline and never recomputed from new data. Imputation (median / most frequent), scaling and one-hot encoding (`handle_unknown="ignore"`) are fitted on training data only inside the pipeline.

Numeric features: items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used, hour_sin, hour_cos, peak_hour, rating, avg_prep_min, price_tier, rest_freq, dist_x_rain. Categorical features: city, weather, payment_mode, cuisine, dist_band.

### Leakage register

| column | decision | reason |
|---|---|---|
| order_id | excluded | pure identifier, no causal information; would let tree models memorise rows |
| customer_id | excluded | identifier; customer behaviour is handled in Part C, not here |
| restaurant_id | excluded as raw id (kept via rest_freq and restaurant attributes) | high-cardinality id; its frequency and the restaurant attributes carry the useful part |
| order_ts | replaced by derived features | raw text/datetime is not a numeric feature; hour, hour_sin, hour_cos, peak_hour are derived from it |
| delivery_time_min | excluded (this is the target) | the quantity being predicted |
| cancelled | excluded | outcome of the order; a cancelled order never completes a delivery, and it is the Stage 2 target |
| refund_issued | excluded | recorded after the order outcome (1 for every cancelled order): leaks the outcome |
| is_value_outlier | excluded | analysis flag created in Part A from the order value; no extra information for ETA |
| prep_time_min | KEPT | assumption: the estimate is shown when the restaurant has accepted the order and quoted its preparation time, so the quoted prep time is known at that moment. If the estimate had to be shown before acceptance, this column must be dropped (restaurant `avg_prep_min` stays available) |
| rider_load | KEPT | known when the order is assigned to a rider, which happens before the estimate is displayed in this platform; if rider assignment came later, it would have to be dropped |

### Full-rank check

With `OneHotEncoder(drop="first")` the design matrix (plus intercept column) has 32 columns and rank **32**, so it has full column rank (keeping every dummy next to the intercept would make the dummies of one variable sum to 1 and the matrix rank-deficient).

### Sensitivity of the availability decision (training cross-validation only)

| feature set | 5-fold CV RMSE (Ridge, alpha=1) |
|---|---|
| with prep_time_min and rider_load (kept) | 4.7795 |
| without them (set to missing) | 5.9827 |

This shows how much the availability assumption is worth in minutes, so the serving contract in Part E can state it plainly.

## 3. Linear regression and k-nearest neighbours

kNN uses scaled features; k chosen by 5-fold CV (shuffle, seed 42) on the training set:

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 7.6882 | 0.2061 |
| 5 | 7.2989 | 0.2033 |
| 7 | 7.1077 | 0.2524 |
| 9 | 7.0495 | 0.2652 |
| 11 | 7.0330 | 0.2478 |
| 13 | 7.0099 | 0.2575 |
| 15 | 7.0181 | 0.2529 |
| 17 | 7.0169 | 0.2505 |
| 19 | 7.0383 | 0.2491 |
| 21 | 7.0400 | 0.2422 |
| 23 | 7.0566 | 0.2362 |
| 25 | 7.0714 | 0.2445 |
| 27 | 7.1009 | 0.2442 |
| 29 | 7.1040 | 0.2400 |
| 31 | 7.1238 | 0.2391 |

Best k = **13**.

Three largest linear-regression coefficients (absolute value):

- `cat__weather_heavy_rain`: +13.92 min **relative to the baseline category** `clear` of that variable (a one-hot dummy is a difference, not an absolute effect).
- `num__distance_km`: +11.05 min per one standard deviation (2.71 units) of the feature, i.e. +4.076 min per unit.
- `cat__weather_rain`: +5.86 min **relative to the baseline category** `clear` of that variable (a one-hot dummy is a difference, not an absolute effect).

## 4. Regularisation (exhaustive grid search, 5-fold CV, logarithmic grids of 10 alphas)

| model | grid size | best params | cv_rmse_mean | cv_rmse_std |
|---|---|---|---|---|
| Ridge | 10 | {"alpha": 0.59948} | 4.7795 | 0.1405 |
| Lasso | 10 | {"alpha": 0.00599} | 4.7783 | 0.1408 |
| ElasticNet | 30 | {"alpha": 0.00215, "l1_ratio": 0.8} | 4.7792 | 0.1410 |

Lasso (chosen strength) sets **6** of 31 coefficients exactly to zero: `num__items`, `num__hour_sin`, `num__price_tier`, `cat__city_Mumbai`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`. A zeroed dummy means that category is not different from the baseline category once the other features are known.

Why Lasso can do this and Ridge cannot: the L1 penalty (sum of absolute coefficients) has a corner at zero, so the optimum can land exactly on zero for weak features; the L2 penalty (sum of squares) is smooth with zero slope at zero, so it only shrinks coefficients towards zero without reaching it.

## 5. Tree ensembles

ETA validation split (defined once in `src/features.py::eta_validation_split`): 80/20 random split of the training set, seed 42; it is used for every `val_rmse`, the random-forest comparison and the XGBoost early stopping.

### Random forest (200 trees, min_samples_leaf=10, out-of-bag scoring)

| measure | value |
|---|---|
| OOB R-squared (80% part) | 0.8657 |
| R-squared on the 20% ETA validation split | 0.8624 |
| R-squared on the test set (reporting figure only) | 0.8615 |

The out-of-bag score and the validation score should be close, because the OOB estimate is an honest internal validation of each tree on rows it did not see; a large gap would signal a problem with the split or with overfitting.

### Top-5 importances (random forest)

| rank | impurity-based | permutation (validation split, drop in R-squared) |
|---|---|---|
| 1 | num__distance_km (0.6775) | num__distance_km (1.0324) |
| 2 | num__prep_time_min (0.1502) | num__prep_time_min (0.2300) |
| 3 | num__dist_x_rain (0.0593) | num__dist_x_rain (0.0933) |
| 4 | num__rider_load (0.0246) | num__peak_hour (0.0395) |
| 5 | num__peak_hour (0.0234) | num__rider_load (0.0377) |

They may disagree because impurity importance is computed on the training data and favours features with many split points (continuous or high-cardinality columns) and splits credit among correlated features, while permutation importance measures the loss in held-out accuracy when a feature is shuffled.

### XGBoost with early stopping (evaluated on the ETA validation split)

Best iteration **196** of at most 1000 (learning rate 0.05, depth 4); validation RMSE 4.922 min. Early stopping is used only for this single validation-split fit, never inside cross-validation.

## 6. Validation protocol, tuning and experiment tracking

Protocol: all choices use 5-fold CV on the training set (KFold, shuffle, seed 42) and the ETA validation split; the test set is evaluated once, for the single chosen model. Tuning: an **exhaustive grid search** for the regularised linear family (section 4) and a **randomised search with 20 sampled configurations** for XGBoost (no `early_stopping_rounds` inside any cross-validated estimator). `experiments/experiment_log.csv` holds 28 rows (including FINAL); `data_version` = SHA-256 of `data/train.csv` = `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.

Eight best runs by cross-validated RMSE:

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|---|
| lasso_grid | Lasso | 4.7783 | 0.1408 | 4.7720 |
| FINAL | Lasso | 4.7783 | 0.1408 | 4.7720 |
| elasticnet_grid | ElasticNet | 4.7792 | 0.1410 | 4.7735 |
| ridge_grid | Ridge | 4.7795 | 0.1405 | 4.7754 |
| lin_ols | LinearRegression | 4.7795 | 0.1404 | 4.7756 |
| xgb_rs_11 | XGBRegressor | 4.9287 | 0.1490 | 4.9021 |
| xgb_rs_02 | XGBRegressor | 4.9331 | 0.1449 | 4.9160 |
| xgb_rs_06 | XGBRegressor | 4.9392 | 0.1424 | 4.8990 |

Chosen model (lowest CV RMSE): **lasso_grid** (Lasso), params `{"alpha": 0.005994842503189409}`. Validation RMSE of that configuration (80% fit): 4.772 min.

### FINAL result (test set, evaluated once)

| metric | value |
|---|---|
| baseline RMSE | 14.750 min |
| FINAL RMSE | 4.915 min |
| FINAL MAE | 3.544 min |
| FINAL R-squared | 0.8890 |
| RMSE reduction vs baseline | 66.7 % |
| success criterion (>= 30 %) | MET |

## 7. Residual and segment analysis (test set)

Residual (actual minus predicted): mean **-0.038** min, standard deviation **4.916** min. Distance bands: short <= 3 km, medium 3-6 km, long > 6 km; the rows with missing distance fall in no band and are reported separately.

| segment | n | RMSE | residual std |
|---|---|---|---|
| city: Bengaluru | 518 | 4.6868 | 4.6912 |
| city: Delhi | 450 | 4.6706 | 4.6730 |
| city: Hyderabad | 426 | 4.9232 | 4.9288 |
| city: Mumbai | 525 | 4.8148 | 4.8193 |
| city: Pune | 473 | 5.4579 | 5.4518 |
| distance: short (<= 3 km) | 950 | 3.5931 | 3.5950 |
| distance: medium (3-6 km) | 866 | 4.1557 | 4.1580 |
| distance: long (> 6 km) | 485 | 5.2365 | 5.2419 |
| distance missing | 91 | 13.7723 | 13.8321 |

Spread by distance band (residual std short/medium/long): 3.60 / 4.16 / 5.24 min - the error spread **grows** with distance. For presentation this argues for showing a range for long-distance orders (for example 'about 55-65 min') rather than one exact number.

In plain words: a typical estimate is off by about 3.5 minutes (MAE), and large misses are rarer but reach RMSE 4.9 minutes. Limitations: the model is least reliable in the segment with the highest RMSE (distance missing), and it cannot know events outside the data (traffic incidents, kitchen delays after the order is confirmed); it was trained on four months of synthetic data from five cities, so it should be monitored for drift (Part E).

## 8. Artefact

`models/eta_pipeline.joblib` - size **0.00 MB** (limit 25 MB), SHA-256 of the file produced by this run: `374d365d6577efdded7925ab3ca5adf0956d9aa3954d7f89dd90609aad19dc8f`. It reloads and predicts five rows of `data/test.csv` identically to the in-memory pipeline (asserted). **Security note:** a joblib/pickle file can run arbitrary code when loaded - never load a model file from an untrusted source.

## 9. My own analysis

_Add 4-6 sentences in your own words: which model won and why you think so, what the leakage decisions mean, and where the estimate should not be trusted._
