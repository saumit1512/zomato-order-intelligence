# Part A - Data audit

All numbers below are produced by `scripts/partA_clean_and_audit.py` (seed 42). **Training-only rule:** the 80/20 split is made right after cleaning; the IQR fences, imputation values, skewness, correlations, hypothesis tests and confidence interval below are computed on the training set only. The test files were never used for any statistic.

## 1. Cleaning-step log

| step | rows | missing cells (distance_km, prep_time_min, rider_load, weather) |
|---|---|---|
| 0. raw file | 12400 | 1245 |
| 1. remove exact duplicates | 12000 | 1200 |
| 2. standardise strings (city, weather NA -> missing) | 12000 | 1440 |
| 3. correct types (order_value_inr float, order_ts datetime) | 12000 | 1440 |
| 4. remove impossible values (items = 0, distance_km < 0) | 11960 | 1437 |
| 5. outlier flag added (rows kept; train+test) | 11960 | 1437 |
| 6. impute (train medians/mode) | 11960 | 0 |

Cleaned row count after steps 1-4: **11,960**. Train 9,568 rows / test 2,392 rows (stratified on `cancelled`; cancellation rate train 0.0654, test 0.0656).

## 2. Outlier flag (order_value_inr, IQR fences from the training set)

| Q1 | Q3 | IQR | lower fence | upper fence |
|---|---|---|---|---|
| 404.00 | 1066.00 | 662.00 | -589.00 | 2059.00 |

| set | rows | flagged is_value_outlier = 1 | share flagged |
|---|---|---|---|
| train | 9568 | 124 | 0.0130 |
| test | 2392 | 30 | 0.0125 |

Flagged rows are kept (not removed or capped) because Part C needs the extreme baskets.

## 3. Imputation (training-set statistics only)

| column | fill value | method |
|---|---|---|
| distance_km | 3.56 | median |
| prep_time_min | 18.2 | median |
| rider_load | 2.0 | median |
| weather | clear | mode |

After imputation both `train_imputed.csv` and `test_imputed.csv` have 0 missing values (asserted).

## 4. Merge check

`train_imputed.csv` left-joined to `restaurants.csv` (indicator `_merge_restaurant`) and `customers.csv` (indicator `_merge_customer`, `customers.city` dropped): 0 `left_only` rows in either indicator; merged shape 9,568 x 27.

### Mean delivery time, order count and cancellation rate by city and weather (pandas)

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Percentage of orders with delivery_time_min > 60, per city (pandas vs NumPy)

| city | pandas % | NumPy % |
|---|---|---|
| Bengaluru | 30.2854 | 30.2854 |
| Delhi | 30.7197 | 30.7197 |
| Hyderabad | 29.1979 | 29.1979 |
| Mumbai | 30.1085 | 30.1085 |
| Pune | 30.0204 | 30.0204 |

### Mean delivery time, city x weather (NumPy 5 x 3 matrix)

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

Maximum absolute difference NumPy vs pandas: per-city percentage **0.00e+00**, 5x3 matrix **1.42e-14** (both < 1e-6, asserted).

## 5. Exploratory analysis (training set)

### Skewness before and after log1p

| variable | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

### Three features most correlated with delivery_time_min (Pearson r, merged training table)

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

### Data-quality table

| dimension | defect found | affected rows/cells | fixed by |
|---|---|---|---|
| Accuracy | impossible values: items = 0 (25 rows) and distance_km = -1 (15 rows) | 40 | Step 4 |
| Completeness | blank distance_km / prep_time_min / rider_load (1200 cells) and weather stored as text 'NA' (240 rows) | 1440 | Step 2 (NA -> missing); remaining gaps imputed from train medians/mode (task 4b) |
| Consistency | order_ts in two formats (2400 day-first rows); city case/space/'Bangalore' variants (1438 rows); order_value_inr as text such as 'INR 1,240' (1200 rows) | 5038 | Steps 2 and 3 |
| Timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future: none found | 0 | none needed |

## 6. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1 - clear vs rain weather

Normality first (Shapiro-Wilk, random sample of 500 rows per group, seed 42):

| group | W | p-value | looks normal (p > 0.05) |
|---|---|---|---|
| clear | 0.9658 | 0.0000 | False |
| rain | 0.9823 | 0.0000 | False |

Choice: **Mann-Whitney U test** - at least one sample rejects normality, so the rank-based Mann-Whitney U test is used instead of the t-test.

- H0: delivery time distribution/mean is the same in clear and rain weather.
- H1: delivery time differs between clear and rain weather (two-sided).
- Test statistic: 89128.5000; p-value: 3.996e-15; alpha: 0.05.
- Sample means: clear 51.50 min, rain 58.28 min.
- Decision: reject H0 - rain orders take a measurably different time than clear-weather orders, so ETA promises should depend on weather.
- Type I error for this test: concluding that rain changes delivery time when it really does not (false alarm, probability alpha = 0.05). Type II error: concluding rain makes no difference when it really does (a missed effect).

### Test 2 - five cities

Choice: **Kruskal-Wallis H test** (Shapiro-Wilk in Test 1 argued against normality).

- H0: mean (or distribution of) delivery time is equal across the five cities.
- H1: at least one city differs.
- Test statistic: 2.9936; p-value: 0.5589; alpha: 0.05.
- Reference one-way ANOVA: F = 0.6622, p = 0.6182.
- City means (min): Bengaluru 54.11, Delhi 53.73, Hyderabad 53.51, Mumbai 54.0, Pune 54.17.
- Decision: fail to reject H0 - no evidence that cities differ, so one common ETA baseline across cities is defensible (city is not needed for ETA).

### Test 3 - payment_mode vs cancelled (chi-square test of independence)

Observed frequencies:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

Cancellation rate by payment mode: card 0.0496, cod 0.1356, upi 0.05, wallet 0.0417. Expected cells below 5: 0.

- H0: payment_mode and cancelled are independent.
- H1: payment_mode and cancelled are associated.
- Test statistic: chi-square = 182.2249 (dof = 3); p-value: 2.917e-39; alpha: 0.05.
- Decision: reject H0 - cancellation rates differ by payment mode, so payment mode is worth keeping as a feature for Part B.
- A significant association does not prove causation: payment mode could be linked to cancellation through other factors (for example cash-on-delivery customers may order larger baskets or in different conditions), so the test shows an association only.

### Test 4 - 95% confidence interval of mean delivery_time_min

| n | mean | std (ddof=1) | half-width 1.96*s/sqrt(n) | lower | upper |
|---|---|---|---|---|---|
| 9568.0000 | 53.9166 | 14.5575 | 0.2917 | 53.6249 | 54.2083 |

95% CI = (53.625, 54.208) minutes.
Interpretation: if we repeated the sampling many times and built the interval each time, about 95% of such intervals would contain the true mean; it does not mean there is a 95% probability that this particular interval contains it.

## 7. My own analysis

_Add 4-6 sentences here in your own words: what the cleaning log shows, which defect mattered most, what the tests mean for the ETA and cancellation models in Part B._
