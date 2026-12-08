# Part C - Customer segmentation, anomaly detection and recommendation

All numbers come from `scripts/partC_segments_anomaly_reco.py` (seed 42).

## 1. Segmentation: choosing K

The four behavioural columns of `customers.csv` (monthly_orders, avg_order_value_inr, promo_share, late_night_share) are standardised (mean 0, std 1), then K-Means is run with 10 initialisations and seed 42. The Dunn index is computed from its definition: the smallest distance between two points in different clusters divided by the largest distance between two points in the same cluster (higher = compact, well separated clusters).

| K | WCSS (inertia) | Dunn index |
|---|---|---|
| 2 | 3587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

Elbow: the WCSS falls by 2686 when going from K=2 to K=3 but only by 89 from K=3 to K=4, so the curve bends at **K = 3** (largest slowdown in improvement). The Dunn index is highest at K = 3 (0.3342) and is 0.3342 at K = 3.

Choice: **K = 3**. Both columns agree: the elbow is at K=3 and the Dunn index is also highest there, so adding clusters beyond 3 buys little compactness and no extra separation.

## 2. Segment profiles (unscaled means) and actions

| segment | segment name | size | mean monthly_orders | mean avg_order_value_inr | mean promo_share | mean late_night_share | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Late-night big spenders | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Guarantee late-night rider capacity and push premium restaurants and combo upsells after 10 pm, where basket value is highest. |
| 1 | Occasional budget customers | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Run a reactivation campaign: a single first-week-of-month coupon on low-price-tier restaurants to lift order frequency. |
| 2 | Promo-driven regulars | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Keep them engaged with a loyalty/streak offer (for example a free-delivery pass after 8 orders a month) instead of ever-deeper discount codes, to protect margin. |

PCA on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios sum to 1.000000 (asserted within 1e-6). Components needed to keep 95 % of the variance: **3**.

Two-dimensional PCA coordinates of each K-Means centroid:

| segment | segment name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night big spenders | 1.434 | 2.230 |
| 1 | Occasional budget customers | -1.511 | 0.040 |
| 2 | Promo-driven regulars | 1.270 | -1.270 |

Limitation of PCA here: it is linear and keeps directions of largest variance, so with only four features it needs most components to retain 95 % of the variance and a 2-D picture hides a part of the structure. The components are also mixtures of all four columns, so they are harder to explain to the business than the original features.

## 3. Anomaly detection (cleaned orders, train + test together, median imputation)

11,960 cleaned orders; `anomaly_truth.csv` lists 120 injected abnormal baskets, of which **120** are still present after cleaning (the others were removed with the impossible-value rows) and are the positives used here. IQR fences on the combined data: Q1 = 405, Q3 = 1064, upper fence = 2052. Isolation forest: features items, order_value_inr, distance_km, prep_time_min, rider_load, seed 42.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score (|z| > 3) on order_value_inr | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (1.5 x IQR) on order_value_inr | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest, contamination 0.01 (5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity and limits

Isolation forest with different contamination values:

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| isolation forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| isolation forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

I would deploy the z-score (|z| > 3) on order_value_inr (F1 1.00, precision 1.00, recall 1.00). A z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation and hide each other (masking). Skew is present here: order_value_inr has skewness 10.6 in the Part A training set. Masking is weak in this data: the injected baskets are only about 1 % of orders and far larger than normal ones, so the z-score still reaches recall 1.00 (F1 1.00); the rule remains fragile if anomalies were more frequent or less extreme.

_(99 words; skewness of order_value_inr: 10.58 on the Part A training set, 10.46 on all cleaned orders.)_

## 5. Item-based collaborative filtering

`interactions.csv`: 19,694 ratings from 2,996 of the 3,000 panel users on 80 restaurants. Sparsity of the 3000 x 80 user-restaurant matrix = 1 - 19,694/(3000 x 80) = **0.9179** (about 91.8 % empty).

Protocol: 20 % of the ratings held out at random (seed 42): 15,755 training and 3,939 test ratings. User means, mean-centred ratings and the item-item cosine similarities (unrated = 0) are fitted on the training ratings only. Neighbour rule: for user u and restaurant i take the restaurants u rated in training with positive similarity to i, keep at most the 10 with the highest similarity (ties: smaller restaurant_id), and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). No positive-similarity neighbour: u's mean. No training rating for u: the global training mean.

| predictor | test RMSE |
|---|---|
| (i) global mean | 1.1751 |
| (ii) item-based CF | 1.0055 |

The item-based predictor is **lower** (1.0055 vs 1.1751). With 91.8 % of the matrix empty, a typical user has only about 6.6 ratings, so a constant cannot reflect individual taste, but even a few ratings of similar restaurants carry useful signal; the same sparsity also limits the gain, because many predictions rest on only a handful of neighbours.

Top-5 recommendations after refitting on all ratings in `interactions.csv` (restaurants the user has already rated anywhere are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

| user | rank | restaurant_id | predicted rating | user's mean rating | user's ratings |
|---|---|---|---|---|---|
| 1 | 1 | 71 | 2.4691 | 2.1429 | 7 |
| 1 | 2 | 58 | 2.3439 | 2.1429 | 7 |
| 1 | 3 | 56 | 2.2886 | 2.1429 | 7 |
| 1 | 4 | 46 | 2.2824 | 2.1429 | 7 |
| 1 | 5 | 6 | 2.2787 | 2.1429 | 7 |
| 2 | 1 | 42 | 4.7815 | 3.0000 | 6 |
| 2 | 2 | 68 | 4.7236 | 3.0000 | 6 |
| 2 | 3 | 10 | 4.6988 | 3.0000 | 6 |
| 2 | 4 | 8 | 4.6801 | 3.0000 | 6 |
| 2 | 5 | 59 | 4.6446 | 3.0000 | 6 |
| 3 | 1 | 1 | 4.0000 | 2.6667 | 3 |
| 3 | 2 | 11 | 4.0000 | 2.6667 | 3 |
| 3 | 3 | 12 | 4.0000 | 2.6667 | 3 |
| 3 | 4 | 13 | 4.0000 | 2.6667 | 3 |
| 3 | 5 | 14 | 4.0000 | 2.6667 | 3 |

User 3 has only 3 ratings (mean 2.667), so the predictions take very few distinct values: 21 candidate restaurants are tied at the top value 4.0 (the user's single 4-star restaurant is the only positive-similarity neighbour, so the prediction is the mean plus that centred rating), and the smaller-restaurant_id tie-break rule alone decides the list.

## 6. My own analysis

_Add 4-6 sentences in your own words: which K and why, what the segments mean for marketing, which anomaly method you trust and why, and what limits the recommender._
