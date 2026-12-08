# Part B, Stage 2 - Cancellation-risk classifier

All numbers come from `scripts/partB_cancel.py` (seed 42). The test set is used only for reporting figures and after every choice has been made.

## 1. Framing and imbalance diagnostics

Positive class: `cancelled = 1` (the order is cancelled before delivery). Business costs: a missed cancellation (false negative) costs INR 120; a needless confirmation call (false positive) costs INR 15.

| set | orders | cancelled (positive) | not cancelled | positive rate |
|---|---|---|---|---|
| train | 9568 | 626 | 8942 | 0.0654 |
| test | 2392 | 157 | 2235 | 0.0656 |

A 'never cancelled' dummy classifier has test accuracy **0.9344**. The no-skill precision-recall AUC equals the positive rate: **0.0656** (test), 0.0654 (train).

Accuracy is a poor headline metric because a model that never flags anything already scores about 93 %, so it rewards ignoring the rare class; ROC-AUC is also flattering here because the huge number of true negatives keeps the false-positive rate tiny even when many flags are wrong. Precision-recall AUC ignores true negatives and shows how many of the flagged orders are real cancellations at each recall level, which is what operations pays for.

## 2. Leakage audit with evidence

A plain logistic regression trained once **with** `refund_issued` and `delivery_time_min` as extra features reaches test ROC-AUC **0.9977** (reporting figure). That near-perfect score is not skill: both columns are written after the outcome and are unavailable when the order is placed. They are removed and everything below uses the leak-free feature set of Stage 1.

### Leakage register (Stage 2 additions included)

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier |
| customer_id | excluded | identifier |
| restaurant_id | excluded as raw id | high-cardinality id; rest_freq and restaurant attributes are used instead |
| cancelled | excluded (target) | the quantity being predicted |
| refund_issued | EXCLUDED (new in Stage 2) | recorded after the order outcome; equals 1 for every cancelled order, so it reveals the label |
| delivery_time_min | EXCLUDED (new in Stage 2) | known only after delivery; a cancelled order has no real delivery, and at order time only the ETA model's estimate exists |
| is_value_outlier | excluded | analysis flag derived in Part A from the order value |
| prep_time_min | KEPT | same decision as Stage 1: known when the restaurant has accepted the order and quoted its prep time; the cancellation score is computed at that moment (order time) |
| rider_load | KEPT | same decision as Stage 1: known when the order is assigned to a rider, before the score is computed |

## 3. Logistic regression at the default 0.5 threshold (test set)

| model | TN | FP | FN | TP | precision | recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| logistic, default | 2228 | 7 | 145 | 12 | 0.6316 | 0.0764 | 0.1364 | 0.3309 | 0.8070 |
| logistic, class_weight=balanced | 1650 | 585 | 43 | 114 | 0.1631 | 0.7261 | 0.2664 | 0.3268 | 0.8092 |

Precision, recall and F1 were recomputed by hand from the confusion-matrix cells (TP/(TP+FP), TP/(TP+FN), 2PR/(P+R)) and asserted equal to the scikit-learn values.

Class predictions versus predicted probabilities for the five highest-risk test orders (default model): a class label is only the probability cut at 0.5, so a risky order can have a clearly elevated probability and still be labelled 0.

| order_id | predicted probability | class prediction at 0.5 | actual cancelled |
|---|---|---|---|
| 108498 | 0.8134 | 1 | 1 |
| 108013 | 0.7702 | 1 | 1 |
| 106784 | 0.7624 | 1 | 1 |
| 107570 | 0.7192 | 1 | 1 |
| 105510 | 0.6540 | 1 | 1 |

## 4. Resampling and model comparison (stratified 5-fold CV on the training set, shuffle, seed 42, same folds for all)

Approach (c) is an `imblearn.pipeline.Pipeline` with the structure `features -> prep -> SMOTE -> logistic regression`, so SMOTE is fitted and applied only on the training part of each fold; the validation fold and the test set are never oversampled. (SMOTE interpolates between one-hot columns, so synthetic rows have fractional dummies - a known limitation.) For XGBoost `scale_pos_weight` = negatives/positives of the training labels = 14.28.

| approach | precision | recall | F1 | PR-AUC mean | PR-AUC fold std | ROC-AUC |
|---|---|---|---|---|---|---|
| (a) logistic regression, default | 0.5074 | 0.0527 | 0.0948 | 0.2600 | 0.0348 | 0.7780 |
| (b) logistic regression, class weights | 0.1502 | 0.6806 | 0.2460 | 0.2501 | 0.0308 | 0.7754 |
| (c) logistic regression + SMOTE (inside folds) | 0.1512 | 0.6822 | 0.2475 | 0.2514 | 0.0310 | 0.7738 |
| (d) random forest, class weights | 0.2319 | 0.4777 | 0.3117 | 0.2500 | 0.0328 | 0.7741 |
| (e) XGBoost, scale_pos_weight | 0.1697 | 0.6359 | 0.2678 | 0.2658 | 0.0246 | 0.7787 |

Best by mean cross-validated PR-AUC: **(e) XGBoost, scale_pos_weight** (0.2658); runner-up (a) logistic regression, default (0.2600); difference 0.0057 versus a fold standard deviation of 0.0246. **This is a near-tie** (the difference is smaller than one fold standard deviation), so the choice is not strongly supported by the data; the stated criterion still decides.

## 5. Interpretable tree and pruning

| tree | train PR-AUC | test PR-AUC | train-test gap |
|---|---|---|---|
| unpruned (no depth limit) | 1.0000 | 0.0773 | 0.9227 |
| pruned ({"max_depth": 4, "min_samples_leaf": 50}, chosen by CV PR-AUC) | 0.2033 | 0.2071 | -0.0038 |

Pruning shrinks the train-test gap from 0.923 to -0.004: the unpruned tree memorises the training labels, the pruned tree generalises more honestly.

Root-node Gini impurity by hand, 1 - sum(p_k^2) = 1 - (0.065426^2 + 0.934574^2) = **0.122291610**; library value 0.122291610; asserted equal within 1e-9.

Pruned tree rules (depth at most 4):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0
```

## 6. Threshold tuning by business cost

Expected cost = (120 x false negatives + 15 x false positives) / orders x 1000, in INR per 1,000 orders. Thresholds 0.05 to 0.95 in steps of 0.01 were swept on the **training out-of-fold** probabilities of the chosen approach ((e) XGBoost, scale_pos_weight); the test set played no part in the choice.

Selected rows of the sweep (the full sweep is in the script):

| threshold | cost INR/1000 orders |
|---|---|
| 0.05 | 13637.65 |
| 0.10 | 12432.07 |
| 0.15 | 11035.22 |
| 0.20 | 9766.93 |
| 0.30 | 7733.59 |
| 0.40 | 6598.56 |
| 0.50 | 5908.76 |
| 0.63 | 5635.97 |
| 0.70 | 6020.07 |
| 0.95 | 7827.65 |

Lowest out-of-fold cost: threshold **0.63** (5636 INR per 1,000 orders). Saved to `models/cancel_threshold.json`.

Test-set results at the fixed threshold, at 0.5, and for two trivial policies:

| operating point | cost INR/1000 | recall | precision | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| chosen threshold 0.63 | 5323.997 | 0.541 | 0.237 | 1962 | 273 | 72 | 85 |
| default 0.50 | 5737.876 | 0.669 | 0.174 | 1736 | 499 | 52 | 105 |
| never flag (reference) | 7876.254 | 0.000 | 0.000 | 2235 | 0 | 157 | 0 |
| flag everything (reference) | 14015.468 | 1.000 | 0.066 | 0 | 2235 | 0 | 157 |

## 7. Explanation with SHAP (XGBoost, TreeExplainer; contributions are in log-odds)

Global importance - five features with the highest mean absolute SHAP value (test set):

| feature | mean |SHAP| |
|---|---|
| num__rider_load | 0.4694 |
| num__order_value_inr | 0.4406 |
| num__distance_km | 0.4268 |
| cat__payment_mode_cod | 0.4111 |
| num__promo_used | 0.2340 |

**highest predicted risk** (order 106784): base value 0.084, sum of SHAP values +2.718, raw margin 2.802. Top three contributions: `distance_km = 10.77` (+0.973); `payment_mode = cod` (+0.606); `rider_load = 4.00` (+0.472).

> Order 106784 has a predicted cancellation risk of 94.3%; it is pushed up mainly by distance_km = 10.77, payment_mode = cod, rider_load = 4.00.

**near the median** (order 108260): base value 0.084, sum of SHAP values -0.979, raw margin -0.895. Top three contributions: `rider_load = 0.00` (-1.187); `payment_mode = cod` (+0.726); `distance_km = 2.53` (-0.468).

> Order 108260 has a predicted cancellation risk of 29.0%; it is pushed up mainly by payment_mode = cod and held down by rider_load = 0.00, distance_km = 2.53.

**lowest predicted risk** (order 107391): base value 0.084, sum of SHAP values -4.032, raw margin -3.948. Top three contributions: `rider_load = 1.00` (-0.627); `promo_used = 1.00` (-0.616); `rating = 5.00` (-0.599).

> Order 107391 has a predicted cancellation risk of 1.9%; nothing in its top drivers pushes it up and held down by rider_load = 1.00, promo_used = 1.00, rating = 5.00.

Additivity: for each of the three orders `base value + sum(SHAP values)` equals the model's raw margin (`predict(X, output_margin=True)`) within 1e-4 (asserted).

## 8. Saved artefacts

`models/cancel_pipeline.joblib` (0.05 MB; SHA-256 `6cf17b10408d65dbf48c0469a4b22788f60a90b7d705af196c7e1d60bb47635d`): the chosen approach, with `build_features` as its first step; `models/cancel_threshold.json`: threshold 0.63; `models/cancel_preprocessor.joblib`: the fitted `build_features` + column transformer used by the Stage 3 network. Never load a model file from an untrusted source (pickle files can execute code).

## 9. My own analysis

_Add 4-6 sentences in your own words: what the leakage demonstration taught you, whether resampling helped, what the cost-optimal threshold means for operations._
