# Part E - Serving, MLOps, monitoring and responsible AI

Assembled from the fragments written by `scripts/partE_drift.py`, `scripts/partE_responsible_ai.py` and `scripts/partE_verify.py`. Every number comes from those scripts; the verbatim command outputs are in `docs/verification_log.md`.

## Serving, packaging, gates and monitoring

**API** (`app/main.py`, FastAPI): `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask` (plus `GET /metrics`). Request bodies are validated with Pydantic (items >= 1, weather one of clear/rain/heavy_rain, city and payment mode restricted, positive distance). Both models are loaded once at start-up. Both saved pipelines start with `build_features` (a `FunctionTransformer` that carries the training-set restaurant frequency counts), so serving cannot drift from training. `tests/api_checks.py` passes: valid requests return 200, an invalid body returns 422, API predictions equal the offline pipelines to within 1e-9 on five complete test rows, and an injection attempt to `/support/ask` is refused (full output in `docs/verification_log.md`).

**Release gates** (`mlops/pipeline_gates.py`): a data-quality gate (no missing values after imputation, exact feature count, binary target, no constant feature, minority share >= 5 %), a model gate (ETA RMSE >= 30 % below baseline, cancel PR-AUC >= twice the positive rate, no NaN) and an output gate (labels 0/1, ETA > 0). The passing run exits 0; the deliberately failing run (distance_km made constant) exits non-zero and names the constant features (see the log). The 5 % minority-share floor is configurable and is relaxed for a naturally rare event because a legitimately rare positive class (fraud, a 1-3 % cancellation rate) would otherwise fail a gate that is meant to catch broken data, while the rarity is handled by PR-AUC, class weights and cost-based thresholds.

**Structured logging and metrics** (`mlops/monitoring.py`): every prediction writes one JSON line (timestamp, model version, endpoint, prediction, confidence, latency in ms; for the ETA endpoint `confidence` is the nominal 0.80 coverage of the model card's error band because a point estimate has no probability) to the git-ignored `logs/predictions.jsonl`, never the request body. The monitor keeps a counter (total predictions and errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution.

| metric | value |
|---|---|
| P50 latency (ms) | 15.491 |
| P95 latency (ms) | 18.128 |
| P99 latency (ms) | 21.391 |
| total predictions | 200.000 |
| total errors | 0.000 |
| flagged share, last 100 cancel-risk predictions | 0.180 |

P99 matters more than the average because the average hides the slow tail: one request in a hundred can be many times slower than the mean, and those slow requests are the ones customers notice and that breach timeouts, so a service-level objective is written on the tail, not the average.

**Docker:** see section 4 of `docs/verification_log.md`.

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

## Responsible AI

### (i) Fairness by city (cancel-risk model, test set, threshold 0.63)

| city | orders | positives | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1506 | 0.5152 | 0.1258 | 0.2179 |
| Delhi | 450 | 25 | 0.1289 | 0.5600 | 0.1035 | 0.2414 |
| Hyderabad | 426 | 29 | 0.1502 | 0.5862 | 0.1184 | 0.2656 |
| Mumbai | 525 | 29 | 0.1695 | 0.6207 | 0.1431 | 0.2022 |
| Pune | 473 | 41 | 0.1459 | 0.4634 | 0.1157 | 0.2754 |

Demographic parity difference (max - min selection rate) = **0.0406**; equal-opportunity difference (max - min true-positive rate) = **0.1573**; selection ratio (lowest / highest selection rate) = **0.760** - **below 0.80, flagged**.

Interpretation: cities have between 25 and 41 cancelled orders in the test set, so each true-positive rate rests on very few events (one more or fewer caught order moves a city's rate by about 4 points); the differences above are therefore weak evidence of unfairness and equally weak evidence of fairness. Cities legitimately differ in distance, weather and payment mix, so unequal selection rates are not automatically unfair, but unequal true-positive rates would mean customers in some cities get fewer proactive confirmations for the same risk. Mitigation to consider: city-specific thresholds chosen on training out-of-fold predictions to equalise the true-positive rate. Trade-off: equal recall across cities is bought with more false positives (INR 15 each) in the cities that need a lower threshold, a higher total cost, and treating similar orders differently by location, which has its own fairness cost; with this few positives per city the thresholds would also be noisy.

### (ii) Privacy

Classification of every column of every generated data file (the six CSV files by column, the two JSON files by key):

| file | column / key | class | reason |
|---|---|---|---|
| restaurants.csv | restaurant_id | direct identifier (of a business) | key for joins; identifies a restaurant, not a customer |
| restaurants.csv | cuisine | non-identifying | category |
| restaurants.csv | rating | non-identifying | aggregate quality score |
| restaurants.csv | avg_prep_min | non-identifying | operational statistic |
| restaurants.csv | price_tier | non-identifying | category |
| customers.csv | customer_id | direct identifier | account key that points to one person (pseudonymous, but linkable) |
| customers.csv | city | quasi-identifier | location; identifying in combination |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile can single out a person in a small group |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural profile |
| customers.csv | promo_share | quasi-identifier | behavioural profile |
| customers.csv | late_night_share | quasi-identifier | behavioural profile (reveals routines) |
| orders.csv | order_id | direct identifier | unique record key linking to one customer through customer_id |
| orders.csv | customer_id | direct identifier | account key |
| orders.csv | restaurant_id | direct identifier (of a business) | join key |
| orders.csv | order_ts | quasi-identifier | exact time plus city and value can single out an order |
| orders.csv | city | quasi-identifier | location |
| orders.csv | items | quasi-identifier | basket size, identifying together with value and time |
| orders.csv | order_value_inr | quasi-identifier | unusual values are re-identifiable |
| orders.csv | distance_km | quasi-identifier | distance plus city and time narrows the delivery address |
| orders.csv | prep_time_min | non-identifying | kitchen statistic |
| orders.csv | rider_load | non-identifying | operational statistic |
| orders.csv | weather | non-identifying | public condition |
| orders.csv | payment_mode | non-identifying | category only; no card or account data is stored |
| orders.csv | promo_used | non-identifying | flag |
| orders.csv | delivery_time_min | non-identifying | outcome measure |
| orders.csv | cancelled | non-identifying | outcome flag (sensitive only once linked to an identifier) |
| orders.csv | refund_issued | non-identifying | outcome flag |
| anomaly_truth.csv | order_id | direct identifier | record key of the injected anomalies |
| interactions.csv | user_id | direct identifier | pseudonymous panel id; rating histories can re-identify a user |
| interactions.csv | restaurant_id | direct identifier (of a business) | join key |
| interactions.csv | rating | quasi-identifier | a set of ratings is a fingerprint of a person's taste |
| tickets.csv | ticket_id | direct identifier | record key |
| tickets.csv | text | quasi-identifier (may contain direct identifiers) | free text can hold names, phone numbers or addresses; treat as personal data |
| tickets.csv | category | non-identifying | label |
| help_center.json | doc_id | non-identifying | public policy identifier |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | question | non-identifying | synthetic evaluation question |
| golden_set.json | expected_doc_id | non-identifying | policy identifier |

**Decision: the prediction logs store no identifiers at all** (no customer_id, order_id, address, free text or request body); each line holds only timestamp, model version, endpoint, prediction, confidence and latency. These fields are all that monitoring and drift analysis need, and data that is never stored cannot leak, be subpoenaed or be re-identified. If a future debugging need requires a join key, store a salted keyed hash (pseudonymised) with a short retention period and the key kept outside the log store, never the raw id. Pseudonymisation replaces identifiers with a token while a separate key or table can still reverse or link it, so the data stays personal data; anonymisation removes identifying information irreversibly so that no one can be singled out, even with extra information.

### (iii) Documentation

`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by segment, limitations, ethical considerations) and `docs/decisions.md` (five decision records and a risk register) are generated by `scripts/partE_responsible_ai.py` from the saved models and the test set.

### (iv) Human oversight policy

| band | probability range | action | orders per 1,000 | cancellations per 1,000 in band | cost if no action (INR/1,000) | cost with action at INR 15 (INR/1,000) | break-even cost per action (INR) |
|---|---|---|---|---|---|---|---|
| low risk | p < 0.30 | no action | 517.6 | 10.9 | 1304.3 | 1304.3 | 2.6 |
| medium risk | 0.30 <= p < 0.63 | automated proactive confirmation message | 332.8 | 19.2 | 2307.7 | 4703.2 | 7.4 |
| high risk | p >= 0.63 | human support call to confirm the order | 149.7 | 35.5 | 4264.2 | 1712.0 | 37.4 |

Thresholds come from the Part B cost sweep recomputed on training out-of-fold predictions: the high-risk limit is the cost-minimising threshold 0.63; the medium-risk limit 0.30 is the lowest threshold at which flagging everything above it costs no more than never flagging (INR 7851 per 1,000 orders in training). Volumes and cancellations per band are measured on the test set per 1,000 orders; costs use the stated INR 120 per missed cancellation and INR 15 per unnecessary confirmation (a caught cancellation costs nothing). **Cost implication:** in the high band an INR 15 action is clearly worth it (INR 1712 against INR 4264 without action per 1,000 orders). In the medium band an INR 15 action does **not** pay (INR 4703 against INR 2308); it pays only if one action costs at most about INR 7.4, which is plausible for an automated message but is an assumption the brief does not give, so the medium band is justified only by a message that is much cheaper than a call; at INR 15 the policy should collapse to two bands (no action below the high limit, call above). Total with the three-band policy at INR 15 per action: INR 7719 per 1,000 orders versus INR 7876 with no action at all.
