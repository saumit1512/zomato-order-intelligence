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
