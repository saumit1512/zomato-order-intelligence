# Model card - cancellation-risk model

## Intended use
Score each order at order time so operations can proactively confirm risky orders (INR 15 per confirmation call) and avoid wasted rider dispatches (INR 120 per missed cancellation). The score is a prioritisation aid for staff, not a decision about a customer: no customer is refused service, charged or penalised because of it.

## Model
`XGBClassifier` (best approach by cross-validated precision-recall AUC in Part B, Stage 2) in a pipeline starting with `build_features`; decision threshold **0.63**, chosen by minimising expected cost on training out-of-fold predictions (`models/cancel_threshold.json`). Leaky columns `refund_issued` and `delivery_time_min` are excluded.

## Training data
Same synthetic training set as the ETA model (9,568 orders; cancellation rate 0.0654, a rare positive class). Class imbalance handled by the approach chosen in Stage 2 (class weights / `scale_pos_weight`), evaluated with stratified 5-fold cross-validation.

## Metrics (test set, evaluated once)
Precision-recall AUC **0.334** (no-skill 0.0656), ROC-AUC 0.791. At threshold 0.63: recall 0.541, precision 0.237, TP 85, FP 273, FN 72, TN 1962. Expected cost **INR 5324 per 1,000 orders** versus INR 7876 if nothing is flagged and INR 14015 if everything is flagged.

By city (fairness view):

| city | orders | positives | selection rate | recall | precision |
|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.151 | 0.515 | 0.218 |
| Delhi | 450 | 25 | 0.129 | 0.560 | 0.241 |
| Hyderabad | 426 | 29 | 0.150 | 0.586 | 0.266 |
| Mumbai | 525 | 29 | 0.170 | 0.621 | 0.202 |
| Pune | 473 | 41 | 0.146 | 0.463 | 0.275 |

## Limitations
- Weak signal: precision at the chosen threshold is low, so most flagged orders would have been completed; the policy therefore uses cheap actions. Probabilities are not calibrated (the cost-weighted training shifts them upwards), so the score ranks orders but should not be read as a literal percentage.
- Very few cancelled orders per city and segment, so subgroup metrics are noisy. Synthetic data: the relationships (distance, rider load, heavy rain, cash on delivery) are generated, not observed.
- Needs `rider_load` and `prep_time_min` at scoring time and drifts if distance or weather mix changes (see drift monitoring).

## Ethical considerations
Fairness across cities is checked (demographic parity, equal opportunity, selection ratio; see `reports/partE_serving_and_responsible_ai.md`) and the result is interpreted with the small counts in mind. Payment mode (cash on delivery) is a model input and could proxy for income; actions are limited to confirmation messages or calls, never to blocking cash-on-delivery customers. A human can always override, and prediction logs contain no identifiers.
