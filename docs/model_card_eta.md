# Model card - delivery-time (ETA) model

## Intended use
Estimate, at the moment an order is confirmed, the minutes until delivery, to show to the customer and to plan rider capacity. Not for rider pay, penalties or performance ranking, and not for orders outside the five cities, the four-month period or the feature ranges seen in training.

## Model
`Lasso` inside a scikit-learn pipeline whose first step is `build_features` (restaurant join, hour/peak/cyclical hour, restaurant frequency, distance x rain interaction, distance bands) followed by median imputation, scaling and one-hot encoding fitted on training data only. File `models/eta_pipeline.joblib`.

## Training data
Synthetic order data from `data/generate_data.py` (seed 2026): 9,568 training orders (Part A split, 80 %, seed 42) from January to April 2026 in Bengaluru, Mumbai, Delhi, Hyderabad and Pune, after cleaning duplicates, text/date inconsistencies and impossible values. Missing distance, preparation time, rider load and weather are imputed with training statistics. No real customer data.

## Metrics (test set, 2,392 orders, evaluated once)
Overall: RMSE **4.915 min** (baseline predicting the training mean: 14.750 min, a 66.7 % reduction), MAE 3.544 min, R-squared 0.8890.

| segment | orders | RMSE (min) | MAE (min) |
|---|---|---|---|
| city: Bengaluru | 518 | 4.687 | 3.504 |
| city: Delhi | 450 | 4.671 | 3.351 |
| city: Hyderabad | 426 | 4.923 | 3.436 |
| city: Mumbai | 525 | 4.815 | 3.561 |
| city: Pune | 473 | 5.458 | 3.849 |
| distance band: distance missing | 91 | 13.772 | 10.480 |
| distance band: long (> 6 km) | 485 | 5.236 | 4.118 |
| distance band: medium (3-6 km) | 866 | 4.156 | 3.290 |
| distance band: short (<= 3 km) | 950 | 3.593 | 2.818 |

## Limitations
- Least reliable segment: **distance band: distance missing** (RMSE 13.77 min). Orders without a distance are imputed with the training median, so the model cannot know the main driver of delivery time for them; show a wide range or ask for the address.
- `prep_time_min` and `rider_load` are used as inputs and are assumed known when the estimate is shown; if they are not, accuracy drops (see the sensitivity table in `reports/partB_eta_model.md`).
- Errors widen with distance and the model cannot see real-time events (traffic, accidents, kitchen delays after confirmation). Trained on synthetic data: real-world performance is unknown until validated on live orders.

## Ethical considerations
Systematically optimistic estimates mislead customers and systematically pessimistic ones lose orders; the estimate should be shown as a range for long distances. Errors by city should be monitored so that no area is consistently under-served with worse estimates. The model uses no personal attributes; logs hold no identifiers.
