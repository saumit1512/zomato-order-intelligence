# Zomato Order Intelligence Platform (capstone)

Synthetic, fictional exercise. Stack used: Python 3.12, versions pinned in `requirements.txt`.
(Work in progress: Part A complete; Parts B-E to be added.)

## Reproduce (run from the repository root)
| # | Command | Result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | dataset self-report (12,400 raw order rows, 400 duplicates) |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | assertions pass, cleaned rows 11,960, train 9,568 / test 2,392, NumPy-vs-pandas diff < 1e-6, test results, writes `reports/partA_data_audit.md` |

On Windows PowerShell use: `$env:PYTHONPATH="."; python scripts/partA_clean_and_audit.py`

## Data dictionary - orders.csv (raw, deliberately dirty)
| Column | Meaning |
|---|---|
| order_id | identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | inconsistent case, stray spaces, spelling "Bangalore" |
| items | number of items |
| order_value_inr | basket value in INR; some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky) |

## Other files
- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1-3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden segments; Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1-5); separate rating panel, user_id is not customers.csv's customer_id.
- `tickets.csv`: ticket_id, text, category (six support categories).
- `help_center.json`, `golden_set.json`: 18 policy documents and 16 questions with expected_doc_id.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal baskets (only for scoring detectors in Part C).
- `train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv`: Part A outputs (80/20 stratified split, seed 42).
