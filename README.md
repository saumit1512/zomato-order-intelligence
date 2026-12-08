# Zomato Order Intelligence Platform (capstone)

Synthetic, fictional exercise. Stack used: Python 3.12, versions pinned in `requirements.txt`.
(Work in progress: Parts A, B, C and D complete; Part E to be added.)

## Reproduce (run from the repository root)
| # | Command | Result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | dataset self-report (12,400 raw order rows, 400 duplicates) |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | assertions pass, cleaned rows 11,960, train 9,568 / test 2,392, NumPy-vs-pandas diff < 1e-6, test results, writes `reports/partA_data_audit.md` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | baseline RMSE, full-rank check, chosen model, FINAL test RMSE vs the 30 % target; writes `reports/partB_eta_model.md`, `experiments/experiment_log.csv`, `models/eta_pipeline.joblib` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | class counts, leakage AUC, 5-approach CV table, Gini and SHAP assertions, threshold and test cost; writes `reports/partB_cancel_risk.md`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | parameter-count assertion, early-stopping epoch, checkpoint check, model comparison; writes `reports/partB_neural_challenger.md`, `models/cancel_mlp.pt` |
| 6 | `python scripts/write_requirements.py` | pins the exact package versions used into `requirements.txt` |
| 7 | `PYTHONPATH=. python scripts/partC_segments_anomaly_reco.py` | K table (WCSS, Dunn), PCA, anomaly metrics, recommender RMSE and top-5 lists; writes `reports/partC_customer_intelligence.md` |
| 8 | `PYTHONPATH=. python scripts/partD_build_index.py` | embedding model, dimension and unit-length assertions, lengths 130 / 142, collection count 18, metadata-filtered query; rebuilds `chroma_store/` |
| 9 | `PYTHONPATH=. python scripts/partD_retrieval.py` | Hit Rate@3 and MRR for dense, BM25, hybrid and cross-encoder; saves the best retriever |
| 10 | `PYTHONPATH=. python scripts/partD_rag.py` | threshold sweep over 0.25-0.50, chosen threshold saved to `data/rag_threshold.json` |
| 11 | `PYTHONPATH=. python scripts/partD_guardrails.py` | input-guard, harmful-content and output-guard tables |
| 12 | `PYTHONPATH=. python scripts/partD_triage.py` | zero-shot vs few-shot accuracy on the 100 sampled tickets |
| 13 | `PYTHONPATH=. python scripts/partD_evaluate.py` | judge means, component-wise failure table, human-vs-judge (needs `data/human_grades.json` filled) |

On Windows PowerShell use: `$env:PYTHONPATH="."; python scripts/partA_clean_and_audit.py` (Anaconda Prompt: `set PYTHONPATH=.`).

Part D model paths: on a machine that can download models the scripts use Qwen 2.5 0.5B Instruct, all-MiniLM-L6-v2 and a cross-encoder; otherwise (or with `FORCE_STUB=1`) they use deterministic fallbacks and every report section says which path ran.

Stack used: _record here the Python version and the output of step 6._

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
