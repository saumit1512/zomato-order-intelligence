# Zomato Order Intelligence Platform (capstone)

A single reproducible system for a (fictional) food-delivery platform, built in five stages on synthetic data (generator `data/generate_data.py`, seed 2026):
**A** cleaned and audited order data with a leak-free train/test split; **B** a delivery-time (ETA) regression model, a cancellation-risk classifier (rare positive class, cost-based threshold) and a PyTorch challenger;
**C** customer segmentation, anomaly detection and an item-based restaurant recommender; **D** a support assistant (ticket triage, retrieval-augmented answers, guardrails, evaluation);
**E** a FastAPI service with release gates, monitoring, drift detection, fairness checks and model documentation. No real Zomato data, policy or system is involved.

## Repository layout
```
data/        generator, generated CSV/JSON files, train/test splits (Part A), oos_questions.json, human_grades.json
src/         cleaning.py, features.py (build_features), reporting.py
scripts/     partA_*, partB_* (eta, cancel, neural), partC_*, partD_* (triage, build_index, retrieval, rag, guardrails, evaluate), partE_* (drift, responsible_ai, verify), write_requirements.py
reports/     one report per Part (partD and partE are assembled from fragments in reports/partD_parts and reports/partE_parts)
experiments/ experiment_log.csv      models/ eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt, cancel_preprocessor.joblib
prompts/     triage, RAG and judge prompts      app/ main.py (FastAPI) and the assistant modules      guardrails/ input_guard.py, output_guard.py
mlops/       pipeline_gates.py, monitoring.py, drift.py      tests/ api_checks.py      docs/ verification_log.md, model cards, decisions.md
logs/ (git-ignored, written by the API)      chroma_store/ (git-ignored, rebuilt by scripts/partD_build_index.py)
```

## Reproduce everything (run from the repository root)
Linux/macOS: `PYTHONPATH=. python ...`; Anaconda Prompt: `set PYTHONPATH=.` once; PowerShell: `$env:PYTHONPATH="."`. Set `FORCE_STUB=1` to skip all model downloads (see "Free-path choices").

| # | Command | Result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | dataset self-report (12,400 raw order rows, 400 duplicates) |
| 2 | `python scripts/partA_clean_and_audit.py` | assertions pass, cleaned rows 11,960, train 9,568 / test 2,392, NumPy-vs-pandas diff < 1e-6, four test results; writes `reports/partA_data_audit.md` |
| 3 | `python scripts/partB_eta.py` | baseline RMSE, full-rank check, chosen model, FINAL test RMSE vs the 30 % target; writes the ETA report, `experiments/experiment_log.csv`, `models/eta_pipeline.joblib` |
| 4 | `python scripts/partB_cancel.py` | class counts, leakage AUC, 5-approach CV table, Gini and SHAP assertions, threshold and test cost; writes the cancellation report, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json` |
| 5 | `python scripts/partB_neural.py` | parameter-count assertion, early-stopping epoch, checkpoint check, model comparison; writes the neural report and `models/cancel_mlp.pt` |
| 6 | `python scripts/partC_segments_anomaly_reco.py` | K table (WCSS, Dunn), PCA, anomaly metrics, recommender RMSE and top-5 lists; writes the Part C report |
| 7 | `python scripts/partD_build_index.py` | embedding model, dimension and unit-length assertions, lengths 130 / 142, collection count 18, metadata-filtered query; rebuilds `chroma_store/` |
| 8 | `python scripts/partD_retrieval.py` | Hit Rate@3 and MRR for dense, BM25, hybrid and cross-encoder; saves the best retriever |
| 9 | `python scripts/partD_rag.py` | threshold sweep 0.25-0.50, chosen threshold saved to `data/rag_threshold.json` |
| 10 | `python scripts/partD_guardrails.py` | input-guard, harmful-content and output-guard tables |
| 11 | `python scripts/partD_triage.py` | zero-shot vs few-shot accuracy on the 100 sampled tickets |
| 12 | `python scripts/partD_evaluate.py` | judge means, component-wise failure table, human-vs-judge (fill `data/human_grades.json` first) |
| 13 | `python scripts/partE_drift.py` | PSI and KS tables for the unshifted and shifted test sets, with flags |
| 14 | `python scripts/partE_responsible_ai.py` | fairness by city, privacy table, model cards, decision records, oversight bands |
| 15 | `python tests/api_checks.py` | every API check passes (exit status 0) |
| 16 | `python mlops/pipeline_gates.py` | all three release gates pass (exit 0); add `--inject-constant distance_km` for the deliberate failing run (exit 1) |
| 17 | `python scripts/partE_verify.py` | runs 15-16, simulates 200 requests (P50/P95/P99), writes `docs/verification_log.md` and the Part E report |
| 18 | `python scripts/write_requirements.py` | pins the exact package versions you used into `requirements.txt` |

## Run the API (new engineer)
```
python -m pip install -r requirements.txt
set PYTHONPATH=.                     (PowerShell: $env:PYTHONPATH=".")
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000/docs` for the interactive documentation; `GET /health` returns `{"status": "ok"}`. The models in `models/` are loaded once at start-up (run steps 3-4 first if they are missing). `POST /support/ask` loads the retrieval index and language model on its first call.
Docker: `docker build -t zomato-order-intelligence .` then `docker run -p 8000:8000 zomato-order-intelligence`.

## Free-path choices
- Language model: Qwen 2.5 0.5B Instruct through `transformers` on CPU when it can be downloaded; otherwise (or with `FORCE_STUB=1`) a deterministic stub (keyword rules, top retrieved policy text, overlap-based judge). Every Part D report section states which path ran.
- Embeddings: all-MiniLM-L6-v2 (normalised, 384 dimensions) when downloadable, otherwise a TF-IDF stand-in labelled as such. Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2` when downloadable, otherwise row (d) equals row (c).
- Vector store: ChromaDB in-process, cosine distance. Docker: used when installed; otherwise the verification log carries the stated alternative.
- Stack used: _record here your Python version and the output of step 18._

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
- `interactions.csv`: user_id, restaurant_id, rating (1-5); a separate rating panel, user_id is not customers.csv's customer_id.
- `tickets.csv`: ticket_id, text, category (six support categories).
- `help_center.json`, `golden_set.json`: 18 policy documents (doc_id, text) and 16 questions with expected_doc_id.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal baskets (used only to score detectors in Part C).
- `train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv`: Part A outputs (80/20 split stratified on `cancelled`, seed 42).
- `oos_questions.json`, `human_grades.json`, `best_retriever.json`, `rag_threshold.json`: Part D inputs and saved choices.
