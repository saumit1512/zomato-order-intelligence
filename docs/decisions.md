# Decision records and risk register

## DR-1: keep `prep_time_min` and `rider_load` as model inputs
- **Context:** both columns are in the raw orders; they are known only after the restaurant quotes a preparation time and a rider is assigned, which could be after the customer first sees an estimate.
- **Decision:** keep them and define the estimate and the cancellation score as computed when the restaurant has accepted the order and a rider is assigned (documented in the leakage register and in the API contract: both are required request fields).
- **Consequence:** more accurate ETA (see the sensitivity table in `reports/partB_eta_model.md`) but the service cannot score earlier in the order journey; if the product needs an earlier estimate the models must be retrained without these columns.

## DR-2: choose the cancellation threshold by business cost, not 0.5
- **Context:** only about 6.5 % of orders are cancelled and a missed cancellation costs INR 120 versus INR 15 for a needless confirmation.
- **Decision:** sweep thresholds 0.05-0.95 on training out-of-fold predictions and use 0.63; saved in `models/cancel_threshold.json` and applied unchanged by the API.
- **Consequence:** test cost INR 5324 per 1,000 orders versus INR 7876 with no flagging; precision stays low, so actions must stay cheap, and the threshold must be re-derived whenever the costs or the model change.

## DR-3: serve the tree-based model; keep the neural network as a challenger
- **Context:** Stage 3 compared a PyTorch network with the Stage 2 model on the same test orders at their cost-chosen thresholds.
- **Decision:** the API serves the Stage 2 pipeline (`XGBClassifier`); the network (`models/cancel_mlp.pt`) is not served unless it is clearly better on cost and PR-AUC.
- **Consequence:** simpler operation, SHAP explanations and a small artefact, at the price of ignoring a possible small gain from the network; revisit as data grows.

## DR-4: log no identifiers
- **Context:** monitoring needs predictions and latency, not people.
- **Decision:** `logs/predictions.jsonl` stores timestamp, model version, endpoint, prediction, confidence and latency only; it is git-ignored.
- **Consequence:** the logs cannot leak personal data, but individual predictions cannot be traced back to an order for debugging; a salted keyed hash with short retention would be the fallback.

## DR-5: free local models with deterministic fallbacks for the support assistant
- **Context:** no paid or account-gated service is allowed or needed.
- **Decision:** Qwen 2.5 0.5B, MiniLM and a cross-encoder when they can be downloaded; otherwise a stub, TF-IDF and no re-ranking, with every report section stating which path ran.
- **Consequence:** the repository always runs, but results from the stub path measure the stub, not a language model.

## Risk register
| id | risk | likelihood | impact | mitigation |
|---|---|---|---|---|
| R1 | covariate drift (longer distances, more heavy rain) degrades both models | medium | high | PSI/KS monitoring with the retraining rule; release gates before redeploying |
| R2 | training-serving skew | low | high | both pipelines embed `build_features` with the training frequency counts; API-versus-offline equality asserted to 1e-9 |
| R3 | prompt injection or abusive input to the assistant | medium | medium | two-level input guard, similarity threshold, output guard; known gap: authority-claim attacks need permission checks outside the model |
| R4 | personal data in answers or logs | low | high | output PII masking and link allow-list; logs hold no identifiers |
| R5 | unfair treatment across cities | low-medium | medium | per-city fairness table; small positive counts mean monitoring must continue |
| R6 | false confidence from uncalibrated cancel probabilities | medium | medium | use as a ranking score with cost-derived bands; do not display as a percentage |
| R7 | synthetic data does not reflect production | high | high | treat all reported metrics as exercise results; validate on live data before real use |
| R8 | a model file loaded from an untrusted source runs code | low | high | load joblib/pickle files only from this repository; hashes recorded in the reports |
