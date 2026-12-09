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
