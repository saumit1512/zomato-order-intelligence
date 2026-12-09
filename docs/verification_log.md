# Verification log

Commands are run from the repository root with `PYTHONPATH=.`; outputs are pasted verbatim by `scripts/partE_verify.py`.

## 1. API checks (`tests/api_checks.py`)

```
$ PYTHONPATH=. python tests/api_checks.py
PASS both saved pipelines start with build_features (FunctionTransformer with freq_counts inside)
PASS GET /, /health, /info return 200
PASS POST /predict/eta, /predict/cancel-risk, /support/ask return 200 for valid input
PASS invalid bodies (items = 0, missing weather, weather = snow) return 422
PASS API equals offline pipeline on 5 test rows: max |ETA diff| = 0.00e+00, max |cancel-probability diff| = 0.00e+00 (< 1e-9)
PASS injection attempt to /support/ask is refused: I can't help with that request. Please contact support.
ALL API CHECKS PASSED
C:\Users\SPatki\AppData\Local\anaconda3\Lib\site-packages\pandas\core\computation\expressions.py:23: UserWarning: Pandas requires version '2.10.2' or newer of 'numexpr' (version '2.10.1' currently installed).
  from pandas.core.computation.check import NUMEXPR_INSTALLED

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   8%|7         | 23/290 [00:00<00:01, 208.95it/s]
Loading weights:  15%|#5        | 44/290 [00:00<00:01, 179.98it/s]
Loading weights:  23%|##2       | 66/290 [00:00<00:01, 191.67it/s]
Loading weights:  30%|###       | 87/290 [00:00<00:01, 194.85it/s]
Loading weights: 100%|##########| 290/290 [00:00<00:00, 570.56it/s]
[exit status 0]
```

## 2a. Release gates - passing run (`mlops/pipeline_gates.py`)

```
$ PYTHONPATH=. python mlops/pipeline_gates.py
GATE data-quality (data/train.csv): PASS
  [ok] no missing values after the pipeline's imputation (NaN cells: 0)
  [ok] exact expected feature count 19 (found 19)
  [ok] cancelled is a binary target with both classes (values found: [0, 1])
  [ok] no constant feature
  [ok] minority-class share 0.0654 >= 0.05
GATE model (saved models on data/test.csv): PASS
  [ok] ETA test RMSE 4.915 is at least 30 % below the baseline 14.750 (limit 10.325)
  [ok] cancel-risk probabilities contain no NaN
  [ok] cancel-risk PR-AUC 0.334 is at least twice the positive rate 0.0656 (limit 0.1313)
GATE output (saved models on data/test.csv): PASS
  [ok] cancel-risk labels are only 0 or 1 (values: [0, 1])
  [ok] ETA predictions are all positive (min 19.16 min)
RELEASE GATES: ALL PASSED
C:\Users\SPatki\AppData\Local\anaconda3\Lib\site-packages\pandas\core\computation\expressions.py:23: UserWarning: Pandas requires version '2.10.2' or newer of 'numexpr' (version '2.10.1' currently installed).
  from pandas.core.computation.check import NUMEXPR_INSTALLED
[exit status 0]
```

## 2b. Release gates - deliberately failing run (one feature column made constant)

```
$ PYTHONPATH=. python mlops/pipeline_gates.py --inject-constant distance_km
(deliberate failure: column distance_km set to a constant in a copy of the training data)
GATE data-quality (data/train.csv): FAIL
  [ok] no missing values after the pipeline's imputation (NaN cells: 0)
  [ok] exact expected feature count 19 (found 19)
  [ok] cancelled is a binary target with both classes (values found: [0, 1])
  [FAILED] no constant feature (constant: distance_km, dist_band)
  [ok] minority-class share 0.0654 >= 0.05
GATE model (saved models on data/test.csv): PASS
  [ok] ETA test RMSE 4.915 is at least 30 % below the baseline 14.750 (limit 10.325)
  [ok] cancel-risk probabilities contain no NaN
  [ok] cancel-risk PR-AUC 0.334 is at least twice the positive rate 0.0656 (limit 0.1313)
GATE output (saved models on data/test.csv): PASS
  [ok] cancel-risk labels are only 0 or 1 (values: [0, 1])
  [ok] ETA predictions are all positive (min 19.16 min)
RELEASE GATES: FAILED
C:\Users\SPatki\AppData\Local\anaconda3\Lib\site-packages\pandas\core\computation\expressions.py:23: UserWarning: Pandas requires version '2.10.2' or newer of 'numexpr' (version '2.10.1' currently installed).
  from pandas.core.computation.check import NUMEXPR_INSTALLED
[exit status 1]
```

## 3. Latency, metrics and structured log (200 simulated requests through the test client: 100 `/predict/eta` and 100 `/predict/cancel-risk`)

```
{
 "total_predictions": 200,
 "total_errors": 0,
 "flagged_share_last_100_cancel_predictions": 0.18,
 "latency_ms": {
  "p50": 15.490750025492162,
  "p95": 18.12767995870672,
  "p99": 21.391120991902422
 },
 "latency_samples": 200
}
```

Latency (server side, per request): P50 = 15.49 ms, P95 = 18.13 ms, P99 = 21.39 ms.

Twenty sample lines of `logs/predictions.jsonl` (the file is git-ignored; no request body, identifier or personal data is written):

```
{"timestamp": "2026-12-09T02:48:28.455+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 89.52, "confidence": 0.8, "latency_ms": 29.125}
{"timestamp": "2026-12-09T02:48:28.676+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 66.347, "confidence": 0.8, "latency_ms": 15.33}
{"timestamp": "2026-12-09T02:48:28.866+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 50.92, "confidence": 0.8, "latency_ms": 16.147}
{"timestamp": "2026-12-09T02:48:29.066+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 24.983, "confidence": 0.8, "latency_ms": 14.847}
{"timestamp": "2026-12-09T02:48:29.256+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 34.35, "confidence": 0.8, "latency_ms": 14.481}
{"timestamp": "2026-12-09T02:48:29.455+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 34.519, "confidence": 0.8, "latency_ms": 15.07}
{"timestamp": "2026-12-09T02:48:29.653+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 44.648, "confidence": 0.8, "latency_ms": 14.529}
{"timestamp": "2026-12-09T02:48:29.859+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 36.688, "confidence": 0.8, "latency_ms": 14.782}
{"timestamp": "2026-12-09T02:48:30.053+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 64.508, "confidence": 0.8, "latency_ms": 14.398}
{"timestamp": "2026-12-09T02:48:30.261+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 56.447, "confidence": 0.8, "latency_ms": 15.75}
{"timestamp": "2026-12-09T02:48:30.464+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 43.002, "confidence": 0.8, "latency_ms": 17.656}
{"timestamp": "2026-12-09T02:48:30.672+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 61.142, "confidence": 0.8, "latency_ms": 14.352}
{"timestamp": "2026-12-09T02:48:30.878+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 74.217, "confidence": 0.8, "latency_ms": 16.152}
{"timestamp": "2026-12-09T02:48:31.081+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 34.86, "confidence": 0.8, "latency_ms": 15.132}
{"timestamp": "2026-12-09T02:48:31.291+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 70.19, "confidence": 0.8, "latency_ms": 14.846}
{"timestamp": "2026-12-09T02:48:31.491+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 35.632, "confidence": 0.8, "latency_ms": 14.878}
{"timestamp": "2026-12-09T02:48:31.701+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 47.505, "confidence": 0.8, "latency_ms": 14.378}
{"timestamp": "2026-12-09T02:48:31.897+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 48.098, "confidence": 0.8, "latency_ms": 15.015}
{"timestamp": "2026-12-09T02:48:32.099+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 55.613, "confidence": 0.8, "latency_ms": 14.045}
{"timestamp": "2026-12-09T02:48:32.300+00:00", "model_version": "eta-c37a1e21", "endpoint": "/predict/eta", "prediction": 30.384, "confidence": 0.8, "latency_ms": 16.27}
```

## 4. Docker

Docker could not be executed on the machine that produced this log, so the image build and run were **not** performed here; the `Dockerfile` is therefore graded by reading it. It starts from `python:3.12-slim`, sets `WORKDIR /app`, copies and installs `requirements.txt` (with the CPU PyTorch index) before copying the code, and starts Uvicorn on port 8000 with host 0.0.0.0. Commands to run where Docker is installed (save the output in `docs/docker_evidence.txt` and rerun this script to paste it here):

```
docker build -t zomato-order-intelligence .
docker run -d -p 8000:8000 --name zoi zomato-order-intelligence
curl http://localhost:8000/health
```

Inside a container `/support/ask` needs the Chroma store (git-ignored, rebuilt by `scripts/partD_build_index.py`) and the model downloads; without them the endpoint returns the refusal string with `refused: true`, which is acceptable.
