"""Structured prediction logging and in-process metrics (counter, gauge, latency distribution)."""
import json
import os
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms, path=LOG_PATH):
    """One JSON line per prediction request. Only these fields are written: never the raw request body,
    personal data or any key (the request is not passed to this function at all)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rec = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": model_version,
           "endpoint": endpoint, "prediction": prediction, "confidence": confidence, "latency_ms": round(float(latency_ms), 3)}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


class Monitor:
    """counter: total predictions and total errors; gauge: share of the last 100 cancel-risk predictions that were flagged;
    latency distribution: P50 / P95 / P99 of the last 10,000 request latencies."""
    def __init__(self):
        self.total_predictions = 0
        self.total_errors = 0
        self._flags = deque(maxlen=100)
        self._lat = deque(maxlen=10000)

    def record_prediction(self, latency_ms, flagged=None):
        self.total_predictions += 1
        self._lat.append(float(latency_ms))
        if flagged is not None:
            self._flags.append(int(flagged))

    def record_error(self):
        self.total_errors += 1

    def flagged_share(self):
        return float(np.mean(self._flags)) if self._flags else None

    def latency_percentiles(self):
        if not self._lat:
            return {"p50": None, "p95": None, "p99": None}
        a = np.asarray(self._lat)
        return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100_cancel_predictions": self.flagged_share(),
                "latency_ms": self.latency_percentiles(), "latency_samples": len(self._lat)}
