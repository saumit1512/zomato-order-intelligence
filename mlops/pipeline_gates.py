"""Release gates: data-quality, model and output gates. Exit status 1 when any gate fails.
Run from the repository root:  PYTHONPATH=. python mlops/pipeline_gates.py
Deliberate failure for the verification log:  PYTHONPATH=. python mlops/pipeline_gates.py --inject-constant distance_km
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features import CATEGORICAL, NUMERIC, rmse

# Configurable on purpose: a 5 % floor is a sensible default, but a naturally rare event (fraud, cancellations at 1-3 %) would
# fail it although the data are perfectly valid, so the floor is lowered per use case and the rarity is handled with PR-AUC, class weights and cost-based thresholds instead.
MIN_MINORITY_SHARE = 0.05
EXPECTED_FEATURES = len(NUMERIC) + len(CATEGORICAL)
ETA_PATH, CANCEL_PATH, THRESHOLD_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib", "models/cancel_threshold.json"


class Gate:
    def __init__(self, name):
        self.name, self.checks = name, []

    def check(self, ok, text):
        self.checks.append((bool(ok), text))

    @property
    def passed(self):
        return all(ok for ok, _ in self.checks)

    def report(self):
        lines = [f"GATE {self.name}: {'PASS' if self.passed else 'FAIL'}"]
        lines += [f"  [{'ok' if ok else 'FAILED'}] {text}" for ok, text in self.checks]
        return "\n".join(lines)


def data_quality_gate(train, min_minority=MIN_MINORITY_SHARE):
    g = Gate("data-quality (data/train.csv)")
    eta = joblib.load(ETA_PATH)
    feats = eta.steps[0][1].transform(train.drop(columns=["delivery_time_min"]))
    Xt = np.asarray(eta.named_steps["prep"].transform(feats), dtype=float)
    g.check(not np.isnan(Xt).any(), f"no missing values after the pipeline's imputation (NaN cells: {int(np.isnan(Xt).sum())})")
    g.check(feats.shape[1] == EXPECTED_FEATURES, f"exact expected feature count {EXPECTED_FEATURES} (found {feats.shape[1]})")
    y = train["cancelled"]
    g.check(set(y.unique()) == {0, 1}, f"cancelled is a binary target with both classes (values found: {sorted(y.unique().tolist())})")
    const = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    g.check(not const, "no constant feature" + (f" (constant: {', '.join(const)})" if const else ""))
    share = float(min(y.mean(), 1 - y.mean()))
    g.check(share >= min_minority, f"minority-class share {share:.4f} >= {min_minority:.2f}")
    return g


def model_gate(train, test):
    g = Gate("model (saved models on data/test.csv)")
    eta, cancel = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    pred = eta.predict(test.drop(columns=["delivery_time_min"]))
    base = rmse(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))
    r = rmse(test["delivery_time_min"], pred)
    g.check(r <= 0.7 * base, f"ETA test RMSE {r:.3f} is at least 30 % below the baseline {base:.3f} (limit {0.7 * base:.3f})")
    p = cancel.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
    g.check(not np.isnan(p).any(), "cancel-risk probabilities contain no NaN")
    pr = average_precision_score(test["cancelled"], p) if not np.isnan(p).any() else float("nan")
    pos = float(test["cancelled"].mean())
    g.check(pr >= 2 * pos, f"cancel-risk PR-AUC {pr:.3f} is at least twice the positive rate {pos:.4f} (limit {2 * pos:.4f})")
    return g


def output_gate(test):
    g = Gate("output (saved models on data/test.csv)")
    eta, cancel = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    thr = float(json.load(open(THRESHOLD_PATH))["threshold"])
    flags = (cancel.predict_proba(test.drop(columns=["cancelled"]))[:, 1] >= thr).astype(int)
    g.check(set(np.unique(flags)) <= {0, 1}, f"cancel-risk labels are only 0 or 1 (values: {sorted(np.unique(flags).tolist())})")
    pred = eta.predict(test.drop(columns=["delivery_time_min"]))
    g.check(bool(np.all(np.isfinite(pred)) and np.all(pred > 0)), f"ETA predictions are all positive (min {pred.min():.2f} min)")
    return g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default="data/train.csv")
    ap.add_argument("--inject-constant", default=None, help="make this column constant in an in-memory copy of the training data")
    a = ap.parse_args(argv)
    train, test = pd.read_csv(a.train_csv), pd.read_csv("data/test.csv")
    if a.inject_constant:
        train = train.copy()
        train[a.inject_constant] = train[a.inject_constant].dropna().iloc[0]
        print(f"(deliberate failure: column {a.inject_constant} set to a constant in a copy of the training data)")
    gates = [data_quality_gate(train), model_gate(train, test), output_gate(test)]
    print("\n".join(g.report() for g in gates))
    ok = all(g.passed for g in gates)
    print("RELEASE GATES:", "ALL PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
