"""Part B Stage 2 - cancellation-risk classifier for a rare event.
Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel.py
Run scripts/partB_eta.py first is NOT required, but Part A files must exist.
Writes reports/partB_cancel_risk.md, models/cancel_pipeline.joblib, models/cancel_threshold.json, models/cancel_preprocessor.joblib.
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (CATEGORICAL, NUMERIC, build_features, compute_freq_counts, file_sha256, make_pipeline,
                          make_preprocessor, md_table, SEED)

warnings.filterwarnings("ignore")
np.random.seed(SEED)
os.makedirs("models", exist_ok=True)
FN_COST, FP_COST = 120.0, 15.0
TARGET = "cancelled"

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
freq = compute_freq_counts(train)
X_tr, y_tr = train.drop(columns=[TARGET]), train[TARGET].to_numpy()
X_te, y_te = test.drop(columns=[TARGET]), test[TARGET].to_numpy()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
R = []
def w(*l): R.extend(l)

def pipe(model, drop_first, sampler=None):
    return make_pipeline(model, freq, drop_first, pipeline_cls=ImbPipeline if sampler is not None else Pipeline, sampler=sampler)

def cm_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), precision=prec, recall=rec, f1=f1)

def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000

# ------------------------------------------------------------------ Task 9: framing and imbalance
pos_tr, pos_te = int(y_tr.sum()), int(y_te.sum())
dummy_acc = 1 - y_te.mean()
w("# Part B, Stage 2 - Cancellation-risk classifier", "",
  "All numbers come from `scripts/partB_cancel.py` (seed 42). The test set is used only for reporting figures and after every choice has been made.", "",
  "## 1. Framing and imbalance diagnostics", "",
  "Positive class: `cancelled = 1` (the order is cancelled before delivery). Business costs: a missed cancellation (false negative) costs INR 120; a needless confirmation call (false positive) costs INR 15.", "",
  md_table(pd.DataFrame({"set": ["train", "test"], "orders": [len(y_tr), len(y_te)], "cancelled (positive)": [pos_tr, pos_te],
                         "not cancelled": [len(y_tr) - pos_tr, len(y_te) - pos_te], "positive rate": [y_tr.mean(), y_te.mean()]})), "",
  f"A 'never cancelled' dummy classifier has test accuracy **{dummy_acc:.4f}**. The no-skill precision-recall AUC equals the positive rate: **{y_te.mean():.4f}** (test), {y_tr.mean():.4f} (train).", "",
  "Accuracy is a poor headline metric because a model that never flags anything already scores about 93 %, so it rewards ignoring the rare class; ROC-AUC is also flattering here because the huge number of true negatives keeps the false-positive rate tiny even when many flags are wrong. "
  "Precision-recall AUC ignores true negatives and shows how many of the flagged orders are real cancellations at each recall level, which is what operations pays for.", "")
print(f"Train positives {pos_tr}/{len(y_tr)}, test positives {pos_te}/{len(y_te)}; dummy accuracy {dummy_acc:.4f}; no-skill PR-AUC {y_te.mean():.4f}")

# ------------------------------------------------------------------ Task 10: leakage audit
def build_features_leaky(df, freq_counts):
    out = build_features(df, freq_counts)
    out["refund_issued"] = df["refund_issued"].astype(float)
    out["delivery_time_min"] = df["delivery_time_min"].astype(float)
    return out
leaky = make_pipeline(LogisticRegression(max_iter=2000), freq, True, builder=build_features_leaky,
                      extra_numeric=("refund_issued", "delivery_time_min")).fit(X_tr, y_tr)
leak_auc = roc_auc_score(y_te, leaky.predict_proba(X_te)[:, 1])
print(f"Leaky logistic regression (with refund_issued and delivery_time_min): test ROC-AUC = {leak_auc:.4f}")
leak = pd.DataFrame([
    ["order_id", "excluded", "identifier"],
    ["customer_id", "excluded", "identifier"],
    ["restaurant_id", "excluded as raw id", "high-cardinality id; rest_freq and restaurant attributes are used instead"],
    ["cancelled", "excluded (target)", "the quantity being predicted"],
    ["refund_issued", "EXCLUDED (new in Stage 2)", "recorded after the order outcome; equals 1 for every cancelled order, so it reveals the label"],
    ["delivery_time_min", "EXCLUDED (new in Stage 2)", "known only after delivery; a cancelled order has no real delivery, and at order time only the ETA model's estimate exists"],
    ["is_value_outlier", "excluded", "analysis flag derived in Part A from the order value"],
    ["prep_time_min", "KEPT", "same decision as Stage 1: known when the restaurant has accepted the order and quoted its prep time; the cancellation score is computed at that moment (order time)"],
    ["rider_load", "KEPT", "same decision as Stage 1: known when the order is assigned to a rider, before the score is computed"],
], columns=["column", "decision", "reason"])
w("## 2. Leakage audit with evidence", "",
  f"A plain logistic regression trained once **with** `refund_issued` and `delivery_time_min` as extra features reaches test ROC-AUC **{leak_auc:.4f}** (reporting figure). "
  "That near-perfect score is not skill: both columns are written after the outcome and are unavailable when the order is placed. They are removed and everything below uses the leak-free feature set of Stage 1.", "",
  "### Leakage register (Stage 2 additions included)", "", md_table(leak), "")

# ------------------------------------------------------------------ Task 11: logistic regression
def fit_eval_lr(name, **kw):
    m = pipe(LogisticRegression(max_iter=2000, **kw), True).fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    pred = (p >= 0.5).astype(int)
    met = cm_metrics(y_te, pred)
    assert np.isclose(met["precision"], precision_score(y_te, pred, zero_division=0))
    assert np.isclose(met["recall"], recall_score(y_te, pred, zero_division=0))
    assert np.isclose(met["f1"], f1_score(y_te, pred, zero_division=0))
    met["PR-AUC"] = average_precision_score(y_te, p)
    met["ROC-AUC"] = roc_auc_score(y_te, p)
    return m, p, pred, met
m_lr, p_lr, pred_lr, met_lr = fit_eval_lr("default")
m_lrw, p_lrw, pred_lrw, met_lrw = fit_eval_lr("balanced", class_weight="balanced")
print("Hand-computed precision/recall/F1 equal the library values (asserted) for both logistic regressions.")
top5 = np.argsort(-p_lr)[:5]
five = pd.DataFrame({"order_id": test.order_id.to_numpy()[top5], "predicted probability": p_lr[top5],
                     "class prediction at 0.5": pred_lr[top5], "actual cancelled": y_te[top5]})
def met_row(n, m):
    return {"model": n, "TN": m["tn"], "FP": m["fp"], "FN": m["fn"], "TP": m["tp"], "precision": m["precision"], "recall": m["recall"],
            "F1": m["f1"], "PR-AUC": m["PR-AUC"], "ROC-AUC": m["ROC-AUC"]}
w("## 3. Logistic regression at the default 0.5 threshold (test set)", "",
  md_table(pd.DataFrame([met_row("logistic, default", met_lr), met_row("logistic, class_weight=balanced", met_lrw)])), "",
  "Precision, recall and F1 were recomputed by hand from the confusion-matrix cells (TP/(TP+FP), TP/(TP+FN), 2PR/(P+R)) and asserted equal to the scikit-learn values.", "",
  "Class predictions versus predicted probabilities for the five highest-risk test orders (default model): a class label is only the probability cut at 0.5, so a risky order can have a clearly elevated probability and still be labelled 0.", "",
  md_table(five), "")

# ------------------------------------------------------------------ Task 12: five approaches, same stratified folds
neg_pos = float((y_tr == 0).sum() / (y_tr == 1).sum())
approaches = {
    "(a) logistic regression, default": lambda: pipe(LogisticRegression(max_iter=2000), True),
    "(b) logistic regression, class weights": lambda: pipe(LogisticRegression(max_iter=2000, class_weight="balanced"), True),
    "(c) logistic regression + SMOTE (inside folds)": lambda: pipe(LogisticRegression(max_iter=2000), True, sampler=SMOTE(random_state=SEED)),
    "(d) random forest, class weights": lambda: pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=SEED), False),
    "(e) XGBoost, scale_pos_weight": lambda: pipe(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                              scale_pos_weight=neg_pos, eval_metric="logloss", random_state=SEED, n_jobs=1), False),
}
scoring = {"precision": make_scorer(precision_score, zero_division=0), "recall": make_scorer(recall_score, zero_division=0),
           "f1": make_scorer(f1_score, zero_division=0), "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = []
for name, mk in approaches.items():
    sc = cross_validate(mk(), X_tr, y_tr, cv=skf, scoring=scoring)
    cv_rows.append({"approach": name, "precision": sc["test_precision"].mean(), "recall": sc["test_recall"].mean(), "F1": sc["test_f1"].mean(),
                    "PR-AUC mean": sc["test_pr_auc"].mean(), "PR-AUC fold std": sc["test_pr_auc"].std(), "ROC-AUC": sc["test_roc_auc"].mean()})
    print(f"{name}: PR-AUC {sc['test_pr_auc'].mean():.4f} +/- {sc['test_pr_auc'].std():.4f}")
cv_df = pd.DataFrame(cv_rows)
order = cv_df.sort_values("PR-AUC mean", ascending=False).reset_index(drop=True)
best_name = order.loc[0, "approach"]
gap = order.loc[0, "PR-AUC mean"] - order.loc[1, "PR-AUC mean"]
near_tie = gap < order.loc[0, "PR-AUC fold std"]
print("Best by mean CV PR-AUC:", best_name, "| near tie with runner-up:", near_tie)
w("## 4. Resampling and model comparison (stratified 5-fold CV on the training set, shuffle, seed 42, same folds for all)", "",
  "Approach (c) is an `imblearn.pipeline.Pipeline` with the structure `features -> prep -> SMOTE -> logistic regression`, so SMOTE is fitted and applied only on the training part of each fold; "
  "the validation fold and the test set are never oversampled. (SMOTE interpolates between one-hot columns, so synthetic rows have fractional dummies - a known limitation.) "
  f"For XGBoost `scale_pos_weight` = negatives/positives of the training labels = {neg_pos:.2f}.", "",
  md_table(cv_df), "",
  f"Best by mean cross-validated PR-AUC: **{best_name}** ({order.loc[0, 'PR-AUC mean']:.4f}); runner-up {order.loc[1, 'approach']} ({order.loc[1, 'PR-AUC mean']:.4f}); "
  f"difference {gap:.4f} versus a fold standard deviation of {order.loc[0, 'PR-AUC fold std']:.4f}. "
  + ("**This is a near-tie** (the difference is smaller than one fold standard deviation), so the choice is not strongly supported by the data; the stated criterion still decides." if near_tie
     else "The difference exceeds one fold standard deviation, so the choice is reasonably clear."), "")

# ------------------------------------------------------------------ Task 13: decision tree and pruning
tree_u = pipe(DecisionTreeClassifier(criterion="gini", random_state=SEED), False).fit(X_tr, y_tr)
gs = GridSearchCV(pipe(DecisionTreeClassifier(criterion="gini", random_state=SEED), False),
                  {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [20, 50, 100]}, cv=skf, scoring="average_precision").fit(X_tr, y_tr)
tree_p = gs.best_estimator_
def tr_te_pr(m):
    return average_precision_score(y_tr, m.predict_proba(X_tr)[:, 1]), average_precision_score(y_te, m.predict_proba(X_te)[:, 1])
u_tr, u_te = tr_te_pr(tree_u)
p_tr, p_te = tr_te_pr(tree_p)
p1 = y_tr.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = float(tree_u.named_steps["model"].tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9
print(f"Root Gini by hand {gini_hand:.6f} == library {gini_lib:.6f} (asserted within 1e-9)")
fnames = list(tree_p.named_steps["prep"].get_feature_names_out())
rules = export_text(tree_p.named_steps["model"], feature_names=fnames, max_depth=4)
w("## 5. Interpretable tree and pruning", "",
  md_table(pd.DataFrame({"tree": ["unpruned (no depth limit)", f"pruned ({json.dumps({k.replace('model__', ''): v for k, v in gs.best_params_.items()})}, chosen by CV PR-AUC)"],
                         "train PR-AUC": [u_tr, p_tr], "test PR-AUC": [u_te, p_te], "train-test gap": [u_tr - u_te, p_tr - p_te]})), "",
  f"Pruning shrinks the train-test gap from {u_tr - u_te:.3f} to {p_tr - p_te:.3f}: the unpruned tree memorises the training labels, the pruned tree generalises more honestly.", "",
  f"Root-node Gini impurity by hand, 1 - sum(p_k^2) = 1 - ({p1:.6f}^2 + {1 - p1:.6f}^2) = **{gini_hand:.9f}**; library value {gini_lib:.9f}; asserted equal within 1e-9.", "",
  "Pruned tree rules (depth at most 4):", "", "```", rules.rstrip(), "```", "")

# ------------------------------------------------------------------ Task 14: threshold tuning by cost
best_mk = approaches[best_name]
oof = cross_val_predict(best_mk(), X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
ths = np.round(np.arange(0.05, 0.9501, 0.01), 2)
costs = np.array([cost_per_1000(y_tr, (oof >= t).astype(int)) for t in ths])
t_star = float(ths[int(np.argmin(costs))])
sweep = pd.DataFrame({"threshold": ths, "cost INR/1000 orders": costs})
final = best_mk().fit(X_tr, y_tr)
p_te_final = final.predict_proba(X_te)[:, 1]
rows = []
for lbl, t in [(f"chosen threshold {t_star:.2f}", t_star), ("default 0.50", 0.5)]:
    pr = (p_te_final >= t).astype(int)
    m = cm_metrics(y_te, pr)
    rows.append({"operating point": lbl, "cost INR/1000": cost_per_1000(y_te, pr), "recall": m["recall"], "precision": m["precision"],
                 "TN": m["tn"], "FP": m["fp"], "FN": m["fn"], "TP": m["tp"]})
rows.append({"operating point": "never flag (reference)", "cost INR/1000": cost_per_1000(y_te, np.zeros_like(y_te)), "recall": 0.0, "precision": 0.0,
             "TN": int((y_te == 0).sum()), "FP": 0, "FN": int(y_te.sum()), "TP": 0})
rows.append({"operating point": "flag everything (reference)", "cost INR/1000": cost_per_1000(y_te, np.ones_like(y_te)), "recall": 1.0, "precision": float(y_te.mean()),
             "TN": 0, "FP": int((y_te == 0).sum()), "FN": 0, "TP": int(y_te.sum())})
thr_df = pd.DataFrame(rows)
test_cost_star = float(thr_df.loc[0, "cost INR/1000"])
json.dump({"threshold": t_star, "model": best_name, "fn_cost_inr": FN_COST, "fp_cost_inr": FP_COST,
           "oof_cost_per_1000_at_threshold": float(costs.min()), "selected_on": "training out-of-fold predicted probabilities",
           "pipeline": "models/cancel_pipeline.joblib"}, open("models/cancel_threshold.json", "w"), indent=1)
print(f"Chosen threshold {t_star:.2f} (OOF cost {costs.min():.0f} INR/1000); test cost {test_cost_star:.0f} vs {thr_df.loc[1, 'cost INR/1000']:.0f} at 0.5")
sel = sweep[sweep.threshold.isin([0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 0.95, t_star])].drop_duplicates()
w("## 6. Threshold tuning by business cost", "",
  f"Expected cost = (120 x false negatives + 15 x false positives) / orders x 1000, in INR per 1,000 orders. Thresholds 0.05 to 0.95 in steps of 0.01 were swept on the **training out-of-fold** probabilities of the chosen approach ({best_name}); the test set played no part in the choice.", "",
  "Selected rows of the sweep (the full sweep is in the script):", "", md_table(sel, "{:.2f}"), "",
  f"Lowest out-of-fold cost: threshold **{t_star:.2f}** ({costs.min():.0f} INR per 1,000 orders). Saved to `models/cancel_threshold.json`.", "",
  "Test-set results at the fixed threshold, at 0.5, and for two trivial policies:", "", md_table(thr_df, "{:.3f}"), "")

# ------------------------------------------------------------------ Task 15: SHAP
if best_name.startswith("(e)"):
    xp = final
else:
    xp = approaches["(e) XGBoost, scale_pos_weight"]().fit(X_tr, y_tr)
xmodel = xp.named_steps["model"]
Xt_te = xp[:-1].transform(X_te)
Fte = build_features(X_te, freq)
expl = shap.TreeExplainer(xmodel)
sv = np.asarray(expl.shap_values(Xt_te))
base = float(np.ravel(expl.expected_value)[0])
margin = xmodel.predict(Xt_te, output_margin=True)
xnames = list(xp.named_steps["prep"].get_feature_names_out())
gl = pd.Series(np.abs(sv).mean(axis=0), index=xnames).sort_values(ascending=False).head(5)
p_x = xmodel.predict_proba(Xt_te)[:, 1]
picks = {"highest predicted risk": int(np.argmax(p_x)), "near the median": int(np.argsort(np.abs(p_x - np.median(p_x)))[0]), "lowest predicted risk": int(np.argmin(p_x))}
def describe(n, i):
    if n.startswith("num__"):
        f = n[5:]; return f"{f} = {Fte.iloc[i][f]:.2f}"
    c = next(c for c in CATEGORICAL if n[5:].startswith(c + "_"))
    return f"{c} = {n[5 + len(c) + 1:]}"
w("## 7. Explanation with SHAP (XGBoost, TreeExplainer; contributions are in log-odds)", "",
  "Global importance - five features with the highest mean absolute SHAP value (test set):", "",
  md_table(pd.DataFrame({"feature": gl.index, "mean |SHAP|": gl.values})), "")
for lbl, i in picks.items():
    tot = base + sv[i].sum()
    assert abs(tot - margin[i]) < 1e-4, (lbl, tot, margin[i])
    top = np.argsort(-np.abs(sv[i]))[:3]
    drivers = [f"`{describe(xnames[j], i)}` ({sv[i, j]:+.3f})" for j in top]
    ups = [describe(xnames[j], i) for j in top if sv[i, j] > 0]
    dns = [describe(xnames[j], i) for j in top if sv[i, j] < 0]
    sent = (f"Order {int(test.order_id.iloc[i])} has a predicted cancellation risk of {p_x[i]:.1%}; "
            + (f"it is pushed up mainly by {', '.join(ups)}" if ups else "nothing in its top drivers pushes it up")
            + (f" and held down by {', '.join(dns)}." if dns else "."))
    w(f"**{lbl}** (order {int(test.order_id.iloc[i])}): base value {base:.3f}, sum of SHAP values {sv[i].sum():+.3f}, raw margin {margin[i]:.3f}. "
      f"Top three contributions: {'; '.join(drivers)}.", "", f"> {sent}", "")
    print(f"SHAP additivity OK for {lbl}: base+sum = {tot:.5f}, margin = {margin[i]:.5f}")
w("Additivity: for each of the three orders `base value + sum(SHAP values)` equals the model's raw margin (`predict(X, output_margin=True)`) within 1e-4 (asserted).", "")

# ------------------------------------------------------------------ Task 16: save artefacts
joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
prep_only = Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
                      ("prep", make_preprocessor(False))]).fit(X_tr)
joblib.dump(prep_only, "models/cancel_preprocessor.joblib", compress=3)
size = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
assert size < 25 and os.path.exists("models/cancel_threshold.json")
chk = joblib.load("models/cancel_pipeline.joblib").predict_proba(X_te.head(5))[:, 1]
assert np.allclose(chk, p_te_final[:5])
print(f"Saved models/cancel_pipeline.joblib ({size:.2f} MB, SHA-256 {file_sha256('models/cancel_pipeline.joblib')}) and models/cancel_threshold.json")
w("## 8. Saved artefacts", "",
  f"`models/cancel_pipeline.joblib` ({size:.2f} MB; SHA-256 `{file_sha256('models/cancel_pipeline.joblib')}`): the chosen approach, with `build_features` as its first step; "
  f"`models/cancel_threshold.json`: threshold {t_star:.2f}; `models/cancel_preprocessor.joblib`: the fitted `build_features` + column transformer used by the Stage 3 network. "
  "Never load a model file from an untrusted source (pickle files can execute code).", "",
  "## 9. My own analysis", "",
  "_Add 4-6 sentences in your own words: what the leakage demonstration taught you, whether resampling helped, what the cost-optimal threshold means for operations._", "")
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print("Wrote reports/partB_cancel_risk.md")
