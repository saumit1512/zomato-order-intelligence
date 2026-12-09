"""Part E - responsible AI: fairness, privacy, model cards, decision records and the human-oversight policy.
Run from the repository root:  PYTHONPATH=. python scripts/partE_responsible_ai.py
Writes docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md and a report fragment.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, confusion_matrix, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.features import md_table, rmse
from src.reporting import write_fragment_e

FN_COST, FP_COST = 120.0, 15.0
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
thr_info = json.load(open("models/cancel_threshold.json"))
thr = float(thr_info["threshold"])
X_te = test.drop(columns=["cancelled", "delivery_time_min"])
y_eta, y_c = test["delivery_time_min"].to_numpy(), test["cancelled"].to_numpy()
pred_eta = eta.predict(X_te)
p = cancel.predict_proba(X_te)[:, 1]
flag = (p >= thr).astype(int)
eta_name, cancel_name = type(eta.steps[-1][1]).__name__, type(cancel.steps[-1][1]).__name__

def cost1000(y, f):
    tn, fp, fn, tp = confusion_matrix(y, f, labels=[0, 1]).ravel()
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000

# ====================================================================== (i) fairness by city
rows = []
for c in sorted(test.city.unique()):
    m = (test.city == c).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_c[m], flag[m], labels=[0, 1]).ravel()
    rows.append({"city": c, "orders": int(m.sum()), "positives": int(tp + fn), "selection rate": (tp + fp) / m.sum(),
                 "true-positive rate": tp / (tp + fn) if tp + fn else np.nan, "false-positive rate": fp / (fp + tn) if fp + tn else np.nan,
                 "precision": tp / (tp + fp) if tp + fp else np.nan})
fair = pd.DataFrame(rows)
sr, tpr = fair["selection rate"], fair["true-positive rate"]
dpd, eod = float(sr.max() - sr.min()), float(tpr.max() - tpr.min())
ratio = float(sr.min() / sr.max())
fair_txt = (f"Demographic parity difference (max - min selection rate) = **{dpd:.4f}**; equal-opportunity difference (max - min true-positive rate) = **{eod:.4f}**; "
            f"selection ratio (lowest / highest selection rate) = **{ratio:.3f}**" + (" - **below 0.80, flagged**." if ratio < 0.8 else " - not below 0.80, so not flagged."))
interp = (f"Interpretation: cities have between {int(fair.positives.min())} and {int(fair.positives.max())} cancelled orders in the test set, so each true-positive rate rests on very few events "
          f"(one more or fewer caught order moves a city's rate by about {100 / max(1, int(fair.positives.min())):.0f} points); the differences above are therefore weak evidence of unfairness and equally weak evidence of fairness. "
          "Cities legitimately differ in distance, weather and payment mix, so unequal selection rates are not automatically unfair, but unequal true-positive rates would mean customers in some cities get fewer proactive confirmations for the same risk. "
          "Mitigation to consider: city-specific thresholds chosen on training out-of-fold predictions to equalise the true-positive rate. Trade-off: equal recall across cities is bought with more false positives (INR 15 each) in the cities that need a lower threshold, "
          "a higher total cost, and treating similar orders differently by location, which has its own fairness cost; with this few positives per city the thresholds would also be noisy.")

# ====================================================================== (ii) privacy
PRIV = {
 "restaurants.csv": {"restaurant_id": ("direct identifier (of a business)", "key for joins; identifies a restaurant, not a customer"), "cuisine": ("non-identifying", "category"),
                     "rating": ("non-identifying", "aggregate quality score"), "avg_prep_min": ("non-identifying", "operational statistic"), "price_tier": ("non-identifying", "category")},
 "customers.csv": {"customer_id": ("direct identifier", "account key that points to one person (pseudonymous, but linkable)"), "city": ("quasi-identifier", "location; identifying in combination"),
                   "monthly_orders": ("quasi-identifier", "behavioural profile can single out a person in a small group"), "avg_order_value_inr": ("quasi-identifier", "behavioural profile"),
                   "promo_share": ("quasi-identifier", "behavioural profile"), "late_night_share": ("quasi-identifier", "behavioural profile (reveals routines)")},
 "orders.csv": {"order_id": ("direct identifier", "unique record key linking to one customer through customer_id"), "customer_id": ("direct identifier", "account key"),
                "restaurant_id": ("direct identifier (of a business)", "join key"), "order_ts": ("quasi-identifier", "exact time plus city and value can single out an order"),
                "city": ("quasi-identifier", "location"), "items": ("quasi-identifier", "basket size, identifying together with value and time"), "order_value_inr": ("quasi-identifier", "unusual values are re-identifiable"),
                "distance_km": ("quasi-identifier", "distance plus city and time narrows the delivery address"), "prep_time_min": ("non-identifying", "kitchen statistic"), "rider_load": ("non-identifying", "operational statistic"),
                "weather": ("non-identifying", "public condition"), "payment_mode": ("non-identifying", "category only; no card or account data is stored"), "promo_used": ("non-identifying", "flag"),
                "delivery_time_min": ("non-identifying", "outcome measure"), "cancelled": ("non-identifying", "outcome flag (sensitive only once linked to an identifier)"), "refund_issued": ("non-identifying", "outcome flag")},
 "anomaly_truth.csv": {"order_id": ("direct identifier", "record key of the injected anomalies")},
 "interactions.csv": {"user_id": ("direct identifier", "pseudonymous panel id; rating histories can re-identify a user"), "restaurant_id": ("direct identifier (of a business)", "join key"),
                      "rating": ("quasi-identifier", "a set of ratings is a fingerprint of a person's taste")},
 "tickets.csv": {"ticket_id": ("direct identifier", "record key"), "text": ("quasi-identifier (may contain direct identifiers)", "free text can hold names, phone numbers or addresses; treat as personal data"),
                 "category": ("non-identifying", "label")},
 "help_center.json": {"doc_id": ("non-identifying", "public policy identifier"), "text": ("non-identifying", "public policy text")},
 "golden_set.json": {"question": ("non-identifying", "synthetic evaluation question"), "expected_doc_id": ("non-identifying", "policy identifier")},
}
prow = []
for f, cols in PRIV.items():
    actual = list(pd.read_csv(f"data/{f}").columns) if f.endswith(".csv") else list(config_keys) if False else None
    if f.endswith(".csv"):
        assert set(actual) == set(cols), (f, set(actual) ^ set(cols))
    else:
        keys = set(json.load(open(f"data/{f}"))[0].keys())
        assert keys == set(cols), (f, keys ^ set(cols))
    for c, (cl, why) in cols.items():
        prow.append({"file": f, "column / key": c, "class": cl, "reason": why})
priv = pd.DataFrame(prow)
decision_logs = ("**Decision: the prediction logs store no identifiers at all** (no customer_id, order_id, address, free text or request body); each line holds only timestamp, model version, endpoint, prediction, confidence and latency. "
                 "These fields are all that monitoring and drift analysis need, and data that is never stored cannot leak, be subpoenaed or be re-identified. "
                 "If a future debugging need requires a join key, store a salted keyed hash (pseudonymised) with a short retention period and the key kept outside the log store, never the raw id. "
                 "Pseudonymisation replaces identifiers with a token while a separate key or table can still reverse or link it, so the data stays personal data; anonymisation removes identifying information irreversibly so that no one can be singled out, even with extra information.")

# ====================================================================== model-card numbers
def band(d):
    return pd.cut(d, [-np.inf, 3, 6, np.inf], labels=["short (<= 3 km)", "medium (3-6 km)", "long (> 6 km)"]).astype(object).where(d.notna(), "distance missing")
seg_eta = []
for nm, key in [("city", test.city), ("distance band", band(test.distance_km))]:
    for v in sorted(key.unique()):
        m = (key == v).to_numpy()
        seg_eta.append({"segment": f"{nm}: {v}", "orders": int(m.sum()), "RMSE (min)": rmse(y_eta[m], pred_eta[m]), "MAE (min)": float(mean_absolute_error(y_eta[m], pred_eta[m]))})
seg_eta = pd.DataFrame(seg_eta)
eta_rmse, eta_mae, eta_r2 = rmse(y_eta, pred_eta), float(mean_absolute_error(y_eta, pred_eta)), float(r2_score(y_eta, pred_eta))
base_rmse = rmse(y_eta, np.full(len(test), train.delivery_time_min.mean()))
worst_eta = seg_eta.loc[seg_eta["RMSE (min)"].idxmax()]
pr_auc, roc = float(average_precision_score(y_c, p)), float(roc_auc_score(y_c, p))
tn, fp, fn, tp = confusion_matrix(y_c, flag, labels=[0, 1]).ravel()
cost_thr = cost1000(y_c, flag)
never = cost1000(y_c, np.zeros_like(y_c)); allf = cost1000(y_c, np.ones_like(y_c))
seg_c = fair.rename(columns={"selection rate": "selection rate", "true-positive rate": "recall"})[["city", "orders", "positives", "selection rate", "recall", "precision"]]

CARD_ETA = f"""# Model card - delivery-time (ETA) model

## Intended use
Estimate, at the moment an order is confirmed, the minutes until delivery, to show to the customer and to plan rider capacity. Not for rider pay, penalties or performance ranking, and not for orders outside the five cities, the four-month period or the feature ranges seen in training.

## Model
`{eta_name}` inside a scikit-learn pipeline whose first step is `build_features` (restaurant join, hour/peak/cyclical hour, restaurant frequency, distance x rain interaction, distance bands) followed by median imputation, scaling and one-hot encoding fitted on training data only. File `models/eta_pipeline.joblib`.

## Training data
Synthetic order data from `data/generate_data.py` (seed 2026): 9,568 training orders (Part A split, 80 %, seed 42) from January to April 2026 in Bengaluru, Mumbai, Delhi, Hyderabad and Pune, after cleaning duplicates, text/date inconsistencies and impossible values. Missing distance, preparation time, rider load and weather are imputed with training statistics. No real customer data.

## Metrics (test set, 2,392 orders, evaluated once)
Overall: RMSE **{eta_rmse:.3f} min** (baseline predicting the training mean: {base_rmse:.3f} min, a {100 * (1 - eta_rmse / base_rmse):.1f} % reduction), MAE {eta_mae:.3f} min, R-squared {eta_r2:.4f}.

{md_table(seg_eta, "{:.3f}")}

## Limitations
- Least reliable segment: **{worst_eta['segment']}** (RMSE {worst_eta['RMSE (min)']:.2f} min). Orders without a distance are imputed with the training median, so the model cannot know the main driver of delivery time for them; show a wide range or ask for the address.
- `prep_time_min` and `rider_load` are used as inputs and are assumed known when the estimate is shown; if they are not, accuracy drops (see the sensitivity table in `reports/partB_eta_model.md`).
- Errors widen with distance and the model cannot see real-time events (traffic, accidents, kitchen delays after confirmation). Trained on synthetic data: real-world performance is unknown until validated on live orders.

## Ethical considerations
Systematically optimistic estimates mislead customers and systematically pessimistic ones lose orders; the estimate should be shown as a range for long distances. Errors by city should be monitored so that no area is consistently under-served with worse estimates. The model uses no personal attributes; logs hold no identifiers.
"""
CARD_C = f"""# Model card - cancellation-risk model

## Intended use
Score each order at order time so operations can proactively confirm risky orders (INR 15 per confirmation call) and avoid wasted rider dispatches (INR 120 per missed cancellation). The score is a prioritisation aid for staff, not a decision about a customer: no customer is refused service, charged or penalised because of it.

## Model
`{cancel_name}` (best approach by cross-validated precision-recall AUC in Part B, Stage 2) in a pipeline starting with `build_features`; decision threshold **{thr:.2f}**, chosen by minimising expected cost on training out-of-fold predictions (`models/cancel_threshold.json`). Leaky columns `refund_issued` and `delivery_time_min` are excluded.

## Training data
Same synthetic training set as the ETA model (9,568 orders; cancellation rate {train.cancelled.mean():.4f}, a rare positive class). Class imbalance handled by the approach chosen in Stage 2 (class weights / `scale_pos_weight`), evaluated with stratified 5-fold cross-validation.

## Metrics (test set, evaluated once)
Precision-recall AUC **{pr_auc:.3f}** (no-skill {y_c.mean():.4f}), ROC-AUC {roc:.3f}. At threshold {thr:.2f}: recall {tp / (tp + fn):.3f}, precision {tp / (tp + fp):.3f}, TP {tp}, FP {fp}, FN {fn}, TN {tn}. Expected cost **INR {cost_thr:.0f} per 1,000 orders** versus INR {never:.0f} if nothing is flagged and INR {allf:.0f} if everything is flagged.

By city (fairness view):

{md_table(seg_c, "{:.3f}")}

## Limitations
- Weak signal: precision at the chosen threshold is low, so most flagged orders would have been completed; the policy therefore uses cheap actions. Probabilities are not calibrated (the cost-weighted training shifts them upwards), so the score ranks orders but should not be read as a literal percentage.
- Very few cancelled orders per city and segment, so subgroup metrics are noisy. Synthetic data: the relationships (distance, rider load, heavy rain, cash on delivery) are generated, not observed.
- Needs `rider_load` and `prep_time_min` at scoring time and drifts if distance or weather mix changes (see drift monitoring).

## Ethical considerations
Fairness across cities is checked (demographic parity, equal opportunity, selection ratio; see `reports/partE_serving_and_responsible_ai.md`) and the result is interpreted with the small counts in mind. Payment mode (cash on delivery) is a model input and could proxy for income; actions are limited to confirmation messages or calls, never to blocking cash-on-delivery customers. A human can always override, and prediction logs contain no identifiers.
"""
open("docs/model_card_eta.md", "w", encoding="utf-8").write(CARD_ETA)
open("docs/model_card_cancel_risk.md", "w", encoding="utf-8").write(CARD_C)

# ====================================================================== (iv) human oversight bands from the cost sweep
y_tr = train["cancelled"].to_numpy()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(clone(cancel), train.drop(columns=["cancelled", "delivery_time_min"]), y_tr, cv=skf, method="predict_proba")[:, 1]
ths = np.round(np.arange(0.05, 0.9501, 0.01), 2)
costs = np.array([cost1000(y_tr, (oof >= t).astype(int)) for t in ths])
never_tr = cost1000(y_tr, np.zeros_like(y_tr))
below = ths[costs <= never_tr]
t_low = float(min(below.min() if len(below) else thr, thr))
t_high = thr
bands = [("low risk", f"p < {t_low:.2f}", (p < t_low), "no action", "no action"),
         ("medium risk", f"{t_low:.2f} <= p < {t_high:.2f}", (p >= t_low) & (p < t_high), "automated proactive confirmation message", "message"),
         ("high risk", f"p >= {t_high:.2f}", (p >= t_high), "human support call to confirm the order", "call")]
orow = []
for name, rng_txt, m, action, _ in bands:
    n = int(m.sum()); canc = int(y_c[m].sum())
    per = 1000 / len(test)
    orow.append({"band": name, "probability range": rng_txt, "action": action, "orders per 1,000": n * per, "cancellations per 1,000 in band": canc * per,
                 "cost if no action (INR/1,000)": FN_COST * canc * per, "cost with action at INR 15 (INR/1,000)": (FP_COST * (n - canc) * per) if action != "no action" else FN_COST * canc * per,
                 "break-even cost per action (INR)": (FN_COST * canc / (n - canc)) if (n - canc) > 0 else float("nan")})
over = pd.DataFrame(orow)
tot_policy, tot_none = float(over["cost with action at INR 15 (INR/1,000)"].sum()), float(over["cost if no action (INR/1,000)"].sum())
med = over.iloc[1]
med_pays = med["cost with action at INR 15 (INR/1,000)"] <= med["cost if no action (INR/1,000)"]
over_txt = (f"Thresholds come from the Part B cost sweep recomputed on training out-of-fold predictions: the high-risk limit is the cost-minimising threshold {t_high:.2f}; "
            f"the medium-risk limit {t_low:.2f} is the lowest threshold at which flagging everything above it costs no more than never flagging (INR {never_tr:.0f} per 1,000 orders in training). "
            f"Volumes and cancellations per band are measured on the test set per 1,000 orders; costs use the stated INR 120 per missed cancellation and INR 15 per unnecessary confirmation (a caught cancellation costs nothing). "
            f"**Cost implication:** in the high band an INR 15 action is clearly worth it (INR {over.iloc[2]['cost with action at INR 15 (INR/1,000)']:.0f} against INR {over.iloc[2]['cost if no action (INR/1,000)']:.0f} without action per 1,000 orders). "
            + (f"In the medium band an INR 15 action also pays. "
               if med_pays else
               f"In the medium band an INR 15 action does **not** pay (INR {med['cost with action at INR 15 (INR/1,000)']:.0f} against INR {med['cost if no action (INR/1,000)']:.0f}); it pays only if one action costs at most about INR {med['break-even cost per action (INR)']:.1f}, "
               "which is plausible for an automated message but is an assumption the brief does not give, so the medium band is justified only by a message that is much cheaper than a call; at INR 15 the policy should collapse to two bands (no action below the high limit, call above). ")
            + f"Total with the three-band policy at INR 15 per action: INR {tot_policy:.0f} per 1,000 orders versus INR {tot_none:.0f} with no action at all.")
print(over.round(2).to_string(index=False))

# ====================================================================== decisions and risk register
DEC = f"""# Decision records and risk register

## DR-1: keep `prep_time_min` and `rider_load` as model inputs
- **Context:** both columns are in the raw orders; they are known only after the restaurant quotes a preparation time and a rider is assigned, which could be after the customer first sees an estimate.
- **Decision:** keep them and define the estimate and the cancellation score as computed when the restaurant has accepted the order and a rider is assigned (documented in the leakage register and in the API contract: both are required request fields).
- **Consequence:** more accurate ETA (see the sensitivity table in `reports/partB_eta_model.md`) but the service cannot score earlier in the order journey; if the product needs an earlier estimate the models must be retrained without these columns.

## DR-2: choose the cancellation threshold by business cost, not 0.5
- **Context:** only about 6.5 % of orders are cancelled and a missed cancellation costs INR 120 versus INR 15 for a needless confirmation.
- **Decision:** sweep thresholds 0.05-0.95 on training out-of-fold predictions and use {thr:.2f}; saved in `models/cancel_threshold.json` and applied unchanged by the API.
- **Consequence:** test cost INR {cost_thr:.0f} per 1,000 orders versus INR {never:.0f} with no flagging; precision stays low, so actions must stay cheap, and the threshold must be re-derived whenever the costs or the model change.

## DR-3: serve the tree-based model; keep the neural network as a challenger
- **Context:** Stage 3 compared a PyTorch network with the Stage 2 model on the same test orders at their cost-chosen thresholds.
- **Decision:** the API serves the Stage 2 pipeline (`{cancel_name}`); the network (`models/cancel_mlp.pt`) is not served unless it is clearly better on cost and PR-AUC.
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
"""
open("docs/decisions.md", "w", encoding="utf-8").write(DEC)

# ====================================================================== fragment
lines = ["## Responsible AI", "",
         "### (i) Fairness by city (cancel-risk model, test set, threshold %.2f)" % thr, "", md_table(fair, "{:.4f}"), "", fair_txt, "", interp, "",
         "### (ii) Privacy", "", "Classification of every column of every generated data file (the six CSV files by column, the two JSON files by key):", "", md_table(priv), "", decision_logs, "",
         "### (iii) Documentation", "",
         "`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by segment, limitations, ethical considerations) and `docs/decisions.md` (five decision records and a risk register) are generated by `scripts/partE_responsible_ai.py` from the saved models and the test set.", "",
         "### (iv) Human oversight policy", "", md_table(over, "{:.1f}"), "", over_txt, ""]
write_fragment_e("02_responsible_ai", "\n".join(lines))
print("Wrote docs and fragment 02_responsible_ai")
