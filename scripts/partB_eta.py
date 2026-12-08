"""Part B Stage 1 - delivery-time (ETA) regression.
Run from the repository root:  PYTHONPATH=. python scripts/partB_eta.py
Writes reports/partB_eta_model.md, experiments/experiment_log.csv, models/eta_pipeline.joblib.
The test set is touched only for reporting figures and for the single FINAL row.
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (NUMERIC, CATEGORICAL, compute_freq_counts, eta_validation_split, file_sha256,
                          make_pipeline, md_table, rmse, SEED)

warnings.filterwarnings("ignore")
np.random.seed(SEED)
os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)
TARGET = "delivery_time_min"

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
freq = compute_freq_counts(train)                       # target-free counts, computed once on training data
data_version = file_sha256("data/train.csv")
X_tr, y_tr = train.drop(columns=[TARGET]), train[TARGET]
X_te, y_te = test.drop(columns=[TARGET]), test[TARGET]
fit_part, val_part = eta_validation_split(train)        # THE ETA validation split (80/20, seed 42)
Xf, yf = fit_part.drop(columns=[TARGET]), fit_part[TARGET]
Xv, yv = val_part.drop(columns=[TARGET]), val_part[TARGET]
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
R = []          # report lines
def w(*l): R.extend(l)

def pipe(model, drop_first):
    return make_pipeline(model, freq, drop_first)

# ------------------------------------------------------------------ Task 1: framing
base_pred = np.full(len(y_te), y_tr.mean())
base_rmse = rmse(y_te, base_pred)
target_rmse = 0.70 * base_rmse
print(f"Baseline (train mean {y_tr.mean():.2f} min) test RMSE = {base_rmse:.3f}; 30% target RMSE <= {target_rmse:.3f}")
w("# Part B, Stage 1 - Delivery-time (ETA) regression", "",
  "All numbers come from `scripts/partB_eta.py` (seed 42). The test set is used only for reporting figures and for the single FINAL model.", "",
  "## 1. Problem framing", "",
  "- Business brief: show customers a delivery time they can trust.",
  f"- ML problem: supervised **regression**, target `{TARGET}` (minutes), one prediction per order at the moment the estimate is shown.",
  "- Success metric: **RMSE in minutes** (it penalises large misses, which are what customers remember); MAE and R-squared are secondary.",
  f"- Baseline: predict the training mean ({y_tr.mean():.2f} min) for every order. Baseline **test RMSE = {base_rmse:.3f} min** (reporting figure only).",
  f"- Success criterion: the final model must cut test RMSE by at least 30 %, i.e. test RMSE <= {target_rmse:.3f} min.", "")

# ------------------------------------------------------------------ Task 2: features and leakage register
w("## 2. Feature engineering and leakage register", "",
  "`src/features.py::build_features(df, freq_counts)` is the first step of every saved pipeline "
  "(`FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`). It (a) joins `restaurants.csv`, "
  "(b) extracts hour and a peak flag (19-21), (c) adds sine/cosine of the hour, (d) frequency-encodes `restaurant_id` from a dictionary of "
  "training-order counts, (e) adds the interaction `dist_x_rain` (distance times a rain/heavy-rain indicator) and the binned feature `dist_band` "
  "(short <= 3 km, medium 3-6 km, long > 6 km, `unknown` when distance is missing). "
  "The frequency counts use no target, so computing them once on the whole training set is acceptable; they are stored inside the pipeline and never recomputed from new data. "
  "Imputation (median / most frequent), scaling and one-hot encoding (`handle_unknown=\"ignore\"`) are fitted on training data only inside the pipeline.", "",
  f"Numeric features: {', '.join(NUMERIC)}. Categorical features: {', '.join(CATEGORICAL)}.", "")
leak = pd.DataFrame([
    ["order_id", "excluded", "pure identifier, no causal information; would let tree models memorise rows"],
    ["customer_id", "excluded", "identifier; customer behaviour is handled in Part C, not here"],
    ["restaurant_id", "excluded as raw id (kept via rest_freq and restaurant attributes)", "high-cardinality id; its frequency and the restaurant attributes carry the useful part"],
    ["order_ts", "replaced by derived features", "raw text/datetime is not a numeric feature; hour, hour_sin, hour_cos, peak_hour are derived from it"],
    ["delivery_time_min", "excluded (this is the target)", "the quantity being predicted"],
    ["cancelled", "excluded", "outcome of the order; a cancelled order never completes a delivery, and it is the Stage 2 target"],
    ["refund_issued", "excluded", "recorded after the order outcome (1 for every cancelled order): leaks the outcome"],
    ["is_value_outlier", "excluded", "analysis flag created in Part A from the order value; no extra information for ETA"],
    ["prep_time_min", "KEPT", "assumption: the estimate is shown when the restaurant has accepted the order and quoted its preparation time, so the quoted prep time is known at that moment. If the estimate had to be shown before acceptance, this column must be dropped (restaurant `avg_prep_min` stays available)"],
    ["rider_load", "KEPT", "known when the order is assigned to a rider, which happens before the estimate is displayed in this platform; if rider assignment came later, it would have to be dropped"],
], columns=["column", "decision", "reason"])
w("### Leakage register", "", md_table(leak), "")

# full-rank check for the linear family (drop="first")
lin_check = pipe(LinearRegression(), True).fit(X_tr, y_tr)
Xd = lin_check[:-1].transform(X_tr)
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(Xd)), Xd]))
print(f"Linear-family design matrix: columns+intercept = {Xd.shape[1] + 1}, rank = {rank}")
assert rank == Xd.shape[1] + 1
w("### Full-rank check", "", f"With `OneHotEncoder(drop=\"first\")` the design matrix (plus intercept column) has {Xd.shape[1] + 1} columns and rank **{rank}**, so it has full column rank "
  "(keeping every dummy next to the intercept would make the dummies of one variable sum to 1 and the matrix rank-deficient).", "")

# ablation: is the estimate still good without prep_time_min and rider_load?
abl = make_pipeline(Ridge(alpha=1.0), freq, True)
abl_cols = [c for c in X_tr.columns if c not in ("prep_time_min", "rider_load")]
abl.fit(X_tr[abl_cols].assign(prep_time_min=np.nan, rider_load=np.nan), y_tr)
abl_rmse_cv = np.sqrt(-cross_validate(make_pipeline(Ridge(alpha=1.0), freq, True),
                                      X_tr.assign(prep_time_min=np.nan, rider_load=np.nan), y_tr, cv=cv,
                                      scoring="neg_mean_squared_error")["test_score"]).mean()
full_rmse_cv = np.sqrt(-cross_validate(make_pipeline(Ridge(alpha=1.0), freq, True), X_tr, y_tr, cv=cv,
                                       scoring="neg_mean_squared_error")["test_score"]).mean()
w("### Sensitivity of the availability decision (training cross-validation only)", "",
  md_table(pd.DataFrame({"feature set": ["with prep_time_min and rider_load (kept)", "without them (set to missing)"],
                         "5-fold CV RMSE (Ridge, alpha=1)": [full_rmse_cv, abl_rmse_cv]})), "",
  "This shows how much the availability assumption is worth in minutes, so the serving contract in Part E can state it plainly.", "")

# ------------------------------------------------------------------ experiment log helpers
LOG = []
def log_run(run_id, name, model_pipe, params, notes="", cv_stats=None):
    """cv_stats = (mean, std) if already known from a search; val_rmse = fit on 80% part, evaluated on the ETA validation split."""
    if cv_stats is None:
        sc = cross_validate(model_pipe, X_tr, y_tr, cv=cv, scoring="neg_mean_squared_error")
        rm = np.sqrt(-sc["test_score"]); cv_stats = (rm.mean(), rm.std())
    m = model_pipe.fit(Xf, yf)
    v = rmse(yv, m.predict(Xv))
    LOG.append({"run_id": run_id, "model": name, "data_version": data_version,
                "params_json": json.dumps(params, default=str, sort_keys=True),
                "cv_rmse_mean": cv_stats[0], "cv_rmse_std": cv_stats[1], "val_rmse": v,
                "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes})
    return v

# ------------------------------------------------------------------ Task 3: linear + kNN
ks = list(range(3, 32, 2))
knn_rows = []
for k in ks:
    sc = cross_validate(pipe(KNeighborsRegressor(n_neighbors=k), True), X_tr, y_tr, cv=cv, scoring="neg_mean_squared_error")
    rm = np.sqrt(-sc["test_score"])
    knn_rows.append({"k": k, "cv_rmse_mean": rm.mean(), "cv_rmse_std": rm.std()})
knn_df = pd.DataFrame(knn_rows)
best_k = int(knn_df.loc[knn_df.cv_rmse_mean.idxmin(), "k"])
print("kNN best k:", best_k, "CV RMSE", round(knn_df.cv_rmse_mean.min(), 3))

lin = pipe(LinearRegression(), True)
log_run("lin_ols", "LinearRegression", lin, {}, "drop=first one-hot")
log_run(f"knn_k{best_k}", "KNeighborsRegressor", pipe(KNeighborsRegressor(n_neighbors=best_k), True), {"n_neighbors": best_k}, "k chosen by 5-fold CV")
lin.fit(X_tr, y_tr)
names = lin.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lin.named_steps["model"].coef_, index=names)
scaler = lin.named_steps["prep"].named_transformers_["num"].named_steps["sc"]
num_scale = dict(zip(["num__" + c for c in NUMERIC], scaler.scale_))
enc = lin.named_steps["prep"].named_transformers_["cat"].named_steps["oh"]
baseline_cat = {f"cat__{c}_": enc.categories_[i][0] for i, c in enumerate(CATEGORICAL)}
top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
lines = []
for n, c in top3.items():
    if n in num_scale:
        lines.append(f"- `{n}`: {c:+.2f} min per one standard deviation ({num_scale[n]:.2f} units) of the feature, i.e. {c / num_scale[n]:+.3f} min per unit.")
    else:
        pref = next(p for p in baseline_cat if n.startswith(p))
        lines.append(f"- `{n}`: {c:+.2f} min **relative to the baseline category** `{baseline_cat[pref]}` of that variable (a one-hot dummy is a difference, not an absolute effect).")
w("## 3. Linear regression and k-nearest neighbours", "",
  "kNN uses scaled features; k chosen by 5-fold CV (shuffle, seed 42) on the training set:", "", md_table(knn_df), "",
  f"Best k = **{best_k}**.", "", "Three largest linear-regression coefficients (absolute value):", "", *lines, "")

# ------------------------------------------------------------------ Task 4: regularisation (exhaustive grid)
alphas = np.logspace(-3, 2, 10)
reg_rows, reg_best = [], {}
for nm, est, grid in [("Ridge", Ridge(), {"model__alpha": alphas}),
                      ("Lasso", Lasso(max_iter=20000), {"model__alpha": np.logspace(-4, 0, 10)}),
                      ("ElasticNet", ElasticNet(max_iter=20000), {"model__alpha": np.logspace(-4, 0, 10), "model__l1_ratio": [0.2, 0.5, 0.8]})]:
    gs = GridSearchCV(pipe(est, True), grid, cv=cv, scoring="neg_mean_squared_error").fit(X_tr, y_tr)
    i = gs.best_index_
    rms = np.sqrt(-np.array([gs.cv_results_[f"split{s}_test_score"][i] for s in range(5)]))
    reg_best[nm] = gs
    reg_rows.append({"model": nm, "grid size": len(gs.cv_results_["params"]), "best params": json.dumps({k.replace("model__", ""): round(float(v), 5) for k, v in gs.best_params_.items()}),
                     "cv_rmse_mean": rms.mean(), "cv_rmse_std": rms.std()})
    log_run(f"{nm.lower()}_grid", nm, pipe(est.set_params(**{k.replace("model__", ""): v for k, v in gs.best_params_.items()}), True),
            {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}, "exhaustive GridSearchCV", cv_stats=(rms.mean(), rms.std()))
reg_df = pd.DataFrame(reg_rows)
lasso_best = reg_best["Lasso"].best_estimator_
lcoef = pd.Series(lasso_best.named_steps["model"].coef_, index=lasso_best.named_steps["prep"].get_feature_names_out())
zeros = list(lcoef.index[lcoef == 0])
w("## 4. Regularisation (exhaustive grid search, 5-fold CV, logarithmic grids of 10 alphas)", "",
  md_table(reg_df), "",
  f"Lasso (chosen strength) sets **{len(zeros)}** of {len(lcoef)} coefficients exactly to zero: {', '.join('`'+z+'`' for z in zeros) if zeros else 'none'}. "
  "A zeroed dummy means that category is not different from the baseline category once the other features are known.", "",
  "Why Lasso can do this and Ridge cannot: the L1 penalty (sum of absolute coefficients) has a corner at zero, so the optimum can land exactly on zero for weak features; "
  "the L2 penalty (sum of squares) is smooth with zero slope at zero, so it only shrinks coefficients towards zero without reaching it.", "")

# ------------------------------------------------------------------ Task 5: tree ensembles
rf = pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True, n_jobs=-1, random_state=SEED), False)
rf.fit(Xf, yf)
rfm = rf.named_steps["model"]
rf_val_r2 = r2_score(yv, rf.predict(Xv))
rf_test_r2 = r2_score(y_te, rf.predict(X_te))          # reporting figure only
Xf_t, Xv_t = rf[:-1].transform(Xf), rf[:-1].transform(Xv)
fnames = rf.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rfm.feature_importances_, index=fnames).sort_values(ascending=False).head(5)
perm = permutation_importance(rfm, Xv_t, yv, n_repeats=5, random_state=SEED, n_jobs=1)
perm_s = pd.Series(perm.importances_mean, index=fnames).sort_values(ascending=False).head(5)
w("## 5. Tree ensembles", "",
  "ETA validation split (defined once in `src/features.py::eta_validation_split`): 80/20 random split of the training set, seed 42; it is used for every `val_rmse`, the random-forest comparison and the XGBoost early stopping.", "",
  "### Random forest (200 trees, min_samples_leaf=10, out-of-bag scoring)", "",
  md_table(pd.DataFrame({"measure": ["OOB R-squared (80% part)", "R-squared on the 20% ETA validation split", "R-squared on the test set (reporting figure only)"],
                         "value": [rfm.oob_score_, rf_val_r2, rf_test_r2]})), "",
  "The out-of-bag score and the validation score should be close, because the OOB estimate is an honest internal validation of each tree on rows it did not see; a large gap would signal a problem with the split or with overfitting.", "",
  "### Top-5 importances (random forest)", "",
  md_table(pd.DataFrame({"rank": range(1, 6), "impurity-based": [f"{k} ({v:.4f})" for k, v in imp.items()],
                         "permutation (validation split, drop in R-squared)": [f"{k} ({v:.4f})" for k, v in perm_s.items()]})), "",
  "They may disagree because impurity importance is computed on the training data and favours features with many split points (continuous or high-cardinality columns) "
  "and splits credit among correlated features, while permutation importance measures the loss in held-out accuracy when a feature is shuffled.", "")
print("RF OOB R2", round(rfm.oob_score_, 4), "val R2", round(rf_val_r2, 4))
log_run("rf_100_leaf10", "RandomForestRegressor", pipe(RandomForestRegressor(n_estimators=100, min_samples_leaf=10, n_jobs=-1, random_state=SEED), False),
        {"n_estimators": 100, "min_samples_leaf": 10}, "size-limited forest")

# XGBoost with early stopping on the ETA validation split (NOT inside cross-validation)
prep_x = pipe(XGBRegressor(), False)[:-1]
prep_x.fit(Xf)
xgb_es = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=30, random_state=SEED, n_jobs=1)
xgb_es.fit(prep_x.transform(Xf), yf, eval_set=[(prep_x.transform(Xv), yv)], verbose=False)
best_it = int(xgb_es.best_iteration)
xgb_es_val = rmse(yv, xgb_es.predict(prep_x.transform(Xv)))
w("### XGBoost with early stopping (evaluated on the ETA validation split)", "",
  f"Best iteration **{best_it}** of at most 1000 (learning rate 0.05, depth 4); validation RMSE {xgb_es_val:.3f} min. "
  "Early stopping is used only for this single validation-split fit, never inside cross-validation.", "")
print("XGB early stopping best iteration", best_it, "val RMSE", round(xgb_es_val, 3))

# ------------------------------------------------------------------ Task 6: randomised search (>= 20 configs)
dist = {"model__n_estimators": [100, 200, 300, 400], "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": loguniform(0.02, 0.3), "model__subsample": [0.6, 0.8, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0], "model__min_child_weight": [1, 3, 5, 10]}
rs = RandomizedSearchCV(pipe(XGBRegressor(random_state=SEED, n_jobs=1), False), dist, n_iter=20, cv=cv,
                        scoring="neg_mean_squared_error", random_state=SEED).fit(X_tr, y_tr)
cvr = rs.cv_results_
for i, p in enumerate(cvr["params"]):
    rms = np.sqrt(-np.array([cvr[f"split{s}_test_score"][i] for s in range(5)]))
    params = {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in p.items()}
    est = XGBRegressor(random_state=SEED, n_jobs=1, **params)
    log_run(f"xgb_rs_{i:02d}", "XGBRegressor", pipe(est, False), params, "RandomizedSearchCV candidate", cv_stats=(rms.mean(), rms.std()))
log_run("rf_100_leaf5", "RandomForestRegressor", pipe(RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=SEED), False),
        {"n_estimators": 100, "min_samples_leaf": 5}, "size-limited forest")
log_df = pd.DataFrame(LOG)

# choose the single final model by cross-validated RMSE only (test set not involved)
best = log_df.loc[log_df.cv_rmse_mean.idxmin()]
print("Chosen by CV RMSE:", best.run_id, best.model, round(best.cv_rmse_mean, 4))
params = json.loads(best.params_json)
ctor = {"LinearRegression": LinearRegression, "KNeighborsRegressor": KNeighborsRegressor, "Ridge": Ridge, "Lasso": Lasso,
        "ElasticNet": ElasticNet, "RandomForestRegressor": RandomForestRegressor, "XGBRegressor": XGBRegressor}[best.model]
extra = {"random_state": SEED} if best.model in ("RandomForestRegressor", "XGBRegressor") else {}
if best.model == "RandomForestRegressor":
    extra["n_jobs"] = -1
if best.model in ("Lasso", "ElasticNet"):
    extra["max_iter"] = 20000
final_drop = best.model in ("LinearRegression", "KNeighborsRegressor", "Ridge", "Lasso", "ElasticNet")
final = pipe(ctor(**params, **extra), final_drop)
final_val = float(best.val_rmse)                       # val_rmse of the chosen configuration (fit on the 80% part)
final.fit(X_tr, y_tr)                                  # refit on the whole training set
pred = final.predict(X_te)
f_rmse, f_mae, f_r2 = rmse(y_te, pred), float(mean_absolute_error(y_te, pred)), float(r2_score(y_te, pred))
log_df = pd.concat([log_df, pd.DataFrame([{"run_id": "FINAL", "model": best.model, "data_version": data_version,
                                           "params_json": best.params_json, "cv_rmse_mean": best.cv_rmse_mean,
                                           "cv_rmse_std": best.cv_rmse_std, "val_rmse": final_val,
                                           "test_rmse": f_rmse, "test_mae": f_mae, "test_r2": f_r2,
                                           "notes": f"chosen run {best.run_id} refit on full training set"}])], ignore_index=True)
cols = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]
log_df[cols].to_csv("experiments/experiment_log.csv", index=False)
assert (log_df.test_rmse.astype(str) != "").sum() == 1 and len(log_df) >= 12
assert "early_stopping_rounds" not in log_df.params_json.str.cat()
print(f"FINAL: test RMSE {f_rmse:.3f}, MAE {f_mae:.3f}, R2 {f_r2:.4f}; reduction vs baseline {100 * (1 - f_rmse / base_rmse):.1f}%")

top_log = log_df.sort_values("cv_rmse_mean").head(8)[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]]
w("## 6. Validation protocol, tuning and experiment tracking", "",
  "Protocol: all choices use 5-fold CV on the training set (KFold, shuffle, seed 42) and the ETA validation split; the test set is evaluated once, for the single chosen model. "
  "Tuning: an **exhaustive grid search** for the regularised linear family (section 4) and a **randomised search with 20 sampled configurations** for XGBoost "
  "(no `early_stopping_rounds` inside any cross-validated estimator). "
  f"`experiments/experiment_log.csv` holds {len(log_df)} rows (including FINAL); `data_version` = SHA-256 of `data/train.csv` = `{data_version}`.", "",
  "Eight best runs by cross-validated RMSE:", "", md_table(top_log), "",
  f"Chosen model (lowest CV RMSE): **{best.run_id}** ({best.model}), params `{best.params_json}`. Validation RMSE of that configuration (80% fit): {final_val:.3f} min.", "",
  "### FINAL result (test set, evaluated once)", "",
  md_table(pd.DataFrame({"metric": ["baseline RMSE", "FINAL RMSE", "FINAL MAE", "FINAL R-squared", "RMSE reduction vs baseline", "success criterion (>= 30 %)"],
                         "value": [f"{base_rmse:.3f} min", f"{f_rmse:.3f} min", f"{f_mae:.3f} min", f"{f_r2:.4f}", f"{100 * (1 - f_rmse / base_rmse):.1f} %",
                                   "MET" if f_rmse <= target_rmse else "NOT MET"]})), "")

# ------------------------------------------------------------------ Task 7: residual and segment analysis
res = y_te.to_numpy() - pred
d = X_te["distance_km"]
band = pd.cut(d, [-np.inf, 3, 6, np.inf], labels=["short (<= 3 km)", "medium (3-6 km)", "long (> 6 km)"])
rows = []
for c in sorted(test.city.unique()):
    mk = (test.city == c).to_numpy()
    rows.append({"segment": f"city: {c}", "n": int(mk.sum()), "RMSE": rmse(y_te[mk], pred[mk]), "residual std": res[mk].std(ddof=1)})
for b in band.cat.categories:
    mk = (band == b).to_numpy()
    rows.append({"segment": f"distance: {b}", "n": int(mk.sum()), "RMSE": rmse(y_te[mk], pred[mk]), "residual std": res[mk].std(ddof=1)})
mk = d.isna().to_numpy()
rows.append({"segment": "distance missing", "n": int(mk.sum()), "RMSE": rmse(y_te[mk], pred[mk]), "residual std": res[mk].std(ddof=1)})
seg = pd.DataFrame(rows)
band_std = seg[seg.segment.str.startswith("distance:")]["residual std"].to_list()
grows = band_std[0] < band_std[1] < band_std[2]
worst = seg.loc[seg.RMSE.idxmax(), "segment"]
w("## 7. Residual and segment analysis (test set)", "",
  f"Residual (actual minus predicted): mean **{res.mean():.3f}** min, standard deviation **{res.std(ddof=1):.3f}** min. "
  "Distance bands: short <= 3 km, medium 3-6 km, long > 6 km; the rows with missing distance fall in no band and are reported separately.", "",
  md_table(seg), "",
  f"Spread by distance band (residual std short/medium/long): {band_std[0]:.2f} / {band_std[1]:.2f} / {band_std[2]:.2f} min - the error spread "
  + ("**grows** with distance." if grows else "does **not** grow monotonically with distance in these bands.") + " "
  + ("For presentation this argues for showing a range for long-distance orders (for example 'about 55-65 min') rather than one exact number." if grows else
     "Even so, a range rather than a single number is the honest way to present an estimate."), "",
  f"In plain words: a typical estimate is off by about {f_mae:.1f} minutes (MAE), and large misses are rarer but reach RMSE {f_rmse:.1f} minutes. "
  f"Limitations: the model is least reliable in the segment with the highest RMSE ({worst}), and it cannot know events outside the data (traffic incidents, kitchen delays after the order is confirmed); "
  "it was trained on four months of synthetic data from five cities, so it should be monitored for drift (Part E).", "")
print(seg.to_string(index=False))

# ------------------------------------------------------------------ Task 8: artefact
path = "models/eta_pipeline.joblib"
joblib.dump(final, path, compress=3)
size_mb = os.path.getsize(path) / 1e6
assert size_mb < 25
loaded = joblib.load(path)
chk = loaded.predict(test.drop(columns=[TARGET]).head(5))
assert np.allclose(chk, pred[:5])
sha = file_sha256(path)
print(f"Saved {path}: {size_mb:.2f} MB, SHA-256 {sha}; reloaded pipeline predicts 5 test rows: {np.round(chk, 1)}")
w("## 8. Artefact", "",
  f"`models/eta_pipeline.joblib` - size **{size_mb:.2f} MB** (limit 25 MB), SHA-256 of the file produced by this run: `{sha}`. "
  "It reloads and predicts five rows of `data/test.csv` identically to the in-memory pipeline (asserted). "
  "**Security note:** a joblib/pickle file can run arbitrary code when loaded - never load a model file from an untrusted source.", "",
  "## 9. My own analysis", "",
  "_Add 4-6 sentences in your own words: which model won and why you think so, what the leakage decisions mean, and where the estimate should not be trusted._", "")
with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print("Wrote reports/partB_eta_model.md")
