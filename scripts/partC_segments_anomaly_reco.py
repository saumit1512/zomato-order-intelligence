"""Part C - customer segmentation, anomaly detection and item-based recommendation.
Run from the repository root:  PYTHONPATH=. python scripts/partC_segments_anomaly_reco.py
Writes reports/partC_customer_intelligence.md.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.features import md_table, SEED

np.random.seed(SEED)
R = []
def w(*l): R.extend(l)

# =====================================================================
# Task 1 - K-Means for K = 2..7: WCSS and Dunn index (from the definition)
# =====================================================================
cust = pd.read_csv("data/customers.csv")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(cust[FEATS])
D = squareform(pdist(Z))                                   # all pairwise Euclidean distances (1800 x 1800)

def dunn_index(D, labels):
    """min distance between points of DIFFERENT clusters / max distance between two points of the SAME cluster."""
    same = labels[:, None] == labels[None, :]
    return D[~same].min() / D[same].max()

rows, models = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    models[k] = km
    rows.append({"K": k, "WCSS (inertia)": km.inertia_, "Dunn index": dunn_index(D, km.labels_)})
kdf = pd.DataFrame(rows)
wcss = kdf["WCSS (inertia)"].to_numpy()
drops = -np.diff(wcss)                                      # drop from K to K+1
rel_drop = drops / wcss[:-1]
second = drops[:-1] - drops[1:]                            # how much the improvement slows down after each K
elbow_k = int(kdf["K"].iloc[1:-1].to_numpy()[np.argmax(second)])     # K after which the curve flattens most sharply
kdf["WCSS drop vs previous K"] = [np.nan] + list(drops)
print(kdf.round(4).to_string(index=False))
best_dunn_k = int(kdf.loc[kdf["Dunn index"].idxmax(), "K"])
K = elbow_k
dunn_at_k = float(kdf.loc[kdf.K == K, "Dunn index"].iloc[0])
prev_k_drop = float(drops[K - 3]) if K >= 3 else float("nan")
next_k_drop = float(drops[K - 2])
w("# Part C - Customer segmentation, anomaly detection and recommendation", "",
  "All numbers come from `scripts/partC_segments_anomaly_reco.py` (seed 42).", "",
  "## 1. Segmentation: choosing K", "",
  "The four behavioural columns of `customers.csv` (monthly_orders, avg_order_value_inr, promo_share, late_night_share) are standardised (mean 0, std 1), then K-Means is run with 10 initialisations and seed 42. "
  "The Dunn index is computed from its definition: the smallest distance between two points in different clusters divided by the largest distance between two points in the same cluster (higher = compact, well separated clusters).", "",
  md_table(kdf.drop(columns=["WCSS drop vs previous K"]), "{:.4f}"), "",
  f"Elbow: the WCSS falls by {prev_k_drop:.0f} when going from K={K-1} to K={K} but only by {next_k_drop:.0f} from K={K} to K={K+1}, so the curve bends at **K = {K}** (largest slowdown in improvement). "
  f"The Dunn index is highest at K = {best_dunn_k} ({kdf['Dunn index'].max():.4f}) and is {dunn_at_k:.4f} at K = {K}.", "",
  f"Choice: **K = {K}**. " + (
      f"Both columns agree: the elbow is at K={K} and the Dunn index is also highest there, so adding clusters beyond {K} buys little compactness and no extra separation."
      if best_dunn_k == K else
      f"The two columns do not point to exactly the same K: the Dunn index is a worst-case measure (one pair of nearby points decides it) and tends to be very small as soon as groups touch, "
      f"so it favours K = {best_dunn_k}, whereas the WCSS elbow is at K = {K}. I choose K = {K} because the WCSS curve flattens clearly after it and the Dunn index at K = {K} ({dunn_at_k:.4f}) is of the same order as at the other values, i.e. K = {K} does not give up separation for compactness; "
      f"the segments are also easy to interpret as three distinct behaviours (section 2)."), "")

# =====================================================================
# Task 2 - profiles and PCA
# =====================================================================
km = models[K]
cust["segment"] = km.labels_
prof = cust.groupby("segment").agg(size=("customer_id", "size"), **{f"mean {c}": (c, "mean") for c in FEATS}).reset_index()
# business names assigned by rule from the profile itself
names = {}
names[int(prof.loc[prof["mean promo_share"].idxmax(), "segment"])] = "Promo-driven regulars"
rest_seg = [s for s in prof.segment if s not in names]
names[int(prof.loc[prof.segment.isin(rest_seg)].sort_values("mean late_night_share").iloc[-1]["segment"])] = "Late-night big spenders"
for s in prof.segment:
    names.setdefault(int(s), "Occasional budget customers")
actions = {
    "Promo-driven regulars": "Keep them engaged with a loyalty/streak offer (for example a free-delivery pass after 8 orders a month) instead of ever-deeper discount codes, to protect margin.",
    "Late-night big spenders": "Guarantee late-night rider capacity and push premium restaurants and combo upsells after 10 pm, where basket value is highest.",
    "Occasional budget customers": "Run a reactivation campaign: a single first-week-of-month coupon on low-price-tier restaurants to lift order frequency.",
}
prof.insert(1, "segment name", prof.segment.map(names))
prof["recommended action"] = prof["segment name"].map(actions)
w("## 2. Segment profiles (unscaled means) and actions", "", md_table(prof, "{:.2f}"), "")

pca = PCA(n_components=4, random_state=SEED).fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
cent2 = PCA(n_components=2, random_state=SEED).fit(Z)
cent_xy = cent2.transform(km.cluster_centers_)
pc_df = pd.DataFrame({"component": [f"PC{i+1}" for i in range(4)], "explained variance ratio": evr, "cumulative": np.cumsum(evr)})
cen_df = pd.DataFrame({"segment": range(K), "segment name": [names[s] for s in range(K)], "PC1": cent_xy[:, 0], "PC2": cent_xy[:, 1]})
w("PCA on the four standardised features:", "", md_table(pc_df, "{:.4f}"), "",
  f"The ratios sum to {evr.sum():.6f} (asserted within 1e-6). Components needed to keep 95 % of the variance: **{n95}**.", "",
  "Two-dimensional PCA coordinates of each K-Means centroid:", "", md_table(cen_df, "{:.3f}"), "",
  "Limitation of PCA here: it is linear and keeps directions of largest variance, so with only four features it needs most components to retain 95 % of the variance and a 2-D picture hides a part of the structure. "
  "The components are also mixtures of all four columns, so they are harder to explain to the business than the original features.", "")
print("Segments:", dict(zip(prof.segment, prof['segment name'])), "| PCA n95 =", n95)

# =====================================================================
# Task 3 - anomaly detection (cleaned orders = train + test together)
# =====================================================================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth_all = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth = truth_all & set(orders.order_id)
num5 = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[num5] = orders[num5].fillna(orders[num5].median())
y_true = orders.order_id.isin(truth).to_numpy()

def score(flag, name):
    flag = np.asarray(flag, dtype=bool)
    tp = int((flag & y_true).sum()); fp = int((flag & ~y_true).sum()); fn = int((~flag & y_true).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"method": name, "flagged": int(flag.sum()), "true positives": tp, "precision": p, "recall": r, "F1": f}

val = orders["order_value_inr"]
z = stats.zscore(val)                                       # (x - mean) / std
q1, q3 = val.quantile([0.25, 0.75]); iqr = q3 - q1
flag_z = np.abs(z) > 3
flag_iqr = (val < q1 - 1.5 * iqr) | (val > q3 + 1.5 * iqr)
def iforest(c):
    return IsolationForest(contamination=c, random_state=SEED).fit_predict(orders[num5]) == -1
an = pd.DataFrame([score(flag_z, "z-score (|z| > 3) on order_value_inr"),
                   score(flag_iqr, "IQR rule (1.5 x IQR) on order_value_inr"),
                   score(iforest(0.01), "isolation forest, contamination 0.01 (5 features)")])
sens = pd.DataFrame([score(iforest(c), f"isolation forest, contamination {c}") for c in (0.005, 0.01, 0.02)])
print(an.round(4).to_string(index=False)); print(sens.round(4).to_string(index=False))
skew_train = float(stats.skew(pd.read_csv("data/train_imputed.csv")["order_value_inr"]))
skew_all = float(stats.skew(val))
all_methods = pd.concat([an, sens.iloc[[0, 2]]], ignore_index=True)
best = all_methods.loc[all_methods.F1.idxmax()]
zrow, irow, frow = an.iloc[0], an.iloc[1], an.iloc[2]
w("## 3. Anomaly detection (cleaned orders, train + test together, median imputation)", "",
  f"{len(orders):,} cleaned orders; `anomaly_truth.csv` lists 120 injected abnormal baskets, of which **{len(truth)}** are still present after cleaning (the others were removed with the impossible-value rows) and are the positives used here. "
  f"IQR fences on the combined data: Q1 = {q1:.0f}, Q3 = {q3:.0f}, upper fence = {q3 + 1.5 * iqr:.0f}. Isolation forest: features {', '.join(num5)}, seed 42.", "",
  md_table(an, "{:.4f}"), "",
  "## 4. Sensitivity and limits", "", "Isolation forest with different contamination values:", "", md_table(sens, "{:.4f}"), "")
# deployment paragraph (<= 120 words), written from the numbers above
zfail_skew = skew_all > 1.0
masking = zrow["recall"] < 0.8
para = (f"I would deploy the {best['method']} (F1 {best['F1']:.2f}, precision {best['precision']:.2f}, recall {best['recall']:.2f}). "
        f"A z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation and hide each other (masking). "
        f"Skew is present here: order_value_inr has skewness {skew_train:.1f} in the Part A training set. "
        + (f"Masking is also visible: the z-score recall is only {zrow['recall']:.2f} against {irow['recall']:.2f} for the IQR rule."
           if masking else
           f"Masking is weak in this data: the injected baskets are only about 1 % of orders and far larger than normal ones, so the z-score still reaches recall {zrow['recall']:.2f} (F1 {zrow['F1']:.2f}); "
           f"the rule remains fragile if anomalies were more frequent or less extreme."))
nw = len(para.split())
assert nw <= 120, nw
w(para, "", f"_({nw} words; skewness of order_value_inr: {skew_train:.2f} on the Part A training set, {skew_all:.2f} on all cleaned orders.)_", "")

# =====================================================================
# Task 5 - item-based collaborative filtering
# =====================================================================
inter = pd.read_csv("data/interactions.csv")
U, I = 3000, 80
sparsity = 1 - len(inter) / (U * I)
tr, te = train_test_split(inter, test_size=0.2, random_state=SEED)

def fit_cf(df):
    """user means, mean-centred user x item matrix, item-item cosine similarity - fitted on `df` only."""
    M = np.zeros((U, I)); mask = np.zeros((U, I), dtype=bool)
    M[df.user_id - 1, df.restaurant_id - 1] = df.rating
    mask[df.user_id - 1, df.restaurant_id - 1] = True
    cnt = mask.sum(1)
    umean = np.where(cnt > 0, M.sum(1) / np.maximum(cnt, 1), np.nan)
    C = np.where(mask, M - np.nan_to_num(umean)[:, None], 0.0)     # unrated entry counts as 0
    norm = np.linalg.norm(C, axis=0)
    S = (C.T @ C) / np.outer(np.where(norm == 0, 1, norm), np.where(norm == 0, 1, norm))
    S[norm == 0, :] = 0; S[:, norm == 0] = 0
    np.fill_diagonal(S, 0.0)
    return {"umean": umean, "C": C, "mask": mask, "S": S, "gmean": float(df.rating.mean())}

def predict(m, u, i):
    """u, i are 0-based. Neighbours: items u rated with positive similarity to i, top 10 by similarity (ties: smaller restaurant_id)."""
    if np.isnan(m["umean"][u]):
        return m["gmean"]
    rated = np.where(m["mask"][u])[0]
    sims = m["S"][i, rated]
    keep = sims > 0
    rated, sims = rated[keep], sims[keep]
    if len(rated) == 0:
        return float(m["umean"][u])
    order = np.lexsort((rated, -sims))[:10]                         # sort by -similarity, then restaurant index
    rated, sims = rated[order], sims[order]
    return float(m["umean"][u] + (sims * m["C"][u, rated]).sum() / np.abs(sims).sum())

m_tr = fit_cf(tr)
yt = te.rating.to_numpy()
p_global = np.full(len(te), m_tr["gmean"])
p_item = np.array([predict(m_tr, u - 1, i - 1) for u, i in zip(te.user_id, te.restaurant_id)])
rm_g = float(np.sqrt(np.mean((yt - p_global) ** 2)))
rm_i = float(np.sqrt(np.mean((yt - p_item) ** 2)))
print(f"Sparsity {sparsity:.4f}; test RMSE global mean {rm_g:.4f}, item-based {rm_i:.4f}")
assert rm_i < rm_g

m_all = fit_cf(inter)
top = {}
for u in (1, 2, 3):
    cand = [(round(predict(m_all, u - 1, i), 6), i + 1) for i in range(I) if not m_all["mask"][u - 1, i]]
    cand.sort(key=lambda t: (-t[0], t[1]))
    top[u] = cand[:5]
    print(f"user {u} ({int(m_all['mask'][u-1].sum())} ratings, mean {m_all['umean'][u-1]:.3f}):", [(r, p) for p, r in top[u]])
rec_rows = [{"user": u, "rank": k + 1, "restaurant_id": r, "predicted rating": p, "user's mean rating": m_all["umean"][u - 1],
             "user's ratings": int(m_all["mask"][u - 1].sum())} for u in top for k, (p, r) in enumerate(top[u])]
u3 = [(round(predict(m_all, 2, i), 6), i + 1) for i in range(I) if not m_all["mask"][2, i]]
top_val = max(p for p, _ in u3)
tied = sum(1 for p, _ in u3 if p == top_val)
U3_NOTE = (f"User 3 has only {int(m_all['mask'][2].sum())} ratings (mean {m_all['umean'][2]:.3f}), so the predictions take very few distinct values: "
           f"{tied} candidate restaurants are tied at the top value {top_val:.1f} (the user's single 4-star restaurant is the only positive-similarity neighbour, so the prediction is the mean plus that centred rating), "
           "and the smaller-restaurant_id tie-break rule alone decides the list.")
w("## 5. Item-based collaborative filtering", "",
  f"`interactions.csv`: {len(inter):,} ratings from {inter.user_id.nunique():,} of the {U:,} panel users on {I} restaurants. Sparsity of the {U} x {I} user-restaurant matrix = 1 - {len(inter):,}/({U} x {I}) = **{sparsity:.4f}** (about {sparsity * 100:.1f} % empty).", "",
  f"Protocol: 20 % of the ratings held out at random (seed 42): {len(tr):,} training and {len(te):,} test ratings. User means, mean-centred ratings and the item-item cosine similarities (unrated = 0) are fitted on the training ratings only. "
  "Neighbour rule: for user u and restaurant i take the restaurants u rated in training with positive similarity to i, keep at most the 10 with the highest similarity (ties: smaller restaurant_id), "
  "and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). No positive-similarity neighbour: u's mean. No training rating for u: the global training mean.", "",
  md_table(pd.DataFrame({"predictor": ["(i) global mean", "(ii) item-based CF"], "test RMSE": [rm_g, rm_i]}), "{:.4f}"), "",
  f"The item-based predictor is **lower** ({rm_i:.4f} vs {rm_g:.4f}). With {sparsity * 100:.1f} % of the matrix empty, a typical user has only about {len(inter) / U:.1f} ratings, so a constant cannot reflect individual taste, "
  "but even a few ratings of similar restaurants carry useful signal; the same sparsity also limits the gain, because many predictions rest on only a handful of neighbours.", "",
  "Top-5 recommendations after refitting on all ratings in `interactions.csv` (restaurants the user has already rated anywhere are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):", "",
  md_table(pd.DataFrame(rec_rows), "{:.4f}"), "",
  U3_NOTE, "",
  "## 6. My own analysis", "", "_Add 4-6 sentences in your own words: which K and why, what the segments mean for marketing, which anomaly method you trust and why, and what limits the recommender._", "")
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print("Wrote reports/partC_customer_intelligence.md")
