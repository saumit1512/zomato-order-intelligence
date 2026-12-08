"""Part A - data foundation and statistical audit.
Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Reads data/orders.csv, restaurants.csv, customers.csv; writes data/train.csv, test.csv,
train_imputed.csv, test_imputed.csv and reports/partA_data_audit.md.
Every statistic after the split is computed from the TRAINING set only.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (load_raw_orders, clean_orders, check_cleaned, flag_outliers,
                          impute_train_test, missing_count, MISSING_COLS, TS_MIN, TS_MAX)

SEED = 42
np.random.seed(SEED)
ALPHA = 0.05


def md_table(df, floatfmt="{:.4f}"):
    """Tiny DataFrame -> Markdown table (no extra dependency)."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


rep = []          # report lines
def w(*lines):
    rep.extend(lines)

# =====================================================================
# Task 2 - cleaning, with a log of each step
# =====================================================================
raw = load_raw_orders("data/orders.csv")
raw_dedup = raw.drop_duplicates()     # used only to COUNT defects (by construction, not for modelling)
clean, log = clean_orders(raw)

# Task 3 - assertions
check_cleaned(clean)
print("All cleaning assertions passed.")
print("Cleaned row count:", len(clean))

# =====================================================================
# Task 4 - split FIRST, then everything is learned from train only
# =====================================================================
train, test = train_test_split(clean, test_size=0.20, random_state=SEED, stratify=clean["cancelled"])
train = train.reset_index(drop=True)
test = test.reset_index(drop=True)

train, test, fences = flag_outliers(train, test)
n_out_tr, n_out_te = int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum())
log.append({"step": "5. outlier flag added (rows kept; train+test)", "rows": len(train) + len(test),
            "missing_cells": missing_count(train) + missing_count(test)})

train.to_csv("data/train.csv", index=False)      # keep missing values
test.to_csv("data/test.csv", index=False)

train_i, test_i, imp = impute_train_test(train, test)
log.append({"step": "6. impute (train medians/mode)", "rows": len(train_i) + len(test_i),
            "missing_cells": missing_count(train_i) + missing_count(test_i)})
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)
print(f"train rows {len(train)}, test rows {len(test)}; outliers flagged train={n_out_tr}, test={n_out_te}")
print(f"cancel rate train={train.cancelled.mean():.4f} test={test.cancelled.mean():.4f}")

# =====================================================================
# Task 5 - merge (training, imputed) with restaurants and customers
# =====================================================================
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])   # avoid duplicate city column
m = train_i.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] != "left_only").all(), "orders with no matching restaurant"
assert (m["_merge_customer"] != "left_only").all(), "orders with no matching customer"
assert len(m) == len(train_i), "merge changed the row count"
print("Merge OK: no left_only rows in either indicator; merged shape", m.shape)

by_city_weather = (m.groupby(["city", "weather"])
                    .agg(mean_delivery_time_min=("delivery_time_min", "mean"),
                         order_count=("delivery_time_min", "size"),
                         cancellation_rate=("cancelled", "mean"))
                    .reset_index())
pct60_pd = (m.assign(over60=(m["delivery_time_min"] > 60).astype(float))
              .groupby("city")["over60"].mean().mul(100).rename("pct_over_60_min"))
pivot_pd = m.pivot_table(index="city", columns="weather", values="delivery_time_min", aggfunc="mean")

# =====================================================================
# Task 6 - NumPy re-computation, no loops over rows
# =====================================================================
y = m["delivery_time_min"].to_numpy(dtype=float)
city_arr = m["city"].to_numpy()
wx_arr = m["weather"].to_numpy()
cities = np.array(sorted(set(city_arr)))                      # 5
weathers = np.array(["clear", "rain", "heavy_rain"])          # 3
city_mask = city_arr[None, :] == cities[:, None]              # 5 x n  Boolean
wx_mask = wx_arr[None, :] == weathers[:, None]                # 3 x n
pct60_np = ((y > 60)[None, :] & city_mask).sum(axis=1) / city_mask.sum(axis=1) * 100
joint = city_mask[:, None, :] & wx_mask[None, :, :]           # 5 x 3 x n
mat_np = (joint * y).sum(axis=2) / joint.sum(axis=2)          # 5 x 3 mean delivery time
diff_pct = np.abs(pct60_np - pct60_pd.reindex(cities).to_numpy()).max()
diff_mat = np.abs(mat_np - pivot_pd.reindex(index=cities, columns=weathers).to_numpy()).max()
assert diff_pct < 1e-6 and diff_mat < 1e-6
print(f"NumPy vs pandas max abs difference: pct>60 = {diff_pct:.2e}, 5x3 matrix = {diff_mat:.2e}")

# =====================================================================
# Task 7 - EDA on the training set
# =====================================================================
sk = pd.DataFrame({
    "variable": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(train_i["delivery_time_min"]), stats.skew(train_i["order_value_inr"])],
    "skew_log1p": [stats.skew(np.log1p(train_i["delivery_time_min"])), stats.skew(np.log1p(train_i["order_value_inr"]))],
})
excl = {"order_id", "customer_id", "restaurant_id", "delivery_time_min", "cancelled", "refund_issued", "is_value_outlier"}
num_cols = [c for c in m.select_dtypes("number").columns if c not in excl]
corr = m[num_cols].corrwith(m["delivery_time_min"]).sort_values(key=np.abs, ascending=False)
top3 = corr.head(3).rename("pearson_r").reset_index().rename(columns={"index": "feature"})

# data quality table: counts are taken on the de-duplicated raw rows (the defect rows, not copies)
rd = raw_dedup
n_items0 = int((rd["items"] == 0).sum())
n_negdist = int((rd["distance_km"] < 0).sum())
n_miss_blank = int(rd[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
n_na_text = int((rd["weather"] == "NA").sum())
s = rd["order_ts"].astype(str).str.strip()
n_dmy = int((~s.str.match(r"^\d{4}-")).sum())
city_clean = rd["city"].str.strip().str.title().replace({"Bangalore": "Bengaluru"})
n_city = int((rd["city"] != city_clean).sum())
n_text_val = int(rd["order_value_inr"].astype(str).str.contains("INR").sum())
n_late = int(((clean["order_ts"] < TS_MIN) | (clean["order_ts"] > TS_MAX) | (clean["order_ts"] > pd.Timestamp("2026-12-08"))).sum())
dq = pd.DataFrame([
    ["Accuracy", f"impossible values: items = 0 ({n_items0} rows) and distance_km = -1 ({n_negdist} rows)", n_items0 + n_negdist, "Step 4"],
    ["Completeness", f"blank distance_km / prep_time_min / rider_load ({n_miss_blank} cells) and weather stored as text 'NA' ({n_na_text} rows)", n_miss_blank + n_na_text, "Step 2 (NA -> missing); remaining gaps imputed from train medians/mode (task 4b)"],
    ["Consistency", f"order_ts in two formats ({n_dmy} day-first rows); city case/space/'Bangalore' variants ({n_city} rows); order_value_inr as text such as 'INR 1,240' ({n_text_val} rows)", n_dmy + n_city + n_text_val, "Steps 2 and 3"],
    ["Timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future: none found", n_late, "none needed"],
], columns=["dimension", "defect found", "affected rows/cells", "fixed by"])

# =====================================================================
# Task 8 - hypothesis tests on the imputed training set
# =====================================================================
rng = np.random.default_rng(SEED)
clear = train_i.loc[train_i.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain = train_i.loc[train_i.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
normal = (sw_c.pvalue > ALPHA) and (sw_r.pvalue > ALPHA)
if normal:
    t1_name = "Independent two-sample t-test (Welch)"
    t1 = stats.ttest_ind(clear, rain, equal_var=False)
else:
    t1_name = "Mann-Whitney U test"
    t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
t1_stat, t1_p = float(t1.statistic), float(t1.pvalue)

groups = [g["delivery_time_min"].to_numpy() for _, g in train_i.groupby("city")]
if normal:
    t2_name = "One-way ANOVA"
    t2 = stats.f_oneway(*groups)
else:
    t2_name = "Kruskal-Wallis H test"
    t2 = stats.kruskal(*groups)
t2_stat, t2_p = float(t2.statistic), float(t2.pvalue)
anova_ref = stats.f_oneway(*groups)       # shown for reference
city_means = train_i.groupby("city")["delivery_time_min"].mean().round(2)

obs = pd.crosstab(train_i["payment_mode"], train_i["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(obs)
exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
cancel_by_pay = train_i.groupby("payment_mode")["cancelled"].mean().round(4)
low_exp = int((exp < 5).sum())

x = train_i["delivery_time_min"]
n, xbar, sd = len(x), x.mean(), x.std(ddof=1)
half = 1.96 * sd / np.sqrt(n)
ci = (xbar - half, xbar + half)

def decision(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"

print(f"T1 {t1_name}: stat={t1_stat:.4f}, p={t1_p:.4g}  (Shapiro clear p={sw_c.pvalue:.4g}, rain p={sw_r.pvalue:.4g})")
print(f"T2 {t2_name}: stat={t2_stat:.4f}, p={t2_p:.4g}")
print(f"T3 chi-square: chi2={chi2:.4f}, dof={dof}, p={p3:.4g}")
print(f"T4 95% CI of mean delivery time: ({ci[0]:.3f}, {ci[1]:.3f}), mean={xbar:.3f}, n={n}")

# =====================================================================
# Report
# =====================================================================
w("# Part A - Data audit", "",
  "All numbers below are produced by `scripts/partA_clean_and_audit.py` (seed 42). "
  "**Training-only rule:** the 80/20 split is made right after cleaning; the IQR fences, imputation values, "
  "skewness, correlations, hypothesis tests and confidence interval below are computed on the training set only. "
  "The test files were never used for any statistic.", "",
  "## 1. Cleaning-step log", "",
  md_table(pd.DataFrame(log).rename(columns={"missing_cells": "missing cells (distance_km, prep_time_min, rider_load, weather)"})), "",
  f"Cleaned row count after steps 1-4: **{len(clean):,}**. Train {len(train):,} rows / test {len(test):,} rows "
  f"(stratified on `cancelled`; cancellation rate train {train.cancelled.mean():.4f}, test {test.cancelled.mean():.4f}).", "",
  "## 2. Outlier flag (order_value_inr, IQR fences from the training set)", "",
  md_table(pd.DataFrame([{"Q1": fences["q1"], "Q3": fences["q3"], "IQR": fences["iqr"],
                          "lower fence": fences["lower"], "upper fence": fences["upper"]}]), "{:.2f}"), "",
  md_table(pd.DataFrame({"set": ["train", "test"], "rows": [len(train), len(test)],
                         "flagged is_value_outlier = 1": [n_out_tr, n_out_te],
                         "share flagged": [n_out_tr / len(train), n_out_te / len(test)]})), "",
  "Flagged rows are kept (not removed or capped) because Part C needs the extreme baskets.", "",
  "## 3. Imputation (training-set statistics only)", "",
  md_table(pd.DataFrame({"column": list(imp.keys()), "fill value": [str(round(v, 4)) if not isinstance(v, str) else v for v in imp.values()],
                         "method": ["median"] * 3 + ["mode"]})), "",
  "After imputation both `train_imputed.csv` and `test_imputed.csv` have 0 missing values (asserted).", "",
  "## 4. Merge check", "",
  f"`train_imputed.csv` left-joined to `restaurants.csv` (indicator `_merge_restaurant`) and `customers.csv` "
  f"(indicator `_merge_customer`, `customers.city` dropped): 0 `left_only` rows in either indicator; merged shape {m.shape[0]:,} x {m.shape[1]}.", "",
  "### Mean delivery time, order count and cancellation rate by city and weather (pandas)", "",
  md_table(by_city_weather), "",
  "### Percentage of orders with delivery_time_min > 60, per city (pandas vs NumPy)", "",
  md_table(pd.DataFrame({"city": cities, "pandas %": pct60_pd.reindex(cities).to_numpy(), "NumPy %": pct60_np})), "",
  "### Mean delivery time, city x weather (NumPy 5 x 3 matrix)", "",
  md_table(pd.DataFrame(mat_np, index=cities, columns=weathers).reset_index().rename(columns={"index": "city"})), "",
  f"Maximum absolute difference NumPy vs pandas: per-city percentage **{diff_pct:.2e}**, 5x3 matrix **{diff_mat:.2e}** (both < 1e-6, asserted).", "",
  "## 5. Exploratory analysis (training set)", "",
  "### Skewness before and after log1p", "", md_table(sk), "",
  "### Three features most correlated with delivery_time_min (Pearson r, merged training table)", "", md_table(top3), "",
  "### Data-quality table", "", md_table(dq), "",
  "## 6. Hypothesis tests (imputed training set, alpha = 0.05)", "",
  "### Test 1 - clear vs rain weather", "",
  "Normality first (Shapiro-Wilk, random sample of 500 rows per group, seed 42):", "",
  md_table(pd.DataFrame({"group": ["clear", "rain"], "W": [sw_c.statistic, sw_r.statistic], "p-value": [sw_c.pvalue, sw_r.pvalue],
                         "looks normal (p > 0.05)": [bool(sw_c.pvalue > ALPHA), bool(sw_r.pvalue > ALPHA)]})), "",
  f"Choice: **{t1_name}** - " + ("both samples look normal, so a parametric test is acceptable." if normal else
   "at least one sample rejects normality, so the rank-based Mann-Whitney U test is used instead of the t-test."), "",
  f"- H0: delivery time distribution/mean is the same in clear and rain weather.",
  f"- H1: delivery time differs between clear and rain weather (two-sided).",
  f"- Test statistic: {t1_stat:.4f}; p-value: {t1_p:.4g}; alpha: 0.05.",
  f"- Sample means: clear {clear.mean():.2f} min, rain {rain.mean():.2f} min.",
  f"- Decision: {decision(t1_p)} - " + ("rain orders take a measurably different time than clear-weather orders, so ETA promises should depend on weather." if t1_p < ALPHA else "no evidence of a weather effect on delivery time in this sample."),
  "- Type I error for this test: concluding that rain changes delivery time when it really does not (false alarm, probability alpha = 0.05). "
  "Type II error: concluding rain makes no difference when it really does (a missed effect).", "",
  "### Test 2 - five cities", "",
  f"Choice: **{t2_name}** (" + ("Shapiro-Wilk did not argue against normality" if normal else "Shapiro-Wilk in Test 1 argued against normality") + ").", "",
  "- H0: mean (or distribution of) delivery time is equal across the five cities.",
  "- H1: at least one city differs.",
  f"- Test statistic: {t2_stat:.4f}; p-value: {t2_p:.4g}; alpha: 0.05.",
  f"- Reference one-way ANOVA: F = {anova_ref.statistic:.4f}, p = {anova_ref.pvalue:.4g}.",
  f"- City means (min): " + ", ".join(f"{k} {v}" for k, v in city_means.items()) + ".",
  f"- Decision: {decision(t2_p)} - " + ("cities differ in delivery time, so city-level ETA baselines may be justified." if t2_p < ALPHA else "no evidence that cities differ, so one common ETA baseline across cities is defensible (city is not needed for ETA)."), "",
  "### Test 3 - payment_mode vs cancelled (chi-square test of independence)", "",
  "Observed frequencies:", "", md_table(obs.reset_index().rename(columns={0: "not cancelled", 1: "cancelled"})), "",
  "Expected frequencies under independence:", "", md_table(exp_df.reset_index().rename(columns={0: "not cancelled", 1: "cancelled"}), "{:.2f}"), "",
  f"Cancellation rate by payment mode: " + ", ".join(f"{k} {v}" for k, v in cancel_by_pay.items()) + f". Expected cells below 5: {low_exp}.", "",
  "- H0: payment_mode and cancelled are independent.",
  "- H1: payment_mode and cancelled are associated.",
  f"- Test statistic: chi-square = {chi2:.4f} (dof = {dof}); p-value: {p3:.4g}; alpha: 0.05.",
  f"- Decision: {decision(p3)} - " + ("cancellation rates differ by payment mode, so payment mode is worth keeping as a feature for Part B." if p3 < ALPHA else "no evidence that payment mode is related to cancellation."),
  "- A significant association does not prove causation: payment mode could be linked to cancellation through other factors "
  "(for example cash-on-delivery customers may order larger baskets or in different conditions), so the test shows an association only.", "",
  "### Test 4 - 95% confidence interval of mean delivery_time_min", "",
  md_table(pd.DataFrame([{"n": n, "mean": xbar, "std (ddof=1)": sd, "half-width 1.96*s/sqrt(n)": half, "lower": ci[0], "upper": ci[1]}])), "",
  f"95% CI = ({ci[0]:.3f}, {ci[1]:.3f}) minutes.",
  "Interpretation: if we repeated the sampling many times and built the interval each time, about 95% of such intervals would contain the true mean; "
  "it does not mean there is a 95% probability that this particular interval contains it.", "",
  "## 7. My own analysis", "",
  "_Add 4-6 sentences here in your own words: what the cleaning log shows, which defect mattered most, what the tests mean for the ETA and cancellation models in Part B._", "")

with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print("Wrote reports/partA_data_audit.md")
