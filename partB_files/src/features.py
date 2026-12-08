"""Part B feature engineering shared by Stage 1 (ETA), Stage 2 (cancellation) and Stage 3 (neural net).

build_features(df, freq_counts) is the FIRST step of every saved pipeline:
    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
The restaurant-frequency counts travel inside the pickled pipeline and are never recomputed from new data.
"""
import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RESTAURANTS_PATH = "data/restaurants.csv"
DIST_CUTS = [-np.inf, 3.0, 6.0, np.inf]          # fixed business cut points (km), not learned from data
DIST_LABELS = ["short", "medium", "long"]

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
           "hour_sin", "hour_cos", "peak_hour", "rating", "avg_prep_min", "price_tier",
           "rest_freq", "dist_x_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "dist_band"]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(RESTAURANTS_PATH)


def build_features(df, freq_counts):
    """Raw order rows (train.csv / test.csv layout) -> model feature frame.
    Columns not listed in NUMERIC / CATEGORICAL (order_id, customer_id, cancelled, refund_issued,
    delivery_time_min, is_value_outlier, order_ts, restaurant_id) never reach a model."""
    out = pd.DataFrame(index=df.index)
    # (a) left join with restaurants.csv
    rest = _restaurants().set_index("restaurant_id").reindex(df["restaurant_id"].to_numpy())
    rest.index = df.index
    for c in ["cuisine", "rating", "avg_prep_min", "price_tier"]:
        out[c] = rest[c]
    # (b) hour and peak flag (19-21 inclusive); (c) cyclical encoding
    ts = pd.to_datetime(df["order_ts"])
    hour = ts.dt.hour.to_numpy()
    out["peak_hour"] = ((hour >= 19) & (hour <= 21)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    # (d) frequency encoding of restaurant_id from the training-set dictionary (absent id -> 0)
    out["rest_freq"] = df["restaurant_id"].map(lambda r: freq_counts.get(r, 0)).astype(float)
    # plain columns
    for c in ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]:
        out[c] = df[c].astype(float)
    for c in ["city", "weather", "payment_mode"]:
        out[c] = df[c].astype(object)
    # (e) interaction feature and binned feature
    rain = df["weather"].isin(["rain", "heavy_rain"]).to_numpy().astype(float)
    out["dist_x_rain"] = df["distance_km"].astype(float).to_numpy() * rain
    band = pd.cut(df["distance_km"].astype(float), DIST_CUTS, labels=DIST_LABELS)
    out["dist_band"] = band.astype(object).where(df["distance_km"].notna(), "unknown")
    return out[NUMERIC + CATEGORICAL]


def compute_freq_counts(train):
    """{restaurant_id: number of training orders}; uses no target, computed once on the training set."""
    return train["restaurant_id"].value_counts().to_dict()


def make_preprocessor(drop_first, extra_numeric=()):
    """Imputation + scaling (numeric) and imputation + one-hot (categorical), fitted on training data only.
    drop_first=True for the linear family (full-rank design); False for tree models."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(drop="first" if drop_first else None,
                                         handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC + list(extra_numeric)), ("cat", cat, CATEGORICAL)])


def make_pipeline(model, freq_counts, drop_first, builder=build_features, extra_numeric=(), pipeline_cls=Pipeline,
                  sampler=None):
    """build_features -> column transformer -> (optional sampler) -> model, as ONE object."""
    steps = [("features", FunctionTransformer(builder, kw_args={"freq_counts": freq_counts})),
             ("prep", make_preprocessor(drop_first, extra_numeric))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return pipeline_cls(steps)


def eta_validation_split(train):
    """THE ETA validation split, defined once: 80/20 random split of the training set, seed 42."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def md_table(df, floatfmt="{:.4f}"):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in df.itertuples(index=False):
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
