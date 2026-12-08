"""Part A cleaning utilities for the Zomato Order Intelligence capstone.

Functions
---------
load_raw_orders(path)        read the raw file the way the brief prescribes
clean_orders(df)             the four cleaning steps (returns cleaned df + step log)
check_cleaned(df)            the task-3 assertions (fail loudly)
flag_outliers(train, test)   IQR fences learned on TRAIN only, applied to both
impute_train_test(train, test)  medians / mode learned on TRAIN only, applied to both
"""
import numpy as np
import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")
FMT_ISO = "%Y-%m-%d %H:%M"
FMT_DMY = "%d/%m/%Y %H:%M"


def load_raw_orders(path="data/orders.csv"):
    """keep_default_na=False keeps the text 'NA' as text until cleaning step 2;
    na_values=[''] still reads genuinely empty cells as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_count(df):
    """Total missing cells across distance_km, prep_time_min, rider_load, weather."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, df):
    log.append({"step": step, "rows": len(df), "missing_cells": missing_count(df)})


def clean_orders(df):
    """Apply cleaning steps 1-4 in order. Returns (cleaned_df, log) where log is a
    list of dicts {step, rows, missing_cells}."""
    log = []
    df = df.copy()
    _log(log, "0. raw file", df)

    # Step 1 - exact duplicate rows, keep first occurrence
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "1. remove exact duplicates", df)

    # Step 2 - standardise strings
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    _log(log, "2. standardise strings (city, weather NA -> missing)", df)

    # Step 3 - correct types
    val = (df["order_value_inr"].astype(str)
           .str.replace("INR", "", regex=False)
           .str.replace(",", "", regex=False)
           .str.strip())
    df["order_value_inr"] = pd.to_numeric(val, errors="raise").astype(float)

    s = df["order_ts"].astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}")          # year-first strings
    parsed_iso = pd.to_datetime(s[iso], format=FMT_ISO)  # each format has its OWN format string
    parsed_dmy = pd.to_datetime(s[~iso], format=FMT_DMY)
    df["order_ts"] = pd.concat([parsed_iso, parsed_dmy]).reindex(df.index)
    _log(log, "3. correct types (order_value_inr float, order_ts datetime)", df)

    # Step 4 - impossible values (order_value_inr / items are NOT otherwise altered)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    _log(log, "4. remove impossible values (items = 0, distance_km < 0)", df)
    return df, log


def check_cleaned(df):
    """Task-3 assertions. Plain asserts so a failure stops the script loudly."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == VALID_CITIES, f"bad city values: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance_km found"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01..2026-04-30"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    assert df["order_value_inr"].notna().all(), "order_value_inr has missing values"
    return True


def flag_outliers(train, test):
    """is_value_outlier = 1 outside [Q1-1.5*IQR, Q3+1.5*IQR]; fences from TRAIN only.
    Rows are flagged, never removed or capped. Returns (train, test, fences)."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, {"q1": q1, "q3": q3, "iqr": iqr, "lower": lo, "upper": hi}


def impute_train_test(train, test):
    """Median (numeric) and mode (weather) learned on TRAIN only, applied to both.
    Returns (train_imputed, test_imputed, params)."""
    num_cols = ["distance_km", "prep_time_min", "rider_load"]
    params = {c: float(train[c].median()) for c in num_cols}
    params["weather"] = train["weather"].mode().iloc[0]
    train, test = train.copy(), test.copy()
    for d in (train, test):
        for c in num_cols:
            d[c] = d[c].fillna(params[c])
        d["weather"] = d["weather"].fillna(params["weather"])
    assert train[MISSING_COLS].isna().sum().sum() == 0, "train still has missing values"
    assert test[MISSING_COLS].isna().sum().sum() == 0, "test still has missing values"
    return train, test, params
