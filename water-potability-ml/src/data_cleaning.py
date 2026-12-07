"""Data loading and cleaning for the Water Potability dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "Potability"
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]


def load_data(source) -> pd.DataFrame:
    """Load the CSV from a path or an uploaded file object."""
    df = pd.read_csv(source)
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")
    return df


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values per column."""
    counts = df.isna().sum()
    out = pd.DataFrame({"missing": counts, "percent": (counts / len(df) * 100).round(2)})
    return out.sort_values("missing", ascending=False)


def clean_data(df: pd.DataFrame, cap_outliers: bool = True) -> tuple[pd.DataFrame, dict]:
    """Clean the raw data and return (cleaned_df, log).

    Steps
    -----
    1. Drop exact duplicate rows.
    2. Drop rows with a missing / invalid target.
    3. Mark physically impossible values as NaN (pH outside 0-14, negative measurements).
    4. Optionally cap outliers with the 1.5 * IQR rule (winsorising, no rows removed).

    Missing values are NOT imputed here. Imputation lives inside the model pipeline
    (fitted on the training split only) so no information leaks from the test set.
    """
    log: dict = {"rows_before": len(df)}
    df = df.copy()

    n = len(df)
    df = df.drop_duplicates()
    log["duplicates_removed"] = n - len(df)

    n = len(df)
    df = df[df[TARGET].isin([0, 1])]
    df[TARGET] = df[TARGET].astype(int)
    log["invalid_target_removed"] = n - len(df)

    invalid = 0
    bad_ph = (df["ph"] < 0) | (df["ph"] > 14)
    invalid += int(bad_ph.sum())
    df.loc[bad_ph, "ph"] = np.nan
    for col in FEATURES:
        if col == "ph":
            continue
        neg = df[col] < 0
        invalid += int(neg.sum())
        df.loc[neg, col] = np.nan
    log["invalid_values_set_to_nan"] = invalid

    capped = 0
    if cap_outliers:
        for col in FEATURES:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            capped += int(((df[col] < lo) | (df[col] > hi)).sum())
            df[col] = df[col].clip(lo, hi)
    log["outliers_capped"] = capped

    log["rows_after"] = len(df)
    log["missing_after_cleaning"] = int(df[FEATURES].isna().sum().sum())
    return df.reset_index(drop=True), log


def impute_median(df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute features. Used only for EDA plots; models impute inside their pipeline."""
    out = df.copy()
    out[FEATURES] = out[FEATURES].fillna(out[FEATURES].median())
    return out
