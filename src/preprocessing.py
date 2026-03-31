"""
preprocessing.py
----------------
Raw data cleaning pipeline for the Give Me Some Credit dataset.
Each function corresponds to a documented decision from notebooks/01_eda.ipynb.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TARGET = "SeriousDlqin2yrs"

LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]

AGE_BINS = [18, 25, 35, 45, 55, 65, 120]
AGE_LABELS = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]


# ---------------------------------------------------------------------------
# Step 1 — Remove invalid rows
# ---------------------------------------------------------------------------

def remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with impossible values that cannot be imputed.

    Decision: age < 18 is not a valid credit applicant.
    264 records have age == 0 — likely data entry errors.
    """
    before = len(df)
    df = df[df["age"] >= 18].copy()
    after = len(df)
    print(f"[remove_invalid_rows] Removed {before - after:,} rows (age < 18)")
    return df


# ---------------------------------------------------------------------------
# Step 2 — Fix delinquency codes
# ---------------------------------------------------------------------------

def fix_delinquency_codes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace bureau special codes 96 and 98 with NaN in all late payment
    columns.

    Decision: values 96 and 98 are encoding codes meaning 'no history
    available', not real counts of late payments. Treating them as numeric
    would severely distort the model.
    """
    df = df.copy()
    for col in LATE_COLS:
        n_replaced = (df[col].isin([96, 98])).sum()
        df[col] = df[col].replace({96: np.nan, 98: np.nan})
        print(f"[fix_delinquency_codes] {col}: replaced {n_replaced:,} codes")
    return df


# ---------------------------------------------------------------------------
# Step 3 — Impute missing values
# ---------------------------------------------------------------------------

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values using domain-aware strategies.

    MonthlyIncome (~20% missing):
        - Create binary flag 'income_missing' BEFORE imputing.
          Missing income is not random — it carries risk signal.
        - Impute with median within age band (income correlates with age).

    NumberOfDependents (~2.6% missing):
        - Impute with global median (0). No meaningful grouping variable.

    Delinquency columns (NaN from fix_delinquency_codes):
        - Impute with median per column.
    """
    df = df.copy()

    # --- MonthlyIncome ---
    df["income_missing"] = df["MonthlyIncome"].isna().astype(int)
    df["age_band"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS)
    df["MonthlyIncome"] = df.groupby("age_band", observed=True)["MonthlyIncome"] \
                            .transform(lambda x: x.fillna(x.median()))
    # Fallback: any remaining NaN (empty age band) → global median
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())

    # --- NumberOfDependents ---
    median_dep = df["NumberOfDependents"].median()
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(median_dep)

    # --- Delinquency columns ---
    for col in LATE_COLS:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    print(f"[impute_missing] Remaining nulls: {df.isnull().sum().sum()}")
    return df


# ---------------------------------------------------------------------------
# Step 4 — Cap outliers
# ---------------------------------------------------------------------------

def cap_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cap extreme values using domain knowledge, not blind winsorisation.

    RevolvingUtilization: cap at 1.0.
        Values above 100% utilisation are a real credit state ('maxed out'),
        but values in the thousands are data errors.

    age: cap at 100 (values above are data entry errors).

    DebtRatio: winsorise at 99th percentile.
        Values above 1 can be legitimate (debts exceed income), but values
        in the thousands are errors.

    Delinquency columns: cap at 10 occurrences.
        After replacing 96/98 codes, remaining high values are implausible.
    """
    df = df.copy()

    df["RevolvingUtilizationOfUnsecuredLines"] = \
        df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=1.0)

    df["age"] = df["age"].clip(upper=100)

    p99_debt = df["DebtRatio"].quantile(0.99)
    df["DebtRatio"] = df["DebtRatio"].clip(upper=p99_debt)

    for col in LATE_COLS:
        df[col] = df[col].clip(upper=10)

    print(f"[cap_outliers] DebtRatio capped at p99 = {p99_debt:.2f}")
    return df


# ---------------------------------------------------------------------------
# Step 5 — Rename columns for clarity
# ---------------------------------------------------------------------------

def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename columns to snake_case for easier handling downstream.
    """
    mapping = {
        "SeriousDlqin2yrs":                        "target",
        "RevolvingUtilizationOfUnsecuredLines":     "revolving_util",
        "age":                                      "age",
        "NumberOfTime30-59DaysPastDueNotWorse":     "late_30_59",
        "DebtRatio":                                "debt_ratio",
        "MonthlyIncome":                            "monthly_income",
        "NumberOfOpenCreditLinesAndLoans":          "open_credit_lines",
        "NumberOfTimes90DaysLate":                  "late_90",
        "NumberRealEstateLoansOrLines":             "real_estate_loans",
        "NumberOfTime60-89DaysPastDueNotWorse":     "late_60_89",
        "NumberOfDependents":                       "dependents",
    }
    df = df.rename(columns=mapping)
    print(f"[rename_columns] Columns: {df.columns.tolist()}")
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Execute the full preprocessing pipeline in order.

    Steps:
        1. Remove invalid rows (age < 18)
        2. Fix bureau delinquency codes (96, 98 → NaN)
        3. Impute missing values
        4. Cap outliers
        5. Rename columns to snake_case

    Returns a clean DataFrame ready for feature engineering.
    """
    df = remove_invalid_rows(df)
    df = fix_delinquency_codes(df)
    df = impute_missing(df)
    df = cap_outliers(df)
    df = rename_columns(df)
    return df