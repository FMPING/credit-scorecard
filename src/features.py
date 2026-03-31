"""
features.py
-----------
Feature engineering for the credit scorecard.
All features are derived from the clean DataFrame produced by preprocessing.py.

Each feature is documented with its credit risk rationale and expected
Information Value (IV) direction. IV will be confirmed in src/binning.py.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Individual feature builders
# ---------------------------------------------------------------------------

def add_delinquency_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate delinquency history across all time buckets.

    total_late_payments:
        Sum of all late payment counts (30-59, 60-89, 90+ days).
        A single aggregated delinquency score — typically the strongest
        predictor in consumer credit models.

    has_severe_delinquency:
        Binary flag: 1 if the customer ever had a 90+ day late payment.
        Captures non-linear risk — even one severe delinquency is a
        strong signal regardless of total count.
    """
    df = df.copy()

    df["total_late_payments"] = (
        df["late_30_59"] + df["late_60_89"] + df["late_90"]
    )

    df["has_severe_delinquency"] = (df["late_90"] > 0).astype(int)

    print(f"[add_delinquency_features] "
          f"severe delinquency rate: {df['has_severe_delinquency'].mean():.2%}")
    return df


def add_income_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive income-based capacity-to-pay features.

    income_per_dependent:
        Monthly income divided by (dependents + 1).
        Captures household financial pressure — a customer with $5k income
        and 4 dependents has much less disposable income than one without.
        The +1 avoids division by zero for customers with no dependents.

    estimated_monthly_debt:
        DebtRatio × MonthlyIncome.
        Converts the ratio into an absolute dollar amount, which is more
        interpretable in a scorecard context.
        Falls back to the median for rows where income is zero.
    """
    df = df.copy()

    df["income_per_dependent"] = (
        df["monthly_income"] / (df["dependents"] + 1)
    )

    df["estimated_monthly_debt"] = np.where(
        df["monthly_income"] > 0,
        df["debt_ratio"] * df["monthly_income"],
        np.nan
    )
    df["estimated_monthly_debt"] = df["estimated_monthly_debt"].fillna(
        df["estimated_monthly_debt"].median()
    )

    print(f"[add_income_features] "
          f"median income_per_dependent: {df['income_per_dependent'].median():.0f}")
    return df


def add_debt_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive debt burden flags.

    debt_to_income_flag:
        Binary: 1 if DebtRatio > 0.5.
        Debt-to-income ratio above 50% is a common hard cutoff in
        underwriting policies — capturing it as a flag preserves this
        threshold logic in the model.

    credit_line_utilization:
        RevolvingUtilization × NumberOfOpenCreditLines.
        Combines utilisation intensity with credit exposure breadth.
        A customer at 90% util with 10 lines is higher risk than one
        at 90% util with 1 line.
    """
    df = df.copy()

    df["debt_to_income_flag"] = (df["debt_ratio"] > 0.5).astype(int)

    df["credit_line_utilization"] = (
        df["revolving_util"] * df["open_credit_lines"]
    )

    print(f"[add_debt_features] "
          f"DTI > 0.5 rate: {df['debt_to_income_flag'].mean():.2%}")
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Execute the full feature engineering pipeline.

    Input:  clean DataFrame from preprocessing.run_preprocessing()
    Output: DataFrame with 6 additional derived features, ready for
            WoE binning in src/binning.py

    New columns added:
        - total_late_payments
        - has_severe_delinquency
        - income_per_dependent
        - estimated_monthly_debt
        - debt_to_income_flag
        - credit_line_utilization
    """
    df = add_delinquency_features(df)
    df = add_income_features(df)
    df = add_debt_features(df)

    new_cols = [
        "total_late_payments", "has_severe_delinquency",
        "income_per_dependent", "estimated_monthly_debt",
        "debt_to_income_flag", "credit_line_utilization",
    ]
    print(f"[run_feature_engineering] Added {len(new_cols)} features: {new_cols}")
    return df