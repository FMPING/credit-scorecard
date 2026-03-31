"""
binning.py
----------
Weight of Evidence (WoE) binning and Information Value (IV) calculation
using the optbinning library.

This module:
    1. Fits a BinningProcess on the training data
    2. Reports IV per feature and drops weak predictors (IV < 0.02)
    3. Transforms features into WoE-encoded values for logistic regression
    4. Persists the fitted BinningProcess for use in the API
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from optbinning import BinningProcess


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IV_THRESHOLD = 0.02   # features below this are dropped
MODELS_DIR = Path("models")

# All candidate features entering the binning process
CANDIDATE_FEATURES = [
    "revolving_util",
    "age",
    "late_30_59",
    "debt_ratio",
    "monthly_income",
    "open_credit_lines",
    "late_90",
    "real_estate_loans",
    "late_60_89",
    "dependents",
    "income_missing",
    "total_late_payments",
    "has_severe_delinquency",
    "income_per_dependent",
    "estimated_monthly_debt",
    "debt_to_income_flag",
    "credit_line_utilization",
]


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def fit_binning(
    X: pd.DataFrame,
    y: pd.Series,
    min_bin_size: float = 0.05,
    max_n_bins: int = 10,
) -> tuple[BinningProcess, pd.DataFrame]:
    """
    Fit a BinningProcess on training data.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix — must contain all CANDIDATE_FEATURES columns.
    y : pd.Series
        Binary target (1 = default).
    min_bin_size : float
        Minimum fraction of records per bin. Default 5%.
        Prevents bins with too few observations — unstable WoE.
    max_n_bins : int
        Maximum number of bins per feature.

    Returns
    -------
    binning_process : fitted BinningProcess
    iv_summary : DataFrame with IV per feature, sorted descending
    """
    # Keep only candidate features present in X
    features = [f for f in CANDIDATE_FEATURES if f in X.columns]

    binning_process = BinningProcess(
        variable_names=features,
        min_bin_size=min_bin_size,
        max_n_bins=max_n_bins,
    )

    binning_process.fit(X[features], y)

    # Build IV summary
    summary = binning_process.summary()
    iv_summary = (
        summary[["name", "iv"]]
        .sort_values("iv", ascending=False)
        .reset_index(drop=True)
    )
    iv_summary.columns = ["feature", "iv"]
    iv_summary["strength"] = iv_summary["iv"].apply(_iv_label)

    print("\n=== Information Value (IV) Summary ===")
    print(iv_summary.to_string(index=False))

    return binning_process, iv_summary


def _iv_label(iv: float) -> str:
    """Human-readable IV strength label."""
    if iv < 0.02:
        return "Useless"
    elif iv < 0.10:
        return "Weak"
    elif iv < 0.30:
        return "Medium"
    elif iv < 0.50:
        return "Strong"
    else:
        return "Very Strong"


# ---------------------------------------------------------------------------
# Select features
# ---------------------------------------------------------------------------

def select_features(iv_summary: pd.DataFrame, threshold: float = IV_THRESHOLD) -> list[str]:
    """
    Return feature names with IV >= threshold.

    Standard thresholds:
        < 0.02  → useless, drop
        0.02–0.10 → weak
        0.10–0.30 → medium
        0.30–0.50 → strong
        > 0.50  → very strong (check for data leakage if too high)

    Decision: drop features below 0.02. Features between 0.02–0.10
    are kept but flagged — they may still contribute to the scorecard
    when combined with WoE transformation.
    """
    selected = iv_summary.loc[
        iv_summary["iv"] >= threshold, "feature"
    ].tolist()

    dropped = iv_summary.loc[
        iv_summary["iv"] < threshold, "feature"
    ].tolist()

    print(f"\n[select_features] Selected {len(selected)} features: {selected}")
    print(f"[select_features] Dropped  {len(dropped)} features:  {dropped}")
    return selected


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

def transform_woe(
    binning_process: BinningProcess,
    X: pd.DataFrame,
    selected_features: list[str],
) -> pd.DataFrame:
    """
    Apply WoE transformation to selected features.

    Transforms all fitted features first (required by BinningProcess),
    then keeps only the selected features by IV threshold.
    """
    # BinningProcess.transform requires ALL fitted features to be present
    fitted_features = binning_process.variable_names
    X_woe_all = binning_process.transform(X[fitted_features], metric="woe")
    X_woe_all.columns = [f"{col}_woe" for col in fitted_features]

    # Keep only selected features
    selected_woe_cols = [f"{col}_woe" for col in selected_features if f"{col}_woe" in X_woe_all.columns]
    X_woe = X_woe_all[selected_woe_cols]

    print(f"[transform_woe] Output shape: {X_woe.shape}")
    return X_woe


# ---------------------------------------------------------------------------
# Persist
# ---------------------------------------------------------------------------

def save_binning_process(binning_process: BinningProcess, path: str = "models/binning_process.pkl") -> None:
    """Serialise the fitted BinningProcess for use in the scoring API."""
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(binning_process, path)
    print(f"[save_binning_process] Saved to {path}")


def load_binning_process(path: str = "models/binning_process.pkl") -> BinningProcess:
    """Load a previously fitted BinningProcess."""
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_binning(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], pd.DataFrame]:
    """
    Full binning pipeline: fit → select → transform train and test.

    Returns
    -------
    X_train_woe : WoE-transformed training features
    X_test_woe  : WoE-transformed test features
    selected    : list of selected feature names (pre-WoE)
    iv_summary  : IV table for all candidate features
    """
    binning_process, iv_summary = fit_binning(X_train, y_train)
    selected = select_features(iv_summary)

    X_train_woe = transform_woe(binning_process, X_train, selected)
    X_test_woe  = transform_woe(binning_process, X_test,  selected)

    save_binning_process(binning_process)

    return X_train_woe, X_test_woe, selected, iv_summary