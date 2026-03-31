"""
metrics.py
----------
Scorecard validation metrics: KS, Gini, AUC, PSI, and bad rate by decile.

These metrics are the standard validation suite for credit scorecards in
regulated environments. All functions accept numpy arrays or pandas Series.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ---------------------------------------------------------------------------
# KS Statistic
# ---------------------------------------------------------------------------

def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Kolmogorov-Smirnov statistic — maximum separation between the
    cumulative distributions of goods and bads.

    KS = max(CDF_good - CDF_bad) across all score thresholds.

    Interpretation:
        < 20  : Poor
        20-40 : Acceptable
        40-60 : Good
        60-75 : Very Good
        > 75  : Suspiciously high (possible data leakage)
    """
    df = pd.DataFrame({"y": y_true, "p": y_prob}).sort_values("p", ascending=False)
    df["cum_good"] = (1 - df["y"]).cumsum() / (1 - df["y"]).sum()
    df["cum_bad"]  = df["y"].cumsum() / df["y"].sum()
    ks = (df["cum_good"] - df["cum_bad"]).abs().max()
    return round(float(ks) * 100, 2)   # return as percentage


# ---------------------------------------------------------------------------
# Gini and AUC
# ---------------------------------------------------------------------------

def gini_coefficient(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Gini coefficient = 2 * AUC - 1.

    Preferred over AUC in credit risk because it ranges 0-1
    (random = 0, perfect = 1) which is more intuitive for business
    stakeholders than AUC's 0.5-1 range.
    """
    auc  = roc_auc_score(y_true, y_prob)
    gini = 2 * auc - 1
    return round(float(gini), 4)


def auc_roc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Area under the ROC curve."""
    return round(float(roc_auc_score(y_true, y_prob)), 4)


# ---------------------------------------------------------------------------
# PSI — Population Stability Index
# ---------------------------------------------------------------------------

def psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Population Stability Index — measures score distribution shift
    between two populations (typically train vs test, or dev vs prod).

    PSI = sum((actual% - expected%) * ln(actual% / expected%))

    Interpretation:
        < 0.10 : Stable — no action needed
        0.10-0.25 : Slight shift — monitor
        > 0.25 : Significant shift — investigate / retrain
    """
    # Build bins from expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    breakpoints  = np.unique(breakpoints)

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts   = np.histogram(actual,   bins=breakpoints)[0]

    # Avoid division by zero and log(0)
    expected_pct = np.where(expected_counts == 0, 1e-4, expected_counts / len(expected))
    actual_pct   = np.where(actual_counts   == 0, 1e-4, actual_counts   / len(actual))

    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return round(float(psi_value), 4)


# ---------------------------------------------------------------------------
# Bad rate by decile
# ---------------------------------------------------------------------------

def bad_rate_by_decile(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> pd.DataFrame:
    """
    Compute bad rate (default rate) per score decile.

    A well-calibrated scorecard must show monotonically decreasing
    bad rates as score increases — higher score = lower risk.
    Non-monotonic bad rates indicate a calibration problem.
    """
    df = pd.DataFrame({"score": scores, "target": y_true})
    df["decile"] = pd.qcut(df["score"], q=10, labels=False, duplicates="drop")

    summary = df.groupby("decile").agg(
        n          = ("target", "count"),
        n_bad      = ("target", "sum"),
        score_min  = ("score", "min"),
        score_max  = ("score", "max"),
        score_mean = ("score", "mean"),
    ).reset_index()

    summary["bad_rate"] = (summary["n_bad"] / summary["n"] * 100).round(2)
    summary["score_mean"] = summary["score_mean"].round(1)
    return summary


# ---------------------------------------------------------------------------
# Full validation report
# ---------------------------------------------------------------------------

def validation_report(
    y_train: np.ndarray,
    y_test: np.ndarray,
    train_prob: np.ndarray,
    test_prob: np.ndarray,
    train_scores: np.ndarray,
    test_scores: np.ndarray,
) -> dict:
    """
    Compute and print the full scorecard validation report.

    Returns a dict with all metrics for programmatic access.
    """
    report = {
        "train": {
            "ks":   ks_statistic(y_train, train_prob),
            "gini": gini_coefficient(y_train, train_prob),
            "auc":  auc_roc(y_train, train_prob),
        },
        "test": {
            "ks":   ks_statistic(y_test, test_prob),
            "gini": gini_coefficient(y_test, test_prob),
            "auc":  auc_roc(y_test, test_prob),
        },
        "psi": psi(train_scores, test_scores),
    }

    print("\n" + "=" * 50)
    print("SCORECARD VALIDATION REPORT")
    print("=" * 50)
    print(f"{'Metric':<12} {'Train':>10} {'Test':>10}")
    print("-" * 34)
    print(f"{'KS':<12} {report['train']['ks']:>10.2f} {report['test']['ks']:>10.2f}")
    print(f"{'Gini':<12} {report['train']['gini']:>10.4f} {report['test']['gini']:>10.4f}")
    print(f"{'AUC':<12} {report['train']['auc']:>10.4f} {report['test']['auc']:>10.4f}")
    print("-" * 34)
    print(f"{'PSI':<12} {report['psi']:>10.4f}  (train vs test)")
    print("=" * 50)

    decile_table = bad_rate_by_decile(y_test, test_scores)
    print("\nBad rate by decile (test set):")
    print(decile_table[["decile","score_min","score_max",
                         "score_mean","n","bad_rate"]].to_string(index=False))

    monotonic = decile_table["bad_rate"].is_monotonic_decreasing
    print(f"\nMonotonic bad rate: {'YES' if monotonic else 'NO — review calibration'}")

    return report