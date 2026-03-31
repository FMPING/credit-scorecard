"""
Unit tests for src/preprocessing.py
"""

import pandas as pd
import numpy as np
import pytest
from src.preprocessing import (
    remove_invalid_rows,
    fix_delinquency_codes,
    impute_missing,
    cap_outliers,
    rename_columns,
    run_preprocessing,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df():
    """Minimal dataframe that mirrors the GMSC schema."""
    return pd.DataFrame({
        "SeriousDlqin2yrs": [0, 1, 0, 0, 1],
        "RevolvingUtilizationOfUnsecuredLines": [0.5, 1.2, 0.0, 500.0, 0.9],
        "age": [0, 35, 45, 55, 17],
        "NumberOfTime30-59DaysPastDueNotWorse": [0, 96, 2, 98, 0],
        "DebtRatio": [0.3, 0.8, 5000.0, 0.1, 0.4],
        "MonthlyIncome": [5000.0, np.nan, 8000.0, np.nan, 3000.0],
        "NumberOfOpenCreditLinesAndLoans": [5, 3, 8, 2, 6],
        "NumberOfTimes90DaysLate": [0, 0, 96, 1, 0],
        "NumberRealEstateLoansOrLines": [1, 0, 2, 0, 1],
        "NumberOfTime60-89DaysPastDueNotWorse": [0, 98, 0, 0, 0],
        "NumberOfDependents": [2.0, np.nan, 1.0, 0.0, 3.0],
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_remove_invalid_rows(sample_df):
    result = remove_invalid_rows(sample_df)
    assert (result["age"] >= 18).all(), "All ages should be >= 18"
    assert len(result) < len(sample_df), "Should have fewer rows after removal"


def test_fix_delinquency_codes(sample_df):
    result = fix_delinquency_codes(sample_df)
    for col in ["NumberOfTime30-59DaysPastDueNotWorse",
                "NumberOfTimes90DaysLate",
                "NumberOfTime60-89DaysPastDueNotWorse"]:
        assert 96 not in result[col].values, f"96 should be removed from {col}"
        assert 98 not in result[col].values, f"98 should be removed from {col}"


def test_impute_missing(sample_df):
    df = fix_delinquency_codes(sample_df)
    df = remove_invalid_rows(df)
    result = impute_missing(df)
    assert result["MonthlyIncome"].isnull().sum() == 0
    assert result["NumberOfDependents"].isnull().sum() == 0
    assert "income_missing" in result.columns, "Missing flag should be created"


def test_cap_outliers(sample_df):
    df = fix_delinquency_codes(sample_df)
    df = remove_invalid_rows(df)
    df = impute_missing(df)
    result = cap_outliers(df)
    assert result["RevolvingUtilizationOfUnsecuredLines"].max() <= 1.0
    assert result["age"].max() <= 100


def test_rename_columns(sample_df):
    df = fix_delinquency_codes(sample_df)
    df = remove_invalid_rows(df)
    df = impute_missing(df)
    df = cap_outliers(df)
    result = rename_columns(df)
    assert "revolving_util" in result.columns
    assert "target" in result.columns
    assert "monthly_income" in result.columns


def test_run_preprocessing_no_nulls(sample_df):
    result = run_preprocessing(sample_df)
    assert result.isnull().sum().sum() == 0, "Clean df should have zero nulls"


def test_run_preprocessing_shape(sample_df):
    result = run_preprocessing(sample_df)
    assert len(result) < len(sample_df), "Invalid rows should be removed"