"""Unit tests for telecom data validation and cleaning."""

import pandas as pd
import pytest

from churn_system.data.cleaner import TelecomDataCleaner


def test_cleaner_handles_missing_whitespace_and_duplicates(sample_raw_df):
    cleaner = TelecomDataCleaner()
    cleaned_df, report = cleaner.clean(sample_raw_df)

    assert report.raw_rows > 450  # includes injected duplicates
    assert report.duplicates_removed > 0
    assert report.missing_values_imputed > 0
    assert cleaned_df.isna().sum().sum() == 0
    assert cleaned_df["customerID"].is_unique
    assert set(cleaned_df["ChurnFlag"].unique()).issubset({0, 1})
    assert pd.api.types.is_numeric_dtype(cleaned_df["TotalCharges"])
    assert pd.api.types.is_numeric_dtype(cleaned_df["MonthlyCharges"])


def test_cleaner_raises_on_missing_required_columns(sample_raw_df):
    bad_df = sample_raw_df.drop(columns=["MonthlyCharges"])
    cleaner = TelecomDataCleaner()
    with pytest.raises(ValueError, match="Missing required columns"):
        cleaner.clean(bad_df)
