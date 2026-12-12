"""Unit tests for feature engineering module."""

from churn_system.data.cleaner import TelecomDataCleaner
from churn_system.features.engineering import engineer_features, get_model_feature_columns


def test_engineer_features_adds_expected_columns(sample_raw_df):
    cleaned_df, _ = TelecomDataCleaner().clean(sample_raw_df)
    featured_df = engineer_features(cleaned_df)

    num_cols, cat_cols = get_model_feature_columns()
    for col in num_cols + cat_cols:
        assert col in featured_df.columns
        assert featured_df[col].isna().sum() == 0

    assert (featured_df["avg_monthly_spend"] >= 0).all()
    assert (featured_df["service_count"] >= 0).all()
    assert set(featured_df["is_month_to_month"].unique()).issubset({0, 1})
    assert set(featured_df["is_fiber_no_security"].unique()).issubset({0, 1})
