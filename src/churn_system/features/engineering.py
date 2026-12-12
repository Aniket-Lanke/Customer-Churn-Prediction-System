"""Feature engineering pipeline for telecom customer churn prediction."""

from typing import List, Tuple
import numpy as np
import pandas as pd

from churn_system.logging_utils import get_logger

logger = get_logger(__name__)

ADDON_COLUMNS: Tuple[str, ...] = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

SECURITY_COLUMNS: Tuple[str, ...] = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
)

NUMERIC_FEATURES: List[str] = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "charge_delta",
    "service_count",
    "security_support_count",
    "has_security_bundle",
    "is_month_to_month",
    "is_electronic_check",
    "is_fiber_no_security",
    "annualized_revenue",
]

CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
    "monthly_revenue_tier",
]


def _assign_tenure_group(tenure: pd.Series) -> pd.Series:
    bins = [-1, 6, 12, 24, 48, 1000]
    labels = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]
    return pd.cut(tenure, bins=bins, labels=labels).astype(str)


def _assign_revenue_tier(monthly_charges: pd.Series) -> pd.Series:
    bins = [-0.01, 35.0, 70.0, 95.0, 10000.0]
    labels = ["Low (<$35)", "Medium ($35-$70)", "High ($70-$95)", "Premium ($95+)"]
    return pd.cut(monthly_charges, bins=bins, labels=labels).astype(str)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific behavioral, tenure, and revenue features."""
    featured = df.copy()

    effective_tenure = np.maximum(featured["tenure"].astype(float), 1.0)
    featured["avg_monthly_spend"] = (
        featured["TotalCharges"].astype(float) / effective_tenure
    ).round(2)
    featured["charge_delta"] = (
        featured["MonthlyCharges"].astype(float) - featured["avg_monthly_spend"]
    ).round(2)

    featured["service_count"] = sum((featured[col] == "Yes").astype(int) for col in ADDON_COLUMNS)
    featured["security_support_count"] = sum(
        (featured[col] == "Yes").astype(int) for col in SECURITY_COLUMNS
    )
    featured["has_security_bundle"] = (
        (featured["OnlineSecurity"] == "Yes") & (featured["TechSupport"] == "Yes")
    ).astype(int)
    featured["is_month_to_month"] = (featured["Contract"] == "Month-to-month").astype(int)
    featured["is_electronic_check"] = (featured["PaymentMethod"] == "Electronic check").astype(int)
    featured["is_fiber_no_security"] = (
        (featured["InternetService"] == "Fiber optic") & (featured["OnlineSecurity"] != "Yes")
    ).astype(int)
    featured["annualized_revenue"] = (featured["MonthlyCharges"].astype(float) * 12.0).round(2)

    featured["tenure_group"] = _assign_tenure_group(featured["tenure"])
    featured["monthly_revenue_tier"] = _assign_revenue_tier(featured["MonthlyCharges"])

    logger.debug(
        "Engineered features for %d records (%d columns)", len(featured), featured.shape[1]
    )
    return featured


def get_model_feature_columns() -> Tuple[List[str], List[str]]:
    """Return numeric and categorical feature lists used by the Scikit-learn pipeline."""
    return list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)
