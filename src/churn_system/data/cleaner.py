"""Data ingestion, validation, and cleaning pipeline for telecom churn records."""

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple
import pandas as pd

from churn_system.logging_utils import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

CANONICAL_VALUES: Dict[str, Dict[str, str]] = {
    "Contract": {
        "month-to-month": "Month-to-month",
        "one year": "One year",
        "two year": "Two year",
    },
    "InternetService": {
        "fiber optic": "Fiber optic",
        "dsl": "DSL",
        "no": "No",
    },
    "PaymentMethod": {
        "electronic check": "Electronic check",
        "mailed check": "Mailed check",
        "bank transfer (automatic)": "Bank transfer (automatic)",
        "credit card (automatic)": "Credit card (automatic)",
    },
}


@dataclass
class CleaningReport:
    """Summary statistics produced by the data cleaning pipeline."""

    raw_rows: int
    cleaned_rows: int
    duplicates_removed: int
    missing_values_imputed: int
    invalid_target_rows_dropped: int
    churn_positive_rate: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


class TelecomDataCleaner:
    """Cleans raw telecom customer churn records and handles missing values."""

    def __init__(self, id_col: str = "customerID", target_col: str = "Churn") -> None:
        self.id_col = id_col
        self.target_col = target_col

    def validate_schema(self, df: pd.DataFrame) -> None:
        """Ensure required columns exist in raw DataFrame."""
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in raw dataset: {missing}")

    def clean(self, raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
        """Clean raw telecom data: deduplicate, normalize strings, coerce types, impute."""
        self.validate_schema(raw_df)
        df = raw_df.copy()
        raw_rows = len(df)

        # Normalize string columns and convert blank whitespace to NaN
        obj_cols: List[str] = df.select_dtypes(include=["object", "string"]).columns.tolist()
        for col in obj_cols:
            df[col] = df[col].astype("string").str.strip()
            df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NULL": pd.NA})

        # Standardize canonical casing for key categorical fields
        for col, mapping in CANONICAL_VALUES.items():
            if col in df.columns:
                lowered = df[col].astype("string").str.lower()
                df[col] = lowered.map(lambda val: mapping.get(val, val) if pd.notna(val) else pd.NA)

        # Deduplicate on customerID keeping first valid record
        before_dedup = len(df)
        df = df.dropna(subset=[self.id_col]).drop_duplicates(subset=[self.id_col], keep="first")
        duplicates_removed = before_dedup - len(df)

        # Clean target column and drop rows with missing/invalid target
        before_target = len(df)
        df[self.target_col] = df[self.target_col].astype("string").str.strip().str.title()
        df = df[df[self.target_col].isin(["Yes", "No"])].copy()
        invalid_target_rows_dropped = before_target - len(df)
        df["ChurnFlag"] = (df[self.target_col] == "Yes").astype(int)

        # Coerce numeric columns
        numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Count missing values prior to imputation
        missing_before = int(df.isna().sum().sum())

        # Impute numeric columns with domain-aware logic
        df["tenure"] = df["tenure"].fillna(df["tenure"].median()).clip(lower=0).round().astype(int)

        # Impute MonthlyCharges using group median (InternetService & Contract), fallback global
        group_monthly = df.groupby(["InternetService", "Contract"])["MonthlyCharges"].transform(
            "median"
        )
        df["MonthlyCharges"] = (
            df["MonthlyCharges"]
            .fillna(group_monthly)
            .fillna(df["MonthlyCharges"].median())
            .clip(lower=0.0)
            .round(2)
        )

        # Impute TotalCharges: tenure * MonthlyCharges for missing or tenure==0 records
        computed_total = (df["tenure"] * df["MonthlyCharges"]).round(2)
        df["TotalCharges"] = df["TotalCharges"].fillna(computed_total).clip(lower=0.0).round(2)

        df["SeniorCitizen"] = df["SeniorCitizen"].fillna(0).astype(int).clip(0, 1)

        # Impute remaining categorical columns with mode
        categorical_cols = [
            c
            for c in df.columns
            if c not in numeric_cols + [self.id_col, self.target_col, "ChurnFlag"]
        ]
        for col in categorical_cols:
            if df[col].isna().any():
                mode_series = df[col].dropna().mode()
                fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
                df[col] = df[col].fillna(fill_val)
            df[col] = df[col].astype(str)

        missing_after = int(df.isna().sum().sum())
        imputed_count = max(0, missing_before - missing_after)

        df = df.reset_index(drop=True)
        churn_rate = float(df["ChurnFlag"].mean()) if len(df) > 0 else 0.0

        report = CleaningReport(
            raw_rows=raw_rows,
            cleaned_rows=len(df),
            duplicates_removed=duplicates_removed,
            missing_values_imputed=imputed_count,
            invalid_target_rows_dropped=invalid_target_rows_dropped,
            churn_positive_rate=round(churn_rate, 4),
        )
        logger.info(
            "Cleaned dataset: %d -> %d rows | duplicates=%d | imputed=%d | churn_rate=%.2f%%",
            report.raw_rows,
            report.cleaned_rows,
            report.duplicates_removed,
            report.missing_values_imputed,
            report.churn_positive_rate * 100,
        )
        return df, report
