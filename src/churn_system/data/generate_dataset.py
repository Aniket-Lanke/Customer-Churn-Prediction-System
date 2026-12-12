"""Deterministic synthetic generator for 7k+ telecom churn records.

Produces a realistic Telco Customer Churn dataset including common real-world
data quality anomalies (whitespace-encoded missing values, duplicate IDs,
inconsistent string formatting, and occasional NaNs) for the cleaning pipeline.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from churn_system.logging_utils import get_logger

logger = get_logger(__name__)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _random_customer_id(rng: np.random.Generator) -> str:
    letters = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), 5))
    return f"{rng.integers(1000, 9999)}-{letters}"


def generate_telecom_dataset(
    n_records: int = 7043,
    random_state: int = 42,
    output_path: Optional[Path] = None,
    inject_anomalies: bool = True,
) -> pd.DataFrame:
    """Generate a realistic telecom churn dataset with optional dirty records."""
    rng = np.random.default_rng(random_state)

    customer_ids = [_random_customer_id(rng) for _ in range(n_records)]
    # Ensure unique base IDs
    seen = set()
    unique_ids = []
    for idx in range(n_records):
        cid = customer_ids[idx]
        while cid in seen:
            cid = _random_customer_id(rng)
        seen.add(cid)
        unique_ids.append(cid)

    gender = rng.choice(["Male", "Female"], size=n_records, p=[0.505, 0.495])
    senior_citizen = rng.choice([0, 1], size=n_records, p=[0.838, 0.162])
    partner = rng.choice(["Yes", "No"], size=n_records, p=[0.483, 0.517])
    dependents = np.where(
        partner == "Yes",
        rng.choice(["Yes", "No"], size=n_records, p=[0.45, 0.55]),
        rng.choice(["Yes", "No"], size=n_records, p=[0.16, 0.84]),
    )

    # Contract types drive tenure and churn strongly
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_records,
        p=[0.55, 0.21, 0.24],
    )

    tenure = np.zeros(n_records, dtype=int)
    m2m_mask = contract == "Month-to-month"
    one_yr_mask = contract == "One year"
    two_yr_mask = contract == "Two year"

    tenure[m2m_mask] = rng.integers(0, 42, size=m2m_mask.sum())
    tenure[one_yr_mask] = rng.integers(6, 66, size=one_yr_mask.sum())
    tenure[two_yr_mask] = rng.integers(18, 73, size=two_yr_mask.sum())

    phone_service = rng.choice(["Yes", "No"], size=n_records, p=[0.903, 0.097])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_records, p=[0.467, 0.533]),
    )

    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_records,
        p=[0.44, 0.344, 0.216],
    )

    def _addon(prob_yes: float) -> np.ndarray:
        vals = rng.choice(["Yes", "No"], size=n_records, p=[prob_yes, 1.0 - prob_yes])
        return np.where(internet_service == "No", "No internet service", vals)

    online_security = _addon(0.36)
    online_backup = _addon(0.44)
    device_protection = _addon(0.44)
    tech_support = _addon(0.37)
    streaming_tv = _addon(0.49)
    streaming_movies = _addon(0.50)

    paperless_billing = np.where(
        internet_service == "Fiber optic",
        rng.choice(["Yes", "No"], size=n_records, p=[0.74, 0.26]),
        rng.choice(["Yes", "No"], size=n_records, p=[0.49, 0.51]),
    )

    payment_probs = np.where(contract == "Month-to-month", 0, 1)
    payment_method = np.empty(n_records, dtype=object)
    m2m_pay = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    lt_pay = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    payment_method[payment_probs == 0] = rng.choice(
        m2m_pay, size=(payment_probs == 0).sum(), p=[0.46, 0.24, 0.15, 0.15]
    )
    payment_method[payment_probs == 1] = rng.choice(
        lt_pay, size=(payment_probs == 1).sum(), p=[0.18, 0.21, 0.31, 0.30]
    )

    # Pricing structure aligned with services
    monthly_charges = np.full(n_records, 20.0)
    monthly_charges += np.where(phone_service == "Yes", 5.0, -5.0)
    monthly_charges += np.where(multiple_lines == "Yes", 6.5, 0.0)
    monthly_charges += np.where(internet_service == "DSL", 25.0, 0.0)
    monthly_charges += np.where(internet_service == "Fiber optic", 50.0, 0.0)
    for addon_col, price in [
        (online_security, 5.5),
        (online_backup, 5.5),
        (device_protection, 6.0),
        (tech_support, 6.0),
        (streaming_tv, 10.0),
        (streaming_movies, 10.0),
    ]:
        monthly_charges += np.where(addon_col == "Yes", price, 0.0)

    monthly_charges += rng.normal(0.0, 3.2, size=n_records)
    monthly_charges = np.round(np.clip(monthly_charges, 18.25, 118.75), 2)

    total_charges_num = np.round(
        np.where(
            tenure == 0,
            0.0,
            tenure * monthly_charges * rng.uniform(0.96, 1.04, size=n_records),
        ),
        2,
    )

    # Realistic logistic churn log-odds
    logit = np.full(n_records, -1.65)
    logit += np.where(contract == "Month-to-month", 1.35, 0.0)
    logit += np.where(contract == "Two year", -1.25, 0.0)
    logit += np.where(internet_service == "Fiber optic", 0.85, 0.0)
    logit += np.where(internet_service == "No", -0.95, 0.0)
    logit += np.where(payment_method == "Electronic check", 0.65, 0.0)
    logit += np.where(paperless_billing == "Yes", 0.32, 0.0)
    logit += np.where(senior_citizen == 1, 0.28, 0.0)
    logit += np.where(online_security == "Yes", -0.45, 0.0)
    logit += np.where(tech_support == "Yes", -0.42, 0.0)
    logit += np.where(partner == "Yes", -0.18, 0.0)
    logit += np.where(dependents == "Yes", -0.22, 0.0)
    logit += -0.036 * tenure
    logit += 0.012 * (monthly_charges - 60.0)
    logit += rng.normal(0.0, 0.35, size=n_records)

    churn_prob = _sigmoid(logit)
    churn_flag = rng.binomial(1, churn_prob)
    churn = np.where(churn_flag == 1, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": unique_ids,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges_num.astype(str),
            "Churn": churn,
        }
    )

    if inject_anomalies:
        # 1. Whitespace-only strings in TotalCharges for tenure==0 (classic telecom dirty data)
        zero_tenure_idx = df.index[df["tenure"] == 0]
        if len(zero_tenure_idx) > 0:
            df.loc[zero_tenure_idx, "TotalCharges"] = " "

        # 2. Random missing values across numeric & categorical fields
        miss_total = rng.choice(df.index, size=min(18, len(df)), replace=False)
        df.loc[miss_total, "TotalCharges"] = np.nan

        miss_monthly = rng.choice(df.index, size=min(12, len(df)), replace=False)
        df.loc[miss_monthly, "MonthlyCharges"] = np.nan

        miss_tenure = rng.choice(df.index, size=min(10, len(df)), replace=False)
        df.loc[miss_tenure, "tenure"] = np.nan

        miss_pay = rng.choice(df.index, size=min(14, len(df)), replace=False)
        df.loc[miss_pay, "PaymentMethod"] = np.nan

        # 3. Leading/trailing whitespace and inconsistent casing
        dirty_case_idx = rng.choice(df.index, size=min(25, len(df)), replace=False)
        df.loc[dirty_case_idx, "Contract"] = (
            df.loc[dirty_case_idx, "Contract"].astype(str).str.lower() + "  "
        )

        # 4. Duplicate customer records (15 rows) to verify deduplication
        dup_rows = df.sample(n=min(15, len(df)), random_state=random_state)
        df = pd.concat([df, dup_rows], ignore_index=True)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info("Generated dataset with %d rows saved to %s", len(df), output_path)

    return df
