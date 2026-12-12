"""Segment-level churn rate and high-risk revenue driver analytics."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import pandas as pd

from churn_system.logging_utils import get_logger

logger = get_logger(__name__)

SEGMENT_DIMENSIONS: List[str] = [
    "Contract",
    "tenure_group",
    "InternetService",
    "PaymentMethod",
    "monthly_revenue_tier",
]


def _segment_breakdown(df: pd.DataFrame, group_col: str) -> List[Dict[str, Any]]:
    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            customers=("customerID", "count"),
            churned=("ChurnFlag", "sum"),
            churn_rate=("ChurnFlag", "mean"),
            avg_churn_prob=("churn_probability", "mean"),
            monthly_revenue=("MonthlyCharges", "sum"),
            revenue_at_risk=("monthly_revenue_at_risk", "sum"),
            high_risk_count=("risk_tier", lambda s: int((s == "High").sum())),
        )
        .reset_index()
    )

    records: List[Dict[str, Any]] = []
    for _, row in grouped.iterrows():
        records.append(
            {
                "segment": str(row[group_col]),
                "customers": int(row["customers"]),
                "churned": int(row["churned"]),
                "churn_rate_pct": round(float(row["churn_rate"]) * 100, 2),
                "avg_predicted_prob_pct": round(float(row["avg_churn_prob"]) * 100, 2),
                "monthly_revenue": round(float(row["monthly_revenue"]), 2),
                "revenue_at_risk": round(float(row["revenue_at_risk"]), 2),
                "high_risk_count": int(row["high_risk_count"]),
            }
        )

    return sorted(records, key=lambda item: item["churn_rate_pct"], reverse=True)


def compute_retention_analytics(
    scored_df: pd.DataFrame,
    metrics: Dict[str, Any],
    feature_importance_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute KPIs, segment churn rates, revenue-at-risk drivers, and retention playbooks."""
    total_customers = int(len(scored_df))
    churned_customers = int(scored_df["ChurnFlag"].sum())
    total_monthly_rev = float(scored_df["MonthlyCharges"].sum())
    total_rev_at_risk = float(scored_df["monthly_revenue_at_risk"].sum())

    high_risk_df = scored_df[scored_df["risk_tier"] == "High"]
    med_risk_df = scored_df[scored_df["risk_tier"] == "Medium"]

    kpis = {
        "total_customers": total_customers,
        "churned_customers": churned_customers,
        "overall_churn_rate_pct": round((churned_customers / max(total_customers, 1)) * 100, 2),
        "total_monthly_revenue": round(total_monthly_rev, 2),
        "monthly_revenue_at_risk": round(total_rev_at_risk, 2),
        "annualized_revenue_at_risk": round(total_rev_at_risk * 12.0, 2),
        "high_risk_customers": int(len(high_risk_df)),
        "medium_risk_customers": int(len(med_risk_df)),
        "high_risk_monthly_revenue": round(float(high_risk_df["MonthlyCharges"].sum()), 2),
    }

    segments: Dict[str, List[Dict[str, Any]]] = {
        dim: _segment_breakdown(scored_df, dim) for dim in SEGMENT_DIMENSIONS
    }

    # Senior vs Non-Senior breakdown
    senior_frame = scored_df.copy()
    senior_frame["SeniorStatus"] = senior_frame["SeniorCitizen"].map(
        {1: "Senior Citizen", 0: "Non-Senior"}
    )
    segments["SeniorStatus"] = _segment_breakdown(senior_frame, "SeniorStatus")

    # High-risk revenue driver matrix: Contract x InternetService x PaymentMethod
    driver_matrix = (
        scored_df.groupby(["Contract", "InternetService", "PaymentMethod"], dropna=False)
        .agg(
            customers=("customerID", "count"),
            churn_rate=("ChurnFlag", "mean"),
            avg_monthly_charge=("MonthlyCharges", "mean"),
            revenue_at_risk=("monthly_revenue_at_risk", "sum"),
            high_risk_customers=("risk_tier", lambda s: int((s == "High").sum())),
        )
        .reset_index()
    )
    driver_matrix = driver_matrix[driver_matrix["customers"] >= 20].sort_values(
        "revenue_at_risk", ascending=False
    )

    revenue_driver_segments = [
        {
            "contract": str(r["Contract"]),
            "internet_service": str(r["InternetService"]),
            "payment_method": str(r["PaymentMethod"]),
            "label": f"{r['Contract']} | {r['InternetService']} | {r['PaymentMethod']}",
            "customers": int(r["customers"]),
            "churn_rate_pct": round(float(r["churn_rate"]) * 100, 2),
            "avg_monthly_charge": round(float(r["avg_monthly_charge"]), 2),
            "revenue_at_risk": round(float(r["revenue_at_risk"]), 2),
            "high_risk_customers": int(r["high_risk_customers"]),
        }
        for _, r in driver_matrix.head(12).iterrows()
    ]

    # Retention playbook aggregation for High & Medium risk cohorts
    actionable = scored_df[scored_df["risk_tier"].isin(["High", "Medium"])]
    playbook_grouped = (
        actionable.groupby("retention_action")
        .agg(
            target_customers=("customerID", "count"),
            avg_churn_prob=("churn_probability", "mean"),
            monthly_revenue_at_risk=("monthly_revenue_at_risk", "sum"),
            high_risk_share=("risk_tier", lambda s: float((s == "High").mean())),
        )
        .reset_index()
        .sort_values("monthly_revenue_at_risk", ascending=False)
    )
    retention_playbook = [
        {
            "action": str(r["retention_action"]),
            "target_customers": int(r["target_customers"]),
            "avg_churn_prob_pct": round(float(r["avg_churn_prob"]) * 100, 1),
            "monthly_revenue_at_risk": round(float(r["monthly_revenue_at_risk"]), 2),
            "annualized_exposure": round(float(r["monthly_revenue_at_risk"]) * 12.0, 2),
            "high_risk_share_pct": round(float(r["high_risk_share"]) * 100, 1),
        }
        for _, r in playbook_grouped.iterrows()
    ]

    # Top 20 highest revenue-at-risk individual accounts
    top_accounts_df = scored_df.sort_values(
        ["monthly_revenue_at_risk", "churn_probability"], ascending=False
    ).head(20)
    top_risk_accounts = [
        {
            "customerID": str(r["customerID"]),
            "Contract": str(r["Contract"]),
            "InternetService": str(r["InternetService"]),
            "PaymentMethod": str(r["PaymentMethod"]),
            "tenure": int(r["tenure"]),
            "MonthlyCharges": round(float(r["MonthlyCharges"]), 2),
            "churn_probability_pct": round(float(r["churn_probability"]) * 100, 1),
            "risk_tier": str(r["risk_tier"]),
            "monthly_revenue_at_risk": round(float(r["monthly_revenue_at_risk"]), 2),
            "retention_action": str(r["retention_action"]),
        }
        for _, r in top_accounts_df.iterrows()
    ]

    feature_drivers = feature_importance_df.head(15).to_dict(orient="records")

    payload: Dict[str, Any] = {
        "kpis": kpis,
        "segments": segments,
        "revenue_driver_segments": revenue_driver_segments,
        "feature_drivers": feature_drivers,
        "retention_playbook": retention_playbook,
        "top_risk_accounts": top_risk_accounts,
        "model_evaluation": metrics,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Saved retention analytics summary to %s", output_path)

    return payload
