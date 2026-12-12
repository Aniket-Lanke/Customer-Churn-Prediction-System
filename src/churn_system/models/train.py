"""Scikit-learn training pipeline for Logistic Regression and Random Forest churn models."""

from pathlib import Path
from typing import Any, Dict, Tuple
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_system.features.engineering import get_model_feature_columns
from churn_system.logging_utils import get_logger
from churn_system.models.evaluate import evaluate_classifier, extract_feature_importance

logger = get_logger(__name__)


def build_preprocessor() -> ColumnTransformer:
    """Create Scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_features, categorical_features = get_model_feature_columns()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def assign_risk_tier(
    probability: float,
    high_threshold: float = 0.65,
    medium_threshold: float = 0.35,
) -> str:
    """Map churn probability into actionable retention risk tiers."""
    if probability >= high_threshold:
        return "High"
    if probability >= medium_threshold:
        return "Medium"
    return "Low"


def recommend_retention_action(row: pd.Series) -> str:
    """Generate targeted retention recommendation based on customer drivers."""
    risk = row.get("risk_tier", "Low")
    if risk == "Low":
        return "Standard lifecycle nurture & loyalty check-in"

    contract = row.get("Contract", "")
    internet = row.get("InternetService", "")
    security = row.get("OnlineSecurity", "")
    payment = row.get("PaymentMethod", "")
    tenure = float(row.get("tenure", 0))

    if contract == "Month-to-month" and internet == "Fiber optic" and security != "Yes":
        return "Offer 12-month contract discount + complimentary Online Security bundle"
    if contract == "Month-to-month" and tenure <= 12:
        return "Early-tenure concierge onboarding + 1-year loyalty rate lock"
    if payment == "Electronic check":
        return "Incentivize Auto-Pay enrollment ($5/mo credit for 6 months)"
    if float(row.get("MonthlyCharges", 0)) >= 80.0:
        return "Proactive account review & tiered bundle optimization"
    return "Targeted retention outreach with multi-service discount"


class ChurnModelTrainer:
    """Trains, evaluates, selects, and persists telecom churn prediction models."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.random_state = int(config["project"]["random_state"])
        self.modeling_cfg = config["modeling"]

    def _build_logistic_pipeline(self) -> Pipeline:
        lr_cfg = self.modeling_cfg["logistic_regression"]
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        C=float(lr_cfg["C"]),
                        max_iter=int(lr_cfg["max_iter"]),
                        class_weight=lr_cfg["class_weight"],
                        solver=lr_cfg["solver"],
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def _build_random_forest_pipeline(self) -> Pipeline:
        rf_cfg = self.modeling_cfg["random_forest"]
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=int(rf_cfg["n_estimators"]),
                        max_depth=int(rf_cfg["max_depth"]),
                        min_samples_split=int(rf_cfg["min_samples_split"]),
                        min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
                        class_weight=rf_cfg["class_weight"],
                        n_jobs=int(rf_cfg.get("n_jobs", -1)),
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def train_and_evaluate(
        self,
        featured_df: pd.DataFrame,
        models_dir: Path,
        metrics_path: Path,
        feature_importance_path: Path,
        scored_output_path: Path,
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """Train Logistic Regression and Random Forest, evaluate, and score customers."""
        numeric_features, categorical_features = get_model_feature_columns()
        feature_cols = numeric_features + categorical_features

        x = featured_df[feature_cols]
        y = featured_df["ChurnFlag"].astype(int)

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=float(self.modeling_cfg["test_size"]),
            stratify=y,
            random_state=self.random_state,
        )

        lr_pipeline = self._build_logistic_pipeline()
        rf_pipeline = self._build_random_forest_pipeline()

        logger.info("Training Logistic Regression classifier on %d records...", len(x_train))
        lr_pipeline.fit(x_train, y_train)

        logger.info("Training Random Forest classifier on %d records...", len(x_train))
        rf_pipeline.fit(x_train, y_train)

        cv_folds = int(self.modeling_cfg["cv_folds"])
        lr_eval = evaluate_classifier(
            "Logistic Regression",
            lr_pipeline,
            x_train,
            y_train,
            x_test,
            y_test,
            cv_folds=cv_folds,
            random_state=self.random_state,
        )
        rf_eval = evaluate_classifier(
            "Random Forest",
            rf_pipeline,
            x_train,
            y_train,
            x_test,
            y_test,
            cv_folds=cv_folds,
            random_state=self.random_state,
        )

        primary_metric = self.modeling_cfg.get("primary_metric", "recall")
        lr_score = lr_eval["test_metrics"][primary_metric]
        rf_score = rf_eval["test_metrics"][primary_metric]

        # Select champion model based on primary metric, breaking ties with F1
        if (rf_score, rf_eval["test_metrics"]["f1_score"]) >= (
            lr_score,
            lr_eval["test_metrics"]["f1_score"],
        ):
            best_key = "random_forest"
            best_name = "Random Forest"
            best_pipeline = rf_pipeline
        else:
            best_key = "logistic_regression"
            best_name = "Logistic Regression"
            best_pipeline = lr_pipeline

        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(lr_pipeline, models_dir / "logistic_regression.joblib")
        joblib.dump(rf_pipeline, models_dir / "random_forest.joblib")
        joblib.dump(best_pipeline, models_dir / "best_model.joblib")

        importance_df = extract_feature_importance(lr_pipeline, rf_pipeline, top_n=20)
        feature_importance_path.parent.mkdir(parents=True, exist_ok=True)
        importance_df.to_csv(feature_importance_path, index=False)

        # Score all customers for retention analytics dashboard
        scored_df = featured_df.copy()
        probs = best_pipeline.predict_proba(x)[:, 1]
        high_cut = float(self.modeling_cfg["high_risk_threshold"])
        med_cut = float(self.modeling_cfg["medium_risk_threshold"])

        scored_df["churn_probability"] = probs.round(4)
        scored_df["predicted_churn"] = (probs >= 0.5).astype(int)
        scored_df["risk_tier"] = [
            assign_risk_tier(p, high_threshold=high_cut, medium_threshold=med_cut) for p in probs
        ]
        scored_df["monthly_revenue_at_risk"] = (
            scored_df["MonthlyCharges"] * scored_df["churn_probability"]
        ).round(2)
        scored_df["retention_action"] = scored_df.apply(recommend_retention_action, axis=1)

        scored_output_path.parent.mkdir(parents=True, exist_ok=True)
        scored_df.to_csv(scored_output_path, index=False)

        metrics_payload: Dict[str, Any] = {
            "dataset_summary": {
                "total_records": int(len(featured_df)),
                "train_records": int(len(x_train)),
                "test_records": int(len(x_test)),
                "churn_rate": round(float(y.mean()), 4),
            },
            "selection_criterion": primary_metric,
            "best_model_key": best_key,
            "best_model_name": best_name,
            "models": {
                "logistic_regression": lr_eval,
                "random_forest": rf_eval,
            },
        }

        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("w", encoding="utf-8") as fh:
            json.dump(metrics_payload, fh, indent=2)

        logger.info(
            "LR -> Precision: %.3f, Recall: %.3f, F1: %.3f, ROC-AUC: %.3f",
            lr_eval["test_metrics"]["precision"],
            lr_eval["test_metrics"]["recall"],
            lr_eval["test_metrics"]["f1_score"],
            lr_eval["test_metrics"]["roc_auc"],
        )
        logger.info(
            "RF -> Precision: %.3f, Recall: %.3f, F1: %.3f, ROC-AUC: %.3f",
            rf_eval["test_metrics"]["precision"],
            rf_eval["test_metrics"]["recall"],
            rf_eval["test_metrics"]["f1_score"],
            rf_eval["test_metrics"]["roc_auc"],
        )
        logger.info(
            "Champion model: %s | Scored records saved to %s", best_name, scored_output_path
        )

        return metrics_payload, scored_df
