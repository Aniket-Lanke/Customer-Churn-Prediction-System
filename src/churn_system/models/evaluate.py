"""Classifier evaluation with precision/recall focus and feature importance extraction."""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline


def evaluate_classifier(
    model_name: str,
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    cv_folds: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Evaluate a fitted Scikit-learn classifier using precision, recall, and AUC metrics."""
    y_pred = pipeline.predict(x_test)
    y_prob = pipeline.predict_proba(x_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # Cross-validation on training set for stability assessment
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cv_results = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring=["precision", "recall", "f1", "roc_auc"],
        n_jobs=1,
    )

    # Precision-Recall curve downsampled for clean JSON reporting
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    step = max(1, len(thresholds) // 30)
    pr_curve = [
        {
            "threshold": round(float(thresholds[i]), 4),
            "precision": round(float(precisions[i]), 4),
            "recall": round(float(recalls[i]), 4),
        }
        for i in range(0, len(thresholds), step)
    ]

    # Threshold trade-off summary at key operational cutoffs
    threshold_analysis: List[Dict[str, float]] = []
    for cutoff in (0.30, 0.40, 0.50, 0.60, 0.70):
        pred_at_cut = (y_prob >= cutoff).astype(int)
        threshold_analysis.append(
            {
                "threshold": cutoff,
                "precision": round(float(precision_score(y_test, pred_at_cut, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred_at_cut, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, pred_at_cut, zero_division=0)), 4),
                "flagged_customers": int(pred_at_cut.sum()),
            }
        )

    return {
        "model_name": model_name,
        "test_metrics": {
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        },
        "cv_metrics": {
            "precision_mean": round(float(np.mean(cv_results["test_precision"])), 4),
            "recall_mean": round(float(np.mean(cv_results["test_recall"])), 4),
            "f1_mean": round(float(np.mean(cv_results["test_f1"])), 4),
            "roc_auc_mean": round(float(np.mean(cv_results["test_roc_auc"])), 4),
        },
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Retained", "Churned"], output_dict=True
        ),
        "threshold_analysis": threshold_analysis,
        "pr_curve": pr_curve,
    }


def extract_feature_importance(
    lr_pipeline: Pipeline,
    rf_pipeline: Pipeline,
    top_n: int = 20,
) -> pd.DataFrame:
    """Extract aligned feature importance from Logistic Regression and Random Forest."""
    preprocessor = lr_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    lr_clf = lr_pipeline.named_steps["classifier"]
    rf_clf = rf_pipeline.named_steps["classifier"]

    lr_coefs = lr_clf.coef_[0]
    rf_importances = rf_clf.feature_importances_

    df = pd.DataFrame(
        {
            "feature": [name.replace("num__", "").replace("cat__", "") for name in feature_names],
            "lr_coefficient": np.round(lr_coefs, 4),
            "lr_abs_importance": np.round(np.abs(lr_coefs), 4),
            "rf_importance": np.round(rf_importances, 4),
        }
    )

    # Normalize each to [0, 1] for combined driver ranking
    max_lr = df["lr_abs_importance"].max() or 1.0
    max_rf = df["rf_importance"].max() or 1.0
    df["combined_driver_score"] = np.round(
        0.5 * (df["lr_abs_importance"] / max_lr) + 0.5 * (df["rf_importance"] / max_rf),
        4,
    )
    df["direction"] = np.where(
        df["lr_coefficient"] >= 0, "Increases Churn Risk", "Reduces Churn Risk"
    )

    return (
        df.sort_values("combined_driver_score", ascending=False).head(top_n).reset_index(drop=True)
    )
