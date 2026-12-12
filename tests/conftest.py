"""Shared pytest fixtures."""

from pathlib import Path
import pytest
import yaml

from churn_system.data.generate_dataset import generate_telecom_dataset


@pytest.fixture(scope="session")
def sample_raw_df():
    """Return a deterministic 450-record synthetic telecom dataset with anomalies."""
    return generate_telecom_dataset(n_records=450, random_state=7, inject_anomalies=True)


@pytest.fixture()
def temp_project_config(tmp_path: Path) -> Path:
    """Create an isolated temporary YAML config for end-to-end tests."""
    config = {
        "project": {"name": "Test Churn System", "version": "1.0.0", "random_state": 42},
        "data": {
            "raw_path": str(tmp_path / "data" / "raw.csv"),
            "cleaned_path": str(tmp_path / "data" / "cleaned.csv"),
            "featured_path": str(tmp_path / "data" / "featured.csv"),
            "scored_path": str(tmp_path / "data" / "scored.csv"),
            "synthetic_records": 500,
            "target_column": "Churn",
            "id_column": "customerID",
        },
        "modeling": {
            "test_size": 0.20,
            "cv_folds": 3,
            "primary_metric": "recall",
            "high_risk_threshold": 0.65,
            "medium_risk_threshold": 0.35,
            "logistic_regression": {
                "C": 1.0,
                "max_iter": 500,
                "class_weight": "balanced",
                "solver": "lbfgs",
            },
            "random_forest": {
                "n_estimators": 40,
                "max_depth": 8,
                "min_samples_split": 5,
                "min_samples_leaf": 2,
                "class_weight": "balanced_subsample",
                "n_jobs": 1,
            },
        },
        "artifacts": {
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
            "metrics_path": str(tmp_path / "reports" / "metrics.json"),
            "segment_summary_path": str(tmp_path / "reports" / "segment_summary.json"),
            "feature_importance_path": str(tmp_path / "reports" / "feature_importance.csv"),
            "static_dashboard_path": str(tmp_path / "reports" / "churn_dashboard.html"),
        },
        "dashboard": {"host": "127.0.0.1", "port": 5055, "debug": False},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return cfg_path
