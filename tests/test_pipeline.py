"""Integration tests for training, evaluation, and full pipeline execution."""

import json
from pathlib import Path

from churn_system.cli import run_pipeline
from churn_system.config import load_config


def test_end_to_end_pipeline_creates_all_artifacts(temp_project_config: Path):
    run_pipeline(config_path=temp_project_config, skip_generate=False)
    cfg = load_config(temp_project_config)

    assert Path(cfg["data"]["raw_path"]).exists()
    assert Path(cfg["data"]["cleaned_path"]).exists()
    assert Path(cfg["data"]["scored_path"]).exists()
    assert Path(cfg["artifacts"]["models_dir"], "logistic_regression.joblib").exists()
    assert Path(cfg["artifacts"]["models_dir"], "random_forest.joblib").exists()
    assert Path(cfg["artifacts"]["models_dir"], "best_model.joblib").exists()
    assert Path(cfg["artifacts"]["feature_importance_path"]).exists()
    assert Path(cfg["artifacts"]["static_dashboard_path"]).exists()

    metrics = json.loads(Path(cfg["artifacts"]["metrics_path"]).read_text(encoding="utf-8"))
    for model_key in ("logistic_regression", "random_forest"):
        test_metrics = metrics["models"][model_key]["test_metrics"]
        assert 0.0 <= test_metrics["precision"] <= 1.0
        assert 0.0 <= test_metrics["recall"] <= 1.0
        assert 0.0 <= test_metrics["roc_auc"] <= 1.0
