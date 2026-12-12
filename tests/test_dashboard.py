"""Tests for Flask dashboard routes and real-time /api/predict scoring."""

from pathlib import Path

from churn_system.cli import run_pipeline
from churn_system.dashboard.app import create_app


def test_dashboard_routes_and_prediction_api(temp_project_config: Path):
    run_pipeline(config_path=temp_project_config, skip_generate=False)
    app = create_app(config_path=temp_project_config)
    client = app.test_client()

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["model_ready"] is True

    analytics_resp = client.get("/api/analytics")
    assert analytics_resp.status_code == 200
    analytics = analytics_resp.get_json()
    assert "kpis" in analytics
    assert "segments" in analytics
    assert "revenue_driver_segments" in analytics

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert b"Customer Churn Prediction" in html_resp.data

    pred_resp = client.post(
        "/api/predict",
        json={
            "Contract": "Month-to-month",
            "tenure": 2,
            "MonthlyCharges": 95.0,
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "TechSupport": "No",
            "PaymentMethod": "Electronic check",
        },
    )
    assert pred_resp.status_code == 200
    pred_json = pred_resp.get_json()
    assert 0.0 <= pred_json["churn_probability"] <= 1.0
    assert pred_json["risk_tier"] in {"High", "Medium", "Low"}
    assert pred_json["retention_action"]
