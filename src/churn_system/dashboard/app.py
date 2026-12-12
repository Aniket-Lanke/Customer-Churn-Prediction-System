"""Flask web application and REST API for the Churn Retention Dashboard."""

from pathlib import Path
from typing import Any, Dict, Optional
import json
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from churn_system.config import load_config, resolve_path
from churn_system.features.engineering import engineer_features, get_model_feature_columns
from churn_system.models.train import assign_risk_tier, recommend_retention_action


def _default_customer_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    defaults = {
        "customerID": payload.get("customerID", "NEW-CUSTOMER"),
        "gender": payload.get("gender", "Female"),
        "SeniorCitizen": int(payload.get("SeniorCitizen", 0)),
        "Partner": payload.get("Partner", "No"),
        "Dependents": payload.get("Dependents", "No"),
        "tenure": int(payload.get("tenure", 3)),
        "PhoneService": payload.get("PhoneService", "Yes"),
        "MultipleLines": payload.get("MultipleLines", "No"),
        "InternetService": payload.get("InternetService", "Fiber optic"),
        "OnlineSecurity": payload.get("OnlineSecurity", "No"),
        "OnlineBackup": payload.get("OnlineBackup", "No"),
        "DeviceProtection": payload.get("DeviceProtection", "No"),
        "TechSupport": payload.get("TechSupport", "No"),
        "StreamingTV": payload.get("StreamingTV", "Yes"),
        "StreamingMovies": payload.get("StreamingMovies", "Yes"),
        "Contract": payload.get("Contract", "Month-to-month"),
        "PaperlessBilling": payload.get("PaperlessBilling", "Yes"),
        "PaymentMethod": payload.get("PaymentMethod", "Electronic check"),
        "MonthlyCharges": float(payload.get("MonthlyCharges", 89.5)),
    }
    if "TotalCharges" in payload and payload["TotalCharges"] not in (None, ""):
        defaults["TotalCharges"] = float(payload["TotalCharges"])
    else:
        defaults["TotalCharges"] = round(defaults["tenure"] * defaults["MonthlyCharges"], 2)
    return defaults


def create_app(config_path: Optional[Path] = None) -> Flask:
    """Create and configure the Flask dashboard application."""
    config = load_config(config_path)
    root = Path(config["_project_root"])
    template_dir = Path(__file__).resolve().parent / "templates"

    app = Flask(__name__, template_folder=str(template_dir))
    CORS(app)

    summary_path = resolve_path(config["artifacts"]["segment_summary_path"], root)
    best_model_path = resolve_path(config["artifacts"]["models_dir"], root) / "best_model.joblib"

    def _load_summary() -> Dict[str, Any]:
        if not summary_path.exists():
            return {}
        with summary_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def _load_model():
        if not best_model_path.exists():
            return None
        return joblib.load(best_model_path)

    @app.route("/", methods=["GET"])
    def index():
        summary = _load_summary()
        return render_template("index.html", analytics_data=summary, static_mode=False)

    @app.route("/api/health", methods=["GET"])
    def health():
        summary = _load_summary()
        return jsonify(
            {
                "status": "ok",
                "analytics_ready": bool(summary),
                "model_ready": best_model_path.exists(),
                "best_model": summary.get("model_evaluation", {}).get("best_model_name", "unknown"),
            }
        )

    @app.route("/api/analytics", methods=["GET"])
    def get_analytics():
        summary = _load_summary()
        if not summary:
            return jsonify({"error": "Analytics summary not generated. Run pipeline first."}), 404
        return jsonify(summary)

    @app.route("/api/predict", methods=["POST"])
    def predict_customer():
        model = _load_model()
        if model is None:
            return jsonify({"error": "Trained model not found. Run training pipeline first."}), 503

        raw_payload = request.get_json(silent=True)
        if not isinstance(raw_payload, dict):
            return jsonify({"error": "JSON request body is required."}), 400

        try:
            normalized = _default_customer_payload(raw_payload)
            df = pd.DataFrame([normalized])
            featured = engineer_features(df)
            num_cols, cat_cols = get_model_feature_columns()
            prob = float(model.predict_proba(featured[num_cols + cat_cols])[:, 1][0])
        except (ValueError, TypeError, KeyError) as exc:
            return jsonify({"error": f"Invalid customer input: {exc}"}), 400

        high_cut = float(config["modeling"]["high_risk_threshold"])
        med_cut = float(config["modeling"]["medium_risk_threshold"])
        risk_tier = assign_risk_tier(prob, high_threshold=high_cut, medium_threshold=med_cut)

        row_series = featured.iloc[0].copy()
        row_series["risk_tier"] = risk_tier
        action = recommend_retention_action(row_series)
        rev_at_risk = round(float(normalized["MonthlyCharges"]) * prob, 2)

        return jsonify(
            {
                "customerID": normalized["customerID"],
                "churn_probability": round(prob, 4),
                "churn_probability_pct": round(prob * 100, 1),
                "predicted_churn": int(prob >= 0.5),
                "risk_tier": risk_tier,
                "monthly_revenue_at_risk": rev_at_risk,
                "annualized_revenue_at_risk": round(rev_at_risk * 12.0, 2),
                "retention_action": action,
            }
        )

    return app
