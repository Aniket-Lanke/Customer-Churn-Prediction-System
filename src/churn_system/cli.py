"""Command-line interface for running the Customer Churn Prediction System."""

import argparse
from pathlib import Path
from typing import Optional
import pandas as pd

from churn_system.config import load_config, resolve_path
from churn_system.dashboard.analytics import compute_retention_analytics
from churn_system.dashboard.app import create_app
from churn_system.dashboard.export_static import export_static_dashboard
from churn_system.data.cleaner import TelecomDataCleaner
from churn_system.data.generate_dataset import generate_telecom_dataset
from churn_system.features.engineering import engineer_features
from churn_system.logging_utils import get_logger
from churn_system.models.train import ChurnModelTrainer

logger = get_logger(__name__)


def run_pipeline(config_path: Optional[Path] = None, skip_generate: bool = False) -> None:
    """Run cleaning, feature engineering, training, evaluation, and dashboard export."""
    config = load_config(config_path)
    root = Path(config["_project_root"])

    raw_path = resolve_path(config["data"]["raw_path"], root)
    cleaned_path = resolve_path(config["data"]["cleaned_path"], root)
    featured_path = resolve_path(config["data"]["featured_path"], root)
    scored_path = resolve_path(config["data"]["scored_path"], root)

    models_dir = resolve_path(config["artifacts"]["models_dir"], root)
    metrics_path = resolve_path(config["artifacts"]["metrics_path"], root)
    fi_path = resolve_path(config["artifacts"]["feature_importance_path"], root)
    summary_path = resolve_path(config["artifacts"]["segment_summary_path"], root)
    static_html_path = resolve_path(config["artifacts"]["static_dashboard_path"], root)

    if not skip_generate or not raw_path.exists():
        generate_telecom_dataset(
            n_records=int(config["data"]["synthetic_records"]),
            random_state=int(config["project"]["random_state"]),
            output_path=raw_path,
            inject_anomalies=True,
        )

    raw_df = pd.read_csv(raw_path)
    cleaner = TelecomDataCleaner(
        id_col=config["data"]["id_column"],
        target_col=config["data"]["target_column"],
    )
    cleaned_df, _ = cleaner.clean(raw_df)
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)

    featured_df = engineer_features(cleaned_df)
    featured_path.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_csv(featured_path, index=False)

    trainer = ChurnModelTrainer(config)
    metrics_payload, scored_df = trainer.train_and_evaluate(
        featured_df=featured_df,
        models_dir=models_dir,
        metrics_path=metrics_path,
        feature_importance_path=fi_path,
        scored_output_path=scored_path,
    )

    fi_df = pd.read_csv(fi_path)
    analytics_payload = compute_retention_analytics(
        scored_df=scored_df,
        metrics=metrics_payload,
        feature_importance_df=fi_df,
        output_path=summary_path,
    )
    export_static_dashboard(analytics_payload, static_html_path)
    logger.info("Pipeline execution complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Customer Churn Prediction System CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser("generate-data", help="Generate raw 7k+ telecom churn CSV")
    gen_parser.add_argument("--config", type=Path, default=None)

    run_parser = subparsers.add_parser(
        "run-all", help="Run full cleaning, training, and dashboard pipeline"
    )
    run_parser.add_argument("--config", type=Path, default=None)
    run_parser.add_argument("--use-existing-raw", action="store_true")

    serve_parser = subparsers.add_parser(
        "serve", help="Start interactive Flask retention dashboard"
    )
    serve_parser.add_argument("--config", type=Path, default=None)
    serve_parser.add_argument("--host", type=str, default=None)
    serve_parser.add_argument("--port", type=int, default=None)

    args = parser.parse_args()

    if args.command == "generate-data":
        cfg = load_config(args.config)
        root = Path(cfg["_project_root"])
        generate_telecom_dataset(
            n_records=int(cfg["data"]["synthetic_records"]),
            random_state=int(cfg["project"]["random_state"]),
            output_path=resolve_path(cfg["data"]["raw_path"], root),
            inject_anomalies=True,
        )
    elif args.command == "run-all":
        run_pipeline(config_path=args.config, skip_generate=args.use_existing_raw)
    elif args.command == "serve":
        cfg = load_config(args.config)
        app = create_app(args.config)
        host = args.host or cfg["dashboard"]["host"]
        port = args.port or int(cfg["dashboard"]["port"])
        app.run(host=host, port=port, debug=bool(cfg["dashboard"]["debug"]))


if __name__ == "__main__":
    main()
