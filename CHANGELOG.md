# Changelog

All notable changes to the Customer Churn Prediction System are documented in this file.

## [1.0.0] - 2026-12-10
### Added
- Reproducible 7,043+ record telecom customer churn dataset generator with realistic data anomalies.
- `TelecomDataCleaner` for schema validation, duplicate removal, whitespace normalization, and group-median/mode imputation.
- Feature engineering pipeline (`tenure_group`, `avg_monthly_spend`, `charge_delta`, `service_count`, `is_fiber_no_security`, `annualized_revenue`).
- Scikit-learn training and evaluation pipeline for `LogisticRegression` and `RandomForestClassifier` with Precision, Recall, F1, ROC-AUC, PR-AUC, 5-fold cross-validation, and threshold analysis.
- Retention analytics engine, Flask web dashboard (`/` + `/api/analytics` + `/api/predict`), and standalone static HTML dashboard export (`reports/churn_dashboard.html`).
- Project management documentation (`PROJECT_CHARTER.md`, `ARCHITECTURE.md`, `SPRINT_BOARD.md`), `pytest` suite, and GitHub Actions CI workflow.
