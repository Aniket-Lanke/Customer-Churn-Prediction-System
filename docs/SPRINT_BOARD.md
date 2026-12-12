# Agile Sprint Board & Project Management

## Release Roadmap
- **v1.0.0 (Current Release)**: End-to-end ML pipeline (7k+ records), Logistic Regression & Random Forest precision/recall evaluation, Flask & static HTML retention dashboard, full test suite & CI.
- **v1.1.0 (Planned)**: Hyperparameter optimization (GridSearchCV / Optuna), SHAP individual explanation endpoint, Docker containerization.
- **v2.0.0 (Backlog)**: Scheduled batch scoring automation, drift monitoring alerts, CRM retention webhook integration.

---

## Sprint 1: Data Engineering & Feature Pipeline
| ID | User Story | Priority | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| CHURN-101 | Reproducible 7,043+ telecom dataset generator with realistic dirty-data edge cases | High | Done | Generates 7k+ rows with whitespace `TotalCharges`, missing values, and duplicate IDs |
| CHURN-102 | Schema validation & missing value imputation (`TelecomDataCleaner`) | High | Done | Deduplicates IDs, normalizes strings, imputes numeric/categorical NaNs with zero nulls left |
| CHURN-103 | Domain-driven feature engineering (`engineer_features`) | High | Done | Adds `tenure_group`, `charge_delta`, `service_count`, `is_fiber_no_security`, `annualized_revenue` |

## Sprint 2: Modeling & Precision/Recall Evaluation
| ID | User Story | Priority | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| CHURN-201 | Scikit-learn preprocessing + Logistic Regression & Random Forest pipelines | High | Done | `ColumnTransformer` + balanced classifiers saved as `.joblib` artifacts |
| CHURN-202 | Precision, Recall, F1, PR-AUC, 5-Fold CV & threshold analysis | High | Done | `metrics.json` captures confusion matrices, PR curve points, and threshold cutoffs |
| CHURN-203 | Unified feature driver scoring & customer risk tiering | Medium | Done | Exports `feature_importance.csv` and `scored_customers.csv` with retention actions |

## Sprint 3: Retention Dashboard, API & Quality Assurance
| ID | User Story | Priority | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| CHURN-301 | Segment-level churn & high-risk revenue driver analytics engine | High | Done | Aggregates churn rate and `$` revenue at risk across 6 dimensions + micro-segments |
| CHURN-302 | Interactive Flask dashboard (`/api/analytics`, `/api/predict`) & static HTML export | High | Done | Plotly visualizations, retention playbook table, live customer risk scorer |
| CHURN-303 | Unit/Integration tests (`pytest`) & GitHub Actions CI (`flake8`, `black`) | High | Done | All tests pass; CI lint and formatting checks green |

---

## Risk Register
| Risk | Likelihood | Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| Class imbalance (~26% churn) biases accuracy | High | High | Use `class_weight="balanced"` / `"balanced_subsample"` and optimize for Recall & PR-AUC |
| Dirty CSV inputs (whitespace in numeric fields) | High | Medium | Explicit string stripping, `pd.to_numeric(..., errors="coerce")`, and group-median imputation |
| Retention offer budget over-allocation | Medium | Medium | Expose threshold sensitivity table (`0.30–0.70`) and risk tiers (`High` >= 0.65) |
