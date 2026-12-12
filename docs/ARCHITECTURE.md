# System Architecture

## 1. High-Level Pipeline Flow
```
Raw Telecom CSV (7,043+ rows)
        │
        ▼
[TelecomDataCleaner]  ──► Schema validation, deduplication, string normalization,
        │                 numeric coercion, group-median & mode imputation
        ▼
[Feature Engineering] ──► tenure_group, avg_monthly_spend, charge_delta,
        │                 service_count, is_fiber_no_security, annualized_revenue
        ▼
[Scikit-learn Pipeline] ─► ColumnTransformer (Median Impute + StandardScaler,
        │                  Mode Impute + OneHotEncoder)
        ├─► LogisticRegression (class_weight="balanced")
        └─► RandomForestClassifier (class_weight="balanced_subsample")
        │
        ▼
[Evaluation & Scoring] ─► Precision, Recall, F1, ROC-AUC, PR-AUC, 5-Fold CV,
        │                 Threshold Sensitivity, Risk Tiering, Retention Playbook
        ▼
[Dashboard & API]     ──► Flask REST API (/api/analytics, /api/predict)
                          + Interactive Plotly Dashboard & Static HTML Export
```

## 2. Module Breakdown
| Module | Path | Responsibility |
| :--- | :--- | :--- |
| Config & Logging | `src/churn_system/config.py`, `logging_utils.py` | YAML config loading, path resolution, structured stdout logging |
| Data Ingestion & Cleaning | `src/churn_system/data/generate_dataset.py`, `cleaner.py` | Reproducible 7k+ telecom dataset generation and cleaning pipeline |
| Feature Engineering | `src/churn_system/features/engineering.py` | Behavioral, tenure-cohort, spend-delta, and bundle risk features |
| Training & Evaluation | `src/churn_system/models/train.py`, `evaluate.py` | Model pipelines, CV evaluation, PR curves, feature importance, scoring |
| Analytics & Dashboard | `src/churn_system/dashboard/analytics.py`, `app.py`, `export_static.py` | Segment KPIs, revenue drivers, Flask REST API, static HTML export |
| CLI Orchestrator | `src/churn_system/cli.py` | `generate-data`, `run-all`, and `serve` entry points |

## 3. Feature Engineering Specification
- `avg_monthly_spend`: `TotalCharges / max(tenure, 1)`
- `charge_delta`: `MonthlyCharges - avg_monthly_spend` (detects recent bill increases)
- `service_count`: total subscribed add-on services (0–8)
- `security_support_count`: count of protective services (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`)
- `has_security_bundle`: `1` if both `OnlineSecurity` and `TechSupport` are `"Yes"`
- `is_month_to_month`: binary flag for month-to-month contracts
- `is_electronic_check`: binary flag for electronic check payment method
- `is_fiber_no_security`: interaction flag for Fiber optic subscribers lacking `OnlineSecurity`
- `tenure_group`: `0-6m`, `7-12m`, `13-24m`, `25-48m`, `49m+`
- `monthly_revenue_tier`: `Low (<$35)`, `Medium ($35-$70)`, `High ($70-$95)`, `Premium ($95+)`

## 4. REST API Contract
- `GET /` — Interactive HTML Dashboard
- `GET /api/health` — Returns `{ status, analytics_ready, model_ready, best_model }`
- `GET /api/analytics` — Full JSON payload of KPIs, segment churn rates, revenue drivers, playbook, and evaluation metrics
- `POST /api/predict` — Accepts JSON customer profile; returns `{ churn_probability, churn_probability_pct, predicted_churn, risk_tier, monthly_revenue_at_risk, annualized_revenue_at_risk, retention_action }`
