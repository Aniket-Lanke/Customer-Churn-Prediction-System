# Customer Churn Prediction System

[![CI Pipeline](https://img.shields.io/badge/CI-flake8%20%7C%20black%20%7C%20pytest-blue)](#testing--ci)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Dashboard-Flask%20%2B%20Plotly-000000?logo=flask)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end machine learning pipeline and retention analytics dashboard that cleans 7,000+ telecom subscriber records, engineers behavioral and revenue features, trains and evaluates **Logistic Regression** and **Random Forest** classifiers using **Precision** and **Recall**, and surfaces **segment-level churn rates** and **high-risk revenue drivers** to guide retention decisions.

---

## Key Capabilities

1. **Automated Data Cleaning Pipeline (`TelecomDataCleaner`)**
   - Validates schema across 21 telecom customer attributes.
   - Normalizes whitespace/casing anomalies, removes duplicate `customerID` rows, coerces string-encoded `TotalCharges`, and performs domain-aware imputation (group-median by `InternetService` × `Contract` for `MonthlyCharges`, tenure-based recovery for `TotalCharges`, and mode imputation for categorical fields).
2. **Feature Engineering (`engineer_features`)**
   - Engineers behavioral, spend, and risk indicators: `tenure_group`, `avg_monthly_spend`, `charge_delta`, `service_count`, `security_support_count`, `has_security_bundle`, `is_month_to_month`, `is_electronic_check`, `is_fiber_no_security`, `monthly_revenue_tier`, and `annualized_revenue`.
3. **Scikit-learn Classification & Precision/Recall Evaluation**
   - Trains balanced `LogisticRegression` and `RandomForestClassifier` pipelines (`ColumnTransformer` + `StandardScaler` + `OneHotEncoder`).
   - Evaluates models on a stratified 80/20 split plus 5-fold cross-validation using **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, **PR-AUC**, confusion matrices, and threshold sensitivity (`0.30`–`0.70`).
4. **Retention Decision Dashboard & Real-Time Scoring API**
   - Interactive Flask + Plotly web dashboard (`/`), REST API (`/api/analytics`, `/api/predict`, `/api/health`), and self-contained standalone HTML report (`reports/churn_dashboard.html`).
   - Surfaces segment churn rates, monthly/annualized revenue at risk, top micro-segment drivers, a prioritized retention playbook, and top 20 high-risk outreach accounts.

---

## Architecture

```mermaid
flowchart LR
    A["Raw Telecom CSV<br/>(7,043+ records)"] --> B["TelecomDataCleaner<br/>Schema, Dedup, Imputation"]
    B --> C["Feature Engineering<br/>Tenure, Spend Delta, Bundles"]
    C --> D["Scikit-learn Pipeline<br/>ColumnTransformer + LR / RF"]
    D --> E["Evaluation Engine<br/>Precision, Recall, PR-AUC, 5-Fold CV"]
    E --> F["Scored Customers & Analytics<br/>Risk Tiers & Revenue at Risk"]
    F --> G["Flask REST API &<br/>Interactive Plotly Dashboard"]
    F --> H["Standalone Static HTML<br/>reports/churn_dashboard.html"]
```

---

## Verified Benchmark Results (7,043 Telecom Records)

### Model Performance (Holdout Test Set: 1,409 records | 5-Fold Stratified CV)

| Classifier | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | PR-AUC | CV Recall (5-Fold) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Champion)* | 48.96% | **77.01%** | **59.86%** | **0.8396** | **0.5868** | **80.67%** |
| **Random Forest** | **51.76%** | 70.15% | 59.57% | 0.8338 | 0.5764 | 71.64% |

> **Why Recall is prioritized:** Missing an actual churner (False Negative) loses recurring subscription revenue, whereas a False Positive only triggers a low-cost retention offer. Threshold sensitivity tables (`0.30`–`0.70`) in `reports/metrics.json` and the dashboard let retention teams tune Precision vs. Recall to campaign budget.

### Retention Analytics Snapshot
- **Total Records Cleaned**: `7,043` (`23.78%` historical churn rate)
- **Monthly Revenue at Risk**: `$228,927.29` (`$2,747,127.48` annualized)
- **High-Risk Accounts (`prob >= 0.65`)**: `1,911` accounts (`$174,548.76/mo` direct exposure)
- **Highest-Risk Contract Segment**: `Month-to-month` (`38.35%` churn rate, `$189,544.91/mo` at risk) vs. `Two year` (`2.42%` churn rate)
- **Top High-Risk Revenue Driver**: `Month-to-month | Fiber optic | Electronic check` (`790` customers, `64.18%` churn rate, `$63,479.35/mo` at risk)

---

## Quickstart

### 1. Environment Setup
```bash
git clone <repository-url>
cd customer-churn-prediction-system
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Full ML Pipeline
Generates/cleans the 7k+ telecom dataset, engineers features, trains Logistic Regression & Random Forest, evaluates Precision/Recall, scores customers, and exports `reports/churn_dashboard.html`:
```bash
python -m churn_system.cli run-all
```
*(Or using an existing raw CSV configured in `config/config.yaml`: `python -m churn_system.cli run-all --use-existing-raw`)*

### 3. Launch the Interactive Dashboard & REST API
```bash
python -m churn_system.cli serve
```
Open `http://127.0.0.1:5050` in your browser, or open the standalone file `reports/churn_dashboard.html` directly without starting a server.

### 4. Score a Customer via REST API
```bash
curl -X POST http://127.0.0.1:5050/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Contract": "Month-to-month",
    "tenure": 3,
    "MonthlyCharges": 89.5,
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "PaymentMethod": "Electronic check"
  }'
```

---

## Project Structure

```text
customer-churn-prediction-system/
├── .github/workflows/ci.yml        # Automated CI: flake8, black, pytest, pipeline smoke test
├── config/config.yaml              # Pipeline paths, model hyperparameters, risk thresholds
├── data/
│   ├── raw/                        # Raw telecom records (7,043+ rows)
│   └── processed/                  # Cleaned, featured, and scored customer datasets
├── docs/
│   ├── PROJECT_CHARTER.md          # Business objectives, stakeholders, KPIs, scope
│   ├── ARCHITECTURE.md             # Data flow, feature spec, REST API contract
│   └── SPRINT_BOARD.md             # Agile backlog, sprint tracking, risk register
├── models/                         # Serialized Scikit-learn pipelines (.joblib)
├── reports/
│   ├── churn_dashboard.html        # Standalone interactive retention dashboard
│   ├── metrics.json                # Precision, recall, PR curves, confusion matrices
│   ├── segment_summary.json        # Segment churn rates & revenue-at-risk payload
│   └── feature_importance.csv      # Combined LR coefficient & RF importance rankings
├── src/churn_system/
│   ├── cli.py                      # CLI entry point (generate-data, run-all, serve)
│   ├── config.py                   # YAML configuration loader
│   ├── logging_utils.py            # Structured logging
│   ├── data/                       # Dataset generator & TelecomDataCleaner
│   ├── features/                   # Feature engineering module
│   ├── models/                     # Model training & precision/recall evaluation
│   └── dashboard/                  # Analytics engine, Flask app, HTML exporter
├── tests/                          # Pytest unit & integration suite
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
├── Makefile
└── pyproject.toml
```

---

## Testing & CI

Run the full quality suite locally:
```bash
python -m pytest
python -m flake8 src tests
python -m black --check src tests
```

---

## Project Management Documentation
- [Project Charter](docs/PROJECT_CHARTER.md) — Problem statement, KPIs, stakeholders, and scope
- [System Architecture](docs/ARCHITECTURE.md) — Pipeline diagram, feature definitions, and API contract
- [Agile Sprint Board](docs/SPRINT_BOARD.md) — Sprint backlog, user stories, acceptance criteria, and risk register
- [Changelog](CHANGELOG.md) & [Contributing Guide](CONTRIBUTING.md)
