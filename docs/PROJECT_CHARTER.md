# Project Charter: Customer Churn Prediction System

## 1. Executive Summary
Telecom subscription businesses face significant recurring revenue erosion from voluntary customer churn. Acquiring a new subscriber costs substantially more than retaining an existing one. The **Customer Churn Prediction System** provides an end-to-end machine learning pipeline and decision-support dashboard that cleans raw customer billing/service records, predicts churn propensity using Scikit-learn classifiers, and quantifies segment-level churn rates and monthly revenue at risk to guide proactive retention campaigns.

## 2. Business Objectives
1. **Standardize Data Quality**: Automate ingestion, schema validation, deduplication, whitespace parsing, and domain-aware missing value imputation across 7,000+ telecom subscriber records.
2. **Optimize Churn Detection (Recall & Precision)**: Train and compare interpretable (**Logistic Regression**) and non-linear (**Random Forest**) classifiers evaluated with **Precision**, **Recall**, **F1-Score**, and **PR-AUC** to minimize missed churners while controlling retention offer waste.
3. **Quantify Revenue at Risk**: Surface segment-level churn rates and high-risk revenue drivers (`Contract` x `InternetService` x `PaymentMethod`) via an interactive web dashboard and standalone executive report.
4. **Operationalize Retention Decisions**: Provide a real-time `/api/predict` scoring endpoint and prioritized customer outreach playbook.

## 3. Stakeholders & Roles
| Role | Responsibility |
| :--- | :--- |
| **Product / Retention Lead** | Defines risk tier thresholds, retention offer budget, and campaign KPIs |
| **ML / Software Engineer** | Owns ETL pipeline, feature engineering, Scikit-learn training, API, and CI/CD |
| **Customer Success Ops** | Executes outreach playbooks using High-Risk Account queues |
| **Data Governance** | Audits schema validation, missing value imputation, and model fairness |

## 4. Success Criteria & KPIs
- **Data Pipeline**: 100% schema validation, zero remaining NaNs post-cleaning, deterministic reproducibility.
- **Model Quality**: Recall >= 70% on holdout churners with balanced Precision and ROC-AUC >= 0.80.
- **Engineering Rigor**: Automated `pytest` suite covering cleaning, features, training, and Flask API, enforced via GitHub Actions CI (`flake8`, `black`, `pytest`).
- **Decision Support**: Interactive dashboard displaying segment churn rates, revenue-at-risk drivers, and model PR tradeoff curves.

## 5. Out of Scope (v1.0.0)
- Automated CRM webhook triggers (e.g., Salesforce/HubSpot write-back)
- Real-time streaming ingestion (Kafka/Spark); v1.0.0 operates on batch CSV + REST API scoring
- Deep learning / survival analysis models (planned for v2.0.0 roadmap)
