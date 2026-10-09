# 🗺️ Customer Churn Intelligence: Project Roadmap & Technical Milestone Tracker

> **Project Goal**: Build an end-to-end, enterprise-grade machine learning and deep learning system that accurately identifies customers at risk of churn, uncovers the underlying behavioral drivers of attrition, and generates automated, actionable retention playbooks for business teams.

---

## 🧭 Master Roadmap Flowchart

```mermaid
flowchart TD
    A[📂 1. Data Ingestion & Auditing] --> B[🔍 2. Statistical EDA & SQL Analytics]
    B --> C[🧹 3. Cleaning & Feature Engineering]
    C --> D[⚖️ 4. Stratified Train / Test Split]
    D --> E[📊 5. Baseline Machine Learning Models]
    D --> F[🧠 6. Deep Learning ANN Architecture]
    E --> G[🌲 7. Advanced Ensemble Tree Models]
    F --> H[📈 8. Comprehensive Evaluation & ROC-AUC]
    G --> H
    H --> I[🔍 9. Explainability & Business Playbooks]
    I --> J[💾 10. Model Artifact Serialization]
    J --> K[⚡ 11. FastAPI REST Microservice]
    J --> L[💻 12. Interactive Streamlit Web App]
    K --> M[🐳 13. Docker Containerization & Cloud Deployment]
    L --> M
```

---

## 🎯 Technical Milestones & Execution Status

### Phase 1: Data Ingestion & Understanding `[COMPLETED]`
- [x] Ingest Bank Customer Dataset (`Churn_Modelling.csv` - 10,000 records).
- [x] Ingest Telco Customer Dataset (`dataset.xls` - 20,000 records).
- [x] Schema verification, data type auditing, and null value inspections.
- [x] Duplicate record audits (0 duplicate records confirmed).
- [x] Descriptive statistics: mean, median, standard deviation, interquartile ranges.

### Phase 2: SQL & Exploratory Data Analysis (EDA) `[COMPLETED]`
- [x] Relational In-Memory SQLite Database integration (`sqlite3`).
- [x] Execute core SQL queries:
  - `SELECT`, `WHERE`, `ORDER BY`: High overage churn filtering.
  - `GROUP BY`, Aggregate Functions (`COUNT`, `AVG`, `SUM`): Attrition rates per segment.
  - `HAVING`: High-risk cohorts with statistical sample thresholds.
  - Subqueries & CTEs: High-income earner overage and attrition profiling.
  - Relational `JOIN`: Dimension tier mapping join.
- [x] Visual Exploratory Data Analysis:
  - Geographic disparities (Germany 32.4% vs France 16.2% vs Spain 16.7%).
  - Product saturation curves (2-product sweet spot vs severe 3 & 4 product defection).
  - Age demographic risk bands (ages 40–65 peak churn propensity).
  - Membership engagement risk (inactive churn rate 26.9% vs active 14.3%).
  - Correlation heatmaps across financial and behavioral features.

### Phase 3: Cleaning & Feature Engineering `[COMPLETED]`
- [x] Elimination of zero-variance and non-predictive identifiers (`CustomerId`, `Surname`, `RowNumber`).
- [x] **Financial Ratio**: Balance-to-Salary Ratio (`Balance / (Salary + 1)`).
- [x] **Tenure & Age Interaction Ratios**: `Tenure / Age` and `CreditScore / Age`.
- [x] **Behavioral Flags**: Zero balance indicator (`HasZeroBalance`).
- [x] **Segment Interactions**: German Female interaction (`GermanyFemale`).
- [x] **Risk Cohorts**: High-risk age band (`Age 40-65`) and product saturation (`NumOfProducts >= 3`).
- [x] Categorical Encoding: One-Hot Encoding for `Geography` and `Gender` with `drop_first=True`.

### Phase 4: Leakage-Free Preprocessing & Splitting `[COMPLETED]`
- [x] Stratified 80/20 train/test holdout split to preserve class imbalance ratios.
- [x] Standalone `FeaturePipeline` class with unified `fit_transform` and `transform` logic.
- [x] Fixed test-set data leakage bug (`scaler.fit_transform` on test changed to `scaler.transform`).
- [x] Serialized scaler (`models/scaler.pkl`) and feature schema (`models/feature_names.json`).

### Phase 5: Machine Learning Benchmarking `[COMPLETED]`
- [x] **Logistic Regression**: Linear baseline with balanced class weights (ROC-AUC: 0.8461).
- [x] **Random Forest Classifier**: Non-linear bagging ensemble with 250 estimators (ROC-AUC: 0.8599).
- [x] **Gradient Boosting Classifier**: Sequential gradient boosting (ROC-AUC: 0.8570).
- [x] **XGBoost Classifier**: High-performance gradient boosted decision trees (ROC-AUC: 0.8631, Accuracy: 85.85%).

### Phase 6: Deep Learning Architecture (ANN) `[COMPLETED]`
- [x] Construct Multi-Layer Perceptron using TensorFlow 2 / Keras.
- [x] Architecture: Input (18 features) ➔ Dense(64, ReLU) ➔ BatchNorm ➔ Dropout(0.3) ➔ Dense(32, ReLU) ➔ BatchNorm ➔ Dropout(0.2) ➔ Dense(16, ReLU) ➔ Dense(1, Sigmoid).
- [x] Early stopping callback on validation loss (`patience=10`) with `restore_best_weights=True`.
- [x] Training vs. Validation Loss and Accuracy convergence curves.
- [x] Holdout Evaluation: Accuracy: 86.20%, ROC-AUC: 0.8536.
- [x] Serialized ANN model (`models/ann_model.keras`).

### Phase 7: Model Explainability & Business Retention `[COMPLETED]`
- [x] Information gain / relative feature importances extracted from Champion model.
- [x] Addressed the core business question: **"Which customers are likely to churn, and why?"**
- [x] Rules-based automated retention strategy engine (`src/explain.py`):
  - Geographic actions (Germany branch service audit).
  - Product tier actions (consolidation fee waiver).
  - Activity re-engagement workflows.
  - Wealth management advisor assignments for high-balance single-product accounts.

### Phase 8: Production Deployment & Services `[COMPLETED]`
- [x] **Interactive Streamlit Web Dashboard (`app.py`)**:
  - Real-time customer churn probability gauge meter.
  - Risk tier classifications: Low, Medium, High.
  - Dynamic retention playbook recommendation cards.
  - Batch CSV scoring with download capability.
  - Interactive Exploratory Insights tab with Plotly.
  - Model Benchmark leaderboard and ROC curve comparison.
- [x] **FastAPI REST Microservice (`api.py`)**:
  - `/health` endpoint with model status and test ROC-AUC.
  - `/predict` endpoint with Pydantic request validation and explanation output.
  - `/batch-predict` endpoint for bulk enterprise inference.
  - Interactive Swagger documentation at `/docs`.
- [x] **Docker Containerization**:
  - Multi-stage `Dockerfile` and `docker-compose.yml` for unified 1-click deployment.
- [x] **Jupyter Notebooks**:
  - Fully executed `credit_card_churn_prediction.ipynb` (783 KB with all charts and metrics).
  - Fully executed `DataAnalysis.ipynb` (460 KB with SQL queries and EDA).

---

## 🔮 Future Enhancements & Planned Horizons
- [ ] **SHAP (SHapley Additive exPlanations)**: Add waterfall force plots for micro-level marginal contribution visualization in the Streamlit UI.
- [ ] **Continuous ML Monitoring & Drift Detection**: Add Evidently AI / Great Expectations data drift monitors for inference data distribution shift.
- [ ] **Automated Retraining CI/CD Workflow**: GitHub Actions workflow to retrain and benchmark models upon new batch data ingest.
- [ ] **CRM Webhook Integrations**: Webhook dispatcher to automatically push high-risk customer profiles into Salesforce or HubSpot.
