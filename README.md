# 🎯 Customer Churn Intelligence & Retention Platform
### Enterprise Machine Learning, Deep Learning, and Production Serving System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.7.2-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-EB5424.svg?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20%2B-FF6F00.svg?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> An end-to-end Machine Learning and Deep Learning system designed to identify high-risk customer attrition early, uncover the behavioral drivers of defection, and recommend targeted retention interventions with actionable business strategies.

**[Try the live demo](https://himel7009.github.io/demos/churn/)**: the champion model runs in your browser, nothing to install.

---

## 📌 Executive Summary & Business Problem

In retail banking and telecommunications, **acquiring a new customer costs 5 to 7 times more than retaining an existing customer**. Unmitigated customer churn directly degrades Customer Lifetime Value (LTV) and recurring revenue.

Traditional churn prevention often relies on reactive, backward-looking metrics after customers have already decided to leave. This platform transforms retention from a **reactive crisis** into a **proactive, algorithmic strategy**:

1. **High Discrimination Accuracy**: Predicts churn propensity with an **ROC-AUC of 0.8631** and **85.85% test accuracy**.
2. **Behavioral Root-Cause Diagnostics**: Uncovers *why* individual customers are disengaging (e.g., product saturation, inactive status, geographical branch issues).
3. **Automated Retention Playbooks**: Translates raw ML probabilities into tailored business interventions (e.g., fee-waivers, wealth advisor check-ins, multi-product re-bundling).
4. **Dual Production Serving**: Provides an **interactive Streamlit Web Dashboard** for business analysts and a **high-throughput FastAPI REST API** for automated pipeline integration.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A1[Bank Customer Data<br/>10,000 records]
        A2[Telco Churn Data<br/>20,000 records]
        A3[In-Memory SQLite Engine<br/>Analytical Queries]
    end

    subgraph Feature Engineering & Pipeline
        B1[Feature Transformer]
        B2[Balance/Salary Ratio<br/>Tenure/Age Ratio<br/>Risk Flags]
        B3[One-Hot Encoder &<br/>StandardScaler]
    end

    subgraph Model Zoo & Benchmarks
        C1[Logistic Regression<br/>Balanced Class Weights]
        C2[Random Forest<br/>250 Estimators]
        C3[Gradient Boosting<br/>Sequential Boosting]
        C4[XGBoost Classifier<br/>Champion: ROC-AUC 0.863]
        C5[TensorFlow ANN<br/>BatchNorm + Dropout]
    end

    subgraph Production Serving
        D1[Interactive Streamlit App<br/>Port 8501]
        D2[FastAPI Microservice<br/>Port 8000 / Swagger Docs]
        D3[Docker Container<br/>Multi-platform Deployment]
    end

    A1 --> B1
    A2 --> A3
    B1 --> B2 --> B3
    B3 --> C1 & C2 & C3 & C4 & C5
    C4 & C5 --> D1 & D2 --> D3
```

---

## 🏆 Model Benchmark & Evaluation Leaderboard

All models were evaluated on an **unseen holdout test set (2,000 records)** with a **stratified 80/20 split** to handle class imbalance (~20% churn rate):

| Algorithm | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC | Optimal F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier (Champion)** 🏆 | **85.85%** | **0.6640** | **0.6167** | **0.6395** | **0.8631** | **0.6447** |
| **Random Forest Classifier** | 84.60% | 0.6253 | 0.6069 | 0.6160 | 0.8599 | 0.6226 |
| **Gradient Boosting Classifier** | 86.45% | 0.7537 | 0.4963 | 0.5985 | 0.8570 | 0.6247 |
| **Artificial Neural Network (ANN)** | 86.05% | 0.7832 | 0.4349 | 0.5592 | 0.8586 | 0.6376 |
| **Logistic Regression (Baseline)** | 76.65% | 0.4554 | 0.7518 | 0.5672 | 0.8461 | 0.6041 |

> **Key Takeaway**: **XGBoost** achieved the highest overall **ROC-AUC (0.8631)** and the best harmonic balance between Precision (66.4%) and Recall (61.7%), successfully capturing high-risk churners without excessive false alarms.

---

## 🧠 Key Business Insights: Why Do Customers Churn?

Through extensive Exploratory Data Analysis (EDA) and model explainability, four decisive attrition drivers were discovered:

1. **The 2-Product Sweet Spot**:
   - Customers holding **2 products** have the lowest churn rate in the entire bank (**7.6%**).
   - Customers holding **1 product** churn at **27.7%**.
   - Customers holding **3 products** churn at **82.7%**, and **4 products** churn at **100.0%**. Multiple disconnected banking products cause fee fatigue and uncoordinated communication.
2. **Geographical Outlier in Germany**:
   - Customers located in **Germany** churn at **32.4%**, which is **more than double** France (16.2%) and Spain (16.7%). High digital competitor density and branch service expectations in Germany require targeted retention.
3. **Middle-Aged Wealth Exodus**:
   - Churned customers peak between **ages 40 and 65**, whereas retained customers peak around age 35. High-balance customers in this bracket frequently migrate to competitive wealth management products.
4. **The Cost of Inactivity**:
   - Inactive bank members churn at **26.9%** vs. **14.3%** for active members. Simple automated engagement nudges yield immediate churn reduction.

---

## 💻 Interactive Streamlit Web Application

The interactive web dashboard (`app.py`) provides a complete suite of retention analytics:

1. **🔮 Single Customer Risk Assessment**:
   - Input sliders and form fields for demographic, financial, and engagement metrics.
   - Dynamic **Plotly Churn Probability Gauge** with color-coded risk tiers (**Low**, **Medium**, **High**).
   - Automated identification of customer-specific risk drivers and tailored **Retention Playbook Actions**.
2. **📁 Batch Customer Scoring**:
   - Upload a CSV of customer profiles to score thousands of accounts in seconds. A file with missing columns or unknown values gets a clear message.
   - Summarized portfolio health: projected churn rate, total flagged churners, and high-risk count.
   - One-click export of scored predictions with attached risk labels.
3. **📊 Exploratory Insights Dashboard**:
   - Interactive visualizations of churn by country, product holdings, age distributions, and activity status.
4. **🏆 Model Benchmarks & Explainability**:
   - Real-time comparison table across all 5 benchmarked algorithms.
   - Multi-model ROC Curves plot and XGBoost Feature Importance ranking.

---

## ⚡ FastAPI Production Microservice

The platform includes a dedicated, container-ready FastAPI service (`api.py`) equipped with Pydantic validation and auto-generated Swagger UI documentation at `/docs`.

### Available Endpoints
- `GET /health`: Health check, model status, and test ROC-AUC.
- `POST /predict`: Single customer profile prediction, probability score, risk tier, and retention strategies.
- `POST /batch-predict`: Batch array prediction for bulk enterprise scoring.

### Sample API Request

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "CreditScore": 650,
       "Geography": "Germany",
       "Gender": "Female",
       "Age": 45,
       "Tenure": 5,
       "Balance": 85000.0,
       "NumOfProducts": 1,
       "HasCrCard": 1,
       "IsActiveMember": 0,
       "EstimatedSalary": 95000.0
     }'
```

### Sample API Response

```json
{
  "churn_probability": 0.6187,
  "churn_prediction": 1,
  "risk_level": "Medium",
  "urgency": "Monitor & Proactive Engagement (Next 14 Days)",
  "risk_factors": [
    {
      "factor": "Age Demographic (45 years old)",
      "impact": "High Negative",
      "detail": "Customers aged 40-65 have a 37% historical churn rate, against 10% for younger customers, often seeking wealth management and better digital yields."
    },
    {
      "factor": "Single Product with High Balance (€85,000.00)",
      "impact": "Moderate Negative",
      "detail": "High-balance single-product accounts represent flight-risk capital without sticky ecosystem ties."
    },
    {
      "factor": "Geography: Germany",
      "impact": "High Negative",
      "detail": "German customer churn rate is 32.4%, twice as high as France (16.2%) and Spain (16.7%)."
    },
    {
      "factor": "Inactive Member Status",
      "impact": "High Negative",
      "detail": "Inactive members churn at almost double the rate of active members (26.9% vs 14.3%)."
    }
  ],
  "retention_strategies": [
    "Propose dedicated financial advisory consultation and preferred retirement / investment yields.",
    "Cross-sell secondary services (rewards credit card, high-yield deposit) with an introductory bonus.",
    "Check local customer service SLA in German branches; offer competitive Euro savings rates.",
    "Launch digital reactivation workflow: mobile app push notifications, login incentives, or survey."
  ],
  "retention_buffers": []
}
```

---

## 🚀 Quickstart & Installation

### Option 1: Local Virtual Environment

```bash
# 1. Clone the repository
git clone https://github.com/himel7009/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Retrain the models and run the tests (optional, pre-trained weights included)
pip install -r requirements-train.txt
python -m src.train
pytest

# 5. Launch the Streamlit Web Application
streamlit run app.py

# 6. (Optional) In a separate terminal, launch the FastAPI microservice
uvicorn api:app --reload --port 8000
```

Access the Streamlit Dashboard at `http://localhost:8501` and FastAPI Swagger docs at `http://localhost:8000/docs`.

### Option 2: Docker & Docker Compose (1-Click Run)

```bash
# Build and run both Streamlit and FastAPI containers simultaneously
docker-compose up --build
```

- Streamlit Web App: `http://localhost:8501`
- FastAPI REST Microservice: `http://localhost:8000`

---

## ☁️ Deployment Guide (Live Portfolio Hosting)

This repository is optimized for free 1-click cloud deployment:

### 1. Streamlit Community Cloud (Recommended & Free)
1. Fork or push this repository to your GitHub account.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
3. Click **"New app"**, select your repository `Customer-Churn-Prediction`, branch `Himel` (or `main`), and set the main file path to `app.py`.
4. Click **"Deploy!"** — your app is live on a public URL in 2 minutes!

### 2. Hugging Face Spaces (Streamlit SDK)
1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces).
2. Select **Streamlit** as the SDK.
3. Connect your GitHub repository or push files — Hugging Face will automatically detect `requirements.txt` and launch `app.py`.

### 3. Render / Railway (Docker Deployment)
1. Connect this GitHub repository on [Render](https://render.com).
2. Choose **Web Service** with the **Docker** runtime.
3. Render will automatically build the included `Dockerfile` and expose your port.

---

## 📁 Repository Structure

```
Customer-Churn-Prediction/
├── .streamlit/
│   └── config.toml                  # Streamlit theme and upload limit
├── Churn_Modelling.csv              # Bank customer dataset (10,000 records)
├── dataset.xls                      # Telco customer dataset (20,000 records)
├── models/                          # Serialized production models & metrics
│   ├── best_model.pkl               # Champion model (XGBoost Classifier)
│   ├── scaler.pkl                   # Production fitted StandardScaler
│   ├── feature_names.json           # Trained feature schema & column ordering
│   ├── ann_model.keras              # Deep Learning Artificial Neural Network
│   └── model_metrics.json           # Comprehensive test benchmark metrics
├── credit_card_churn_prediction.ipynb # End-to-end ML, DL (ANN), and visualizations
├── DataAnalysis.ipynb               # Telco Churn EDA and Relational SQL queries
├── scripts/export_web_model.py      # Exports the champion model for the browser demo
├── tests/                           # Prediction, API and dashboard checks
├── src/                             # Production modular source code
│   ├── __init__.py
│   ├── config.py                    # Global paths, constants, and hyperparameters
│   ├── data_loader.py               # Dataset ingestion & in-memory SQLite connector
│   ├── features.py                  # Leakage-free feature engineering pipeline
│   ├── models.py                    # Algorithm definitions (ML + Keras ANN)
│   ├── train.py                     # Master training and artifact serialization script
│   ├── evaluate.py                  # Model evaluation metrics & threshold optimizer
│   └── explain.py                   # Customer risk explainer & retention playbook engine
├── app.py                           # Full-featured Streamlit interactive web dashboard
├── api.py                           # Production FastAPI microservice with Swagger docs
├── Dockerfile                       # Multi-platform production container
├── docker-compose.yml               # Unified multi-service orchestration
├── requirements.txt                 # What the dashboard and API need
├── requirements-train.txt           # Extra packages for training and tests
├── ROADMAP.md                       # Comprehensive project roadmap & milestone tracker
└── README.md                        # Project documentation & portfolio presentation
```

---

## 👨‍💻 Author & Contact

**Himel Debnath**  
- **GitHub**: [@himel7009](https://github.com/himel7009)  
- **Repository**: [Customer-Churn-Prediction](https://github.com/himel7009/Customer-Churn-Prediction)  

*Contributions, issues, and feature requests are welcome! If you found this project helpful, feel free to give it a ⭐️ on GitHub.*
