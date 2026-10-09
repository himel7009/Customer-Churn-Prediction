"""
FastAPI Production Microservice for Customer Churn Prediction.
Includes Pydantic request validation, Swagger docs (/docs), and batch endpoints.
"""
import json
from typing import List, Dict, Any, Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import (
    BEST_MODEL_PATH,
    SCALER_PATH,
    FEATURE_NAMES_PATH,
    METRICS_PATH,
)
from src.features import FeaturePipeline
from src.explain import explain_customer_risk

app = FastAPI(
    title="Customer Churn Prediction API",
    description="High-performance ML microservice predicting customer attrition and retention recommendations.",
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
state: Dict[str, Any] = {}

def load_models_into_state():
    if "model" not in state:
        state["model"] = joblib.load(BEST_MODEL_PATH)
        state["pipeline"] = FeaturePipeline().load(SCALER_PATH, FEATURE_NAMES_PATH)
        with open(METRICS_PATH, "r") as f:
            state["metrics"] = json.load(f)

# Eagerly load models on module import
try:
    load_models_into_state()
except Exception:
    pass

@app.on_event("startup")
def startup_event():
    load_models_into_state()


class CustomerProfile(BaseModel):
    CreditScore: int = Field(..., ge=300, le=850, description="Credit score between 300 and 850", example=650)
    Geography: str = Field(..., description="Country of customer: France, Germany, or Spain", example="Germany")
    Gender: str = Field(..., description="Gender: Female or Male", example="Female")
    Age: int = Field(..., ge=18, le=100, description="Age in years", example=45)
    Tenure: int = Field(..., ge=0, le=10, description="Tenure with the bank (years)", example=5)
    Balance: float = Field(..., ge=0.0, description="Account balance in Euros", example=85000.0)
    NumOfProducts: int = Field(..., ge=1, le=4, description="Number of bank products held (1-4)", example=1)
    HasCrCard: int = Field(..., ge=0, le=1, description="1 if customer holds credit card, else 0", example=1)
    IsActiveMember: int = Field(..., ge=0, le=1, description="1 if active member, else 0", example=0)
    EstimatedSalary: float = Field(..., ge=0.0, description="Estimated annual salary in Euros", example=95000.0)


class SinglePredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_level: str
    urgency: str
    risk_factors: List[Dict[str, Any]]
    retention_strategies: List[str]
    retention_buffers: List[str]


class BatchPredictionResponse(BaseModel):
    total_customers: int
    predicted_churners: int
    projected_churn_rate: float
    predictions: List[Dict[str, Any]]


@app.get("/", tags=["General"])
def root():
    return {
        "service": "Customer Churn Prediction API",
        "status": "online",
        "documentation": "/docs",
        "champion_model": "XGBoost Classifier",
    }


@app.get("/health", tags=["Health"])
def health():
    if "model" not in state or "pipeline" not in state:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return {
        "status": "healthy",
        "model_loaded": True,
        "features_count": len(state["pipeline"].feature_names),
        "test_roc_auc": state["metrics"].get("XGBoost", {}).get("roc_auc", None),
    }


@app.post("/predict", response_model=SinglePredictionResponse, tags=["Prediction"])
def predict(customer: CustomerProfile):
    try:
        data_dict = customer.dict()
        df = pd.DataFrame([data_dict])
        pipeline: FeaturePipeline = state["pipeline"]
        model = state["model"]

        encoded_df, _ = pipeline.transform(df)
        prob = float(model.predict_proba(encoded_df)[:, 1][0])
        pred = int(prob >= 0.5)

        explanation = explain_customer_risk(data_dict, prob)
        return {
            "churn_probability": round(prob, 4),
            "churn_prediction": pred,
            "risk_level": explanation["risk_level"],
            "urgency": explanation["urgency"],
            "risk_factors": explanation["risk_factors"],
            "retention_strategies": explanation["retention_strategies"],
            "retention_buffers": explanation["retention_buffers"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-predict", response_model=BatchPredictionResponse, tags=["Prediction"])
def batch_predict(customers: List[CustomerProfile]):
    try:
        data_dicts = [c.dict() for c in customers]
        df = pd.DataFrame(data_dicts)
        pipeline: FeaturePipeline = state["pipeline"]
        model = state["model"]

        encoded_df, _ = pipeline.transform(df)
        probs = model.predict_proba(encoded_df)[:, 1]
        preds = (probs >= 0.5).astype(int)

        results = []
        for d, p, pred in zip(data_dicts, probs, preds):
            exp = explain_customer_risk(d, float(p))
            results.append({
                "customer": d,
                "churn_probability": round(float(p), 4),
                "churn_prediction": int(pred),
                "risk_level": exp["risk_level"],
            })

        total = len(customers)
        churners = int(sum(preds))
        return {
            "total_customers": total,
            "predicted_churners": churners,
            "projected_churn_rate": round(churners / total, 4) if total > 0 else 0.0,
            "predictions": results,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
