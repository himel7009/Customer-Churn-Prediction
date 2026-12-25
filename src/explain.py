"""
Explainability and Business Retention Strategy Generator.
Answers: 'Which customers are likely to churn, and WHY?'
"""
from typing import Dict, Any, List
import pandas as pd
import numpy as np

def explain_customer_risk(customer_data: Dict[str, Any], churn_prob: float) -> Dict[str, Any]:
    """
    Generate business-level risk factors and retention actions for a specific customer.
    """
    risk_factors = []
    retention_strategies = []

    # Risk level classification
    if churn_prob >= 0.65:
        risk_level = "High"
        urgency = "Immediate Intervention Required (Next 48 Hours)"
    elif churn_prob >= 0.35:
        risk_level = "Medium"
        urgency = "Monitor & Proactive Engagement (Next 14 Days)"
    else:
        risk_level = "Low"
        urgency = "Standard Nurturing & Regular Touchpoints"

    age = customer_data.get("Age", 35)
    products = customer_data.get("NumOfProducts", 1)
    is_active = customer_data.get("IsActiveMember", 1)
    geography = customer_data.get("Geography", "France")
    balance = customer_data.get("Balance", 0.0)
    has_card = customer_data.get("HasCrCard", 1)
    credit_score = customer_data.get("CreditScore", 650)

    # 1. Age Factor
    if 40 <= age <= 65:
        risk_factors.append({
            "factor": f"Age Demographic ({age} years old)",
            "impact": "High Negative",
            "detail": "Customers aged 40-65 have a 37% historical churn rate, against 10% for younger customers, often seeking wealth management and better digital yields."
        })
        retention_strategies.append("Propose dedicated financial advisory consultation and preferred retirement / investment yields.")

    # 2. Number of Products
    if products >= 3:
        risk_factors.append({
            "factor": f"Product Over-saturation ({products} products)",
            "impact": "Critical Negative",
            "detail": "Historical churn rate is >82% for customers holding 3 or 4 products due to uncompetitive bundling and fee fatigue."
        })
        retention_strategies.append("Review multi-product service fees; bundle accounts into a single fee-free relationship tier.")
    elif products == 1 and balance > 50000:
        risk_factors.append({
            "factor": f"Single Product with High Balance (€{balance:,.2f})",
            "impact": "Moderate Negative",
            "detail": "High-balance single-product accounts represent flight-risk capital without sticky ecosystem ties."
        })
        retention_strategies.append("Cross-sell secondary services (rewards credit card, high-yield deposit) with an introductory bonus.")

    # 3. Geography
    if geography == "Germany":
        risk_factors.append({
            "factor": "Geography: Germany",
            "impact": "High Negative",
            "detail": "German customer churn rate is 32.4%, twice as high as France (16.2%) and Spain (16.7%)."
        })
        retention_strategies.append("Check local customer service SLA in German branches; offer competitive Euro savings rates.")

    # 4. Activity Status
    if is_active == 0:
        risk_factors.append({
            "factor": "Inactive Member Status",
            "impact": "High Negative",
            "detail": "Inactive members churn at almost double the rate of active members (26.9% vs 14.3%)."
        })
        retention_strategies.append("Launch digital reactivation workflow: mobile app push notifications, login incentives, or survey.")

    # 5. Credit Score
    if credit_score < 500:
        risk_factors.append({
            "factor": f"Low Credit Score ({credit_score})",
            "impact": "Moderate Negative",
            "detail": "Low credit score accounts have higher default or closure propensities."
        })
        retention_strategies.append("Offer credit-builder financial literacy resources and personalized repayment flexibility.")

    # Positive retention buffers
    retention_buffers = []
    if is_active == 1:
        retention_buffers.append("Active Member: High continuous digital engagement.")
    if products == 2:
        retention_buffers.append("Optimal Product Tier (2 products): Safest demographic with only 7.6% churn rate.")
    if customer_data.get("Tenure", 5) >= 7:
        retention_buffers.append(f"Long-standing Loyalty ({customer_data.get('Tenure')} years tenure).")

    return {
        "churn_probability": float(churn_prob),
        "risk_level": risk_level,
        "urgency": urgency,
        "risk_factors": risk_factors,
        "retention_strategies": retention_strategies,
        "retention_buffers": retention_buffers,
    }
