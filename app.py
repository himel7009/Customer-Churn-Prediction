"""
Customer Churn Prediction - Interactive Enterprise Dashboard.
Built with Streamlit, Plotly, Scikit-learn, XGBoost, and TensorFlow.
"""
import io
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    BEST_MODEL_PATH,
    SCALER_PATH,
    FEATURE_NAMES_PATH,
    METRICS_PATH,
    BANK_DATA_PATH,
)
from src.features import FeaturePipeline
from src.explain import explain_customer_risk

st.set_page_config(
    page_title="Customer Churn Intelligence Platform",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1e293b;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 16px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre-wrap;
        border-radius: 8px;
        font-weight: 600;
        padding-left: 18px;
        padding-right: 18px;
    }
    .badge-high {
        background-color: #ef4444;
        color: white;
        padding: 4px 12px;
        border-radius: 16px;
        font-weight: 700;
        display: inline-block;
    }
    .badge-medium {
        background-color: #f59e0b;
        color: white;
        padding: 4px 12px;
        border-radius: 16px;
        font-weight: 700;
        display: inline-block;
    }
    .badge-low {
        background-color: #10b981;
        color: white;
        padding: 4px 12px;
        border-radius: 16px;
        font-weight: 700;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model = joblib.load(BEST_MODEL_PATH)
    pipeline = FeaturePipeline().load(SCALER_PATH, FEATURE_NAMES_PATH)
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
    return model, pipeline, metrics


@st.cache_data
def load_sample_dataset():
    return pd.read_csv(BANK_DATA_PATH)


try:
    model, pipeline, metrics = load_artifacts()
    raw_df = load_sample_dataset()
except Exception as e:
    st.error(f"Error loading models or dataset: {e}. Please ensure src/train.py has been executed.")
    st.stop()

# Sidebar
st.sidebar.image("https://img.icons8.com/fluency/96/bullseye.png", width=80)
st.sidebar.title("Churn Intelligence")
st.sidebar.caption("AI-Powered Retention & Risk Prevention")
st.sidebar.markdown("---")

st.sidebar.markdown("### 📌 Model Information")
st.sidebar.info(f"""
- **Champion Model**: XGBoost Classifier
- **Test ROC-AUC**: {metrics["XGBoost"]["roc_auc"]:.4f}
- **Test Accuracy**: {metrics["XGBoost"]["accuracy"]:.2%}
- **Evaluation Metric**: Stratified ROC-AUC & F1
""")

st.sidebar.markdown("### 👤 Author Portfolio")
st.sidebar.markdown("""
- **Developer**: Himel Debnath
- **Repository**: [Customer-Churn-Prediction](https://github.com/himel7009/Customer-Churn-Prediction)
- **Tech Stack**: Python, XGBoost, TensorFlow, Streamlit, FastAPI
""")

# Main Title
st.title("🎯 Customer Churn Intelligence Platform")
st.markdown("Predict customer defection, uncover behavioral risk drivers, and trigger automated retention workflows.")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Real-time Prediction",
    "📁 Batch Scoring",
    "📊 Exploratory Insights",
    "🏆 Model Benchmarks"
])

# ==============================================================================
# TAB 1: REAL-TIME PREDICTION
# ==============================================================================
with tab1:
    st.subheader("Customer Risk Assessment")
    st.write("Enter the customer's attributes to calculate churn probability and tailored retention interventions.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 👤 Demographics & Identity")
        credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=650, step=1)
        geography = st.selectbox("Geography", options=["France", "Germany", "Spain"], index=0)
        gender = st.selectbox("Gender", options=["Female", "Male"], index=0)
        age = st.slider("Customer Age", min_value=18, max_value=92, value=42, step=1)
        tenure = st.slider("Tenure (Years as Customer)", min_value=0, max_value=10, value=4, step=1)

    with col2:
        st.markdown("#### 💳 Financials & Engagement")
        balance = st.number_input("Account Balance (€)", min_value=0.0, max_value=300000.0, value=75000.0, step=1000.0)
        num_products = st.selectbox("Number of Products", options=[1, 2, 3, 4], index=0)
        has_card = st.radio("Has Credit Card?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)
        is_active = st.radio("Is Active Member?", options=[1, 0], format_func=lambda x: "Yes (Active)" if x == 1 else "No (Inactive)", horizontal=True)
        estimated_salary = st.number_input("Estimated Annual Salary (€)", min_value=0.0, max_value=250000.0, value=95000.0, step=1000.0)

    customer_dict = {
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_card,
        "IsActiveMember": is_active,
        "EstimatedSalary": estimated_salary,
    }

    predict_btn = st.button("🚀 Calculate Churn Probability", type="primary", width="stretch")

    if predict_btn:
        input_df = pd.DataFrame([customer_dict])
        encoded_df, _ = pipeline.transform(input_df)
        prob = float(model.predict_proba(encoded_df)[:, 1][0])
        explanation = explain_customer_risk(customer_dict, prob)

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 1.3])

        with res_col1:
            # Plotly Gauge Chart
            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Churn Risk Probability (%)", 'font': {'size': 20}},
                number={'suffix': "%", 'valueformat': ".1f"},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1},
                    'bar': {'color': "#ef4444" if prob >= 0.65 else ("#f59e0b" if prob >= 0.35 else "#10b981")},
                    'bgcolor': "#1e293b",
                    'steps': [
                        {'range': [0, 35], 'color': "rgba(16, 185, 129, 0.25)"},
                        {'range': [35, 65], 'color': "rgba(245, 158, 11, 0.25)"},
                        {'range': [65, 100], 'color': "rgba(239, 68, 68, 0.25)"}
                    ],
                    'threshold': {
                        'line': {'color': "white", 'width': 3},
                        'thickness': 0.75,
                        'value': prob * 100
                    }
                }
            ))
            gauge_fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(gauge_fig, width="stretch")

            risk_class = explanation["risk_level"].lower()
            st.markdown(f"### Classification: <span class='badge-{risk_class}'>{explanation['risk_level']} Risk ({prob:.1%})</span>", unsafe_allow_html=True)
            st.write(f"**Action Urgency**: {explanation['urgency']}")

        with res_col2:
            st.markdown("### ⚠️ Key Risk Drivers Identified")
            if explanation["risk_factors"]:
                for item in explanation["risk_factors"]:
                    st.markdown(f"- **{item['factor']}** ({item['impact']}): {item['detail']}")
            else:
                st.success("No critical risk drivers flagged for this profile.")

            if explanation["retention_buffers"]:
                st.markdown("### 🛡️ Retention Buffers (Positive Signals)")
                for buf in explanation["retention_buffers"]:
                    st.markdown(f"- ✅ {buf}")

            st.markdown("### 💡 Recommended Retention Playbook")
            for action in explanation["retention_strategies"]:
                st.info(f"👉 **Playbook Action**: {action}")

# ==============================================================================
# TAB 2: BATCH SCORING
# ==============================================================================
with tab2:
    st.subheader("Batch Customer Risk Scoring")
    st.write("Upload a CSV file containing multiple customers to score them simultaneously.")

    # Sample download template
    sample_df = raw_df.drop(columns=["Exited"]).head(20)
    csv_buffer = io.StringIO()
    sample_df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="📥 Download Sample CSV Template",
        data=csv_buffer.getvalue(),
        file_name="sample_customers_to_score.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

    if uploaded_file is not None:
        # Anything can be uploaded here, so explain a bad file instead of crashing
        try:
            batch_df = pd.read_csv(uploaded_file)
            if batch_df.empty:
                raise ValueError("The file has no customers in it")
            X_batch_encoded, _ = pipeline.transform(batch_df)
        except (ValueError, UnicodeDecodeError) as e:
            st.error(f"This file could not be scored. {e}")
            uploaded_file = None

    if uploaded_file is not None:
        st.write(f"Loaded **{len(batch_df)}** records for batch evaluation.")

        with st.spinner("Executing ML inference pipeline..."):
            probs = model.predict_proba(X_batch_encoded)[:, 1]
            preds = (probs >= 0.5).astype(int)

            result_df = batch_df.copy()
            result_df["Churn_Probability"] = np.round(probs, 4)
            result_df["Predicted_Churn"] = preds
            result_df["Risk_Tier"] = pd.cut(
                probs,
                bins=[-0.01, 0.35, 0.65, 1.0],
                labels=["Low Risk", "Medium Risk", "High Risk"]
            )

        # Metrics overview
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Customers Scored", len(result_df))
        m2.metric("Flagged Churners", int(preds.sum()))
        m3.metric("Projected Churn Rate", f"{(preds.sum() / len(result_df)):.1%}")
        high_risk_count = int((result_df["Risk_Tier"] == "High Risk").sum())
        m4.metric("High-Risk Retention Targets", high_risk_count)

        # Risk distribution bar chart
        tier_counts = result_df["Risk_Tier"].value_counts().reset_index()
        tier_counts.columns = ["Risk Tier", "Count"]
        fig_batch = px.bar(
            tier_counts,
            x="Risk Tier",
            y="Count",
            color="Risk Tier",
            color_discrete_map={"Low Risk": "#10b981", "Medium Risk": "#f59e0b", "High Risk": "#ef4444"},
            title="Batch Customer Risk Tier Distribution"
        )
        fig_batch.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_batch, width="stretch")

        st.dataframe(result_df, width="stretch")

        # Download scored CSV
        scored_csv = io.StringIO()
        result_df.to_csv(scored_csv, index=False)
        st.download_button(
            label="💾 Download Full Scored Results (CSV)",
            data=scored_csv.getvalue(),
            file_name="churn_predictions_scored.csv",
            mime="text/csv",
        )

# ==============================================================================
# TAB 3: EXPLORATORY DATA INSIGHTS
# ==============================================================================
with tab3:
    st.subheader("Exploratory Data Analysis & Strategic Insights")
    st.write("Understand the root causes of customer defection across demographic, geographic, and behavioral dimensions.")

    row1_c1, row1_c2 = st.columns(2)

    with row1_c1:
        # Churn by Geography
        geo_churn = raw_df.groupby("Geography")["Exited"].mean().reset_index()
        geo_churn["Churn_Rate"] = geo_churn["Exited"] * 100
        fig_geo = px.bar(
            geo_churn,
            x="Geography",
            y="Churn_Rate",
            color="Geography",
            text="Churn_Rate",
            title="Churn Rate by Country (%)",
            color_discrete_sequence=["#3b82f6", "#ef4444", "#10b981"]
        )
        fig_geo.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_geo.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig_geo, width="stretch")

    with row1_c2:
        # Churn by Products
        prod_churn = raw_df.groupby("NumOfProducts")["Exited"].mean().reset_index()
        prod_churn["Churn_Rate"] = prod_churn["Exited"] * 100
        fig_prod = px.bar(
            prod_churn,
            x="NumOfProducts",
            y="Churn_Rate",
            color="NumOfProducts",
            text="Churn_Rate",
            title="Churn Rate by Number of Products Held (%)",
            color_continuous_scale="Reds"
        )
        fig_prod.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_prod.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig_prod, width="stretch")

    row2_c1, row2_c2 = st.columns(2)

    with row2_c1:
        # Age distribution
        fig_age = px.histogram(
            raw_df,
            x="Age",
            color="Exited",
            barmode="overlay",
            nbins=30,
            title="Age Distribution by Churn Status",
            color_discrete_map={0: "#3b82f6", 1: "#ef4444"},
            labels={"Exited": "Exited (1=Yes, 0=No)"}
        )
        fig_age.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_age, width="stretch")

    with row2_c2:
        # Active Member Churn
        act_churn = raw_df.groupby(["IsActiveMember", "Gender"])["Exited"].mean().reset_index()
        act_churn["Activity"] = act_churn["IsActiveMember"].map({0: "Inactive", 1: "Active"})
        act_churn["Churn_Rate"] = act_churn["Exited"] * 100
        fig_act = px.bar(
            act_churn,
            x="Activity",
            y="Churn_Rate",
            color="Gender",
            barmode="group",
            text="Churn_Rate",
            title="Churn Rate by Activity & Gender (%)"
        )
        fig_act.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_act.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig_act, width="stretch")

    st.markdown("### 🧠 Executive Takeaways & Business Findings")
    st.markdown("""
    1. **Germany Outlier Effect**: Customers in Germany churn at **32.4%**, which is more than double France (16.2%) and Spain (16.7%).
    2. **The 2-Product Sweet Spot**: Customers with exactly 2 products have the lowest churn rate (**7.6%**). Customers with 3 products churn at **82.7%**, and 4 products have a **100%** churn rate.
    3. **Age Vulnerability**: Older customers (ages 40-65) have the highest churn propensity, indicating competitive dissatisfaction with wealth services.
    4. **Inactivity Risk**: Inactive customers churn at **26.9%** compared to **14.3%** for active members.
    """)

# ==============================================================================
# TAB 4: MODEL BENCHMARKS
# ==============================================================================
with tab4:
    st.subheader("Model Benchmark & Evaluation Leaderboard")
    st.write("Rigorous comparative analysis across 5 classification architectures on the unseen holdout test set.")

    # Leaderboard Table
    table_rows = []
    for m_name, m_data in metrics.items():
        table_rows.append({
            "Algorithm": m_name,
            "Accuracy": f"{m_data['accuracy']:.4f}",
            "Precision": f"{m_data['precision']:.4f}",
            "Recall": f"{m_data['recall']:.4f}",
            "F1-Score": f"{m_data['f1']:.4f}",
            "ROC-AUC": f"{m_data['roc_auc']:.4f}",
            "Optimal F1": f"{m_data.get('optimal_f1', 0):.4f}"
        })
    bench_df = pd.DataFrame(table_rows)
    st.dataframe(bench_df, width="stretch")

    # ROC Curves
    st.markdown("#### 📈 Multi-Model ROC Curves")
    roc_fig = go.Figure()
    roc_fig.add_shape(
        type='line', line=dict(dash='dash', color='gray'),
        x0=0, x1=1, y0=0, y1=1
    )

    colors = ["#94a3b8", "#38bdf8", "#34d399", "#f43f5e", "#a855f7"]
    for idx, (m_name, m_data) in enumerate(metrics.items()):
        if "roc_curve" in m_data:
            roc_fig.add_trace(go.Scatter(
                x=m_data["roc_curve"]["fpr"],
                y=m_data["roc_curve"]["tpr"],
                name=f"{m_name} (AUC = {m_data['roc_auc']:.3f})",
                mode='lines',
                line=dict(color=colors[idx % len(colors)], width=2)
            ))

    roc_fig.update_layout(
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Sensitivity / Recall)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=500,
        legend=dict(x=0.6, y=0.1)
    )
    st.plotly_chart(roc_fig, width="stretch")

    # Feature Importance for Champion Model
    xgb_metrics = metrics.get("XGBoost", {})
    if "feature_importances" in xgb_metrics:
        st.markdown("#### 🌲 XGBoost Feature Importances")
        fi_dict = xgb_metrics["feature_importances"]
        fi_df = pd.DataFrame(list(fi_dict.items()), columns=["Feature", "Importance"]).sort_values("Importance", ascending=True)

        fig_fi = px.bar(
            fi_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance Ranking (Information Gain / Weight)",
            color="Importance",
            color_continuous_scale="Viridis"
        )
        fig_fi.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=550)
        st.plotly_chart(fig_fi, width="stretch")

st.markdown("---")
st.caption("Developed by Himel Debnath • Customer Churn Prediction & Retention Analytics Platform")
