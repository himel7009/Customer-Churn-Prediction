"""
Feature engineering and preprocessing pipeline for Customer Churn Prediction.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.config import (
    CATEGORICAL_COLS,
    CATEGORIES,
    NUMERICAL_COLS,
    DROP_COLS,
    TARGET_COL,
    SCALER_PATH,
    FEATURE_NAMES_PATH,
)

def validate_customers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check customer data before scoring it, and return a cleaned copy.
    Raises ValueError with a message that can be shown to the user.
    """
    missing = [c for c in CATEGORICAL_COLS + NUMERICAL_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    df = df.copy()
    for col, allowed in CATEGORIES.items():
        # Accept "germany" or " Germany " as Germany
        df[col] = df[col].astype(str).str.strip().str.title()
        unknown = sorted(set(df[col]) - set(allowed))
        if unknown:
            raise ValueError(
                f"Unknown {col}: {', '.join(unknown[:5])}. The model only knows {', '.join(allowed)}."
            )

    for col in NUMERICAL_COLS:
        numbers = pd.to_numeric(df[col], errors="coerce")
        if numbers.isna().any():
            rows = (np.flatnonzero(numbers.isna())[:5] + 1).tolist()
            raise ValueError(f"{col} is empty or not a number in data row(s) {rows}")
        df[col] = numbers
    return df


def encode_categories(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode against the fixed category lists.

    pd.get_dummies(drop_first=True) must not be used here: it drops the first
    category *present in the data*, so a single German customer lost the
    Geography_Germany column and was scored as if they were French.
    """
    encoded = df.drop(columns=CATEGORICAL_COLS)
    for col, categories in CATEGORIES.items():
        for category in categories[1:]:
            encoded[f"{col}_{category}"] = (df[col] == category).astype(int)
    return encoded


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply domain-specific feature engineering to customer data.
    """
    df = df.copy()

    # Drop non-predictive identifiers if present
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # 1. Financial Ratios
    df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1.0)

    # 2. Tenure & Age Interactions
    df["TenureAgeRatio"] = df["Tenure"] / (df["Age"] + 1e-5)
    df["CreditScoreAgeRatio"] = df["CreditScore"] / (df["Age"] + 1e-5)

    # 3. Behavioral flags
    df["HasZeroBalance"] = (df["Balance"] == 0).astype(int)
    
    # 4. Demographic & Segment risk interactions
    df["GermanyFemale"] = (
        (df["Geography"] == "Germany") & (df["Gender"] == "Female")
    ).astype(int)
    
    # 5. High Churn Risk Segments (from EDA: Age 40-65 and 3+ products)
    df["HighRiskAge"] = ((df["Age"] >= 40) & (df["Age"] <= 65)).astype(int)
    df["HighRiskProducts"] = (df["NumOfProducts"] >= 3).astype(int)

    return df


class FeaturePipeline:
    """
    Production-ready feature pipeline that guarantees feature consistency
    between training and real-time inference.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = []

    def fit_transform(self, df: pd.DataFrame, target_col: str = TARGET_COL):
        """
        Fit the preprocessor on training data and transform.
        Returns X_df, X_scaled, y
        """
        y = None
        if target_col in df.columns:
            y = df[target_col].values
            df = df.drop(columns=[target_col])

        # Feature engineering
        engineered_df = engineer_features(validate_customers(df))

        # One-hot encoding
        encoded_df = encode_categories(engineered_df)

        self.feature_names = encoded_df.columns.tolist()

        # Scale features
        scaled_data = self.scaler.fit_transform(encoded_df)

        return encoded_df, scaled_data, y

    def transform(self, df: pd.DataFrame):
        """
        Transform new data using fitted preprocessors.
        Guarantees alignment of all dummy columns.
        """
        # Feature engineering
        engineered_df = engineer_features(validate_customers(df))

        # One-hot encoding
        encoded_df = encode_categories(engineered_df)

        # Keep the training column order, and drop any extra uploaded columns
        encoded_df = encoded_df[self.feature_names]

        scaled_data = self.scaler.transform(encoded_df)
        return encoded_df, scaled_data

    def save(self, scaler_path=SCALER_PATH, features_path=FEATURE_NAMES_PATH):
        """Save scaler and feature names for production inference."""
        joblib.dump(self.scaler, scaler_path)
        with open(features_path, "w") as f:
            json.dump(self.feature_names, f, indent=2)

    def load(self, scaler_path=SCALER_PATH, features_path=FEATURE_NAMES_PATH):
        """Load scaler and feature names from disk."""
        self.scaler = joblib.load(scaler_path)
        with open(features_path, "r") as f:
            self.feature_names = json.load(f)
        return self
