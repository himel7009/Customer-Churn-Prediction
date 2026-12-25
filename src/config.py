"""
Configuration and constants for the Customer Churn Prediction project.
"""
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BANK_DATA_PATH = DATA_DIR / "Churn_Modelling.csv"
TELCO_DATA_PATH = DATA_DIR / "dataset.xls"

BEST_MODEL_PATH = MODEL_DIR / "best_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.json"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
ANN_MODEL_PATH = MODEL_DIR / "ann_model.keras"

# Column definitions
TARGET_COL = "Exited"
DROP_COLS = ["RowNumber", "CustomerId", "Surname"]
CATEGORICAL_COLS = ["Geography", "Gender"]
NUMERICAL_COLS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

# Every value the model knows, in training order. The first of each is the
# baseline that one-hot encoding leaves out.
CATEGORIES = {
    "Geography": ["France", "Germany", "Spain"],
    "Gender": ["Female", "Male"],
}

# Random Seed for reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.2
