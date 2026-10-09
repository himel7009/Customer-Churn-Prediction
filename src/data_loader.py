"""
Data ingestion, validation, and SQL querying utilities.
"""
import sqlite3
import pandas as pd
from src.config import BANK_DATA_PATH, TELCO_DATA_PATH

def load_bank_data(filepath=BANK_DATA_PATH) -> pd.DataFrame:
    """Load and validate the Bank Customer Churn dataset."""
    df = pd.read_csv(filepath)
    required_cols = [
        "CreditScore", "Geography", "Gender", "Age", "Tenure",
        "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
        "EstimatedSalary", "Exited"
    ]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column in bank dataset: {col}")
    return df

def load_telco_data(filepath=TELCO_DATA_PATH) -> pd.DataFrame:
    """Load the Telco Churn dataset."""
    try:
        df = pd.read_excel(filepath, engine="xlrd")
    except Exception:
        df = pd.read_excel(filepath)
    return df

def get_sql_connection(bank_df: pd.DataFrame = None, telco_df: pd.DataFrame = None) -> sqlite3.Connection:
    """
    Creates an in-memory SQLite database populated with the datasets
    to execute analytical SQL queries.
    """
    conn = sqlite3.connect(":memory:")
    if bank_df is None:
        bank_df = load_bank_data()
    bank_df.to_sql("bank_customers", conn, if_exists="replace", index=False)

    if telco_df is None:
        try:
            telco_df = load_telco_data()
            telco_df.to_sql("telco_customers", conn, if_exists="replace", index=False)
        except Exception:
            pass

    return conn

def run_sql_query(query: str, conn: sqlite3.Connection = None) -> pd.DataFrame:
    """Execute a SQL query and return results as a DataFrame."""
    close_conn = False
    if conn is None:
        conn = get_sql_connection()
        close_conn = True
    result_df = pd.read_sql_query(query, conn)
    if close_conn:
        conn.close()
    return result_df
