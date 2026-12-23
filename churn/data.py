"""Load the customer CSV, check it and prepare it for training."""

import pandas as pd

NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = [
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod",
    "PaperlessBilling",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"


def load_customers(path: str) -> pd.DataFrame:
    """Return clean rows. Stop with a clear error if the file is not usable."""
    df = pd.read_csv(path)

    missing = [c for c in ["customerID", *FEATURES, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    df = df.drop_duplicates(subset="customerID")
    for column in NUMERIC:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=[*FEATURES, TARGET])

    if not df[TARGET].isin(["Yes", "No"]).all():
        raise ValueError("Churn must be Yes or No")
    if (df[NUMERIC] < 0).any().any():
        raise ValueError("Tenure and monthly charges cannot be negative")

    # Gender and age group are left out on purpose: the model should not use them.
    result = df[FEATURES].copy()
    result[TARGET] = (df[TARGET] == "Yes").astype(int)
    return result.reset_index(drop=True)
