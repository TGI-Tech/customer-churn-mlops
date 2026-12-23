"""Run `python -m churn.train` first: the API tests use the trained model."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.api import app
from churn.data import load_customers

client = TestClient(app)
RISKY = {
    "tenure": 1,
    "MonthlyCharges": 95.0,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "PaymentMethod": "Electronic check",
    "PaperlessBilling": "Yes",
}
LOYAL = {
    **RISKY,
    "tenure": 70,
    "Contract": "Two year",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "TechSupport": "Yes",
    "PaymentMethod": "Credit card (automatic)",
}


def test_data_is_clean():
    df = load_customers("data/customers.csv")
    assert len(df) > 7000
    assert not df.isna().any().any()
    assert set(df["Churn"]) == {0, 1}
    assert "gender" not in df


def test_duplicates_and_bad_numbers_are_removed(tmp_path):
    rows = pd.read_csv("data/customers.csv", dtype=str).head(3)
    rows.loc[2, "tenure"] = "unknown"
    path = tmp_path / "customers.csv"
    pd.concat([rows, rows.head(1)]).to_csv(path, index=False)
    assert len(load_customers(path)) == 2


def test_missing_column_gives_clear_error(tmp_path):
    path = tmp_path / "customers.csv"
    pd.read_csv("data/customers.csv").drop(columns="Contract").head().to_csv(path, index=False)
    with pytest.raises(ValueError, match="Contract"):
        load_customers(path)


def test_risky_customer_scores_higher_than_loyal_customer():
    risky = client.post("/predict", json=RISKY).json()
    loyal = client.post("/predict", json=LOYAL).json()
    assert risky["at_risk"] is True
    assert loyal["at_risk"] is False
    assert 0 <= loyal["probability"] < risky["probability"] <= 1


@pytest.mark.parametrize("change", [{"tenure": -1}, {"Contract": "Weekly"}, {"tenure": None}])
def test_bad_input_is_refused(change):
    assert client.post("/predict", json={**RISKY, **change}).status_code == 422


def test_health_model_and_metrics():
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model").json()["test_auc"] >= 0.80
    text = client.get("/metrics").text
    assert "churn_predictions_total" in text
    assert "churn_request_seconds" in text
