import pandas as pd
import pytest

from src.analyse_retention import clean_and_validate


def valid_customer():
    return {
        "customerID": "A-1", "SeniorCitizen": 0, "tenure": 12,
        "InternetService": "DSL", "OnlineSecurity": "Yes", "TechSupport": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 60,
        "TotalCharges": "720", "Churn": "No",
    }


def test_total_charges_is_cleaned():
    result = clean_and_validate(pd.DataFrame([valid_customer()]))
    assert result.iloc[0]["TotalCharges"] == pytest.approx(720)


def test_duplicate_customers_are_rejected():
    row = valid_customer()
    with pytest.raises(ValueError, match="unique"):
        clean_and_validate(pd.DataFrame([row, row]))


def test_invalid_churn_label_is_rejected():
    row = valid_customer()
    row["Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Yes or No"):
        clean_and_validate(pd.DataFrame([row]))

