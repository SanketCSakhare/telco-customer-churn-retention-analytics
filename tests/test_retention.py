import pandas as pd
import pytest

from src.analyse_retention import clean_and_validate, prepare_matrix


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


def test_holdout_preprocessing_reuses_training_schema_and_statistics():
    first = valid_customer()
    second = {**valid_customer(), "customerID": "A-2", "tenure": 24, "MonthlyCharges": 80}
    training = pd.DataFrame([first, second])
    train_matrix, columns, means, scales = prepare_matrix(training)

    holdout = pd.DataFrame(
        [{**valid_customer(), "customerID": "A-3", "Contract": "Unseen", "tenure": 60}]
    )
    holdout_matrix, holdout_columns, holdout_means, holdout_scales = prepare_matrix(
        holdout, columns=columns, means=means, scales=scales
    )

    assert holdout_columns.equals(columns)
    assert holdout_matrix.columns.equals(train_matrix.columns)
    assert holdout_means.equals(means)
    assert holdout_scales.equals(scales)
    assert holdout_matrix.iloc[0]["tenure"] == pytest.approx(
        (60 - means["tenure"]) / scales["tenure"]
    )
