import pandas as pd
import pytest

from churn.data.validator import SchemaValidator


def test_valid_data():
    df = pd.DataFrame({
        "customerID": ["1"],
        "gender": ["Male"],
        "SeniorCitizen": [0],
        "Partner": ["Yes"],
        "Dependents": ["No"],
        "tenure": [10],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["DSL"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["Yes"],
        "StreamingTV": ["No"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [50.0],
        "TotalCharges": [500.0],
        "Churn": ["No"]
    })

    validator = SchemaValidator()
    validated = validator.validate(df)

    assert validated is not None


def test_invalid_data():
    df = pd.DataFrame({
        "customerID": ["1"],
        "gender": ["Invalid"],  # ❌
        "SeniorCitizen": [0],
        "Partner": ["Yes"],
        "Dependents": ["No"],
        "tenure": [10],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["DSL"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["Yes"],
        "StreamingTV": ["No"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [50.0],
        "TotalCharges": [500.0],
        "Churn": ["No"]
    })

    validator = SchemaValidator()

    with pytest.raises(ValueError):
        validator.validate(df)