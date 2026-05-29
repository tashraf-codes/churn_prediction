import pandera.pandas as pa
from pandera import Column, Check


def get_raw_data_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "customerID": Column(str),
            "gender": Column(str, Check.isin(["Male", "Female"])),
            "SeniorCitizen": Column(int, Check.isin([0, 1])),
            "Partner": Column(str, Check.isin(["Yes", "No"])),
            "Dependents": Column(str, Check.isin(["Yes", "No"])),
            "tenure": Column(int, Check.ge(0)),
            "PhoneService": Column(str, Check.isin(["Yes", "No"])),
            "MultipleLines": Column(str),
            "InternetService": Column(str),
            "OnlineSecurity": Column(str),
            "OnlineBackup": Column(str),
            "DeviceProtection": Column(str),
            "TechSupport": Column(str),
            "StreamingTV": Column(str),
            "StreamingMovies": Column(str),
            "Contract": Column(str),
            "PaperlessBilling": Column(str, Check.isin(["Yes", "No"])),
            "PaymentMethod": Column(str),
            "MonthlyCharges": Column(float, Check.ge(0)),
            "TotalCharges": Column(float, nullable=True),
            "Churn": Column(str, Check.isin(["Yes", "No"]))
        },
        coerce=True,
        strict=True
    )