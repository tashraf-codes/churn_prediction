import pandas as pd
from churn.training.feature_engineer import FeatureEngineer
from churn.training.registry import ModelRegistry


def test_pipeline_builds():
    df = pd.DataFrame({
        "customerID": ["1"],
        "tenure": [10],
        "MonthlyCharges": [50.0],
        "TotalCharges": [500.0],
        "Churn": ["No"]
    })

    registry = ModelRegistry()
    model = registry.get("logistic_regression")

    fe = FeatureEngineer()
    pipeline = fe.build_pipeline(df, model)

    assert pipeline is not None