import pandas as pd
from churn.training.evaluator import Evaluator
from churn.training.registry import ModelRegistry
from churn.training.feature_engineer import FeatureEngineer


def test_evaluator_runs():
    df = pd.DataFrame({
        "customerID": ["1", "2"],
        "tenure": [10, 5],
        "MonthlyCharges": [50.0, 70.0],
        "TotalCharges": [500.0, 300.0],
        "Churn": ["No", "Yes"]
    })

    registry = ModelRegistry()
    model = registry.get("logistic_regression")

    fe = FeatureEngineer()
    pipeline = fe.build_pipeline(df, model)

    X = df.drop(columns=["Churn", "customerID"])
    y = df["Churn"]

    pipeline.fit(X, y)

    evaluator = Evaluator()
    results = evaluator.evaluate(pipeline, X, y)

    assert "accuracy" in results
    assert "f1" in results