import pandas as pd
from churn.data.preprocessor import Preprocessor


def test_preprocessor_runs():
    df = pd.DataFrame({
        "customerID": ["1"],
        "tenure": [10],
        "MonthlyCharges": [50.0],
        "TotalCharges": [500.0],
        "Churn": ["No"]
    })

    preprocessor = Preprocessor()
    X, y = preprocessor.fit_transform(df)

    assert X is not None
    assert len(y) == 1