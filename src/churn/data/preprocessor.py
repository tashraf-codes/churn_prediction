import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


class Preprocessor:
    def __init__(self):
        self.pipeline = None

    def build(self, df: pd.DataFrame):
        numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]

        categorical_features = df.select_dtypes(include=["object", "string"]).columns.tolist() 

        # remove non-feature columns
        for col in ["customerID", "Churn"]:
            if col in categorical_features:
                categorical_features.remove(col)

        numeric_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(handle_unknown="ignore")
        transformers = [
            ("num", numeric_transformer, numeric_features),
        ]

        if categorical_features:
            transformers.append(
                ("cat", categorical_transformer, categorical_features)
            )

        self.pipeline = ColumnTransformer(transformers=transformers)

        return self.pipeline

