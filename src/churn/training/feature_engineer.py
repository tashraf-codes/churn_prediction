from sklearn.pipeline import Pipeline

from churn.data.preprocessor import Preprocessor


class FeatureEngineer:
    def __init__(self):
        self.preprocessor = Preprocessor()

    def build_pipeline(self, df, model):
        # build preprocessing pipeline
        self.preprocessor.build(df)

        return Pipeline(
            steps=[
                ("preprocessing", self.preprocessor.pipeline),
                ("model", model),
            ]
        )