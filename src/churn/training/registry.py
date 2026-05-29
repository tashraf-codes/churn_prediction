from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC


class ModelRegistry:
    def __init__(self):
        self.models = {
            "logistic_regression": LogisticRegression(max_iter=1000),
            "random_forest": RandomForestClassifier(),
            "svm": SVC(probability=True),
            "gradient_boosting": GradientBoostingClassifier(),
        }

    def get(self, name: str):
        if name not in self.models:
            raise ValueError(f"Model '{name}' not found in registry")

        return self.models[name]

    def list_models(self):
        return list(self.models.keys())