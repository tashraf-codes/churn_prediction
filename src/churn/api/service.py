import joblib
import shutil
from pathlib import Path


class PredictionService:
    _instance = None

    def __init__(self, model_path: str = "artifacts/best_model.joblib"):
        self.model_path = Path(model_path)
        self.pipeline = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
            try:
                cls._instance.load()
            except FileNotFoundError:
                pass
        return cls._instance

    def load(self, path: str = None):
        p = Path(path) if path else self.model_path
        if not p.exists():
            raise FileNotFoundError(f"Model not found: {p}")
        self.pipeline = joblib.load(p)
        self.model_path = p

    def reload(self, artifact_path: str):
        dest = Path("artifacts/best_model.joblib")
        src = Path(artifact_path)
        if src != dest:
            shutil.copy2(src, dest)
        self.load(str(dest))

    def predict(self, df):
        if self.pipeline is None:
            raise RuntimeError("No model loaded. Train a model first.")
        return self.pipeline.predict(df)

    def predict_proba(self, df):
        if self.pipeline is None:
            raise RuntimeError("No model loaded. Train a model first.")
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(df)[:, 1]
        return None

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None
