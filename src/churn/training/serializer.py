import joblib
from pathlib import Path


class ModelSerializer:
    def __init__(self, base_path: str = "artifacts"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def save(self, model, name: str):
        path = self.base_path / f"{name}.joblib"
        joblib.dump(model, path)
        return path

    def load(self, name: str):
        path = self.base_path / f"{name}.joblib"

        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

        return joblib.load(path)