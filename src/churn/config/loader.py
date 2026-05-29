import yaml
from pathlib import Path

from churn.config.schemas import TrainingConfig, DatabaseConfig, APIConfig


class ConfigLoader:
    def __init__(self, base_path: str = "configs"):
        self.base_path = Path(base_path)

    def _read_yaml(self, file_name: str) -> dict:
        path = self.base_path / file_name

        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if data is None:
            raise ValueError(f"Empty config file: {path}")

        return data

    def load_training(self) -> TrainingConfig:
        data = self._read_yaml("training.yaml")
        try:
            return TrainingConfig(**data)
        except Exception as e:
            raise ValueError(f"Invalid training config: {e}")

    def load_database(self) -> DatabaseConfig:
        data = self._read_yaml("database.yaml")

        if "database" not in data:
            raise ValueError("Missing 'database' section in database.yaml")

        try:
            return DatabaseConfig(**data["database"])
        except Exception as e:
            raise ValueError(f"Invalid database config: {e}")

    def load_api(self) -> APIConfig:
        data = self._read_yaml("api.yaml")

        if "api" not in data:
            raise ValueError("Missing 'api' section in api.yaml")

        try:
            return APIConfig(**data["api"])
        except Exception as e:
            raise ValueError(f"Invalid API config: {e}")