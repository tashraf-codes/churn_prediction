from pydantic import BaseModel, Field
from typing import List, Optional


class ModelConfig(BaseModel):
    name: str


class MetricsConfig(BaseModel):
    primary: str
    secondary: str


class TuningConfig(BaseModel):
    enabled: bool = True
    n_trials: int = Field(default=10, ge=0)
    timeout: int = Field(default=60, gt=0)


class DataConfig(BaseModel):
    path: str
    target: str


class ValidationConfig(BaseModel):
    method: str
    folds: int = Field(default=5, ge=2)


class TrainingConfig(BaseModel):
    models: List[ModelConfig]
    metrics: MetricsConfig
    validation: ValidationConfig
    tuning: TuningConfig
    data: DataConfig


class DatabaseSettings(BaseModel):
    url: str
    echo: bool = False
    pool_size: int = 5


class DBConfig(BaseModel):
    database: DatabaseSettings


class DatabaseConfig(BaseModel):
    url: str
    echo: bool = False
    pool_size: int = 5


class APIConfig(BaseModel):
    host: str
    port: int
    reload: bool
