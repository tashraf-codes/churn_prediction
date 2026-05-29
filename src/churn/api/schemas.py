from pydantic import BaseModel
from typing import Optional, List, Any


class PredictRequest(BaseModel):
    gender: Optional[str] = None
    SeniorCitizen: Optional[int] = None
    Partner: Optional[str] = None
    Dependents: Optional[str] = None
    tenure: int
    PhoneService: Optional[str] = None
    MultipleLines: Optional[str] = None
    InternetService: Optional[str] = None
    OnlineSecurity: Optional[str] = None
    OnlineBackup: Optional[str] = None
    DeviceProtection: Optional[str] = None
    TechSupport: Optional[str] = None
    StreamingTV: Optional[str] = None
    StreamingMovies: Optional[str] = None
    Contract: Optional[str] = None
    PaperlessBilling: Optional[str] = None
    PaymentMethod: Optional[str] = None
    MonthlyCharges: float
    TotalCharges: float


class PredictResponse(BaseModel):
    prediction: str
    probability: Optional[float] = None


class BatchPredictRequest(BaseModel):
    customer_ids: Optional[List[str]] = None


class BatchPredictResponse(BaseModel):
    results: List[dict]
    total: int


class SplitUpdateRequest(BaseModel):
    customer_ids: List[str]
    split: str


class AutoSplitRequest(BaseModel):
    inference_pct: float = 10.0


class TrainingRequest(BaseModel):
    models: Optional[List[str]] = None
    n_trials: int = 10
    timeout: int = 300
    folds: int = 5
    tuning_enabled: bool = True


class ActivateModelRequest(BaseModel):
    run_id: int


class TableQueryRequest(BaseModel):
    sql: str
    limit: int = 100
    offset: int = 0


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
