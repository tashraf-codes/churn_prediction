import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.ext.asyncio import AsyncSession
import io

from churn.api.schemas import PredictRequest, PredictResponse, BatchPredictRequest, BatchPredictResponse
from churn.api.service import PredictionService
from churn.db.session import get_db
from churn.db.repository import CustomerDataRepository, InferenceRepository

router = APIRouter(prefix="/api/inference", tags=["inference"])


def _service() -> PredictionService:
    svc = PredictionService.get()
    if not svc.is_loaded:
        raise HTTPException(503, "No active model loaded. Activate a model first.")
    return svc


@router.post("/single", response_model=PredictResponse)
async def predict_single(req: PredictRequest, db: AsyncSession = Depends(get_db)):
    svc = _service()
    df = pd.DataFrame([req.model_dump()])

    try:
        prediction = str(svc.predict(df)[0])
        proba = svc.predict_proba(df)
        probability = float(proba[0]) if proba is not None else None
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {e}")

    await InferenceRepository(db).log(
        mode="single",
        input_data=req.model_dump(),
        prediction=prediction,
        probability=probability,
    )

    return PredictResponse(prediction=prediction, probability=probability)


@router.post("/batch/db", response_model=BatchPredictResponse)
async def predict_batch_from_db(req: BatchPredictRequest, db: AsyncSession = Depends(get_db)):
    svc = _service()
    data_repo = CustomerDataRepository(db)

    if req.customer_ids:
        rows = await data_repo.get_all(split="inference", limit=100000)
        rows = [r for r in rows if r.customer_id in set(req.customer_ids)]
    else:
        rows = await data_repo.get_all(split="inference", limit=100000)

    if not rows:
        raise HTTPException(400, "No inference-split rows found")

    col_map = {
        "customer_id": "customerID", "senior_citizen": "SeniorCitizen",
        "partner": "Partner", "dependents": "Dependents", "contract": "Contract",
        "phone_service": "PhoneService", "multiple_lines": "MultipleLines",
        "internet_service": "InternetService", "online_security": "OnlineSecurity",
        "online_backup": "OnlineBackup", "device_protection": "DeviceProtection",
        "tech_support": "TechSupport", "streaming_tv": "StreamingTV",
        "streaming_movies": "StreamingMovies", "paperless_billing": "PaperlessBilling",
        "payment_method": "PaymentMethod", "monthly_charges": "MonthlyCharges",
        "total_charges": "TotalCharges", "churn": "Churn",
    }

    records = []
    for r in rows:
        d = {c.name: getattr(r, c.name) for c in r.__table__.columns}
        renamed = {}
        for k, v in d.items():
            renamed[col_map.get(k, k)] = v
        records.append(renamed)

    df = pd.DataFrame(records)
    customer_ids = df["customerID"].tolist() if "customerID" in df.columns else []

    try:
        predictions = svc.predict(df).tolist()
        probas_arr = svc.predict_proba(df)
        probas = probas_arr.tolist() if probas_arr is not None else [None] * len(predictions)
    except Exception as e:
        raise HTTPException(500, f"Batch prediction failed: {e}")

    results = []
    log_records = []
    for i, (pred, prob) in enumerate(zip(predictions, probas)):
        cid = customer_ids[i] if i < len(customer_ids) else None
        results.append({"customer_id": cid, "prediction": str(pred), "probability": prob})
        log_records.append({
            "mode": "batch",
            "input_data": {"customer_id": cid},
            "prediction": str(pred),
            "probability": float(prob) if prob is not None else None,
        })

    await InferenceRepository(db).log_batch(log_records)

    return BatchPredictResponse(results=results, total=len(results))


@router.post("/batch/upload", response_model=BatchPredictResponse)
async def predict_batch_upload(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    svc = _service()

    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files accepted")

    content = await file.read()
    try:
        df = pd.read_csv(io.StringIO(content.decode("utf-8")))
    except Exception as e:
        raise HTTPException(400, f"Failed to parse CSV: {e}")

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    try:
        predictions = svc.predict(df).tolist()
        probas_arr = svc.predict_proba(df)
        probas = probas_arr.tolist() if probas_arr is not None else [None] * len(predictions)
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {e}")

    customer_ids = df["customerID"].tolist() if "customerID" in df.columns else [None] * len(predictions)

    results = []
    for i, (pred, prob) in enumerate(zip(predictions, probas)):
        results.append({
            "customer_id": customer_ids[i],
            "prediction": str(pred),
            "probability": float(prob) if prob is not None else None,
        })

    return BatchPredictResponse(results=results, total=len(results))
