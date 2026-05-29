import io
import random
import pandas as pd
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from churn.db.session import get_db
from churn.db.repository import CustomerDataRepository
from churn.api.schemas import SplitUpdateRequest, AutoSplitRequest

router = APIRouter(prefix="/api/data", tags=["data"])


def _csv_row_to_dict(row: pd.Series) -> dict:
    return {
        "customer_id": row.get("customerID"),
        "gender": row.get("gender"),
        "senior_citizen": int(row.get("SeniorCitizen", 0) or 0),
        "partner": row.get("Partner"),
        "dependents": row.get("Dependents"),
        "tenure": int(row.get("tenure", 0) or 0),
        "phone_service": row.get("PhoneService"),
        "multiple_lines": row.get("MultipleLines"),
        "internet_service": row.get("InternetService"),
        "online_security": row.get("OnlineSecurity"),
        "online_backup": row.get("OnlineBackup"),
        "device_protection": row.get("DeviceProtection"),
        "tech_support": row.get("TechSupport"),
        "streaming_tv": row.get("StreamingTV"),
        "streaming_movies": row.get("StreamingMovies"),
        "contract": row.get("Contract"),
        "paperless_billing": row.get("PaperlessBilling"),
        "payment_method": row.get("PaymentMethod"),
        "monthly_charges": float(row.get("MonthlyCharges", 0) or 0),
        "total_charges": float(row.get("TotalCharges", 0) or 0),
        "churn": row.get("Churn"),
        "split": "train_test",
    }


@router.post("/upload")
async def upload_csv(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are accepted")

    content = await file.read()
    try:
        df = pd.read_csv(io.StringIO(content.decode("utf-8")))
    except Exception as e:
        raise HTTPException(400, f"Failed to parse CSV: {e}")

    if "customerID" not in df.columns:
        raise HTTPException(400, "CSV must contain a 'customerID' column")

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = df["TotalCharges"].replace(r"^\s*$", None, regex=True)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    repo = CustomerDataRepository(db)
    rows = [_csv_row_to_dict(row) for _, row in df.iterrows()]

    try:
        await repo.bulk_upsert(rows)
    except Exception as e:
        raise HTTPException(500, f"DB insert failed: {e}")

    return {"inserted": len(rows), "message": "All rows loaded with split=train_test"}


@router.get("/rows")
async def list_rows(
    split: str = Query(None),
    limit: int = Query(100, le=1000),
    offset: int = Query(0),
    db: AsyncSession = Depends(get_db),
):
    repo = CustomerDataRepository(db)
    rows = await repo.get_all(split=split, limit=limit, offset=offset)
    total = await repo.count(split=split)
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "rows": [
            {c.name: getattr(r, c.name) for c in r.__table__.columns}
            for r in rows
        ],
    }


@router.get("/summary")
async def split_summary(db: AsyncSession = Depends(get_db)):
    repo = CustomerDataRepository(db)
    summary = await repo.get_split_summary()
    total = sum(summary.values())
    return {"total": total, "by_split": summary}


@router.post("/split/update")
async def update_split(body: SplitUpdateRequest, db: AsyncSession = Depends(get_db)):
    valid = {"train_test", "inference"}
    if body.split not in valid:
        raise HTTPException(400, f"split must be one of {valid}")
    repo = CustomerDataRepository(db)
    await repo.update_split(body.customer_ids, body.split)
    return {"updated": len(body.customer_ids), "split": body.split}


@router.post("/split/auto")
async def auto_split(body: AutoSplitRequest, db: AsyncSession = Depends(get_db)):
    if not (0 < body.inference_pct < 100):
        raise HTTPException(400, "inference_pct must be between 0 and 100")

    repo = CustomerDataRepository(db)
    all_rows = await repo.get_all(limit=100000)
    if not all_rows:
        raise HTTPException(400, "No data loaded yet")

    ids = [r.customer_id for r in all_rows]
    random.shuffle(ids)
    n_inference = max(1, int(len(ids) * body.inference_pct / 100))

    inference_ids = ids[:n_inference]
    train_ids = ids[n_inference:]

    await repo.update_split(inference_ids, "inference")
    await repo.update_split(train_ids, "train_test")

    return {
        "total": len(ids),
        "inference": n_inference,
        "train_test": len(train_ids),
    }
