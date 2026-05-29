from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, func, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from churn.db.models import CustomerData, TrainingJob, TrainingRun, InferenceLog, Client
from datetime import datetime
from typing import Optional
import pandas as pd


class CustomerDataRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def bulk_insert(self, rows: list[dict]):
        objects = [CustomerData(**row) for row in rows]
        self.session.add_all(objects)
        await self.session.commit()

    async def bulk_upsert(self, rows: list[dict], batch_size: int = 500):
        if not rows:
            return
        update_keys = [c for c in rows[0] if c != "customer_id"]
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            stmt = pg_insert(CustomerData).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=["customer_id"],
                set_={c: stmt.excluded[c] for c in update_keys},
            )
            await self.session.execute(stmt)
        await self.session.commit()

    async def get_all(self, split: Optional[str] = None, limit: int = 100, offset: int = 0):
        q = select(CustomerData)
        if split:
            q = q.where(CustomerData.split == split)
        q = q.offset(offset).limit(limit)
        result = await self.session.execute(q)
        return result.scalars().all()

    async def count(self, split: Optional[str] = None) -> int:
        q = select(func.count()).select_from(CustomerData)
        if split:
            q = q.where(CustomerData.split == split)
        result = await self.session.execute(q)
        return result.scalar()

    async def get_split_summary(self):
        q = select(CustomerData.split, func.count().label("count")).group_by(CustomerData.split)
        result = await self.session.execute(q)
        return {row.split: row.count for row in result}

    async def update_split(self, customer_ids: list[str], split: str):
        stmt = (
            update(CustomerData)
            .where(CustomerData.customer_id.in_(customer_ids))
            .values(split=split)
        )
        await self.session.execute(stmt)
        await self.session.commit()

    async def get_by_split_as_df(self, split: str) -> pd.DataFrame:
        rows = await self.get_all(split=split, limit=100000)
        if not rows:
            return pd.DataFrame()
        _rename = {
            "customer_id": "customerID", "senior_citizen": "SeniorCitizen",
            "phone_service": "PhoneService", "multiple_lines": "MultipleLines",
            "internet_service": "InternetService", "online_security": "OnlineSecurity",
            "online_backup": "OnlineBackup", "device_protection": "DeviceProtection",
            "tech_support": "TechSupport", "streaming_tv": "StreamingTV",
            "streaming_movies": "StreamingMovies", "paperless_billing": "PaperlessBilling",
            "payment_method": "PaymentMethod", "monthly_charges": "MonthlyCharges",
            "total_charges": "TotalCharges", "churn": "Churn",
            "partner": "Partner", "dependents": "Dependents", "contract": "Contract",
        }
        _drop = {"id", "split", "created_at"}
        data = [
            {_rename.get(c.name, c.name): getattr(r, c.name)
             for c in CustomerData.__table__.columns if c.name not in _drop}
            for r in rows
        ]
        return pd.DataFrame(data)

    async def query_raw(self, sql: str, limit: int = 500):
        safe = sql.strip().lower()
        if not safe.startswith("select"):
            raise ValueError("Only SELECT queries are allowed")
        result = await self.session.execute(text(sql))
        rows = result.fetchmany(limit)
        keys = list(result.keys())
        return [dict(zip(keys, row)) for row in rows]

    async def exists(self) -> bool:
        n = await self.count()
        return n > 0


class TrainingJobRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, job_id: str, config: dict) -> TrainingJob:
        job = TrainingJob(job_id=job_id, status="pending", config=config)
        self.session.add(job)
        await self.session.commit()
        await self.session.refresh(job)
        return job

    async def set_running(self, job_id: str):
        await self.session.execute(
            update(TrainingJob)
            .where(TrainingJob.job_id == job_id)
            .values(status="running", updated_at=datetime.utcnow())
        )
        await self.session.commit()

    async def set_completed(self, job_id: str, best_model_name: str, best_artifact_path: str):
        await self.session.execute(
            update(TrainingJob)
            .where(TrainingJob.job_id == job_id)
            .values(
                status="completed",
                best_model_name=best_model_name,
                best_artifact_path=best_artifact_path,
                updated_at=datetime.utcnow(),
            )
        )
        await self.session.commit()

    async def set_failed(self, job_id: str, error: str):
        await self.session.execute(
            update(TrainingJob)
            .where(TrainingJob.job_id == job_id)
            .values(status="failed", error_message=error, updated_at=datetime.utcnow())
        )
        await self.session.commit()

    async def set_cancelled(self, job_id: str):
        await self.session.execute(
            update(TrainingJob)
            .where(TrainingJob.job_id == job_id)
            .values(status="cancelled", updated_at=datetime.utcnow())
        )
        await self.session.commit()

    async def get(self, job_id: str) -> Optional[TrainingJob]:
        result = await self.session.execute(
            select(TrainingJob).where(TrainingJob.job_id == job_id)
        )
        return result.scalar_one_or_none()

    async def list_all(self, limit: int = 50):
        result = await self.session.execute(
            select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(limit)
        )
        return result.scalars().all()


class TrainingRunRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def save(self, job_id: str, model_name: str, metrics: dict,
                   artifact_path: str, study_plots: Optional[dict] = None) -> TrainingRun:
        run = TrainingRun(
            job_id=job_id,
            model_name=model_name,
            metrics=metrics,
            artifact_path=str(artifact_path),
            study_plots=study_plots,
        )
        self.session.add(run)
        await self.session.commit()
        await self.session.refresh(run)
        return run

    async def get_by_job(self, job_id: str) -> list[TrainingRun]:
        result = await self.session.execute(
            select(TrainingRun).where(TrainingRun.job_id == job_id)
        )
        return result.scalars().all()

    async def list_all(self, limit: int = 100):
        result = await self.session.execute(
            select(TrainingRun).order_by(TrainingRun.created_at.desc()).limit(limit)
        )
        return result.scalars().all()

    async def activate(self, run_id: int):
        await self.session.execute(update(TrainingRun).values(is_active=False))
        await self.session.execute(
            update(TrainingRun).where(TrainingRun.id == run_id).values(is_active=True)
        )
        await self.session.commit()
        result = await self.session.execute(
            select(TrainingRun).where(TrainingRun.id == run_id)
        )
        return result.scalar_one_or_none()

    async def get_active(self) -> Optional[TrainingRun]:
        result = await self.session.execute(
            select(TrainingRun).where(TrainingRun.is_active == True)
        )
        return result.scalar_one_or_none()


class InferenceRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def log(self, mode: str, input_data: dict, prediction: str,
                  probability: Optional[float] = None) -> InferenceLog:
        log = InferenceLog(
            mode=mode,
            input_data=input_data,
            prediction=prediction,
            probability=probability,
        )
        self.session.add(log)
        await self.session.commit()
        await self.session.refresh(log)
        return log

    async def log_batch(self, records: list[dict]):
        objects = [InferenceLog(**r) for r in records]
        self.session.add_all(objects)
        await self.session.commit()

    async def list_all(self, limit: int = 100, offset: int = 0):
        result = await self.session.execute(
            select(InferenceLog).order_by(InferenceLog.created_at.desc())
            .offset(offset).limit(limit)
        )
        return result.scalars().all()
