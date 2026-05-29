import asyncio
import threading
import uuid
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from churn.api.schemas import TrainingRequest
from churn.api.service import PredictionService
from churn.config.loader import ConfigLoader
from churn.config.schemas import TrainingConfig, ModelConfig, MetricsConfig, ValidationConfig, TuningConfig, DataConfig
from churn.db.session import get_db, AsyncSessionLocal
from churn.db.repository import CustomerDataRepository, TrainingJobRepository, TrainingRunRepository
from churn.training.trainer import Trainer
from churn.training.selector import ModelSelector
from churn.training.serializer import ModelSerializer

router = APIRouter(prefix="/api/training", tags=["training"])

_executor = ThreadPoolExecutor(max_workers=1)
_cancel_events: dict[str, threading.Event] = {}
_job_logs: dict[str, list] = {}


def _make_log_callback(job_id: str):
    def callback(entry: dict):
        logs = _job_logs.setdefault(job_id, [])
        for i, existing in enumerate(logs):
            if existing["model"] == entry["model"]:
                logs[i] = entry
                return
        logs.append(entry)
    return callback


def _build_config(req: TrainingRequest) -> TrainingConfig:
    loader = ConfigLoader(base_path=Path("configs"))
    base = loader._read_yaml("training.yaml")

    models = [ModelConfig(name=m) for m in req.models] if req.models else [ModelConfig(**m) for m in base["models"]]

    return TrainingConfig(
        models=models,
        metrics=MetricsConfig(**base["metrics"]),
        validation=ValidationConfig(method="cross_validation", folds=req.folds),
        tuning=TuningConfig(enabled=req.tuning_enabled, n_trials=req.n_trials, timeout=req.timeout),
        data=DataConfig(**base["data"]),
    )


def _train_sync(job_id: str, df, config: TrainingConfig, cancel_event: threading.Event):
    from churn.training.trainer import Trainer
    from churn.training.selector import ModelSelector
    from churn.training.serializer import ModelSerializer

    trainer = Trainer(config)
    results = trainer.train(df, cancel_event=cancel_event, progress_callback=_make_log_callback(job_id))

    if cancel_event.is_set():
        return None

    selector = ModelSelector()
    best = selector.select(results, metric=config.metrics.primary)

    serializer = ModelSerializer()
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = serializer.save(best["pipeline"], f"{best['model']}_{ts}")

    return results, best, path


async def _run_training_job(job_id: str, df, config: TrainingConfig, cancel_event: threading.Event):
    async with AsyncSessionLocal() as session:
        job_repo = TrainingJobRepository(session)
        await job_repo.set_running(job_id)

    loop = asyncio.get_event_loop()
    try:
        outcome = await loop.run_in_executor(_executor, _train_sync, job_id, df, config, cancel_event)
    except Exception as e:
        async with AsyncSessionLocal() as session:
            await TrainingJobRepository(session).set_failed(job_id, str(e))
        return

    if outcome is None or cancel_event.is_set():
        async with AsyncSessionLocal() as session:
            await TrainingJobRepository(session).set_cancelled(job_id)
        return

    results, best, artifact_path = outcome

    async with AsyncSessionLocal() as session:
        run_repo = TrainingRunRepository(session)
        for r in results:
            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            a_path = str(artifact_path) if r["model"] == best["model"] else f"artifacts/{r['model']}_{ts}.joblib"
            await run_repo.save(
                job_id=job_id,
                model_name=r["model"],
                metrics=r["metrics"],
                artifact_path=a_path,
                study_plots=r.get("study_plots"),
            )

        job_repo = TrainingJobRepository(session)
        await job_repo.set_completed(job_id, best["model"], str(artifact_path))

    _cancel_events.pop(job_id, None)


@router.post("/run")
async def trigger_training(req: TrainingRequest, db: AsyncSession = Depends(get_db)):
    repo = CustomerDataRepository(db)
    df = await repo.get_by_split_as_df("train_test")
    if df.empty:
        raise HTTPException(400, "No train_test data found. Upload a CSV and assign the split first.")

    config = _build_config(req)
    job_id = str(uuid.uuid4())

    job_repo = TrainingJobRepository(db)
    await job_repo.create(job_id, req.model_dump())

    cancel_event = threading.Event()
    _cancel_events[job_id] = cancel_event

    asyncio.ensure_future(_run_training_job(job_id, df, config, cancel_event))

    return {"job_id": job_id, "status": "running"}


@router.post("/cancel/{job_id}")
async def cancel_training(job_id: str):
    event = _cancel_events.get(job_id)
    if not event:
        raise HTTPException(404, "Job not found or already finished")
    event.set()
    return {"job_id": job_id, "message": "Cancel signal sent"}


@router.get("/jobs/{job_id}/logs")
async def get_logs(job_id: str):
    return {"logs": _job_logs.get(job_id, [])}


@router.get("/jobs")
async def list_jobs(db: AsyncSession = Depends(get_db)):
    jobs = await TrainingJobRepository(db).list_all()
    return [
        {
            "job_id": j.job_id,
            "status": j.status,
            "best_model_name": j.best_model_name,
            "best_artifact_path": j.best_artifact_path,
            "error_message": j.error_message,
            "created_at": j.created_at.isoformat() if j.created_at else None,
            "updated_at": j.updated_at.isoformat() if j.updated_at else None,
        }
        for j in jobs
    ]


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, db: AsyncSession = Depends(get_db)):
    job = await TrainingJobRepository(db).get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    runs = await TrainingRunRepository(db).get_by_job(job_id)
    return {
        "job_id": job.job_id,
        "status": job.status,
        "best_model_name": job.best_model_name,
        "error_message": job.error_message,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "runs": [
            {
                "id": r.id,
                "model_name": r.model_name,
                "metrics": r.metrics,
                "artifact_path": r.artifact_path,
                "is_active": r.is_active,
                "has_plots": bool(r.study_plots),
            }
            for r in runs
        ],
    }


@router.get("/runs")
async def list_runs(db: AsyncSession = Depends(get_db)):
    runs = await TrainingRunRepository(db).list_all()
    return [
        {
            "id": r.id,
            "job_id": r.job_id,
            "model_name": r.model_name,
            "metrics": r.metrics,
            "artifact_path": r.artifact_path,
            "is_active": r.is_active,
            "has_plots": bool(r.study_plots),
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in runs
    ]


@router.post("/runs/{run_id}/activate")
async def activate_model(run_id: int, db: AsyncSession = Depends(get_db)):
    run = await TrainingRunRepository(db).activate(run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    try:
        PredictionService.get().reload(run.artifact_path)
    except Exception as e:
        raise HTTPException(500, f"Model activated in DB but failed to load: {e}")
    return {"run_id": run_id, "model_name": run.model_name, "artifact_path": run.artifact_path}


@router.get("/runs/{run_id}/plots")
async def get_plots(run_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        __import__("sqlalchemy").select(__import__("churn.db.models", fromlist=["TrainingRun"]).TrainingRun)
        .where(__import__("churn.db.models", fromlist=["TrainingRun"]).TrainingRun.id == run_id)
    )
    run = result.scalar_one_or_none()
    if not run:
        raise HTTPException(404, "Run not found")
    if not run.study_plots:
        return {"plots": {}}
    return {"model_name": run.model_name, "plots": run.study_plots}


@router.delete("/runs/{run_id}")
async def delete_run(run_id: int, db: AsyncSession = Depends(get_db)):
    from sqlalchemy import select, delete
    from churn.db.models import TrainingRun
    result = await db.execute(select(TrainingRun).where(TrainingRun.id == run_id))
    run = result.scalar_one_or_none()
    if not run:
        raise HTTPException(404, "Run not found")
    artifact = Path(run.artifact_path)
    if artifact.exists():
        artifact.unlink()
    await db.execute(delete(TrainingRun).where(TrainingRun.id == run_id))
    await db.commit()
    return {"deleted": run_id}


@router.delete("/jobs/{job_id}")
async def delete_job(job_id: str, db: AsyncSession = Depends(get_db)):
    from sqlalchemy import select, delete
    from churn.db.models import TrainingJob, TrainingRun
    job = await TrainingJobRepository(db).get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    runs_result = await db.execute(select(TrainingRun).where(TrainingRun.job_id == job_id))
    runs = runs_result.scalars().all()
    for run in runs:
        p = Path(run.artifact_path)
        if p.exists():
            p.unlink()
    await db.execute(delete(TrainingRun).where(TrainingRun.job_id == job_id))
    await db.execute(delete(TrainingJob).where(TrainingJob.job_id == job_id))
    await db.commit()
    return {"deleted": job_id}
