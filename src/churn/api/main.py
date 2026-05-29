from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from churn.api.routers import data, training, inference, tables
from churn.api.service import PredictionService
from churn.db.session import AsyncSessionLocal
from churn.db.seeder import seed_dataset_if_empty

app = FastAPI(title="Churn Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data.router)
app.include_router(training.router)
app.include_router(inference.router)
app.include_router(tables.router)


@app.on_event("startup")
async def startup():
    try:
        PredictionService.get().load()
    except FileNotFoundError:
        pass

    try:
        async with AsyncSessionLocal() as session:
            await seed_dataset_if_empty(session)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("Dataset seed failed: %s", exc)


@app.get("/api/health")
async def health():
    svc = PredictionService.get()
    return {"status": "ok", "model_loaded": svc.is_loaded}


@app.get("/", include_in_schema=False)
async def serve_frontend():
    frontend = Path("frontend/index.html")
    if not frontend.exists():
        return {"message": "Frontend not found"}
    return FileResponse(frontend)
