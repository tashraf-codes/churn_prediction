# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Customer churn prediction ML system using the IBM Telco dataset. Trains multiple scikit-learn classifiers, selects the best by F1, saves artifacts to disk, exposes predictions via FastAPI, and logs training runs to PostgreSQL.

## Python Environment

This system uses pyenv. Always activate it before running any Python commands:

```bash
enable-pyenv              # adds pyenv to PATH (custom shell alias)
pyenv shell 3.11.14       # select Python version
python -m venv .venv      # create virtualenv (first time only)
source .venv/bin/activate # activate virtualenv
disable-pyenv             # removes pyenv from PATH when done
```

## Setup

```bash
enable-pyenv && pyenv shell 3.11.14
pip install -e .
pip install fastapi uvicorn sqlalchemy asyncpg alembic optuna pandera python-multipart aiofiles plotly
```

## Commands

```bash
# Activate environment first (always)
enable-pyenv && pyenv shell 3.11.14 && source .venv/bin/activate

# Run the API + web GUI (serves frontend at http://localhost:8000)
uvicorn churn.api.main:app --host 0.0.0.0 --port 8000 --reload

# Apply DB migrations
alembic upgrade head

# Generate new migration after model changes
alembic revision --autogenerate -m "description"

# CLI train (uses CSV path, writes artifact, saves to DB)
python -m churn.cli.train --config configs/training.yaml

# Tests
pytest
pytest tests/unit/training/test_trainer.py   # single file
```

## Architecture

The system has three entry points that share core modules:

```
CLI (churn.cli.train)
  └─ ConfigLoader → DataLoader → SchemaValidator → Trainer → ModelSelector → ModelSerializer → DB

API (churn.api.main)
  └─ PredictionService (loads artifact at startup) → predict()

DB (churn.db)
  └─ SQLAlchemy async + Alembic migrations
```

**Training pipeline flow** (`src/churn/training/`):
1. `ModelRegistry` — maps name strings to sklearn estimator instances
2. `FeatureEngineer.build_pipeline()` — wraps `Preprocessor` + model into a `sklearn.Pipeline`
3. `Preprocessor` — `ColumnTransformer`: StandardScaler on `[tenure, MonthlyCharges, TotalCharges]`, OneHotEncoder on all other object columns; drops `customerID` and `Churn`
4. `HyperparamTuner` — Optuna study, per-model search spaces; controlled by `tuning.n_trials` in config (set to 0 or 1 to disable effectively)
5. `Trainer.train()` — cross-validates each model, reduces CV folds automatically when the minority class is smaller than `folds`
6. `ModelSelector` — picks the result with the highest value for `metrics.primary`
7. `ModelSerializer` — saves/loads via `joblib` under `artifacts/`

**Config system** (`src/churn/config/`):
- `ConfigLoader` reads YAML files and instantiates Pydantic models (`TrainingConfig`, `DatabaseConfig`, `APIConfig`)
- `TrainingConfig` includes `TuningConfig` which requires both `n_trials` and `timeout` to be `> 0`; `enabled` in the YAML is silently ignored
- `DatabaseConfig` requires a `pool_size` field not present in the default `database.yaml` — add it when needed

**Database** (`src/churn/db/`):
- `session.py` reads `configs/database.yaml` at **import time** relative to CWD — the process must be started from the project root
- Async SQLAlchemy (`asyncpg` driver); all repository methods are `async`
- Three tables: `training_runs`, `inference_logs`, `clients`
- DB is only used by the CLI trainer (`save_training_run`) and repositories; the API does not currently log inferences

**API** (`src/churn/api/`):
- `PredictionService` loads `artifacts/best_model.joblib` at startup
- `PredictRequest` only exposes three numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`); the full Telco feature set is not wired through the API

**Data validation** (`src/churn/data/`):
- `SchemaValidator` uses `pandera` with a strict schema matching the full Telco column set
- Validation is wrapped in a `try/except` in the CLI and prints a warning on failure rather than aborting — intentional for reduced/test datasets

## Key Files

| Path | Purpose |
|------|---------|
| `configs/training.yaml` | Model list, metrics, CV folds, tuning budget, data path |
| `configs/database.yaml` | PostgreSQL connection URL |
| `configs/api.yaml` | Host/port/reload for uvicorn |
| `src/churn/training/registry.py` | Add new sklearn models here |
| `src/churn/training/tuner.py` | Add Optuna search spaces for new models here |
| `src/churn/data/schemas.py` | Pandera schema for raw Telco CSV validation |
| `artifacts/best_model.joblib` | Model file the API loads — must be placed/symlinked manually |
| `alembic.ini` | Alembic config; `script_location` points to `src/churn/db/migrations` |
