# Churn Prediction Platform

An end-to-end customer churn prediction system. Trains multiple scikit-learn classifiers with Optuna hyperparameter tuning, selects the best model by F1, and exposes predictions through a FastAPI backend with a Vue 3 web dashboard.

---

## Docker Setup (Recommended)

The easiest way to run the full stack — no local Python or PostgreSQL installation needed.

### Prerequisites

Install **Docker Desktop** for your platform:

- **Windows**: [docs.docker.com/desktop/install/windows-install](https://docs.docker.com/desktop/install/windows-install/)
- **macOS**: [docs.docker.com/desktop/install/mac-install](https://docs.docker.com/desktop/install/mac-install/)
- **Linux**: [docs.docker.com/engine/install](https://docs.docker.com/engine/install/) (then optionally Docker Desktop)

### Start the stack

```bash
docker compose up --build
```

This will:
1. Pull PostgreSQL 15 and build the application image
2. Wait for the database to be healthy
3. Apply all database migrations automatically
4. Start the API at **http://localhost:8000**

On subsequent runs (no code changes):

```bash
docker compose up
```

### Stop the stack

```bash
docker compose down
```

To also remove the database volume (all training runs and data will be lost):

```bash
docker compose down -v
```

### Trained model artifacts

Trained model files are stored in the `artifacts/` directory on your host machine (mounted into the container). They persist across container restarts.

---

## Local Development Setup

> **Note**: Python **3.11.14** is required. Use your preferred version manager (e.g. pyenv, mise, or the official installer) to install it before proceeding.

### Linux / macOS

**1. Clone and enter the project**

```bash
git clone <repo-url>
cd churn_prediction
```

**2. Create and activate a virtual environment**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -e .
pip install psycopg2-binary
```

**4. Start PostgreSQL**

Using Docker (easiest — no local install needed):

```bash
docker run -d \
  --name churn-db \
  -e POSTGRES_USER=churn \
  -e POSTGRES_PASSWORD=churn \
  -e POSTGRES_DB=churn_db \
  -p 5433:5432 \
  postgres:15-alpine
```

Or install PostgreSQL locally and create the database and user manually.

**5. Apply database migrations**

```bash
alembic upgrade head
```

**6. Start the application**

```bash
uvicorn churn.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser.

---

### Windows

**1. Clone and enter the project**

```powershell
git clone <repo-url>
cd churn_prediction
```

**2. Create and activate a virtual environment**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
```

**3. Install dependencies**

```powershell
pip install -e .
pip install psycopg2-binary
```

**4. Start PostgreSQL**

Using Docker Desktop (easiest):

```powershell
docker run -d `
  --name churn-db `
  -e POSTGRES_USER=churn `
  -e POSTGRES_PASSWORD=churn `
  -e POSTGRES_DB=churn_db `
  -p 5433:5432 `
  postgres:15-alpine
```

Or download and install PostgreSQL from [postgresql.org/download/windows](https://www.postgresql.org/download/windows/) and create the database manually.

**5. Apply database migrations**

```powershell
alembic upgrade head
```

**6. Start the application**

```powershell
uvicorn churn.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser.

---

## Database Configuration

The default connection URL is in `configs/database.yaml`:

```
postgresql+asyncpg://churn:churn@localhost:5433/churn_db
```

To override it (e.g. for a different host or credentials), set the `DATABASE_URL` environment variable:

```bash
# Linux / macOS
export DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/dbname

# Windows PowerShell
$env:DATABASE_URL = "postgresql+asyncpg://user:pass@host:5432/dbname"
```

When `DATABASE_URL` is set it takes precedence over `configs/database.yaml`.

---

## Workflow

1. **Upload data** — Go to the Data tab, upload `data/telco.csv` (or your own Telco-format CSV), then assign rows to the `train_test` and `inference` splits.
2. **Train** — Go to the Training tab, configure models and hyperparameter budget, and click Run.
3. **Activate a model** — In the Models tab, click Activate on the run you want to use for inference.
4. **Predict** — Use the Inference tab for single predictions or batch predictions from the database / a CSV upload.

---

## Project Structure

```
src/churn/
  api/          FastAPI routers, schemas, service layer
  config/       YAML loaders and Pydantic config schemas
  data/         Data loading, preprocessing, schema validation
  db/           SQLAlchemy models, repositories, Alembic migrations
  training/     Trainer, tuner (Optuna), model registry, serializer
  cli/          Command-line training entry point
frontend/
  index.html    Single-file Vue 3 + Bootstrap 5 web dashboard
configs/
  training.yaml Model list, metrics, CV folds, tuning budget
  database.yaml PostgreSQL connection URL
artifacts/      Saved model files (.joblib)
```
