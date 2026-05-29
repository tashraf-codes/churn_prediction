import argparse
import asyncio
from pathlib import Path
from datetime import datetime

from churn.config.schemas import TrainingConfig
from churn.config.loader import ConfigLoader
from churn.data.loader import DataLoader
from churn.data.validator import SchemaValidator
from churn.training.trainer import Trainer
from churn.training.selector import ModelSelector
from churn.training.serializer import ModelSerializer
from churn.db.session import AsyncSessionLocal
from churn.db.repository import TrainingJobRepository, TrainingRunRepository


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config_path = Path(args.config)
    loader = ConfigLoader(base_path=config_path.parent)
    config = TrainingConfig(**loader._read_yaml(config_path.name))

    data_loader = DataLoader()
    df = data_loader.load(config.data.path)

    try:
        validator = SchemaValidator()
        df = validator.validate(df)
    except Exception as e:
        print(f"[WARNING] Validation skipped: {e}")

    trainer = Trainer(config)
    results = trainer.train(df)

    selector = ModelSelector()
    best = selector.select(results, metric=config.metrics.primary)

    serializer = ModelSerializer()
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = serializer.save(best["pipeline"], f"{best['model']}_{timestamp}")

    asyncio.run(_save_to_db(config, results, best, path))

    print(f"Best model: {best['model']}")
    print(f"Saved to: {path}")


async def _save_to_db(config, results, best, artifact_path):
    job_id = f"cli_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    async with AsyncSessionLocal() as session:
        job_repo = TrainingJobRepository(session)
        run_repo = TrainingRunRepository(session)

        await job_repo.create(job_id, config.model_dump())
        await job_repo.set_running(job_id)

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

        await job_repo.set_completed(job_id, best["model"], str(artifact_path))


if __name__ == "__main__":
    main()
