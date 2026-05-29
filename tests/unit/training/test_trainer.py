import pandas as pd
from churn.training.trainer import Trainer


def test_trainer_runs():
    df = pd.DataFrame({
        "customerID": ["1", "2"],
        "tenure": [10, 5],
        "MonthlyCharges": [50.0, 70.0],
        "TotalCharges": [500.0, 300.0],
        "Churn": ["No", "Yes"]
    })

    from churn.config.schemas import (
        TrainingConfig, ModelConfig, MetricsConfig,
        ValidationConfig, TuningConfig, DataConfig
    )

    config = TrainingConfig(
        models=[ModelConfig(name="logistic_regression")],
        metrics=MetricsConfig(primary="f1", secondary="roc_auc"),
        validation=ValidationConfig(method="cross_validation", folds=2),
        tuning=TuningConfig(n_trials=1, timeout=10),
        data=DataConfig(path="", target="Churn"),
    )

    trainer = Trainer(config)
    results = trainer.train(df)

    assert len(results) > 0