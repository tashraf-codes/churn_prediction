import pytest
from churn.config.schemas import TrainingConfig


def test_invalid_training_config():
    with pytest.raises(Exception):
        TrainingConfig(
            models=[],
            metrics={"primary": "f1", "secondary": "roc_auc"},
            tuning={"n_trials": -1, "timeout": 100},
            data={"path": "x.csv", "target": "y"},
        )