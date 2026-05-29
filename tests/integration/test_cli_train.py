import subprocess
from pathlib import Path


def test_cli_training_runs(tmp_path):
    # create a tiny dataset
    data_path = tmp_path / "test.csv"

    data_path.write_text(
        "customerID,tenure,MonthlyCharges,TotalCharges,Churn\n"
        "1,10,50,500,No\n"
        "2,5,70,300,Yes\n"
    )

    # create config file dynamically
    config_path = tmp_path / "config.yaml"
    config_path.write_text(f"""
models:
  - name: logistic_regression

metrics:
  primary: f1
  secondary: roc_auc

validation:
  method: cross_validation
  folds: 2

tuning:
  enabled: false
  n_trials: 1
  timeout: 10

data:
  path: {data_path}
  target: Churn
""")

    # run CLI
    result = subprocess.run(
        ["python", "-m", "churn.cli.train", "--config", str(config_path)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "Best model" in result.stdout

    # check artifact created
    artifacts = Path("artifacts")
    assert any(artifacts.glob("*.joblib"))