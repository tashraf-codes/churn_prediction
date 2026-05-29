import optuna
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import make_scorer, f1_score
from sklearn.pipeline import Pipeline
from churn.data.preprocessor import Preprocessor

optuna.logging.set_verbosity(optuna.logging.WARNING)

_SVM_TUNE_MAX_ROWS = 2000


class HyperparamTuner:
    def __init__(self, model_name: str, config):
        self.model_name = model_name
        self.config = config

    def tune(self, model, X, y, cancel_event=None):
        # SVM kernel is O(n²) — subsample for tuning to keep trials fast.
        # Hyperparameter sensitivity is the same on a representative subset;
        # the final model still trains on the full dataset in trainer.py.
        if self.model_name == "svm" and len(X) > _SVM_TUNE_MAX_ROWS:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(X), _SVM_TUNE_MAX_ROWS, replace=False)
            X = X.iloc[idx].reset_index(drop=True)
            y = y.iloc[idx].reset_index(drop=True)

        unique, counts = np.unique(y, return_counts=True)
        min_class = counts.min()
        cv_folds = min(self.config.validation.folds, min_class)

        # Build a base pipeline template once; objective will clone it per trial
        preprocessor = Preprocessor()
        preprocessor.build(X)
        base_pipeline = Pipeline([
            ("preprocessing", preprocessor.pipeline),
            ("model", clone(model)),
        ])

        def objective(trial):
            params = {}
            if self.model_name == "random_forest":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 150),
                    "max_depth": trial.suggest_int("max_depth", 3, 10),
                }
            elif self.model_name == "logistic_regression":
                params = {"C": trial.suggest_float("C", 0.01, 10.0, log=True)}
            elif self.model_name == "svm":
                # linear kernel is too slow on datasets of this size; rbf is standard
                params = {
                    "C": trial.suggest_float("C", 0.1, 10.0),
                    "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
                }
            elif self.model_name == "gradient_boosting":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 150),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
                }

            # Clone a fresh pipeline for this trial and set the trial's hyperparams
            trial_pipeline = clone(base_pipeline)
            trial_pipeline.named_steps["model"].set_params(**params)

            if cv_folds < 2:
                return _holdout_score_tuner(trial_pipeline, X, y)

            return cross_val_score(
                trial_pipeline, X, y, cv=cv_folds,
                scoring=make_scorer(f1_score, pos_label="Yes"),
            ).mean()

        def _cancel_callback(study, trial):
            if cancel_event and cancel_event.is_set():
                study.stop()

        study = optuna.create_study(direction="maximize")
        study.optimize(
            objective,
            n_trials=self.config.tuning.n_trials,
            timeout=self.config.tuning.timeout,
            callbacks=[_cancel_callback],
        )
        if cancel_event and cancel_event.is_set():
            return model, study
        model.set_params(**study.best_params)
        return model, study


def _holdout_score_tuner(pipeline, X, y) -> float:
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
    pipeline.fit(X_tr, y_tr)
    return f1_score(y_te, pipeline.predict(X_te), pos_label="Yes")


def build_optuna_plots(study, metric_name: str = "f1") -> dict:
    completed = [t for t in study.trials if t.state.name == "COMPLETE"]
    n_params = len(study.best_params)
    label = metric_name.upper()
    plots = {}

    try:
        fig = optuna.visualization.plot_optimization_history(study, target_name=label)
        plots["optimization_history"] = fig.to_json()
    except Exception:
        pass

    try:
        fig = optuna.visualization.plot_parallel_coordinate(study, target_name=label)
        plots["parallel_coordinate"] = fig.to_json()
    except Exception:
        pass

    try:
        fig = optuna.visualization.plot_slice(study, target_name=label)
        plots["slice"] = fig.to_json()
    except Exception:
        pass

    try:
        if len(completed) >= 4 and n_params >= 2:
            fig = optuna.visualization.plot_param_importances(study, target_name=label)
            plots["param_importances"] = fig.to_json()
    except Exception:
        pass

    return plots
