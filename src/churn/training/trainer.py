import threading
import time
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import make_scorer, f1_score
from churn.training.registry import ModelRegistry
from churn.training.feature_engineer import FeatureEngineer
from churn.training.tuner import HyperparamTuner, build_optuna_plots


class Trainer:
    def __init__(self, config):
        self.config = config
        self.registry = ModelRegistry()
        self.feature_engineer = FeatureEngineer()

    def train(self, df, cancel_event: threading.Event = None, progress_callback=None) -> list[dict]:
        results = []
        n_trials_requested = self.config.tuning.n_trials if self.config.tuning.enabled else 0

        X = df.drop(columns=[self.config.data.target, "customerID"], errors="ignore")
        y = df[self.config.data.target]

        for model_cfg in self.config.models:
            if cancel_event and cancel_event.is_set():
                break

            model_name = model_cfg.name
            t0 = time.time()

            if progress_callback:
                progress_callback({"model": model_name, "status": "running",
                                   "trials_done": 0, "trials_requested": n_trials_requested,
                                   "elapsed": 0.0, "score": None, "timed_out": False})

            model = self.registry.get(model_name)
            pipeline = self.feature_engineer.build_pipeline(df, model)

            study = None
            timed_out = False
            if self.config.tuning.enabled and self.config.tuning.n_trials > 0:
                if not (cancel_event and cancel_event.is_set()):
                    tuner = HyperparamTuner(model_name, self.config)
                    pipeline.named_steps["model"], study = tuner.tune(
                        pipeline.named_steps["model"], X, y, cancel_event=cancel_event
                    )
                    if study:
                        trials_done = sum(1 for t in study.trials if t.state.name == "COMPLETE")
                        timed_out = (trials_done < n_trials_requested and
                                     not (cancel_event and cancel_event.is_set()))

            if cancel_event and cancel_event.is_set():
                if progress_callback:
                    progress_callback({"model": model_name, "status": "cancelled",
                                       "trials_done": 0, "trials_requested": n_trials_requested,
                                       "elapsed": round(time.time() - t0, 1), "score": None, "timed_out": False})
                break

            unique, counts = np.unique(y, return_counts=True)
            min_class = counts.min()
            cv_folds = min(self.config.validation.folds, min_class)

            if cv_folds < 2:
                score = _holdout_score(pipeline, X, y)
            else:
                score = cross_val_score(
                    pipeline, X, y, cv=cv_folds,
                    scoring=make_scorer(f1_score, pos_label="Yes"),
                ).mean()

            if cancel_event and cancel_event.is_set():
                break

            pipeline.fit(X, y)

            study_plots = build_optuna_plots(study, metric_name=self.config.metrics.primary) if study else {}
            trials_done = sum(1 for t in study.trials if t.state.name == "COMPLETE") if study else 0

            if progress_callback:
                progress_callback({"model": model_name, "status": "timeout" if timed_out else "done",
                                   "trials_done": trials_done, "trials_requested": n_trials_requested,
                                   "elapsed": round(time.time() - t0, 1),
                                   "score": float(score), "timed_out": timed_out})

            results.append({
                "model": model_name,
                "pipeline": pipeline,
                "metrics": {self.config.metrics.primary: float(score)},
                "study_plots": study_plots,
            })

        return results


def _holdout_score(pipeline, X, y) -> float:
    """Evaluate on a held-out split when CV is not possible."""
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
    eval_pipe = clone(pipeline)
    eval_pipe.fit(X_tr, y_tr)
    return f1_score(y_te, eval_pipe.predict(X_te), pos_label="Yes")
