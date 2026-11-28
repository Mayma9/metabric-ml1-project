"""Experiment tracking with MLflow.

Runs are sent to the DagsHub MLflow server when MLFLOW_TRACKING_URI is set
(in the environment or in the .env file at the project root). Otherwise they go
to a local SQLite store, so tests, CI and offline work never need credentials.

Command line:
    python -m src.models.tracking     # logs a "setup-check" run and prints where it went
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow
from dotenv import load_dotenv

from src.config import PROJECT_ROOT, load_config

ENV_FILE = PROJECT_ROOT / ".env"
TRACKING_URI_VARIABLE = "MLFLOW_TRACKING_URI"


def load_env(env_file: str | Path | None = ENV_FILE) -> bool:
    """Load the variables of a .env file into the environment.

    Variables that are already set in the environment are kept.
    Returns True if a file was found and loaded, False otherwise.
    """
    if env_file is None or not Path(env_file).is_file():
        return False
    return load_dotenv(env_file, override=False)


def get_tracking_uri(config: dict[str, Any] | None = None) -> str:
    """Return MLFLOW_TRACKING_URI if it is set, otherwise the local SQLite store from the config."""
    uri = os.getenv(TRACKING_URI_VARIABLE, "").strip()
    if uri:
        return uri
    config = config if config is not None else load_config()
    local_store = PROJECT_ROOT / config["mlflow"]["local_store"]
    return f"sqlite:///{local_store.as_posix()}"


def init_mlflow(config: dict[str, Any] | None = None, env_file: str | Path | None = ENV_FILE) -> str:
    """Point MLflow to the tracking server and select the project experiment.

    Returns the experiment id. The experiment is created on the first call.
    """
    config = config if config is not None else load_config()
    load_env(env_file)
    mlflow.set_tracking_uri(get_tracking_uri(config))
    experiment = mlflow.set_experiment(config["mlflow"]["experiment_name"])
    return experiment.experiment_id


def log_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float] | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """Log one run (parameters, metrics, tags) in the current experiment and return its run id."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        if tags:
            mlflow.set_tags(tags)
    return run.info.run_id


def main() -> None:
    """Check the tracking setup: log one run with the main settings of config.yaml."""
    config = load_config()
    experiment_id = init_mlflow(config)
    run_id = log_run(
        run_name="setup-check",
        params={
            "seed": config["project"]["seed"],
            "test_size": config["split"]["test_size"],
            "cv_folds": config["cv"]["n_splits"],
            "primary_metric": config["scoring"]["primary"],
        },
        tags={"run_type": "setup_check"},
    )
    print(f"Tracking URI : {mlflow.get_tracking_uri()}")
    print(f"Experiment   : {config['mlflow']['experiment_name']} (id {experiment_id})")
    print(f"Run id       : {run_id}")


if __name__ == "__main__":
    main()
