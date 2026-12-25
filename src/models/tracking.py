"""Experiment tracking with MLflow, and metric files for DVC.

Runs are written to a local SQLite store (`mlflow.local_store` in configs/config.yaml,
`mlflow.db` at the project root). If the standard MLFLOW_TRACKING_URI variable is set,
for example to a running `mlflow server`, runs go there instead.

Command line:
    python -m src.models.tracking                          # logs a "setup-check" run
    mlflow ui --backend-store-uri sqlite:///mlflow.db      # then open http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mlflow
from matplotlib.figure import Figure

from src.config import PROJECT_ROOT, get_path, load_config

TRACKING_URI_VARIABLE = "MLFLOW_TRACKING_URI"


def get_tracking_uri(config: dict[str, Any] | None = None) -> str:
    """Return MLFLOW_TRACKING_URI if it is set, otherwise the local SQLite store from the config."""
    uri = os.getenv(TRACKING_URI_VARIABLE, "").strip()
    if uri:
        return uri
    config = config if config is not None else load_config()
    local_store = PROJECT_ROOT / config["mlflow"]["local_store"]
    return f"sqlite:///{local_store.as_posix()}"


def init_mlflow(config: dict[str, Any] | None = None) -> str:
    """Point MLflow to the tracking store and select the project experiment.

    Returns the experiment id. The experiment is created on the first call.
    """
    config = config if config is not None else load_config()
    mlflow.set_tracking_uri(get_tracking_uri(config))
    experiment = mlflow.set_experiment(config["mlflow"]["experiment_name"])
    return experiment.experiment_id


def save_metrics(name: str, metrics: dict[str, Any], config: dict[str, Any] | None = None) -> Path:
    """Write the main numbers of a stage in <metrics_dir>/<name>.json, committed in Git.

    MLflow keeps every run on this computer; these files keep the numbers of each Git version, so
    `dvc metrics diff` can compare two versions. Four decimals: enough to read, and not sensitive to
    the last digits, which change from one computer to another.
    """
    path = get_path("metrics_dir", config) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_rounded(metrics), indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def _rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _rounded(item) for key, item in value.items()}
    return value if isinstance(value, (int, str)) else round(float(value), 4) + 0.0     # no "-0.0"


def log_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float] | None = None,
    tags: dict[str, str] | None = None,
    figures: dict[str, Figure] | None = None,
) -> str:
    """Log one run (parameters, metrics, tags, figures) in the current experiment and return its run id.

    Each figure is saved as an artifact `figures/<name>.png`.
    """
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        if tags:
            mlflow.set_tags(tags)
        for name, figure in (figures or {}).items():
            mlflow.log_figure(figure, f"figures/{name}.png")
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
    print("View the runs: mlflow ui --backend-store-uri sqlite:///mlflow.db  ->  http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
