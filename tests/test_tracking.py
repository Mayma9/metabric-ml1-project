"""Unit tests for src/models/tracking.py.

Every test writes to a throw-away SQLite store in a temporary folder, never to mlflow.db.
"""

import mlflow
import pytest

from src.config import PROJECT_ROOT, load_config
from src.models.tracking import TRACKING_URI_VARIABLE, get_tracking_uri, init_mlflow, log_run


@pytest.fixture
def temp_store(tmp_path, monkeypatch):
    """Send MLflow runs to a temporary SQLite store."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv(TRACKING_URI_VARIABLE, uri)
    monkeypatch.chdir(tmp_path)  # any local artifact folder is created in tmp_path
    return uri


def test_tracking_uri_comes_from_environment(monkeypatch):
    monkeypatch.setenv(TRACKING_URI_VARIABLE, "http://127.0.0.1:5000")
    assert get_tracking_uri() == "http://127.0.0.1:5000"


def test_tracking_uri_falls_back_to_local_store(monkeypatch):
    monkeypatch.delenv(TRACKING_URI_VARIABLE, raising=False)
    uri = get_tracking_uri()
    assert uri.startswith("sqlite:///")
    assert uri.endswith(load_config()["mlflow"]["local_store"])
    assert PROJECT_ROOT.as_posix() in uri


def test_init_mlflow_selects_the_project_experiment(temp_store):
    experiment_id = init_mlflow()
    assert mlflow.get_tracking_uri() == temp_store
    assert mlflow.get_experiment(experiment_id).name == load_config()["mlflow"]["experiment_name"]


def test_init_mlflow_twice_keeps_the_same_experiment(temp_store):
    assert init_mlflow() == init_mlflow()


def test_log_run_records_params_metrics_and_tags(temp_store):
    init_mlflow()
    run_id = log_run(
        run_name="unit-test",
        params={"seed": 42, "model": "logistic_regression"},
        metrics={"cv_roc_auc": 0.5},
        tags={"run_type": "test"},
    )
    run = mlflow.get_run(run_id)
    assert run.info.run_name == "unit-test"
    assert run.data.params == {"seed": "42", "model": "logistic_regression"}  # MLflow stores params as text
    assert run.data.metrics["cv_roc_auc"] == pytest.approx(0.5)
    assert run.data.tags["run_type"] == "test"


def test_log_run_saves_figures_as_artifacts(temp_store):
    import matplotlib.pyplot as plt

    init_mlflow()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    run_id = log_run(run_name="figure-test", params={"seed": 42}, figures={"line": fig})
    plt.close(fig)
    artifacts = [a.path for a in mlflow.MlflowClient().list_artifacts(run_id, "figures")]
    assert artifacts == ["figures/line.png"]
