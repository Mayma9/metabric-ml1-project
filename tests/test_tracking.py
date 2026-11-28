"""Unit tests for src/models/tracking.py.

No test talks to DagsHub: MLflow is pointed to a throw-away SQLite file in a temporary folder.
"""

import os

import mlflow
import pytest

from src.config import PROJECT_ROOT, load_config
from src.models.tracking import TRACKING_URI_VARIABLE, get_tracking_uri, init_mlflow, load_env, log_run


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    """Send MLflow runs to a temporary SQLite store instead of DagsHub."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv(TRACKING_URI_VARIABLE, uri)
    monkeypatch.chdir(tmp_path)  # any local artifact folder is created in tmp_path
    return uri


def test_tracking_uri_comes_from_environment(monkeypatch):
    monkeypatch.setenv(TRACKING_URI_VARIABLE, "https://dagshub.com/user/repo.mlflow")
    assert get_tracking_uri() == "https://dagshub.com/user/repo.mlflow"


def test_tracking_uri_falls_back_to_local_store(monkeypatch):
    monkeypatch.delenv(TRACKING_URI_VARIABLE, raising=False)
    uri = get_tracking_uri()
    assert uri.startswith("sqlite:///")
    assert uri.endswith(load_config()["mlflow"]["local_store"])
    assert PROJECT_ROOT.as_posix() in uri


def test_load_env_without_file_returns_false(tmp_path):
    assert load_env(None) is False
    assert load_env(tmp_path / "missing.env") is False


def test_load_env_adds_new_variables_and_keeps_existing_ones(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("PROGNOGEN_TEST_VAR=from-file\nPROGNOGEN_KEPT_VAR=from-file\n", encoding="utf-8")
    # setenv then delenv: pytest removes PROGNOGEN_TEST_VAR again after the test
    monkeypatch.setenv("PROGNOGEN_TEST_VAR", "placeholder")
    monkeypatch.delenv("PROGNOGEN_TEST_VAR")
    monkeypatch.setenv("PROGNOGEN_KEPT_VAR", "from-environment")

    assert load_env(env_file) is True
    assert os.environ["PROGNOGEN_TEST_VAR"] == "from-file"
    assert os.environ["PROGNOGEN_KEPT_VAR"] == "from-environment"


def test_init_mlflow_selects_the_project_experiment(local_store):
    experiment_id = init_mlflow(env_file=None)
    assert mlflow.get_tracking_uri() == local_store
    assert mlflow.get_experiment(experiment_id).name == load_config()["mlflow"]["experiment_name"]


def test_log_run_records_params_metrics_and_tags(local_store):
    init_mlflow(env_file=None)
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
