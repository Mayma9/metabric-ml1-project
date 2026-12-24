"""Unit tests for src/models/train.py, on the toy patients (no real data, no real MLflow store)."""

import mlflow
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import get_path
from src.data.make_dataset import load_processed, make_dataset, split_data, split_xy
from src.features.preprocessor import FEATURE_SET_A, FEATURE_SET_B, FEATURE_SET_C
from src.models.tracking import TRACKING_URI_VARIABLE, init_mlflow
from src.models.train import (
    MODEL_CLASSES,
    evaluate_cv,
    evaluate_npi,
    fit_best,
    make_model,
    make_pipeline,
    save_pipeline,
    train_baselines,
)


@pytest.fixture
def toy_xy(toy_patients, toy_cfg):
    return split_xy(make_dataset(toy_patients, toy_cfg), toy_cfg)


@pytest.fixture
def temp_store(tmp_path, monkeypatch, cfg):
    monkeypatch.setenv(TRACKING_URI_VARIABLE, f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.chdir(tmp_path)
    init_mlflow(cfg)


def test_every_model_of_the_config_can_be_built(toy_xy, cfg):
    assert set(MODEL_CLASSES) == set(cfg["models"])
    for name, model_class in MODEL_CLASSES.items():
        assert isinstance(make_model(name, toy_xy[1], cfg), model_class)


def test_unknown_model_is_refused(toy_xy, cfg):
    with pytest.raises(ValueError, match="Unknown model"):
        make_model("neural_network", toy_xy[1], cfg)


def test_xgboost_gets_the_class_ratio(toy_xy, cfg):
    y = toy_xy[1]
    assert make_model("xgboost", y, cfg).scale_pos_weight == pytest.approx((y == 0).sum() / (y == 1).sum())


@pytest.mark.parametrize("name", list(MODEL_CLASSES))
def test_pipeline_gives_one_label_per_patient(name, toy_xy, cfg):
    X, y = toy_xy
    predicted = make_pipeline(name, FEATURE_SET_C, X, y, cfg).fit(X, y).predict(X)
    assert len(predicted) == len(X) and set(predicted) <= {0, 1}


def test_clinical_set_has_no_gene_and_no_mutation(toy_xy, cfg):
    X, y = toy_xy
    pipeline = make_pipeline("logistic_regression", FEATURE_SET_B, X, y, cfg).fit(X, y)
    names = pipeline["preprocessor"].get_feature_names_out()
    assert not [n for n in names if n.endswith("_mut") or "gene_a" in n or "proliferation" in n]


def test_evaluate_cv_gives_the_same_scores_twice(toy_xy, cfg):
    X, y = toy_xy
    first, second = (evaluate_cv(make_pipeline("random_forest", FEATURE_SET_B, X, y, cfg), X, y, cfg)
                     for _ in range(2))
    first.pop("fit_time_s"), second.pop("fit_time_s")
    assert first == second
    assert 0 <= first["cv_roc_auc_mean"] <= 1


def test_npi_that_ranks_perfectly_scores_1(toy_xy, cfg):
    X, y = toy_xy
    X = X.assign(nottingham_prognostic_index=y.astype(float))
    assert evaluate_npi(X, y, cfg)["cv_roc_auc_mean"] == 1.0


def test_train_baselines_logs_one_run_per_row_and_best_is_first(toy_xy, cfg, temp_store):
    X, y = toy_xy
    X = X.fillna({"nottingham_prognostic_index": 50})
    results = train_baselines(X, y, cfg, models=["logistic_regression", "knn"], feature_sets=[FEATURE_SET_B])
    assert set(results["feature_set"]) == {FEATURE_SET_A, FEATURE_SET_B} and len(results) == 3
    assert results["cv_roc_auc_mean"].is_monotonic_decreasing
    run = mlflow.get_run(results.loc[results["model"] == "knn", "run_id"].iloc[0])
    assert run.data.params["model__n_neighbors"] == "5"
    assert run.data.tags["run_type"] == "baseline"


def test_saved_pipeline_predicts_the_same_after_loading(toy_xy, cfg, temp_store, tmp_path):
    import joblib

    X, y = toy_xy
    X = X.fillna({"nottingham_prognostic_index": 50})
    results = train_baselines(X, y, cfg, models=["logistic_regression"], feature_sets=[FEATURE_SET_B])
    name, pipeline = fit_best(results, X, y, cfg)
    assert "logistic_regression" in name and isinstance(pipeline["classifier"], LogisticRegression)
    loaded = joblib.load(save_pipeline(pipeline, tmp_path / "m" / "model.joblib"))
    assert np.array_equal(loaded.predict_proba(X), pipeline.predict_proba(X))


@pytest.mark.skipif(not get_path("processed_data").exists(),
                    reason="processed data not available (run `dvc pull`)")
def test_real_data_gives_the_scores_of_notebook_03(cfg):
    X_train, _, y_train, _ = split_data(*load_processed(cfg=cfg), cfg)
    assert evaluate_npi(X_train, y_train, cfg)["cv_roc_auc_mean"] == pytest.approx(0.676, abs=0.001)
    pipeline = make_pipeline("logistic_regression", FEATURE_SET_B, X_train, y_train, cfg)
    assert evaluate_cv(pipeline, X_train, y_train, cfg)["cv_roc_auc_mean"] == pytest.approx(0.713, abs=0.001)
    assert make_pipeline("knn", FEATURE_SET_C, X_train, y_train, cfg)["preprocessor"].fit_transform(
        X_train).shape == (1521, 579)
