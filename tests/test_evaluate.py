"""Unit tests for src/models/evaluate.py (toy patients, no real data, no MLflow)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.data.make_dataset import make_dataset, split_xy
from src.features.preprocessor import FEATURE_SET_B
from src.models.evaluate import (
    ERROR_GROUPS,
    classification_metrics,
    default_threshold,
    error_groups,
    error_profile,
    make_figures,
    out_of_fold,
    results_by_subgroup,
    risk_scores,
    run_evaluation,
    threshold_for_recall,
    threshold_table,
)
from src.models.train import MODEL_CLASSES, make_pipeline

Y = pd.Series([0, 0, 0, 1, 1, 1])
SCORES = np.array([0.1, 0.4, 0.8, 0.3, 0.6, 0.9])


@pytest.fixture
def toy_xy(toy_patients, toy_cfg):
    X, y = split_xy(make_dataset(toy_patients, toy_cfg), toy_cfg)
    return X.fillna({"nottingham_prognostic_index": 50}), y


@pytest.mark.parametrize("name", list(MODEL_CLASSES))
def test_default_threshold_gives_the_same_labels_as_predict(name, toy_xy, cfg):
    X, y = toy_xy
    model = make_pipeline(name, FEATURE_SET_B, X, y, cfg).fit(X, y)
    assert np.array_equal((risk_scores(model, X) >= default_threshold(model)).astype(int), model.predict(X))


def test_out_of_fold_scores_every_patient_and_is_reproducible(toy_xy, cfg):
    X, y = toy_xy
    first, second = (out_of_fold(make_pipeline("random_forest", FEATURE_SET_B, X, y, cfg), X, y, cfg)
                     for _ in range(2))
    assert len(first["scores"]) == len(X) and np.isfinite(first["scores"]).all()
    assert np.array_equal(first["scores"], second["scores"])
    assert first["train_auc"] == 1.0          # a random forest learns its training folds by heart


def test_classification_metrics_by_hand():
    m = classification_metrics(Y, np.array([0, 0, 1, 0, 1, 1]))          # 1 false alarm, 1 missed death
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision_1"] == m["recall_1"] == m["f1_1"] == pytest.approx(2 / 3)


def test_always_0_has_a_good_accuracy_but_no_recall():
    m = classification_metrics(pd.Series([0, 0, 0, 1]), np.zeros(4, dtype=int))
    assert m["accuracy"] == 0.75 and m["recall_1"] == 0.0


def test_threshold_table_counts_the_errors():
    table = threshold_table(Y, SCORES, [0.2, 0.5]).set_index("threshold")
    assert table.loc[0.5, ["flagged", "missed_deaths", "false_alarms"]].tolist() == [3, 1, 1]
    assert table.loc[0.2, "missed_deaths"] == 0


def test_threshold_for_recall_is_the_highest_one_that_works():
    assert threshold_for_recall(Y, SCORES, 0.6) == pytest.approx(0.6)    # finds 2 deaths out of 3
    assert threshold_for_recall(Y, SCORES, 1.0) == pytest.approx(0.3)


def test_error_groups_and_profile():
    groups = error_groups(Y, SCORES, 0.5)
    assert groups.tolist() == ["true negative", "true negative", "false positive",
                               "false negative", "true positive", "true positive"]
    profile = error_profile(pd.DataFrame({"age": [40, 60, 70, 50, 80, 90]}), groups, ["age"])
    assert list(profile.index) == list(ERROR_GROUPS)
    assert profile["patients"].tolist() == [2, 1, 1, 2] and profile.loc["true negative", "age"] == 50


def test_results_by_subgroup():
    X = pd.DataFrame({"type": ["a", "a", "b", "a", "b", "b"]})
    table = results_by_subgroup(X, Y, error_groups(Y, SCORES, 0.5), "type")
    assert table.loc["a", "recall"] == 0.0 and table.loc["b", "recall"] == 1.0
    assert table.loc["b", "false_alarm_rate"] == 1.0


def test_run_evaluation_and_figures(toy_xy, cfg):
    X, y = toy_xy
    results = run_evaluation(X, y, cfg, models=["logistic_regression", "svm"])
    assert len(results["summary"]) == 4                                  # 2 models x 2 feature sets
    assert results["summary"]["validation_auc"].is_monotonic_decreasing
    assert results["error_profile"]["patients"].sum() == len(y)
    for name, figure in make_figures(results, cfg).items():
        for ax in figure.axes:
            assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel(), name
    plt.close("all")
