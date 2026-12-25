"""Unit tests for src/models/selection.py (toy data, the real test set is never read)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.make_dataset import make_dataset, split_data, split_xy
from src.models.selection import (
    NPI_NAME,
    bootstrap_auc,
    choose_model,
    comparison_table,
    difference,
    evaluate_on_test,
    final_model_path,
    fit_all,
    plot_final_model,
    plot_test_auc,
    risk_cutpoints,
    risk_group,
    risk_group_table,
    run_selection,
    test_threshold_table,
)
from src.models.tune import best_params_path, load_results

Y = pd.Series([0, 0, 1, 1])


@pytest.fixture
def toy_split(toy_patients, toy_cfg):
    X, y = split_xy(make_dataset(toy_patients, toy_cfg), toy_cfg)
    return split_data(X.fillna({"nottingham_prognostic_index": 50}), y, toy_cfg)


@pytest.fixture
def small_cfg(cfg):
    """Two fast models only, few bootstrap samples."""
    keep = ("B-logistic_regression", "C-pca_logistic_regression")
    cfg["selection"]["complexity"] = {k: cfg["selection"]["complexity"][k] for k in keep}
    cfg["selection"]["n_bootstrap"] = 50
    return cfg


def _table(scores, stds):
    return pd.DataFrame({"cv_auc": scores, "cv_std": stds, "complexity": [1, 2, 3]}, index=["a", "b", "c"])


def test_simplest_equivalent_model_is_chosen():
    name, limit = choose_model(_table([0.70, 0.71, 0.72], [0.02, 0.02, 0.05]), n_folds=5)
    assert name == "a" and limit == pytest.approx(0.72 - 0.05 / 5**0.5)


def test_clearly_better_model_wins_even_if_complex():
    assert choose_model(_table([0.60, 0.65, 0.72], [0.01, 0.01, 0.01]), n_folds=5)[0] == "c"


def test_every_tuned_model_is_compared(cfg):
    results = load_results(best_params_path(cfg))
    assert set(comparison_table(results, cfg).index) == set(results)


def test_risk_groups_have_equal_size_and_order():
    scores = np.arange(9) / 10
    cutpoints = risk_cutpoints(scores)
    assert pd.Series(risk_group(scores, cutpoints)).value_counts().tolist() == [3, 3, 3]
    assert risk_group(np.array([0.0, 0.4, 0.9]), cutpoints).tolist() == ["low", "medium", "high"]


def test_bootstrap_is_reproducible_and_perfect_scores_stay_perfect():
    scores = {"perfect": np.array([0.1, 0.2, 0.8, 0.9]), "wrong": np.array([0.9, 0.8, 0.2, 0.1])}
    first, second = (bootstrap_auc(Y, scores, 30, seed=42) for _ in range(2))
    pd.testing.assert_frame_equal(first, second)
    assert (first["perfect"] == 1).all() and (first["wrong"] == 0).all()


def test_threshold_table_counts():
    table = test_threshold_table(Y, np.array([0.1, 0.6, 0.4, 0.9]), {"default": 0.5, "low": 0.3})
    assert table.loc["default", ["found_deaths", "missed_deaths", "false_alarms"]].tolist() == [1, 1, 1]
    assert table.loc["low", "recall"] == 1.0


def test_whole_phase_on_toy_data(toy_split, small_cfg):
    X_train, X_test, y_train, y_test = toy_split
    results = load_results(best_params_path(small_cfg))
    results["C-pca_logistic_regression"]["params"]["pca__genes__n_components"] = 2   # only 6 toy genes
    selected = run_selection(X_train, y_train, results, small_cfg)
    chosen = selected["choice"]["model"]
    assert chosen in small_cfg["selection"]["complexity"]
    assert selected["groups"]["patients"].sum() == len(y_train)

    pipelines, seconds = fit_all(X_train, y_train, results, small_cfg)
    assert (seconds > 0).all()
    test = evaluate_on_test(pipelines, X_test, y_test, small_cfg)
    assert set(test["table"].index) == {*pipelines, NPI_NAME}
    assert (test["table"]["ci_low"] <= test["table"]["ci_high"]).all()
    assert difference(test, chosen, chosen) == {"difference": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    groups = risk_group_table(y_test, test["scores"][chosen], selected["choice"]["risk_cutpoints"])
    assert groups["patients"].sum() == len(y_test)
    for figure in (plot_test_auc(test, chosen), plot_final_model(test, y_test, chosen, 0.4)):
        for ax in figure.axes:
            assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel()
    plt.close("all")


def test_saved_choice_is_a_known_model(cfg):
    choice = yaml.safe_load(final_model_path(cfg).read_text(encoding="utf-8"))
    assert choice["model"] in cfg["selection"]["complexity"]
    assert 0 < choice["risk_cutpoints"][0] < choice["risk_cutpoints"][1] < 1
    assert set(choice["centre_unknown"]) == {"cv_auc", "threshold", "risk_cutpoints", "risk_death_rates"}
