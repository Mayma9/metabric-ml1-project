"""Unit tests for src/models/interpretation.py (toy patients)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.data.make_dataset import make_dataset, split_xy
from src.features.preprocessor import FEATURE_SET_B
from src.models.evaluate import risk_scores
from src.models.interpretation import (
    auc_without,
    coefficient_stability,
    coefficients,
    explain_patients,
    permutation_table,
    plot_coefficients,
    plot_importance,
    plot_partial_dependence,
    readable,
)
from src.models.train import make_pipeline


@pytest.fixture
def toy(toy_patients, toy_cfg):
    """Toy patients where the NPI alone decides the outcome, and a fitted Logistic Regression."""
    X, y = split_xy(make_dataset(toy_patients, toy_cfg), toy_cfg)
    X["nottingham_prognostic_index"] = y * 3.0 + np.linspace(0, 1, len(y))
    toy_cfg["interpretation"].update(n_repeats=2, n_bootstrap=5)
    pipeline = make_pipeline("logistic_regression", FEATURE_SET_B, X, y, toy_cfg)
    return X, y, pipeline.fit(X, y), toy_cfg


def test_readable_removes_the_block_name():
    assert readable("nom__er_status_Positive") == "er_status_Positive"
    assert readable("num__tumor_size") == "tumor_size"


def test_explanation_adds_up_to_the_prediction(toy):
    X, _, pipeline, _ = toy
    log_odds = explain_patients(pipeline, X).sum(axis=1) + pipeline[-1].intercept_[0]
    assert np.allclose(expit(log_odds), risk_scores(pipeline, X))


def test_decisive_feature_comes_first_everywhere(toy):
    X, y, pipeline, cfg = toy
    npi = "nottingham_prognostic_index"
    assert coefficients(pipeline).idxmax() == npi
    stability = coefficient_stability(pipeline, X, y, 5, seed=42)
    assert stability.index[0] == npi and stability.loc[npi, "same_sign"] == 1.0
    importance = permutation_table(pipeline, X, y, _inputs(pipeline), cfg)
    assert importance.index[0] == npi and importance["auc_loss"].iloc[0] > 0.1


def _inputs(pipeline):
    return [c for name, _, columns in pipeline[0].transformers_ if name != "remainder" for c in columns]


def test_stability_is_reproducible(toy):
    X, y, pipeline, _ = toy
    pd.testing.assert_frame_equal(coefficient_stability(pipeline, X, y, 5, seed=42),
                                  coefficient_stability(pipeline, X, y, 5, seed=42))


def test_unknown_cohort_still_gives_a_prediction(toy):
    X, y, pipeline, cfg = toy
    result = auc_without(pipeline, X, y, "cohort", cfg)
    assert 0 <= result["unknown"] <= 1 and 0 <= result["known"] <= 1


def test_figures_have_titles_and_labels(toy):
    X, y, pipeline, _ = toy
    table = coefficient_stability(pipeline, X, y, 2, seed=42)
    importance = pd.DataFrame({"auc_loss": [0.1, 0.0], "std": [0.01, 0.0]}, index=["a", "b"])
    for figure in (plot_coefficients(table, 5, "Title"), plot_importance(importance, 5),
                   plot_partial_dependence(pipeline, X, ["nottingham_prognostic_index", "er_status"])):
        for ax in figure.axes:
            assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel()
    plt.close("all")
