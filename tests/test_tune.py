"""Unit tests for src/models/tune.py (toy patients, a few combinations only)."""

import copy

import matplotlib.pyplot as plt
import pytest

from src.data.make_dataset import make_dataset, split_xy
from src.models.train import MODEL_CLASSES
from src.models.tune import (
    base_pipeline,
    best_params_path,
    compare,
    genomic_value,
    load_results,
    make_distribution,
    plot_before_after,
    plot_validation_curves,
    refine_grid,
    results_table,
    run_search,
    save_results,
    tuned_pipeline,
    without_columns,
)

SEARCH = "B-logistic_regression"


@pytest.fixture
def toy_xy(toy_patients, toy_cfg):
    return split_xy(make_dataset(toy_patients, toy_cfg), toy_cfg)


@pytest.fixture
def small_cfg(cfg):
    """The real config with a much smaller search."""
    small = copy.deepcopy(cfg)
    small["tuning"].update(n_iter=3, refine_factors=[0.5, 1.0], check_repeats=1)
    small["tuning"]["validation_curves"] = [
        {"search": SEARCH, "param": "classifier__C", "values": [0.01, 0.1, 1]}]
    return small


def test_every_search_of_the_config_is_valid(toy_xy, cfg):
    X, y = toy_xy
    for name, search in cfg["tuning"]["searches"].items():
        assert search["model"] in MODEL_CLASSES and set(search["refine"]) <= set(search["params"])
        known = base_pipeline(search, X, y, cfg).get_params()
        assert set(search["params"]) | set(search.get("fixed", {})) <= set(known), name


@pytest.mark.parametrize("spec, low, high", [
    ({"log": [0.001, 10]}, 0.001, 10), ({"uniform": [0.1, 1.0]}, 0.1, 1.0), ({"int": [3, 5]}, 3, 5)])
def test_distributions_stay_inside_their_bounds(spec, low, high):
    values = make_distribution(spec).rvs(200, random_state=0)
    assert low <= values.min() and values.max() <= high


def test_unknown_distribution_is_refused():
    with pytest.raises(ValueError, match="Unknown distribution"):
        make_distribution({"normal": [0, 1]})


def test_refine_grid_only_changes_the_chosen_parameters():
    grid = refine_grid({"C": 0.2, "leaf": 1, "penalty": "l1"}, ["C", "leaf"], [0.5, 1.0, 2.0])
    assert grid["C"] == pytest.approx([0.1, 0.2, 0.4])
    assert grid["leaf"] == [1, 2]                        # whole numbers, never below 1, no duplicates
    assert grid["penalty"] == ["l1"]


def test_search_is_reproducible_and_never_worse_than_its_random_step(toy_xy, small_cfg):
    X, y = toy_xy
    search = small_cfg["tuning"]["searches"][SEARCH]
    first, second = (run_search(search, X, y, small_cfg, n_jobs=1) for _ in range(2))
    for result in (first, second):
        result.pop("minutes")
        result["trials"] = result["trials"][["mean_test_score", "std_test_score"]].to_dict()
    assert first == second
    assert first["tuned_cv"] == max(first["trials"]["mean_test_score"].values())
    assert first["candidates"] == 3 + 2 and first["n_folds"] == 5


def test_gene_pca_replaces_the_genes(toy_xy, small_cfg):
    X, y = toy_xy
    search = small_cfg["tuning"]["searches"]["C-pca_logistic_regression"]
    pipeline = base_pipeline(search, X, y, small_cfg).set_params(pca__genes__n_components=2).fit(X, y)
    names = list(pipeline[:-1].get_feature_names_out())
    assert [n for n in names if n.startswith("genes__")] == ["genes__pca0", "genes__pca1"]
    assert not [n for n in names if "gene_a" in n]
    assert any("tumor_size" in n for n in names)         # the clinical columns are kept


def test_results_file_keeps_the_other_searches(tmp_path):
    path = tmp_path / "best.yaml"
    save_results({"a": {"params": {"C": 1.0}}}, path)
    save_results({"b": {"params": {"C": 2.0}}}, path)
    assert load_results(path) == {"a": {"params": {"C": 1.0}}, "b": {"params": {"C": 2.0}}}


def test_saved_best_settings_match_the_config(toy_xy, cfg):
    X, y = toy_xy
    results = load_results(best_params_path(cfg))
    assert set(results) == set(cfg["tuning"]["searches"])
    for name in results:
        pipeline = tuned_pipeline(name, X, y, cfg, results)
        assert pipeline.get_params().items() >= results[name]["params"].items()


def test_compare_a_model_with_itself_gives_0(toy_xy, small_cfg):
    X, y = toy_xy
    difference = compare(SEARCH, SEARCH, X, y, small_cfg, load_results(best_params_path(small_cfg)), n_jobs=1)
    assert len(difference) == 5 and (difference == 0).all()


def test_without_columns_hides_them_and_keeps_the_original(toy_xy, small_cfg):
    X, y = toy_xy
    full = base_pipeline(small_cfg["tuning"]["searches"][SEARCH], X, y, small_cfg)
    hidden = small_cfg["tuning"]["genomic_value"]["genomic_summaries"]
    names = without_columns(full, hidden).fit(X, y)[:-1].get_feature_names_out()
    assert not [n for n in names for h in hidden if h in n]
    assert any(hidden[0] in n for n in full.fit(X, y)[:-1].get_feature_names_out())


def test_genomic_value_compares_the_four_combinations(toy_xy, small_cfg):
    X, y = toy_xy
    # the toy table has 6 genes: keep 2 components
    results = copy.deepcopy(load_results(best_params_path(small_cfg)))
    results["C-pca_logistic_regression"]["params"]["pca__genes__n_components"] = 2
    scores = genomic_value(X, y, small_cfg, results, n_jobs=1)
    assert scores.shape == (5, 4) and scores.notna().all().all()


def test_figures(toy_xy, small_cfg):
    X, y = toy_xy
    results = load_results(best_params_path(small_cfg))
    assert results_table(results)["check_tuned"].is_monotonic_decreasing
    for figure in (plot_before_after(results), plot_validation_curves(X, y, small_cfg, results, n_jobs=1)):
        for ax in figure.axes:
            assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel()
    plt.close("all")
