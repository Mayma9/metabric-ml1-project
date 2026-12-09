"""Unit tests for src/models/unsupervised.py.

They run on a small synthetic table: 3 well-separated groups of patients in a 12-gene space,
plus 3 patients placed far from everyone. The real-data test is skipped when the processed
file has not been downloaded (`dvc pull`), for example in CI.
"""

import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.config import get_path, load_config
from src.models.unsupervised import (
    agreement,
    cluster_profile,
    components_for_variance,
    fit_kmeans,
    fit_pca,
    gene_columns,
    iqr_outliers,
    k_distances,
    kmeans_scan,
    knee_index,
    make_figures,
    run_analysis,
    run_dbscan,
    scale,
    top_loadings,
)

N_PER_GROUP = 40
N_GENES = 12
N_FAR = 3


@pytest.fixture
def toy_cfg():
    """The project config with settings scaled down to the toy data (12 genes, 3 groups)."""
    cfg = copy.deepcopy(load_config())
    cfg["unsupervised"].update(cluster_components=3, k_values=[2, 3, 4, 5], k_reference=3)
    return cfg


@pytest.fixture
def toy_patients(toy_cfg):
    """3 groups of 40 patients with different gene means, 3 far-away patients, and clinical columns."""
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 6, size=(3, N_GENES))
    genes = np.vstack([rng.normal(c, 1.0, size=(N_PER_GROUP, N_GENES)) for c in centres])
    genes = np.vstack([genes, rng.normal(0, 1, size=(N_FAR, N_GENES)) + 20])
    n = len(genes)
    df = pd.DataFrame(genes, columns=[f"gene_{i}" for i in range(N_GENES)])
    u = toy_cfg["unsupervised"]
    labels = ["A"] * N_PER_GROUP + ["B"] * N_PER_GROUP + ["C"] * N_PER_GROUP + ["NC"] * N_FAR
    df[u["reference_labels"]] = labels
    target = [0] * N_PER_GROUP + [1] * N_PER_GROUP + [0] * N_PER_GROUP + [1] * N_FAR
    df[toy_cfg["data"]["target"]["name"]] = target
    df["er_status"] = ["Positive"] * (2 * N_PER_GROUP) + ["Negative"] * (N_PER_GROUP + N_FAR)
    for column in u["profile_columns"] + u["outlier_columns"]:
        df[column] = rng.normal(50, 5, n)
    df.loc[0, "tumor_size"] = 500.0                       # one clear clinical outlier
    df["tp53_mut"] = rng.integers(0, 2, n)                # a mutation flag: not a gene-expression column
    return df


def test_gene_columns_keeps_only_expression(toy_patients, toy_cfg):
    assert gene_columns(toy_patients, toy_cfg) == [f"gene_{i}" for i in range(N_GENES)]


def test_scale_gives_mean_0_and_std_1(toy_patients, toy_cfg):
    X = scale(toy_patients, gene_columns(toy_patients, toy_cfg))
    assert np.allclose(X.mean(axis=0), 0) and np.allclose(X.std(axis=0), 1)


def test_components_for_variance_reaches_the_threshold(toy_patients, toy_cfg):
    pca = fit_pca(scale(toy_patients, gene_columns(toy_patients, toy_cfg)), seed=42)
    n = components_for_variance(pca, 0.8)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    assert cumulative[n - 1] >= 0.8 and (n == 1 or cumulative[n - 2] < 0.8)


def test_top_loadings_lists_n_negative_and_n_positive_genes(toy_patients, toy_cfg):
    genes = gene_columns(toy_patients, toy_cfg)
    pca = fit_pca(scale(toy_patients, genes), seed=42)
    table = top_loadings(pca, genes, component=0, n=3)
    weights = pd.Series(pca.components_[0], index=genes)
    assert list(table.columns) == ["negative", "positive"] and len(table) == 3
    assert table["negative"].iloc[0] == weights.idxmin() and table["positive"].iloc[0] == weights.idxmax()


def test_kmeans_scan_finds_the_true_number_of_groups(toy_patients, toy_cfg):
    groups_only = toy_patients.iloc[: 3 * N_PER_GROUP]
    X = scale(groups_only, gene_columns(groups_only, toy_cfg))
    scan = kmeans_scan(X, [2, 3, 4, 5], seed=42, n_init=10)
    assert list(scan.columns) == ["k", "inertia", "silhouette"]
    assert scan.loc[scan["silhouette"].idxmax(), "k"] == 3
    assert scan["inertia"].is_monotonic_decreasing


def test_fit_kmeans_gives_the_same_labels_twice(toy_patients, toy_cfg):
    X = scale(toy_patients, gene_columns(toy_patients, toy_cfg))
    assert np.array_equal(fit_kmeans(X, 3, seed=42, n_init=10), fit_kmeans(X, 3, seed=42, n_init=10))


def test_agreement_is_1_for_the_same_partition_and_ignores_excluded_labels():
    reference = pd.Series(["A", "A", "B", "B", "NC"])
    assert agreement(np.array([5, 5, 7, 7, 5]), reference, exclude="NC") == pytest.approx(1.0)
    assert agreement(np.array([5, 7, 5, 7, 5]), reference, exclude="NC") < 0.5


def test_knee_index_finds_the_bend_of_the_curve():
    curve = np.concatenate([np.linspace(1.0, 2.0, 90), np.linspace(3.0, 20.0, 10)])
    assert 88 <= knee_index(curve) <= 91


def test_dbscan_marks_far_points_as_noise(toy_patients, toy_cfg):
    X = scale(toy_patients, gene_columns(toy_patients, toy_cfg))
    labels = run_dbscan(X, eps=float(np.median(k_distances(X, 5))) * 2, min_samples=5)
    assert (labels[-N_FAR:] == -1).all()
    assert (labels[: 3 * N_PER_GROUP] != -1).mean() > 0.9


def test_iqr_outliers_flags_the_extreme_value(toy_patients, toy_cfg):
    flags = iqr_outliers(toy_patients, ["tumor_size"], factor=1.5)
    assert flags.iloc[0] and flags.sum() < 10


def test_cluster_profile_counts_patients_and_rates(toy_patients, toy_cfg):
    labels = np.array([0] * N_PER_GROUP + [1] * (2 * N_PER_GROUP + N_FAR))
    profile = cluster_profile(toy_patients, labels, toy_cfg)
    assert profile["patients"].tolist() == [N_PER_GROUP, 2 * N_PER_GROUP + N_FAR]
    assert profile.loc[0, "death_rate"] == 0.0 and profile.loc[0, "er_status_positive"] == 1.0


def test_run_analysis_on_toy_data(toy_patients, toy_cfg):
    results = run_analysis(toy_patients, toy_cfg)
    m = results["metrics"]
    assert m["n_genes"] == N_GENES
    assert m["dbscan_min_samples"] == 2 * toy_cfg["unsupervised"]["cluster_components"]
    assert m["k_best"] == 4                                  # the 3 groups + the 3 far-away patients
    assert m["ari_reference_k_best"] == pytest.approx(1.0)    # the 3 groups are found exactly (NC left out)
    assert m["dbscan_clusters"] == 3
    assert results["noise"].sum() == N_FAR and results["noise"][-N_FAR:].all()   # far-away patients = noise


def test_run_analysis_gives_the_same_numbers_twice(toy_patients, toy_cfg):
    assert run_analysis(toy_patients, toy_cfg)["metrics"] == run_analysis(toy_patients, toy_cfg)["metrics"]


def test_every_figure_has_a_title_and_axis_labels(toy_patients, toy_cfg):
    figures = make_figures(run_analysis(toy_patients, toy_cfg), toy_cfg)
    assert len(figures) == 8
    for name, figure in figures.items():
        for ax in figure.axes:
            if ax.get_label() == "<colorbar>":
                continue
            assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel(), name
        plt.close(figure)


PROCESSED = get_path("processed_data")


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed data not available (run `dvc pull`)")
def test_real_data_has_489_genes_and_2_components_keep_about_15_percent():
    cfg = load_config()
    df = pd.read_csv(PROCESSED, low_memory=False)
    assert len(gene_columns(df, cfg)) == cfg["data"]["n_expression_columns"]
    pca = fit_pca(scale(df, gene_columns(df, cfg)), seed=cfg["project"]["seed"])
    assert pca.explained_variance_ratio_[:2].sum() == pytest.approx(0.147, abs=0.005)
