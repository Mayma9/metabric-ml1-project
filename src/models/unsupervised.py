"""Phase 10 - Unsupervised analysis of the gene-expression data.

Three techniques on the 489 gene-expression columns. They are fitted on all patients and never
see the target, which is only used afterwards to describe the groups.

1. PCA: how much variance two components keep, which genes drive them, and how the patients
   spread by outcome and by PAM50 subtype.
2. K-means on the first principal components: k chosen with the elbow and the silhouette, then
   compared with the PAM50 subtypes (adjusted Rand index) and profiled.
3. DBSCAN on the same components: eps chosen at the knee of the k-distance curve; the noise
   points are compared with the clinical outliers found in the EDA (Phase 3).

Command line:
    python -m src.models.unsupervised    # prints the results, saves the figures, logs an MLflow run
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.config import get_path, load_config

# ------------------------------------------------------------------ data


def gene_columns(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> list[str]:
    """The gene-expression columns of the processed table.

    Every column that is not clinical (a feature group of the config), not a mutation flag
    (suffix `_mut`) and not the target.
    """
    cfg = cfg or load_config()
    feats = cfg["features"]
    clinical = set(feats["numerical"]) | set(feats["stage"]) | set(feats["ordinal"])
    clinical |= set(feats["nominal"]) | set(feats["binary"]) | {cfg["data"]["target"]["name"]}
    suffix = cfg["data"]["mutation_suffix"]
    return [c for c in df.columns if c not in clinical and not c.endswith(suffix)]


def scale(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Standardise the columns (mean 0, standard deviation 1), so that every gene weighs the same."""
    return StandardScaler().fit_transform(df[columns])


# ------------------------------------------------------------------ PCA


def fit_pca(X: np.ndarray, seed: int) -> PCA:
    """PCA with all the components (exact SVD, so the result is the same on every run)."""
    return PCA(svd_solver="full", random_state=seed).fit(X)


def components_for_variance(pca: PCA, threshold: float) -> int:
    """Smallest number of components whose cumulative explained variance reaches `threshold`."""
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    return int(np.searchsorted(cumulative, threshold) + 1)


def top_loadings(pca: PCA, genes: list[str], component: int, n: int) -> pd.DataFrame:
    """The n genes with the most negative and the n with the most positive weight on a component (0 = PC1)."""
    loadings = pd.Series(pca.components_[component], index=genes).sort_values()
    return pd.DataFrame(
        {"negative": loadings.index[:n], "positive": loadings.index[::-1][:n]}, index=range(1, n + 1)
    )


# ------------------------------------------------------------------ K-means


def kmeans_scan(Z: np.ndarray, k_values: list[int], seed: int, n_init: int) -> pd.DataFrame:
    """Inertia (elbow method) and silhouette score of K-means for each k."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(Z, model.labels_)})
    return pd.DataFrame(rows)


def fit_kmeans(Z: np.ndarray, k: int, seed: int, n_init: int) -> np.ndarray:
    """Cluster label (0 to k-1) of every patient."""
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(Z)


def agreement(labels: np.ndarray, reference: pd.Series, exclude: str | None = None) -> float:
    """Adjusted Rand index between the clusters and known labels (1 = same partition, about 0 = chance).

    Patients with a missing reference label, or with the label `exclude`, are left out.
    """
    reference = pd.Series(reference).reset_index(drop=True)
    keep = reference.notna()
    if exclude is not None:
        keep &= reference.ne(exclude)
    return float(adjusted_rand_score(reference[keep], np.asarray(labels)[keep.to_numpy()]))


def cluster_profile(df: pd.DataFrame, labels: np.ndarray, cfg: dict[str, Any]) -> pd.DataFrame:
    """One row per cluster: number of patients, death rate, share of each `profile_rates` value,
    and the mean of each `profile_columns` column."""
    u = cfg["unsupervised"]
    data = df.reset_index(drop=True)
    target = data[cfg["data"]["target"]["name"]]
    table = pd.DataFrame({"cluster": labels, "patients": 1, "death_rate": target})
    for column, value in u["profile_rates"].items():
        table[f"{column}_{str(value).lower()}"] = (data[column] == value).astype(float)
    for column in u["profile_columns"]:
        table[column] = data[column]
    means = {c: "mean" for c in table.columns if c not in ("cluster", "patients")}
    return table.groupby("cluster").agg({"patients": "sum", **means})


# ------------------------------------------------------------------ DBSCAN


def k_distances(Z: np.ndarray, k: int) -> np.ndarray:
    """Sorted distance from each point to its k-th nearest neighbour (the point itself is the first),
    the same count as DBSCAN's min_samples."""
    distances, _ = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors(Z)
    return np.sort(distances[:, -1])


def knee_index(values: np.ndarray) -> int:
    """Index of the knee of an increasing curve.

    Both axes are rescaled to [0, 1]; the knee is the point farthest from the straight line
    that joins the first and the last point.
    """
    y = np.asarray(values, dtype=float)
    x = np.linspace(0.0, 1.0, len(y))
    y = (y - y.min()) / (y.max() - y.min())
    distance_to_chord = np.abs(y - x * y[-1] - (1 - x) * y[0])
    return int(np.argmax(distance_to_chord))


def run_dbscan(Z: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """DBSCAN label of every patient; -1 means noise."""
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)


def iqr_outliers(df: pd.DataFrame, columns: list[str], factor: float) -> pd.Series:
    """True for a patient outside [Q1 - factor x IQR, Q3 + factor x IQR] on at least one column."""
    flags = pd.Series(False, index=df.index)
    for column in columns:
        q1, q3 = df[column].quantile([0.25, 0.75])
        spread = factor * (q3 - q1)
        flags |= (df[column] < q1 - spread) | (df[column] > q3 + spread)
    return flags


# ------------------------------------------------------------------ the whole analysis


def run_analysis(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run PCA, K-means and DBSCAN and return every number, table and array needed for the report."""
    cfg = cfg or load_config()
    u, seed = cfg["unsupervised"], cfg["project"]["seed"]
    data = df.reset_index(drop=True)
    reference = data[u["reference_labels"]]
    target = data[cfg["data"]["target"]["name"]].to_numpy()

    genes = gene_columns(data, cfg)
    X = scale(data, genes)
    pca = fit_pca(X, seed)
    Z = pca.transform(X)
    Z_cluster = Z[:, : u["cluster_components"]]
    variance = pca.explained_variance_ratio_

    scan = kmeans_scan(Z_cluster, u["k_values"], seed, u["kmeans_n_init"])
    k_best = int(scan.loc[scan["silhouette"].idxmax(), "k"])
    labels_best = fit_kmeans(Z_cluster, k_best, seed, u["kmeans_n_init"])
    labels_reference = fit_kmeans(Z_cluster, u["k_reference"], seed, u["kmeans_n_init"])

    min_samples = u["min_samples_per_dimension"] * Z_cluster.shape[1]
    distances = k_distances(Z_cluster, min_samples)
    knee = knee_index(distances)
    eps = float(distances[knee])
    dbscan_labels = run_dbscan(Z_cluster, eps, min_samples)
    noise = dbscan_labels == -1
    outliers = iqr_outliers(data, u["outlier_columns"], u["iqr_factor"]).to_numpy()

    metrics = {
        "n_genes": len(genes),
        "pc1_variance": float(variance[0]),
        "pc2_variance": float(variance[1]),
        "pc12_variance": float(variance[:2].sum()),
        "components_for_threshold": components_for_variance(pca, u["variance_threshold"]),
        "cluster_components_variance": float(variance[: u["cluster_components"]].sum()),
        "k_best": k_best,
        "silhouette_best": float(scan["silhouette"].max()),
        "ari_reference_k_best": agreement(labels_best, reference, u["unclassified_label"]),
        "ari_reference_k_reference": agreement(labels_reference, reference, u["unclassified_label"]),
        "dbscan_min_samples": int(min_samples),
        "dbscan_eps": eps,
        "dbscan_clusters": int(len(set(dbscan_labels) - {-1})),
        "dbscan_noise": int(noise.sum()),
        "noise_outlier_share": float(outliers[noise].mean()) if noise.any() else 0.0,
        "outlier_share_all": float(outliers.mean()),
        "death_rate_noise": float(target[noise].mean()) if noise.any() else 0.0,
        "death_rate_not_noise": float(target[~noise].mean()),
    }
    for column in u["profile_rates"]:
        metrics[f"ari_{column}_k_best"] = agreement(labels_best, data[column])

    return {
        "metrics": metrics,
        "genes": genes,
        "pca": pca,
        "Z": Z,
        "scan": scan,
        "labels_best": labels_best,
        "labels_reference": labels_reference,
        "profile_best": cluster_profile(data, labels_best, cfg),
        "profile_reference": cluster_profile(data, labels_reference, cfg),
        "crosstab_best": pd.crosstab(pd.Series(labels_best, name="cluster"), reference),
        "crosstab_reference": pd.crosstab(pd.Series(labels_reference, name="cluster"), reference),
        "loadings_pc1": top_loadings(pca, genes, 0, u["n_top_genes"]),
        "loadings_pc2": top_loadings(pca, genes, 1, u["n_top_genes"]),
        "k_distances": distances,
        "knee": knee,
        "noise": noise,
        "noise_by_reference": reference[noise].value_counts(),
        "target": target,
        "reference": reference,
    }


# ------------------------------------------------------------------ figures


def _axis_label(pca: PCA, component: int) -> str:
    return f"PC{component + 1} ({pca.explained_variance_ratio_[component]:.1%} of the variance)"


def plot_scree(pca: PCA, n_show: int, cluster_components: int, threshold: float) -> Figure:
    """Explained variance of each component (left) and cumulative (right)."""
    ratio = pca.explained_variance_ratio_
    n_show = min(n_show, len(ratio))
    shown = np.arange(1, n_show + 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    left.bar(shown, ratio[:n_show] * 100, color="#4C72B0")
    left.axvline(cluster_components + 0.5, color="grey", linestyle="--",
                 label=f"{cluster_components} components kept")
    left.set(title="Variance explained by each component", xlabel="Principal component",
             ylabel="Explained variance (%)")
    left.legend()
    cumulative = np.cumsum(ratio) * 100
    right.plot(np.arange(1, len(ratio) + 1), cumulative, color="#4C72B0")
    right.axhline(threshold * 100, color="grey", linestyle=":", label=f"{threshold:.0%} of the variance")
    right.axvline(cluster_components, color="grey", linestyle="--", label=f"{cluster_components} components")
    right.set(title="Cumulative explained variance", xlabel="Number of components",
              ylabel="Cumulative explained variance (%)")
    right.legend()
    fig.tight_layout()
    return fig


def plot_pca_scatter(Z: np.ndarray, pca: PCA, groups: pd.Series, title: str) -> Figure:
    """Patients on PC1 and PC2, one colour per group."""
    groups = pd.Series(groups).reset_index(drop=True).astype(str)
    fig, ax = plt.subplots(figsize=(8, 6))
    colours = plt.get_cmap("tab10")
    for i, name in enumerate(sorted(groups.unique())):
        mask = (groups == name).to_numpy()
        ax.scatter(Z[mask, 0], Z[mask, 1], s=10, alpha=0.6, color=colours(i % 10),
                   label=f"{name} (n={mask.sum()})")
    ax.set(title=title, xlabel=_axis_label(pca, 0), ylabel=_axis_label(pca, 1))
    ax.legend(markerscale=2, fontsize=8)
    fig.tight_layout()
    return fig


def plot_kmeans_scan(scan: pd.DataFrame, k_best: int) -> Figure:
    """Elbow method (inertia) and silhouette score for each k."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    left.plot(scan["k"], scan["inertia"], marker="o", color="#4C72B0")
    left.set(title="Elbow method: K-means inertia", xlabel="Number of clusters k",
             ylabel="Inertia (within-cluster sum of squares)")
    right.plot(scan["k"], scan["silhouette"], marker="o", color="#4C72B0")
    best = scan.loc[scan["k"] == k_best, "silhouette"].iloc[0]
    right.scatter([k_best], [best], s=120, facecolors="none", edgecolors="#C44E52", linewidths=2,
                  label=f"best: k={k_best}")
    right.set(title="Silhouette score", xlabel="Number of clusters k", ylabel="Mean silhouette score")
    right.legend()
    fig.tight_layout()
    return fig


def plot_crosstab(crosstab: pd.DataFrame, title: str, xlabel: str) -> Figure:
    """Share of each cluster in each reference group (row %), with the patient counts written in."""
    shares = crosstab.div(crosstab.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(1.3 * crosstab.shape[1] + 2, 0.7 * crosstab.shape[0] + 2))
    image = ax.imshow(shares.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (row, col), count in np.ndenumerate(crosstab.to_numpy()):
        colour = "white" if shares.iat[row, col] > 60 else "black"
        ax.text(col, row, f"{count}", ha="center", va="center", color=colour, fontsize=9)
    ax.set_xticks(range(crosstab.shape[1]), crosstab.columns, rotation=30, ha="right")
    ax.set_yticks(range(crosstab.shape[0]), [f"Cluster {c}" for c in crosstab.index])
    ax.set(title=title, xlabel=xlabel, ylabel="K-means cluster")
    fig.colorbar(image, ax=ax, label="Share of the cluster (%)")
    fig.tight_layout()
    return fig


def plot_k_distance(distances: np.ndarray, knee: int, min_samples: int) -> Figure:
    """Sorted k-distance curve with the knee used as eps."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(len(distances)), distances, color="#4C72B0")
    ax.scatter([knee], [distances[knee]], s=80, color="#C44E52", zorder=3,
               label=f"knee: eps = {distances[knee]:.2f}")
    ax.set(title=f"k-distance graph (k = min_samples = {min_samples})",
           xlabel="Patients sorted by distance", ylabel=f"Distance to the {min_samples}th nearest neighbour")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_dbscan(Z: np.ndarray, pca: PCA, noise: np.ndarray, eps: float) -> Figure:
    """Patients on PC1 and PC2 with the DBSCAN noise points highlighted."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(Z[~noise, 0], Z[~noise, 1], s=10, alpha=0.4, color="#8C8C8C",
               label=f"in a cluster (n={(~noise).sum()})")
    ax.scatter(Z[noise, 0], Z[noise, 1], s=30, marker="x", color="#C44E52", label=f"noise (n={noise.sum()})")
    ax.set(title=f"DBSCAN noise points (eps = {eps:.2f})", xlabel=_axis_label(pca, 0),
           ylabel=_axis_label(pca, 1))
    ax.legend()
    fig.tight_layout()
    return fig


def make_figures(results: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Figure]:
    """All the Phase 10 figures, by file name."""
    cfg = cfg or load_config()
    u, m = cfg["unsupervised"], results["metrics"]
    pca, Z = results["pca"], results["Z"]
    outcome = pd.Series(results["target"]).map({0: "Alive or other cause", 1: "Died of breast cancer"})
    return {
        "10_1_pca_scree": plot_scree(pca, 30, u["cluster_components"], u["variance_threshold"]),
        "10_2_pca_by_outcome": plot_pca_scatter(Z, pca, outcome, "Gene expression PCA, coloured by outcome"),
        "10_3_pca_by_pam50": plot_pca_scatter(
            Z, pca, results["reference"], "Gene expression PCA, coloured by PAM50 subtype"),
        "10_4_kmeans_scan": plot_kmeans_scan(results["scan"], m["k_best"]),
        "10_5_kmeans_clusters": plot_pca_scatter(
            Z, pca, pd.Series(results["labels_best"]).map(lambda c: f"Cluster {c}"),
            f"K-means clusters (k = {m['k_best']}) on the gene expression PCA"),
        "10_6_kmeans_vs_pam50": plot_crosstab(
            results["crosstab_reference"], f"K-means (k = {u['k_reference']}) versus PAM50 subtypes",
            "PAM50 subtype"),
        "10_7_k_distance": plot_k_distance(results["k_distances"], results["knee"], m["dbscan_min_samples"]),
        "10_8_dbscan_noise": plot_dbscan(Z, pca, results["noise"], m["dbscan_eps"]),
    }


# ------------------------------------------------------------------ command line


def print_summary(results: dict[str, Any]) -> None:
    """Print the numbers and tables needed for the notebook and the report."""
    m = results["metrics"]
    pd.set_option("display.width", 140)
    print(f"Genes: {m['n_genes']}")
    print(f"PCA: PC1 {m['pc1_variance']:.1%}, PC2 {m['pc2_variance']:.1%}, "
          f"together {m['pc12_variance']:.1%}; "
          f"{m['components_for_threshold']} components for the variance threshold; "
          f"the clustering components keep {m['cluster_components_variance']:.1%}")
    print("\nPC1 top genes:\n", results["loadings_pc1"].to_string())
    print("\nPC2 top genes:\n", results["loadings_pc2"].to_string())
    print("\nK-means scan:\n", results["scan"].round(3).to_string(index=False))
    print(f"\nBest k by silhouette: {m['k_best']} (silhouette {m['silhouette_best']:.3f}); "
          f"ARI with PAM50: {m['ari_reference_k_best']:.3f}")
    for key, value in m.items():
        if key.startswith("ari_") and key not in ("ari_reference_k_best", "ari_reference_k_reference"):
            print(f"{key}: {value:.3f}")
    print("\nProfile, best k:\n", results["profile_best"].round(3).to_string())
    print("\nClusters x PAM50, best k:\n", results["crosstab_best"].to_string())
    print(f"\nK-means with the reference k: ARI with PAM50 {m['ari_reference_k_reference']:.3f}")
    print("Profile, reference k:\n", results["profile_reference"].round(3).to_string())
    print("\nClusters x PAM50, reference k:\n", results["crosstab_reference"].to_string())
    print(f"\nDBSCAN: min_samples {m['dbscan_min_samples']}, eps {m['dbscan_eps']:.2f}, "
          f"{m['dbscan_clusters']} cluster(s), {m['dbscan_noise']} noise points")
    print(f"Noise points that are EDA outliers: {m['noise_outlier_share']:.1%} "
          f"(all patients: {m['outlier_share_all']:.1%})")
    print(f"Death rate: noise {m['death_rate_noise']:.1%}, other patients {m['death_rate_not_noise']:.1%}")
    print("Noise points by PAM50 subtype:", results["noise_by_reference"].to_dict())


def main() -> None:
    """Run the analysis on the processed data, save the figures and log everything in MLflow."""
    from src.models.tracking import init_mlflow, log_run, save_metrics

    cfg = load_config()
    path = get_path("processed_data", cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `dvc pull` to download the data.")
    results = run_analysis(pd.read_csv(path, low_memory=False), cfg)
    print_summary(results)

    figures = make_figures(results, cfg)
    figures_dir = get_path("figures_dir", cfg)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(figures_dir / f"{name}.png", dpi=150)

    save_metrics("unsupervised", results["metrics"], cfg)
    u = cfg["unsupervised"]
    init_mlflow(cfg)
    run_id = log_run(
        run_name="phase10-unsupervised",
        params={"cluster_components": u["cluster_components"], "k_values": str(u["k_values"]),
                "k_reference": u["k_reference"], "kmeans_n_init": u["kmeans_n_init"],
                "min_samples_per_dimension": u["min_samples_per_dimension"], "seed": cfg["project"]["seed"]},
        metrics={k: float(v) for k, v in results["metrics"].items()},
        tags={"phase": "10", "run_type": "unsupervised"},
        figures=figures,
    )
    for figure in figures.values():
        plt.close(figure)
    print(f"\nFigures saved in {figures_dir}; MLflow run {run_id}")


if __name__ == "__main__":
    main()
