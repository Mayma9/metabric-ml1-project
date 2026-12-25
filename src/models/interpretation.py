"""Phase 9 - What did the final model learn, and does it make medical sense?

1. Coefficients of the final Logistic Regression, with their stability on bootstrap samples.
2. Permutation importance of the original columns, on the validation folds.
3. Partial dependence of the predicted risk on a few features.
4. The genes kept by the L1 model on set C (the genomic side of the project).
5. The role of `cohort` (the hospital group), which a new patient does not have.

Only the training set is used: the test set was opened once, in Phase 8.
`explain_patients` gives the contribution of each feature to one prediction; the API uses it.

Command line:
    python -m src.models.interpretation    # prints the tables, saves the figures, logs an MLflow run
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import get_path, load_config
from src.data.make_dataset import load_processed, split_data
from src.models.evaluate import risk_scores
from src.models.selection import final_model_path
from src.models.tracking import init_mlflow, log_run, save_metrics
from src.models.train import make_cv
from src.models.tune import best_params_path, load_results, tuned_pipeline
from src.models.unsupervised import gene_columns

RISK_UP, RISK_DOWN = "#eb6834", "#2a78d6"

# ------------------------------------------------------------------ coefficients


def readable(name: str) -> str:
    """`nom__er_status_Positive` -> `er_status_Positive` (removes the block of the preprocessor)."""
    return name.split("__", 1)[-1]


def coefficients(pipeline: Pipeline) -> pd.Series:
    """Coefficient of each transformed feature of a FITTED linear pipeline.

    Positive = raises the predicted risk. The numerical features are standardised, so one unit is
    one standard deviation; a category or a 0/1 feature goes from absent to present.
    """
    names = [readable(n) for n in pipeline[:-1].get_feature_names_out()]
    return pd.Series(pipeline[-1].coef_[0], index=names, name="coefficient")


def coefficient_stability(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, n: int, seed: int
) -> pd.DataFrame:
    """Refit the pipeline on n bootstrap samples of the patients.

    `coefficient` and `odds_ratio` come from the full training set. `same_sign` is the share of the
    samples where the feature is kept by the L1 penalty with the same sign: near 1, it can be trusted.
    """
    reference = coefficients(clone(pipeline).fit(X, y))
    rng, same = np.random.default_rng(seed), pd.Series(0.0, index=reference.index)
    for _ in range(n):
        index = rng.integers(0, len(X), len(X))
        sample = coefficients(clone(pipeline).fit(X.iloc[index], y.iloc[index]))
        same += (np.sign(sample.reindex(reference.index).fillna(0)) == np.sign(reference)).astype(float)
    table = pd.DataFrame({"coefficient": reference, "odds_ratio": np.exp(reference), "same_sign": same / n})
    kept = table[table["coefficient"] != 0]
    return kept.reindex(kept["coefficient"].abs().sort_values(ascending=False).index)


# ------------------------------------------------------------------ importance of the original columns


def permutation_table(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, columns: list[str], cfg: dict[str, Any]
) -> pd.DataFrame:
    """Mean loss of ROC-AUC when one column is shuffled, measured on the 5 validation folds.

    `columns` are the inputs of the pipeline: shuffling a column that it does not read costs nothing.
    """
    drops = []
    for train, validation in make_cv(cfg).split(X, y):
        model = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        result = permutation_importance(
            model, X.iloc[validation][columns], y.iloc[validation], scoring=cfg["scoring"]["primary"],
            n_repeats=cfg["interpretation"]["n_repeats"], random_state=cfg["project"]["seed"])
        drops.append(pd.Series(result.importances_mean, index=columns))
    folds = pd.concat(drops, axis=1)
    table = pd.DataFrame({"auc_loss": folds.mean(axis=1), "std": folds.std(axis=1, ddof=0)})
    return table.sort_values("auc_loss", ascending=False)


def auc_without(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, column: str, cfg: dict[str, Any]
) -> dict[str, float]:
    """Validation ROC-AUC with the column, and when it is unknown for the new patients.

    "unknown" is a category never seen in training, so the encoder gives 0 to all its columns.
    """
    known, unknown = [], []
    for train, validation in make_cv(cfg).split(X, y):
        model = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        patients, truth = X.iloc[validation], y.iloc[validation]
        known.append(roc_auc_score(truth, risk_scores(model, patients)))
        unknown.append(roc_auc_score(truth, risk_scores(model, patients.assign(**{column: "unknown"}))))
    return {"known": float(np.mean(known)), "unknown": float(np.mean(unknown))}


# ------------------------------------------------------------------ one patient


def explain_patients(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Contribution of each feature to the score of each patient: coefficient x transformed value.

    The sum of a row plus the intercept is the log-odds of the predicted risk, so the explanation
    is exact, not an approximation.
    """
    values = np.asarray(pipeline[:-1].transform(X), dtype=float)
    coef = coefficients(pipeline)
    return pd.DataFrame(values * coef.to_numpy(), index=X.index, columns=coef.index)


# ------------------------------------------------------------------ the whole phase


def run_interpretation(X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any]) -> dict[str, Any]:
    """Every table of Phase 9. X and y must be the TRAINING set."""
    i, seed = cfg["interpretation"], cfg["project"]["seed"]
    results = load_results(best_params_path(cfg))
    final = yaml.safe_load(final_model_path(cfg).read_text(encoding="utf-8"))["model"]
    pipeline = tuned_pipeline(final, X, y, cfg, results)
    fitted = clone(pipeline).fit(X, y)
    blocks = fitted.named_steps["preprocessor"].transformers_
    inputs = [column for name, _, columns in blocks if name != "remainder" for column in columns]
    genes = set(gene_columns(X, cfg))
    gene_table = coefficient_stability(
        tuned_pipeline(i["gene_model"], X, y, cfg, results), X, y, i["n_bootstrap"], seed)
    return {
        "final": final,
        "pipeline": fitted,
        "coefficients": coefficient_stability(pipeline, X, y, i["n_bootstrap"], seed),
        "importance": permutation_table(pipeline, X, y, inputs, cfg),
        "genes": gene_table[[name in genes for name in gene_table.index]],
        "cohort": auc_without(pipeline, X, y, i["centre_column"], cfg),
    }


# ------------------------------------------------------------------ figures


def _signed_bars(ax: plt.Axes, table: pd.DataFrame, title: str) -> None:
    data = table.iloc[::-1]
    ax.barh(range(len(data)), data["coefficient"],
            color=[RISK_UP if c > 0 else RISK_DOWN for c in data["coefficient"]])
    ax.set_yticks(range(len(data)),
                  [f"{n.replace('_', ' ')}  ({s:.0%})" for n, s in data["same_sign"].items()])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title=title, xlabel="Coefficient (orange = raises the risk, blue = lowers it)",
           ylabel="Feature (stability)")


def plot_coefficients(table: pd.DataFrame, n: int, title: str) -> Figure:
    """The n largest coefficients; the stability is written next to each name."""
    fig, ax = plt.subplots(figsize=(11, 0.4 * min(n, len(table)) + 1.6))
    _signed_bars(ax, table.head(n), title)
    fig.tight_layout()
    return fig


def plot_importance(table: pd.DataFrame, n: int) -> Figure:
    """The n columns whose shuffling costs the most ROC-AUC."""
    data = table.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.4 * len(data) + 1.6))
    ax.barh(range(len(data)), data["auc_loss"], xerr=data["std"], color="#1baf7a", ecolor="grey")
    ax.set_yticks(range(len(data)), [name.replace("_", " ") for name in data.index])
    ax.set(title="Permutation importance on the validation folds", ylabel="Original column",
           xlabel="Loss of ROC-AUC when the column is shuffled (mean and std of 5 folds)")
    fig.tight_layout()
    return fig


def plot_partial_dependence(pipeline: Pipeline, X: pd.DataFrame, features: list[str]) -> Figure:
    """Mean predicted risk when one feature takes each value, the others staying as they are."""
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4.4), squeeze=False)
    for ax, feature in zip(axes[0], features):
        numeric = pd.api.types.is_numeric_dtype(X[feature])
        values = X[feature].dropna()
        grid = np.linspace(*values.quantile([0.02, 0.98]), 40) if numeric else sorted(values.unique())
        risk = [risk_scores(pipeline, X.assign(**{feature: value})).mean() for value in grid]
        if numeric:
            ax.plot(grid, risk, color="#1baf7a", linewidth=2)
            ax.plot(values, np.full(len(values), 0.02), "|", color="grey", alpha=0.2,
                    transform=ax.get_xaxis_transform())
            ax.set_xlim(grid[0], grid[-1])
        else:
            order = np.argsort(risk)
            ax.barh([str(grid[k]) for k in order], [risk[k] for k in order], color="#1baf7a")
        label, score = feature.replace("_", " "), "Mean predicted risk score"
        ax.set(title=label, xlabel=label if numeric else score, ylabel=score if numeric else label)
    fig.suptitle("Partial dependence of the predicted risk")
    fig.tight_layout()
    return fig


def make_figures(results: dict[str, Any], X: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Figure]:
    """All the Phase 9 figures, by file name."""
    i = cfg["interpretation"]
    return {
        "9_1_coefficients": plot_coefficients(
            results["coefficients"], i["n_coefficients"], "Final model: largest coefficients"),
        "9_2_permutation_importance": plot_importance(results["importance"], i["n_top"]),
        "9_3_partial_dependence": plot_partial_dependence(results["pipeline"], X, i["pdp_features"]),
        "9_4_genes": plot_coefficients(
            results["genes"], i["n_top"], "Genes with the largest coefficients (L1 model on set C)"),
    }


# ------------------------------------------------------------------ command line


def main() -> None:
    cfg = load_config()
    X, y = load_processed(cfg=cfg)
    X_train, _, y_train, _ = split_data(X, y, cfg)                  # the test set is not used here
    results = run_interpretation(X_train, y_train, cfg)
    pd.set_option("display.width", 160)
    print(f"Final model: {results['final']}, {len(results['coefficients'])} features kept by L1\n")
    print(results["coefficients"].round(3).to_string())
    print("\nPermutation importance:\n" + results["importance"].round(4).to_string())
    print("\nGenes kept by the L1 model on set C:\n" + results["genes"].round(3).to_string())
    print(f"\nROC-AUC with the cohort: {results['cohort']['known']:.3f}, "
          f"cohort unknown: {results['cohort']['unknown']:.3f}")

    figures = make_figures(results, X_train, cfg)
    figures_dir = get_path("figures_dir", cfg)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(figures_dir / f"{name}.png", dpi=150)
    save_metrics("interpretation", {"cohort_auc": results["cohort"],
                                    "auc_loss": results["importance"]["auc_loss"].to_dict()}, cfg)
    init_mlflow(cfg)
    run_id = log_run(
        run_name="phase9-interpretation",
        params={"model": results["final"], "seed": cfg["project"]["seed"],
                "n_bootstrap": cfg["interpretation"]["n_bootstrap"]},
        metrics={**{f"auc_loss_{c}".replace("+", ""): float(v)
                    for c, v in results["importance"]["auc_loss"].items()},
                 "auc_cohort_known": results["cohort"]["known"],
                 "auc_cohort_unknown": results["cohort"]["unknown"]},
        tags={"phase": "9", "run_type": "interpretation"},
        figures=figures,
    )
    plt.close("all")
    print(f"\nFigures saved in {figures_dir}; MLflow run {run_id}")


if __name__ == "__main__":
    main()
