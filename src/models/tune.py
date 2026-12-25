"""Phase 7 - Hyperparameter tuning, logged in MLflow.

For each search of `tuning.searches` in configs/config.yaml:

    1. RandomizedSearchCV: 50 random combinations, to explore widely
    2. GridSearchCV: a small grid around the best combination, to refine
    3. default against tuned on 15 NEW folds (5 folds x 3 repeats)

Step 3 matters: the best of about 60 combinations is partly lucky on the 5 folds that chose it,
so its score there is too optimistic. New folds (same patients, other splits) reduce this luck and
give a fairer before/after comparison. Only the test set, in Phase 8, is fully independent.

Only the training set is used. The best settings are written in configs/best_params.yaml, so the
next phases (selection, API) reuse them without searching again.

Command line:
    python -m src.models.tune                                  # every search
    python -m src.models.tune --searches B-logistic_regression # only one
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    cross_val_score,
    validation_curve,
)
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, get_path, load_config
from src.data.make_dataset import load_processed, split_data
from src.models.evaluate import risk_scores
from src.models.tracking import init_mlflow, log_run
from src.models.train import FEATURE_SET_CODES, make_cv, make_pipeline
from src.models.unsupervised import gene_columns

# ------------------------------------------------------------------ pipelines


def base_pipeline(search: dict[str, Any], X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any]) -> Pipeline:
    """The pipeline of a search with the Phase 5 (default) settings.

    With `gene_pca`, the gene-expression columns are replaced by their first principal components.
    The PCA is a step of the pipeline, so it is fitted on the training folds only.
    """
    pipeline = make_pipeline(search["model"], FEATURE_SET_CODES[search["set"]], X, y, cfg)
    if not search.get("gene_pca"):
        return pipeline
    genes = [f"num__{gene}" for gene in gene_columns(X, cfg)]
    pca = ColumnTransformer(
        [("genes", PCA(random_state=cfg["project"]["seed"]), genes)], remainder="passthrough"
    )
    return Pipeline([pipeline.steps[0], ("pca", pca.set_output(transform="pandas")), pipeline.steps[1]])


def tuned_pipeline(
    name: str, X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any], best: dict[str, Any]
) -> Pipeline:
    """The (not yet fitted) pipeline of the search `name` with its best settings."""
    search = cfg["tuning"]["searches"][name]
    pipeline = base_pipeline(search, X, y, cfg)
    return pipeline.set_params(**search.get("fixed", {}), **best[name]["params"])


# ------------------------------------------------------------------ search space


def make_distribution(spec: dict[str, Any]) -> Any:
    """Turn one line of the config into what RandomizedSearchCV samples from.

    {choice: [...]}, {log: [low, high]}, {uniform: [low, high]}, {int: [low, high]}
    """
    kind, values = next(iter(spec.items()))
    if kind == "choice":
        return values
    low, high = values
    if kind == "log":
        return loguniform(low, high)
    if kind == "uniform":
        return uniform(low, high - low)
    if kind == "int":
        return randint(low, high + 1)
    raise ValueError(f"Unknown distribution {kind!r}")


def refine_grid(best_params: dict[str, Any], names: list[str], factors: list[float]) -> dict[str, list[Any]]:
    """A small grid around the best combination: the parameters in `names` are multiplied by each
    factor, the others keep their best value."""
    grid = {name: [value] for name, value in best_params.items()}
    for name in names:
        value = best_params[name]
        if isinstance(value, (int, np.integer)):
            grid[name] = sorted({max(1, round(value * f)) for f in factors})
        else:
            grid[name] = [value * f for f in factors]
    return grid


def to_python(value: Any) -> Any:
    """NumPy numbers to plain Python numbers, so that YAML can write them."""
    return value.item() if isinstance(value, np.generic) else value


# ------------------------------------------------------------------ one search


def run_search(
    search: dict[str, Any], X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any], n_jobs: int = -1
) -> dict[str, Any]:
    """Random search, then grid search, then default against tuned on new folds."""
    t, seed, metric = cfg["tuning"], cfg["project"]["seed"], cfg["scoring"]["primary"]
    cv = make_cv(cfg)
    start = time.time()
    default = base_pipeline(search, X, y, cfg)
    pipeline = base_pipeline(search, X, y, cfg).set_params(**search.get("fixed", {}))
    options = {"scoring": metric, "cv": cv, "n_jobs": n_jobs, "refit": False, "error_score": "raise"}

    space = {name: make_distribution(spec) for name, spec in search["params"].items()}
    random_search = RandomizedSearchCV(pipeline, space, n_iter=t["n_iter"], random_state=seed, **options)
    random_search.fit(X, y)
    grid = refine_grid(random_search.best_params_, search["refine"], t["refine_factors"])
    grid_search = GridSearchCV(pipeline, grid, **options).fit(X, y)
    best = max((random_search, grid_search), key=lambda s: s.best_score_)
    params = {name: to_python(value) for name, value in best.best_params_.items()}

    new_folds = RepeatedStratifiedKFold(n_splits=cv.n_splits, n_repeats=t["check_repeats"], random_state=seed)
    tuned = base_pipeline(search, X, y, cfg).set_params(**search.get("fixed", {}), **params)
    before = cross_val_score(default, X, y, scoring=metric, cv=new_folds, n_jobs=n_jobs)
    after = cross_val_score(tuned, X, y, scoring=metric, cv=new_folds, n_jobs=n_jobs)
    train_auc = np.mean([metric_on_train(tuned, X.iloc[i], y.iloc[i]) for i, _ in cv.split(X, y)])
    return {
        "params": params,
        "default_cv": float(cross_val_score(default, X, y, scoring=metric, cv=cv, n_jobs=n_jobs).mean()),
        "tuned_cv": float(best.best_score_),
        "tuned_cv_std": float(best.cv_results_["std_test_score"][best.best_index_]),
        "train_auc": float(train_auc),
        "check_default": float(before.mean()),
        "check_tuned": float(after.mean()),
        "check_gain": float((after - before).mean()),
        "check_gain_std": float((after - before).std()),
        "folds_improved": int((after > before).sum()),
        "n_folds": len(after),
        "trials": trials_table(random_search, grid_search),
        "candidates": len(random_search.cv_results_["params"]) + len(grid_search.cv_results_["params"]),
        "minutes": (time.time() - start) / 60,
    }


def trials_table(random_search: RandomizedSearchCV, grid_search: GridSearchCV) -> pd.DataFrame:
    """Every combination tried, best first (saved in MLflow for traceability)."""
    tables = [pd.DataFrame(s.cv_results_).assign(step=step)
              for step, s in (("random", random_search), ("grid", grid_search))]
    trials = pd.concat(tables, ignore_index=True)
    columns = ["step", *[c for c in trials if c.startswith("param_")], "mean_test_score", "std_test_score"]
    return trials[columns].sort_values("mean_test_score", ascending=False, ignore_index=True)


def metric_on_train(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """ROC-AUC on the patients the model was trained on (to compare with the validation score)."""
    return float(roc_auc_score(y, risk_scores(clone(pipeline).fit(X, y), X)))


def compare(
    first: str, second: str, X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any], results: dict[str, Any],
    n_jobs: int = -1,
) -> pd.Series:
    """ROC-AUC of `first` minus ROC-AUC of `second`, fold by fold, on the same 15 folds."""
    folds = RepeatedStratifiedKFold(n_splits=cfg["cv"]["n_splits"], n_repeats=cfg["tuning"]["check_repeats"],
                                    random_state=cfg["project"]["seed"])
    a, b = (cross_val_score(tuned_pipeline(name, X, y, cfg, results), X, y, cv=folds, n_jobs=n_jobs,
                            scoring=cfg["scoring"]["primary"]) for name in (first, second))
    return pd.Series(a - b, name=f"{first} minus {second}")


def without_columns(pipeline: Pipeline, columns: list[str]) -> Pipeline:
    """A copy of a (not yet fitted) pipeline that ignores some input columns."""
    copy = clone(pipeline)
    preprocessor = copy.named_steps["preprocessor"]
    preprocessor.transformers = [
        (name, step, [c for c in used if c not in columns]) for name, step, used in preprocessor.transformers]
    preprocessor.transformers = [block for block in preprocessor.transformers if block[2]]
    return copy


def genomic_value(
    X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any], results: dict[str, Any], n_jobs: int = -1
) -> pd.DataFrame:
    """ROC-AUC on the 15 folds with and without the genomic summaries, with and without the raw genes.

    The clinical set contains classifications computed from genomic data (`genomic_summaries` of the
    config: PAM50, integrative cluster...). Hiding them shows where the genomic information sits.
    One row per fold, one column per combination.
    """
    g = cfg["tuning"]["genomic_value"]
    folds = RepeatedStratifiedKFold(n_splits=cfg["cv"]["n_splits"], n_repeats=cfg["tuning"]["check_repeats"],
                                    random_state=cfg["project"]["seed"])
    scores = {}
    for genes, name in (("no raw genes", g["clinical_model"]), ("raw genes", g["gene_model"])):
        for summaries, hidden in (("no summaries", g["genomic_summaries"]), ("summaries", [])):
            pipeline = without_columns(tuned_pipeline(name, X, y, cfg, results), hidden)
            scores[f"{summaries}, {genes}"] = cross_val_score(
                pipeline, X, y, cv=folds, scoring=cfg["scoring"]["primary"], n_jobs=n_jobs)
    return pd.DataFrame(scores)


# ------------------------------------------------------------------ results file


def best_params_path(cfg: dict[str, Any]) -> Path:
    return PROJECT_ROOT / cfg["tuning"]["results_file"]


def save_results(results: dict[str, Any], path: str | Path) -> Path:
    """Write the results; the searches already in the file and not run again are kept."""
    path = Path(path)
    results = {name: {k: v for k, v in r.items() if k != "minutes"} for name, r in results.items()}
    merged = {**(load_results(path) if path.exists() else {}), **results}
    header = "# Written by `python -m src.models.tune` (Phase 7). Do not edit by hand.\n"
    path.write_text(header + yaml.safe_dump(merged, sort_keys=False), encoding="utf-8", newline="\n")
    return path


def load_results(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def results_table(results: dict[str, Any]) -> pd.DataFrame:
    """Before/after table, best tuned model first."""
    columns = ["default_cv", "tuned_cv", "tuned_cv_std", "train_auc", "check_default", "check_tuned",
               "check_gain", "check_gain_std", "folds_improved"]
    table = pd.DataFrame(results).T[columns].astype(float)
    table["folds_improved"] = table["folds_improved"].astype(int)
    return table.sort_values("check_tuned", ascending=False).rename_axis("search")


# ------------------------------------------------------------------ figures


def plot_before_after(results: dict[str, Any]) -> Figure:
    """Default and tuned ROC-AUC on the new folds."""
    table = results_table(results).iloc[::-1]
    rows = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(table) + 2))
    ax.hlines(rows, table["check_default"], table["check_tuned"], color="grey", linewidth=2)
    ax.scatter(table["check_default"], rows, s=70, color="#9a9a9a", zorder=3, label="default settings")
    ax.scatter(table["check_tuned"], rows, s=70, color="#1baf7a", zorder=3, label="after tuning")
    for row, value in zip(rows, table["check_tuned"]):
        ax.annotate(f"{value:.3f}", (value, row), textcoords="offset points", xytext=(0, 9), ha="center")
    ax.set_yticks(rows, [name.replace("_", " ") for name in table.index])
    ax.set_ylim(-0.6, len(table) - 0.3)
    ax.set(title="Effect of tuning, on 15 folds that were not used by the search",
           xlabel="Mean ROC-AUC", ylabel="Feature set - model")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def plot_validation_curves(
    X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any], results: dict[str, Any], n_jobs: int = -1
) -> Figure:
    """Training and validation ROC-AUC when one hyperparameter changes, the others being tuned."""
    curves = cfg["tuning"]["validation_curves"]
    fig, axes = plt.subplots(1, len(curves), figsize=(5.2 * len(curves), 4.6), squeeze=False)
    for ax, curve in zip(axes[0], curves):
        name, parameter, values = curve["search"], curve["param"], curve["values"]
        train, validation = validation_curve(
            tuned_pipeline(name, X, y, cfg, results), X, y, param_name=parameter, param_range=values,
            scoring=cfg["scoring"]["primary"], cv=make_cv(cfg), n_jobs=n_jobs)
        for scores, colour, label in ((train, "#6250d6", "training"), (validation, "#1baf7a", "validation")):
            mean, std = scores.mean(axis=1), scores.std(axis=1)
            ax.plot(values, mean, marker="o", color=colour, label=label)
            ax.fill_between(values, mean - std, mean + std, color=colour, alpha=0.15)
        ax.axvline(results[name]["params"][parameter], color="black", linestyle="--", label="chosen value")
        ax.set(xscale="log", title=name.replace("_", " "), ylabel="ROC-AUC",
               xlabel=f"{parameter.split('__')[-1]} (log scale)")
        ax.legend(fontsize=8)
    fig.suptitle("Validation curves")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ command line


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    searches = cfg["tuning"]["searches"]
    parser = argparse.ArgumentParser(description="Tune the best models and log them in MLflow.")
    parser.add_argument("--searches", nargs="+", choices=list(searches), help="default: all")
    args = parser.parse_args(argv)

    X, y = load_processed(cfg=cfg)
    X_train, _, y_train, _ = split_data(X, y, cfg)                  # the test set is not used here
    init_mlflow(cfg)
    results = {}
    for name in args.searches or list(searches):
        r = results[name] = run_search(searches[name], X_train, y_train, cfg)
        trials = r.pop("trials")
        numbers = {k: v for k, v in r.items() if k != "params"}
        run_id = log_run(
            run_name=f"tuned-{name}",
            params={"model": searches[name]["model"], "feature_set": searches[name]["set"],
                    "seed": cfg["project"]["seed"], **searches[name].get("fixed", {}), **r["params"]},
            metrics={k: float(v) for k, v in numbers.items()},
            tags={"phase": "7", "run_type": "tuning"},
        )
        with mlflow.start_run(run_id=run_id):
            mlflow.log_text(trials.to_csv(index=False), "trials.csv")
        print(f"{name:<28} CV {r['default_cv']:.3f} -> {r['tuned_cv']:.3f} | new folds "
              f"{r['check_default']:.3f} -> {r['check_tuned']:.3f} | {r['minutes']:.1f} min")
        print(f"    {r['params']}")

    path = save_results(results, best_params_path(cfg))
    everything = load_results(path)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\n" + results_table(everything).round(3).to_string())

    needed = {curve["search"] for curve in cfg["tuning"]["validation_curves"]}
    if needed <= set(everything):
        figures = {"7_1_before_after": plot_before_after(everything),
                   "7_2_validation_curves": plot_validation_curves(X_train, y_train, cfg, everything)}
        figures_dir = get_path("figures_dir", cfg)
        figures_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            figure.savefig(figures_dir / f"{name}.png", dpi=150)
        log_run("phase7-tuning-figures", {"searches": len(everything)}, tags={"phase": "7"}, figures=figures)
        plt.close("all")
        print(f"\nFigures saved in {figures_dir}")
    print(f"Best settings saved in {path}")


if __name__ == "__main__":
    main()
