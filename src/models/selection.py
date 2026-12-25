"""Phase 8 - Comparison of the tuned models, choice of the final one, and the test set (once).

The order matters, and `main` respects it:

    1. choose the final model with cross-validation only (one-standard-error rule)
    2. choose its decision threshold and its risk groups with out-of-fold predictions
    3. write the choice in configs/final_model.yaml
    4. only then, score every tuned model on the test set

The test scores are reported, they never change the choice.

One-standard-error rule: the models whose mean score is less than one standard error below the
best one cannot be told apart from it. Among them, the simplest is chosen.

Command line:
    python -m src.models.selection    # prints the tables, saves the model, logs and registers it
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, get_path, load_config
from src.data.make_dataset import load_processed, split_data
from src.models.evaluate import classification_metrics, out_of_fold, risk_scores, threshold_for_recall
from src.models.tracking import init_mlflow, log_run, save_metrics
from src.models.tune import best_params_path, load_results, tuned_pipeline

NPI_NAME = "NPI alone"
RISK_GROUPS = ("low", "medium", "high")

# ------------------------------------------------------------------ 1. the choice (no test set)


def comparison_table(results: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame:
    """The criteria of the guide that come from cross-validation, simplest model first."""
    rows = []
    for name, rank in cfg["selection"]["complexity"].items():
        r = results[name]
        rows.append({"model": name, "complexity": rank["rank"], "patient_data": rank["patient_data"],
                     "interpretability": rank["interpretability"], "cv_auc": r["tuned_cv"],
                     "cv_std": r["tuned_cv_std"], "overfitting_gap": r["train_auc"] - r["tuned_cv"]})
    return pd.DataFrame(rows).set_index("model").sort_values("complexity")


def choose_model(table: pd.DataFrame, n_folds: int) -> tuple[str, float]:
    """One-standard-error rule: (chosen model, lowest score still considered equivalent to the best)."""
    best = table.loc[table["cv_auc"].idxmax()]
    limit = float(best["cv_auc"] - best["cv_std"] / np.sqrt(n_folds))
    equivalent = table[table["cv_auc"] >= limit]
    return str(equivalent["complexity"].idxmin()), limit


# ------------------------------------------------------------------ 2. threshold and risk groups


def risk_cutpoints(scores: np.ndarray) -> list[float]:
    """The two scores that split the training patients into three groups of equal size."""
    return [float(q) for q in np.quantile(scores, [1 / 3, 2 / 3])]


def risk_group(scores: np.ndarray, cutpoints: list[float]) -> np.ndarray:
    """The group (low, medium, high) of each score."""
    return np.array(RISK_GROUPS)[np.digitize(scores, cutpoints)]


def risk_group_table(y: pd.Series, scores: np.ndarray, cutpoints: list[float]) -> pd.DataFrame:
    """Number of patients and observed death rate of each group."""
    groups = pd.Series(risk_group(scores, cutpoints), index=y.index)
    return y.groupby(groups).agg(patients="size", death_rate="mean").reindex(RISK_GROUPS)


# ------------------------------------------------------------------ 3. the test set


def bootstrap_auc(
    y: pd.Series, scores: dict[str, np.ndarray], n: int, seed: int
) -> pd.DataFrame:
    """ROC-AUC of every model on n random samples of the test patients (drawn with replacement).

    The same samples are used for every model, so two models can be compared sample by sample.
    """
    rng, truth, rows = np.random.default_rng(seed), y.to_numpy(), []
    while len(rows) < n:
        index = rng.integers(0, len(truth), len(truth))
        if 0 < truth[index].sum() < len(index):
            rows.append({name: roc_auc_score(truth[index], s[index]) for name, s in scores.items()})
    return pd.DataFrame(rows)


def interval(values: pd.Series) -> tuple[float, float]:
    """95% interval: 95% of the values lie between these two numbers."""
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def evaluate_on_test(
    pipelines: dict[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series, cfg: dict[str, Any]
) -> dict[str, Any]:
    """ROC-AUC (with a 95% interval) and PR-AUC of the FITTED pipelines and of the NPI on the test set."""
    scores = {name: risk_scores(pipeline, X_test) for name, pipeline in pipelines.items()}
    scores[NPI_NAME] = X_test[cfg["features"]["npi_only"][0]].to_numpy()
    samples = bootstrap_auc(y_test, scores, cfg["selection"]["n_bootstrap"], cfg["project"]["seed"])
    rows = {}
    for name, s in scores.items():
        low, high = interval(samples[name])
        rows[name] = {"test_auc": roc_auc_score(y_test, s), "ci_low": low, "ci_high": high,
                      "test_pr_auc": average_precision_score(y_test, s)}
    return {"scores": scores, "samples": samples, "table": pd.DataFrame(rows).T}


def difference(test: dict[str, Any], first: str, second: str) -> dict[str, float]:
    """Difference of test ROC-AUC between two models, with its 95% interval."""
    low, high = interval(test["samples"][first] - test["samples"][second])
    table = test["table"]["test_auc"]
    return {"difference": float(table[first] - table[second]), "ci_low": low, "ci_high": high}


def test_threshold_table(y: pd.Series, scores: np.ndarray, thresholds: dict[str, float]) -> pd.DataFrame:
    """Metrics and errors of the final model on the test set for each named threshold."""
    rows = {}
    for name, threshold in thresholds.items():
        predicted = (scores >= threshold).astype(int)
        m = classification_metrics(y, predicted)
        _, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        rows[name] = {"threshold": threshold, "accuracy": m["accuracy"], "precision": m["precision_1"],
                      "recall": m["recall_1"], "f1": m["f1_1"], "found_deaths": int(tp),
                      "missed_deaths": int(fn), "false_alarms": int(fp)}
    return pd.DataFrame.from_dict(rows, orient="index")


test_threshold_table.__test__ = False      # the name starts with "test_": tell pytest it is not a test


# ------------------------------------------------------------------ files


def final_model_path(cfg: dict[str, Any]) -> Path:
    return PROJECT_ROOT / cfg["selection"]["choice_file"]


def save_choice(choice: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    header = "# Written by `python -m src.models.selection` (Phase 8). Do not edit by hand.\n"
    path.write_text(header + yaml.safe_dump(choice, sort_keys=False), encoding="utf-8", newline="\n")
    return path


# ------------------------------------------------------------------ the whole phase


def decision_rule(y: pd.Series, scores: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """How a score becomes a decision: threshold, limits of the risk groups and their death rates."""
    cutpoints = risk_cutpoints(scores)
    rates = risk_group_table(y, scores, cutpoints)["death_rate"]
    return {
        "threshold": threshold_for_recall(y, scores, cfg["evaluation"]["target_recall"]),
        "risk_cutpoints": cutpoints,
        "risk_death_rates": {str(group): float(rate) for group, rate in rates.items()},
    }


def run_selection(
    X_train: pd.DataFrame, y_train: pd.Series, results: dict[str, Any], cfg: dict[str, Any]
) -> dict[str, Any]:
    """Steps 1 and 2. This function never receives the test set."""
    table = comparison_table(results, cfg)
    name, limit = choose_model(table, cfg["cv"]["n_splits"])
    pipeline = tuned_pipeline(name, X_train, y_train, cfg, results)
    oof = out_of_fold(pipeline, X_train, y_train, cfg)
    new = out_of_fold(pipeline, X_train, y_train, cfg, hidden=cfg["interpretation"]["centre_column"])
    decision = decision_rule(y_train, oof["scores"], cfg)
    return {
        "table": table,
        "limit": limit,
        "groups": risk_group_table(y_train, oof["scores"], decision["risk_cutpoints"]),
        "choice": {
            "model": name,
            "cv_auc": float(table.loc[name, "cv_auc"]),
            **decision,
            # a new patient comes from none of the 5 centres: her score is lower, so the API needs
            # a threshold and risk groups measured with the centre hidden
            "centre_unknown": {
                "cv_auc": new["validation_auc"], **decision_rule(y_train, new["scores"], cfg)},
        },
    }


def fit_all(
    X_train: pd.DataFrame, y_train: pd.Series, results: dict[str, Any], cfg: dict[str, Any]
) -> tuple[dict[str, Pipeline], pd.Series]:
    """Every tuned pipeline fitted on the whole training set, and its training time in seconds."""
    pipelines, seconds = {}, {}
    for name in cfg["selection"]["complexity"]:
        pipeline = tuned_pipeline(name, X_train, y_train, cfg, results)
        start = time.perf_counter()
        pipelines[name] = pipeline.fit(X_train, y_train)
        seconds[name] = time.perf_counter() - start
    return pipelines, pd.Series(seconds, name="train_seconds")


# ------------------------------------------------------------------ figures


def plot_test_auc(test: dict[str, Any], chosen: str) -> Figure:
    """Test ROC-AUC of every model with its 95% interval."""
    table = test["table"].sort_values("test_auc")
    rows = np.arange(len(table))
    colours = ["#1baf7a" if n == chosen else "black" if n == NPI_NAME else "#9a9a9a" for n in table.index]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(table) + 1.8))
    ax.hlines(rows, table["ci_low"], table["ci_high"], colors=colours, linewidth=3)
    ax.scatter(table["test_auc"], rows, s=80, c=colours, zorder=3)
    for row, value in zip(rows, table["test_auc"]):
        ax.annotate(f"{value:.3f}", (value, row), textcoords="offset points", xytext=(0, 9), ha="center")
    ax.set_yticks(rows, [n.replace("_", " ") + (" (final)" if n == chosen else "") for n in table.index])
    ax.set_ylim(-0.6, len(table) - 0.3)
    ax.set(title="ROC-AUC on the test set, with 95% bootstrap intervals", xlabel="ROC-AUC", ylabel="Model")
    fig.tight_layout()
    return fig


def plot_final_model(test: dict[str, Any], y: pd.Series, chosen: str, threshold: float) -> Figure:
    """Test ROC curve against the NPI, and test confusion matrix at the chosen threshold."""
    scores = test["scores"][chosen]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5))
    for name, style in ((chosen, {"color": "#1baf7a"}), (NPI_NAME, {"color": "black", "linestyle": "--"})):
        fpr, tpr, _ = roc_curve(y, test["scores"][name])
        auc = test["table"].loc[name, "test_auc"]
        left.plot(fpr, tpr, label=f"{name.replace('_', ' ')} ({auc:.3f})", **style)
    flagged = scores >= threshold
    left.scatter([flagged[y == 0].mean()], [flagged[y == 1].mean()], s=80, color="#eb6834", zorder=3,
                 label=f"chosen threshold ({threshold:.2f})")
    left.plot([0, 1], [0, 1], color="grey", linestyle=":")
    left.set(title="ROC curve on the test set", xlabel="False positive rate",
             ylabel="True positive rate (recall)")
    left.legend(loc="lower right")
    counts = confusion_matrix(y, flagged, labels=[0, 1])
    shares = counts / counts.sum(axis=1, keepdims=True)
    right.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for (row, col), count in np.ndenumerate(counts):
        right.text(col, row, f"{count}\n{shares[row, col]:.0%}", ha="center", va="center", fontsize=13,
                   color="white" if shares[row, col] > 0.6 else "black")
    right.set_xticks([0, 1], ["low risk", "at risk"])
    right.set_yticks([0, 1], ["survived", "died"], rotation=90, va="center")
    right.set(title=f"Confusion matrix on the test set (threshold {threshold:.2f})",
              xlabel="Predicted", ylabel="Real")
    right.grid(False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ command line


def main() -> None:
    cfg = load_config()
    s, results = cfg["selection"], load_results(best_params_path(cfg))
    X, y = load_processed(cfg=cfg)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    pd.set_option("display.width", 200, "display.max_columns", 20)

    selected = run_selection(X_train, y_train, results, cfg)
    choice, name = selected["choice"], selected["choice"]["model"]
    path = save_choice(choice, final_model_path(cfg))
    print("STEP 1 - Choice with cross-validation only\n")
    print(selected["table"].round(3).to_string())
    print(f"\nEquivalent to the best (one standard error): ROC-AUC >= {selected['limit']:.3f}")
    print(f"Final model, the simplest of them: {name}")
    print(f"Threshold for {cfg['evaluation']['target_recall']:.0%} recall: {choice['threshold']:.3f}"
          f" | saved in {path}")
    print("\nRisk groups (training set, out-of-fold):\n" + selected["groups"].round(3).to_string())

    print("\nSTEP 2 - Test set, opened after the choice\n")
    pipelines, seconds = fit_all(X_train, y_train, results, cfg)
    test = evaluate_on_test(pipelines, X_test, y_test, cfg)
    print(selected["table"][["cv_auc", "cv_std"]].join(test["table"], how="outer").join(seconds)
          .sort_values("cv_auc", ascending=False).round(3).to_string())
    differences = {f"{a} - {b}": difference(test, a, b) for a, b in ((name, NPI_NAME), *s["comparisons"])}
    print("\nDifferences of ROC-AUC (95% interval):\n" + pd.DataFrame(differences).T.round(3).to_string())
    thresholds = test_threshold_table(y_test, test["scores"][name],
                                      {"default": 0.5, "chosen": choice["threshold"]})
    print("\nFinal model on the test set:\n" + thresholds.round(3).to_string())
    groups = risk_group_table(y_test, test["scores"][name], choice["risk_cutpoints"])
    print("\nRisk groups (test set):\n" + groups.round(3).to_string())

    model_path = get_path("models_dir", cfg) / s["model_file"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipelines[name], model_path)
    figures = {"8_1_test_auc": plot_test_auc(test, name),
               "8_2_final_model": plot_final_model(test, y_test, name, choice["threshold"])}
    figures_dir = get_path("figures_dir", cfg)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for figure_name, figure in figures.items():
        figure.savefig(figures_dir / f"{figure_name}.png", dpi=150)

    save_metrics("test", {
        "final_model": name,
        "roc_auc": test["table"]["test_auc"].to_dict(),
        "differences": differences,
        "at_threshold": {m: thresholds.loc["chosen", m] for m in ("threshold", "recall", "precision")},
    }, cfg)

    init_mlflow(cfg)
    metrics = {f"test_auc_{n}".replace(" ", "_"): float(v) for n, v in test["table"]["test_auc"].items()}
    run_id = log_run(
        run_name=f"final-{name}",
        params={"model": name, "threshold": choice["threshold"], "seed": cfg["project"]["seed"],
                **results[name]["params"]},
        metrics={**metrics, "cv_roc_auc_mean": choice["cv_auc"],
                 "test_recall": thresholds.loc["chosen", "recall"],
                 "test_precision": thresholds.loc["chosen", "precision"]},
        tags={"phase": "8", "run_type": "final_model"},
        figures=figures,
    )
    with mlflow.start_run(run_id=run_id):
        mlflow.sklearn.log_model(pipelines[name], name="model", registered_model_name=s["registered_name"],
                                 serialization_format="cloudpickle")
    plt.close("all")
    print(f"\nModel saved in {model_path} and registered in MLflow as {s['registered_name']!r}")


if __name__ == "__main__":
    main()
