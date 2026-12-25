"""Phase 6 - Evaluation of the baseline models beyond a single number.

Everything here uses OUT-OF-FOLD predictions of the training set: each patient is scored by a
model that was trained on the 4 other folds, so by a model that never saw this patient.
The test set (381 patients) is NOT used. It is kept for the final model (Phase 8), because a
threshold or a model chosen while looking at the test set would make its score too optimistic.

1. For each model: confusion matrix, precision / recall / F1, ROC and precision-recall curves.
2. Overfitting: ROC-AUC on the training folds against ROC-AUC on the validation folds.
3. For the best model: effect of the decision threshold, and which patients are misclassified.

Command line:
    python -m src.models.evaluate    # prints the tables, saves the figures, logs an MLflow run
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import get_path, load_config
from src.data.make_dataset import drop_rows, load_processed, load_raw, split_data
from src.models.tracking import init_mlflow, log_run, save_metrics
from src.models.train import FEATURE_SET_CODES, MODEL_CLASSES, make_cv, make_pipeline

CLASS_COLOURS = ("#2a78d6", "#eb6834")       # class 0, class 1 (same colours as the notebooks)
ERROR_GROUPS = ("true negative", "false positive", "false negative", "true positive")

# ------------------------------------------------------------------ predictions


def risk_scores(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """One number per patient, higher = more at risk.

    The probability of class 1 when the model gives one, otherwise (SVM) the signed distance
    to the decision boundary.
    """
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def default_threshold(pipeline: Pipeline) -> float:
    """The cut-off used by `predict`: 0.5 for a probability, 0 for the SVM distance.

    `predict` answers 0 when the probability is exactly 0.5 (frequent with the 100 trees of a
    random forest), so the threshold is the next number above it: `score >= threshold` then
    gives exactly the same labels as `predict`.
    """
    return float(np.nextafter(0.5 if hasattr(pipeline, "predict_proba") else 0.0, 1.0))


def out_of_fold(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any] | None = None,
    hidden: str | None = None,
) -> dict[str, Any]:
    """Score every training patient with a model that did not see it, and compare train and validation.

    `hidden` is a categorical column that is unknown for the scored patients (the model still learns it).
    """
    scores = np.empty(len(X))
    train_auc, validation_auc = [], []
    for train, validation in make_cv(cfg).split(X, y):
        model = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        patients = X.iloc[validation]
        if hidden:
            patients = patients.assign(**{hidden: "unknown"})
        scores[validation] = risk_scores(model, patients)
        validation_auc.append(roc_auc_score(y.iloc[validation], scores[validation]))
        train_auc.append(roc_auc_score(y.iloc[train], risk_scores(model, X.iloc[train])))
    return {
        "scores": scores,
        "threshold": default_threshold(model),
        "train_auc": float(np.mean(train_auc)),
        "validation_auc": float(np.mean(validation_auc)),
    }


# ------------------------------------------------------------------ metrics


def classification_metrics(y: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Accuracy, then precision / recall / F1 per class (0, 1) and averaged (macro, weighted)."""
    metrics = {"accuracy": float(accuracy_score(y, predicted))}
    per_class = precision_recall_fscore_support(y, predicted, labels=[0, 1], zero_division=0)
    for i, name in enumerate(("precision", "recall", "f1")):
        metrics[f"{name}_0"], metrics[f"{name}_1"] = map(float, per_class[i])
        for average in ("macro", "weighted"):
            value = precision_recall_fscore_support(y, predicted, average=average, zero_division=0)[i]
            metrics[f"{name}_{average}"] = float(value)
    return metrics


def threshold_table(y: pd.Series, scores: np.ndarray, thresholds: list[float]) -> pd.DataFrame:
    """Precision, recall, F1 and number of errors of class 1 at each threshold."""
    rows = []
    for threshold in thresholds:
        predicted = (scores >= threshold).astype(int)
        m = classification_metrics(y, predicted)
        _, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        rows.append({"threshold": threshold, "precision": m["precision_1"], "recall": m["recall_1"],
                     "f1": m["f1_1"], "flagged": int(tp + fp), "missed_deaths": int(fn),
                     "false_alarms": int(fp)})
    return pd.DataFrame(rows)


def threshold_for_recall(y: pd.Series, scores: np.ndarray, target: float) -> float:
    """The highest threshold that still finds at least `target` of the deaths."""
    _, recall, thresholds = precision_recall_curve(y, scores)
    return float(thresholds[recall[:-1] >= target].max())


# ------------------------------------------------------------------ errors


def error_groups(y: pd.Series, scores: np.ndarray, threshold: float) -> pd.Series:
    """The group of each patient: true/false negative/positive."""
    code = 2 * y.to_numpy() + (scores >= threshold).astype(int)
    return pd.Series([ERROR_GROUPS[c] for c in code], index=y.index, name="group")


def error_profile(X: pd.DataFrame, groups: pd.Series, columns: list[str]) -> pd.DataFrame:
    """Number of patients and mean of each column, for the four groups."""
    table = X[columns].groupby(groups).mean()
    table.insert(0, "patients", groups.value_counts())
    return table.reindex(ERROR_GROUPS)


def results_by_subgroup(X: pd.DataFrame, y: pd.Series, groups: pd.Series, column: str) -> pd.DataFrame:
    """For each value of `column`: death rate, recall, and share of survivors flagged by mistake."""
    data = pd.DataFrame({"y": y, "flagged": groups.str.endswith("positive"), column: X[column]})
    rows = {}
    for value, part in data.groupby(column):
        deaths, others = part[part["y"] == 1], part[part["y"] == 0]
        rows[value] = {"patients": len(part), "death_rate": part["y"].mean(),
                       "recall": deaths["flagged"].mean(), "false_alarm_rate": others["flagged"].mean()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(column)


def follow_up_table(groups: pd.Series, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Real outcome and median follow-up (months) of each group, read from the RAW file.

    These two columns are leakage and are never given to a model. They are only used here,
    after the predictions, to understand the errors.
    """
    cfg = cfg or load_config()
    raw = drop_rows(load_raw(cfg=cfg), cfg).loc[groups.index]        # same row numbers as the processed table
    outcome = raw[cfg["data"]["target"]["source_column"]]
    table = pd.crosstab(groups, outcome)
    table["median_months"] = raw[cfg["evaluation"]["follow_up_column"]].groupby(groups).median()
    return table.reindex(ERROR_GROUPS)


# ------------------------------------------------------------------ the whole evaluation


def run_evaluation(
    X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any] | None = None, models: list[str] | None = None
) -> dict[str, Any]:
    """Evaluate every model on the feature sets B and C, then study the best one in detail.

    X and y must be the TRAINING set.
    """
    cfg = cfg or load_config()
    e = cfg["evaluation"]
    predictions, rows = {}, []
    for code, feature_set in FEATURE_SET_CODES.items():
        for name in models or list(MODEL_CLASSES):
            result = out_of_fold(make_pipeline(name, feature_set, X, y, cfg), X, y, cfg)
            predictions[(code, name)] = result
            predicted = (result["scores"] >= result["threshold"]).astype(int)
            rows.append({"set": code, "model": name, "train_auc": result["train_auc"],
                         "validation_auc": result["validation_auc"],
                         "gap": result["train_auc"] - result["validation_auc"],
                         "pr_auc": average_precision_score(y, result["scores"]),
                         **classification_metrics(y, predicted)})
    summary = pd.DataFrame(rows).sort_values("validation_auc", ascending=False).reset_index(drop=True)

    best = (summary.loc[0, "set"], summary.loc[0, "model"])
    scores, threshold = predictions[best]["scores"], predictions[best]["threshold"]
    recall_threshold = threshold_for_recall(y, scores, e["target_recall"])
    groups = error_groups(y, scores, threshold)
    return {
        "y": y,
        "npi": X[cfg["features"]["npi_only"][0]].to_numpy(),
        "predictions": predictions,
        "summary": summary,
        "always_0": classification_metrics(y, np.zeros(len(y), dtype=int)),
        "best": best,
        "scores": scores,
        "threshold": threshold,
        "recall_threshold": recall_threshold,
        "thresholds": threshold_table(y, scores, sorted([*e["thresholds"], recall_threshold])),
        "groups": groups,
        "error_profile": error_profile(X, groups, e["profile_columns"]),
        "subgroups": results_by_subgroup(X, y, groups, e["subgroup_column"]),
    }


# ------------------------------------------------------------------ figures


def plot_confusion_matrices(results: dict[str, Any]) -> Figure:
    """One confusion matrix per model (columns) and feature set (rows)."""
    predictions, y = results["predictions"], results["y"]
    codes = list(dict.fromkeys(code for code, _ in predictions))
    names = list(dict.fromkeys(name for _, name in predictions))
    size = (2.8 * len(names), 3.2 * len(codes))
    fig, axes = plt.subplots(len(codes), len(names), figsize=size, squeeze=False)
    for (code, name), result in predictions.items():
        ax = axes[codes.index(code), names.index(name)]
        counts = confusion_matrix(y, result["scores"] >= result["threshold"], labels=[0, 1])
        shares = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for (row, col), count in np.ndenumerate(counts):
            ax.text(col, row, f"{count}\n{shares[row, col]:.0%}", ha="center", va="center",
                    color="white" if shares[row, col] > 0.6 else "black")
        ax.set_xticks([0, 1], ["survived", "died"])
        ax.set_yticks([0, 1], ["survived", "died"], rotation=90, va="center")
        ax.set(title=f"{code} - {name.replace('_', ' ')}", xlabel="Predicted", ylabel="Real")
        ax.grid(False)
    fig.suptitle("Confusion matrices, out-of-fold predictions (% of each real class)")
    fig.tight_layout()
    return fig


def plot_curves(results: dict[str, Any]) -> Figure:
    """ROC curves (top) and precision-recall curves (bottom), for the feature sets B (left) and C (right)."""
    y, npi = results["y"], results["npi"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for column, code in enumerate(FEATURE_SET_CODES):
        roc, pr = axes[0, column], axes[1, column]
        for (c, name), result in results["predictions"].items():
            if c != code:
                continue
            label = name.replace("_", " ")
            fpr, tpr, _ = roc_curve(y, result["scores"])
            precision, recall, _ = precision_recall_curve(y, result["scores"])
            roc.plot(fpr, tpr, label=f"{label} ({roc_auc_score(y, result['scores']):.3f})")
            pr.plot(recall, precision, label=f"{label} ({average_precision_score(y, result['scores']):.3f})")
        fpr, tpr, _ = roc_curve(y, npi)
        precision, recall, _ = precision_recall_curve(y, npi)
        roc.plot(fpr, tpr, "k--", label=f"NPI alone ({roc_auc_score(y, npi):.3f})")
        roc.plot([0, 1], [0, 1], color="grey", linestyle=":", label="random (0.500)")
        pr.plot(recall, precision, "k--", label=f"NPI alone ({average_precision_score(y, npi):.3f})")
        pr.axhline(y.mean(), color="grey", linestyle=":", label=f"random ({y.mean():.3f})")
        roc.set(title=f"ROC curves, feature set {code}", xlabel="False positive rate",
                ylabel="True positive rate (recall)")
        pr.set(title=f"Precision-recall curves, feature set {code}", xlabel="Recall", ylabel="Precision",
               ylim=(0, 1.02))
        roc.legend(title="Model (ROC-AUC)", fontsize=8, loc="lower right")
        pr.legend(title="Model (PR-AUC)", fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def plot_overfitting(summary: pd.DataFrame) -> Figure:
    """ROC-AUC on the training folds and on the validation folds, joined by a line."""
    data = summary.sort_values("validation_auc").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(data) + 1.5))
    ax.hlines(data.index, data["validation_auc"], data["train_auc"], color="grey", linewidth=2)
    ax.scatter(data["validation_auc"], data.index, s=60, color="#1baf7a", zorder=3, label="validation folds")
    ax.scatter(data["train_auc"], data.index, s=60, color="#6250d6", zorder=3, label="training folds")
    ax.set_yticks(data.index, data["set"] + " - " + data["model"].str.replace("_", " "))
    ax.set(title="Overfitting: the longer the line, the more the model overfits", xlabel="Mean ROC-AUC",
           ylabel="Feature set - model", xlim=(0.5, 1.02))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.6 / len(data)), ncol=2)
    fig.tight_layout()
    return fig


def plot_threshold(results: dict[str, Any], target_recall: float) -> Figure:
    """Precision, recall and F1 of the best model for every threshold."""
    precision, recall, thresholds = precision_recall_curve(results["y"], results["scores"])
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(thresholds, recall, color=CLASS_COLOURS[1], label="recall (deaths found)")
    ax.plot(thresholds, precision, color=CLASS_COLOURS[0], label="precision (correct alarms)")
    ax.plot(thresholds, f1, color="grey", label="F1")
    ax.axvline(results["threshold"], color="black", linestyle="--",
               label=f"default threshold ({results['threshold']:.2f})")
    ax.axvline(results["recall_threshold"], color="black", linestyle=":",
               label=f"recall {target_recall:.0%} (threshold {results['recall_threshold']:.2f})")
    code, name = results["best"]
    ax.set(title=f"Effect of the decision threshold ({code} - {name.replace('_', ' ')})",
           xlabel="Decision threshold", ylabel="Score", ylim=(0, 1.02))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    return fig


def plot_score_distribution(results: dict[str, Any]) -> Figure:
    """Histogram of the predicted risk for the two real classes."""
    y, scores = results["y"].to_numpy(), results["scores"]
    bins = np.linspace(scores.min(), scores.max(), 31)
    fig, ax = plt.subplots(figsize=(10, 5))
    for value, label in enumerate(("survived or died of another cause", "died of breast cancer")):
        ax.hist(scores[y == value], bins=bins, density=True, alpha=0.55,
                color=CLASS_COLOURS[value], label=label)
    ax.axvline(results["threshold"], color="black", linestyle="--", label="default threshold")
    code, name = results["best"]
    ax.set(title=f"Predicted risk by real outcome ({code} - {name.replace('_', ' ')})",
           xlabel="Predicted risk score", ylabel="Density")
    ax.legend()
    fig.tight_layout()
    return fig


def make_figures(results: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Figure]:
    """All the Phase 6 figures, by file name."""
    cfg = cfg or load_config()
    return {
        "6_1_confusion_matrices": plot_confusion_matrices(results),
        "6_2_roc_pr_curves": plot_curves(results),
        "6_3_overfitting": plot_overfitting(results["summary"]),
        "6_4_threshold": plot_threshold(results, cfg["evaluation"]["target_recall"]),
        "6_5_score_distribution": plot_score_distribution(results),
    }


# ------------------------------------------------------------------ command line


def main() -> None:
    cfg = load_config()
    X, y = load_processed(cfg=cfg)
    X_train, _, y_train, _ = split_data(X, y, cfg)                  # the test set is not used here
    results = run_evaluation(X_train, y_train, cfg)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    shown = ["set", "model", "train_auc", "validation_auc", "gap", "pr_auc", "accuracy",
             "precision_1", "recall_1", "f1_1", "recall_0", "f1_macro", "f1_weighted"]
    print(f"Out-of-fold evaluation, training set: {len(X_train)} patients, {int(y_train.sum())} deaths\n")
    print(results["summary"][shown].round(3).to_string(index=False))
    print(f"\nAlways predicting 'survived': accuracy {results['always_0']['accuracy']:.3f}, recall 0")
    print(f"\nBest model: {results['best'][0]} - {results['best'][1]}")
    print("\nThresholds:\n" + results["thresholds"].round(3).to_string(index=False))
    print("\nError profile (means):\n" + results["error_profile"].round(2).to_string())
    print("\nReal outcome of each group:\n" + follow_up_table(results["groups"], cfg).round(1).to_string())
    print("\nResults by subgroup:\n" + results["subgroups"].round(3).to_string())

    figures = make_figures(results, cfg)
    figures_dir = get_path("figures_dir", cfg)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(figures_dir / f"{name}.png", dpi=150)

    save_metrics("evaluation", {
        f"{row['set']} / {row['model']}": {m: row[m] for m in ("validation_auc", "gap", "pr_auc", "recall_1")}
        for _, row in results["summary"].iterrows()}, cfg)

    init_mlflow(cfg)
    metrics = {f"{row['set']}_{row['model']}_{m}": float(row[m]) for _, row in results["summary"].iterrows()
               for m in ("validation_auc", "gap", "pr_auc", "precision_1", "recall_1", "f1_1")}
    run_id = log_run(
        run_name="phase6-evaluation",
        params={"best_set": results["best"][0], "best_model": results["best"][1],
                "seed": cfg["project"]["seed"], "target_recall": cfg["evaluation"]["target_recall"]},
        metrics={**metrics, "recall_threshold": results["recall_threshold"]},
        tags={"phase": "6", "run_type": "evaluation"},
        figures=figures,
    )
    plt.close("all")
    print(f"\nFigures saved in {figures_dir}; MLflow run {run_id}")


if __name__ == "__main__":
    main()
