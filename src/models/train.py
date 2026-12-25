"""Train the baseline models and log every run in MLflow (Phase 5).

For each feature set (B clinical, C clinical + genes + mutations) and each model:

    make_pipeline (preprocessor + classifier) -> 5-fold cross-validation -> one MLflow run

Feature set A is the NPI score alone. It needs no model: the score itself ranks the patients.
Only the TRAINING set (80%) is used here. The test set is kept for the final evaluation.
At the end, the best pipeline is fitted on the whole training set and saved in models/.

Command line:
    python -m src.models.train                                        # everything
    python -m src.models.train --sets B --models logistic_regression  # a quick run
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import get_path, load_config
from src.data.make_dataset import load_processed, split_data
from src.features.build_features import select_frequent_mutations
from src.features.preprocessor import (
    FEATURE_SET_A,
    FEATURE_SET_B,
    FEATURE_SET_C,
    make_feature_sets,
    make_preprocessor,
)
from src.models.tracking import init_mlflow, log_run, save_metrics
from src.models.unsupervised import gene_columns

MODEL_CLASSES = {
    "logistic_regression": LogisticRegression,
    "knn": KNeighborsClassifier,
    "svm": SVC,
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,
    "lightgbm": LGBMClassifier,
}
FEATURE_SET_CODES = {"B": FEATURE_SET_B, "C": FEATURE_SET_C}
NPI_MODEL = "npi_score"


def make_model(name: str, y_train: pd.Series, cfg: dict[str, Any] | None = None) -> ClassifierMixin:
    """The classifier `name` with the settings of `models.<name>` in the config.

    KNN has no random part, so it gets no seed. XGBoost has no class_weight option: the
    imbalance is given as scale_pos_weight = (number of 0) / (number of 1) in the training set.
    """
    cfg = cfg or load_config()
    if name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model {name!r}. Choose from: {', '.join(MODEL_CLASSES)}")
    settings = dict(cfg["models"][name])
    if name != "knn":
        settings["random_state"] = cfg["project"]["seed"]
    if name == "xgboost":
        settings["scale_pos_weight"] = float((y_train == 0).sum() / (y_train == 1).sum())
    return MODEL_CLASSES[name](**settings)


def make_pipeline(
    model_name: str,
    feature_set: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: dict[str, Any] | None = None,
) -> Pipeline:
    """The (not yet fitted) pipeline: preprocessor for the columns of the feature set, then the classifier."""
    cfg = cfg or load_config()
    expr_cols = gene_columns(X_train, cfg)
    mut_keep = select_frequent_mutations(X_train, cfg=cfg, mut_cols=_mutation_columns(X_train, cfg))
    keep = make_feature_sets(cfg, expr_cols, mut_keep)[feature_set]
    return Pipeline([
        ("preprocessor", make_preprocessor(cfg, expr_cols, mut_keep, keep=keep)),
        ("classifier", make_model(model_name, y_train, cfg)),
    ])


def make_cv(cfg: dict[str, Any] | None = None) -> StratifiedKFold:
    """The 5 folds of the project. Same seed, so every model is scored on the same folds."""
    cfg = cfg or load_config()
    return StratifiedKFold(
        n_splits=cfg["cv"]["n_splits"], shuffle=cfg["cv"]["shuffle"], random_state=cfg["project"]["seed"]
    )


def evaluate_cv(
    pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, cfg: dict[str, Any] | None = None
) -> dict[str, float]:
    """Cross-validate a pipeline: mean and std of each metric, plus the ROC-AUC on the training folds.

    The preprocessor is inside the pipeline, so it is fitted again on the training part of each fold.
    A training ROC-AUC far above the validation one is the sign of overfitting.
    """
    cfg = cfg or load_config()
    primary = cfg["scoring"]["primary"]
    names = [primary, *cfg["scoring"]["others"]]
    result = cross_validate(
        pipeline, X_train, y_train, cv=make_cv(cfg), scoring=names,
        return_train_score=True, error_score="raise",
    )
    metrics = {}
    for name in names:
        metrics[f"cv_{name}_mean"] = float(result[f"test_{name}"].mean())
        metrics[f"cv_{name}_std"] = float(result[f"test_{name}"].std())
    metrics[f"train_{primary}_mean"] = float(result[f"train_{primary}"].mean())
    metrics["fit_time_s"] = float(result["fit_time"].mean())
    return metrics


def evaluate_npi(
    X_train: pd.DataFrame, y_train: pd.Series, cfg: dict[str, Any] | None = None
) -> dict[str, float]:
    """Score the NPI alone on the same 5 validation folds. Nothing is fitted.

    Recall and F1 are not given: they need a threshold, and the NPI is only used to rank patients.
    """
    cfg = cfg or load_config()
    npi = X_train[cfg["features"]["npi_only"][0]]
    folds = [index for _, index in make_cv(cfg).split(X_train, y_train)]
    metrics = {}
    for name, score in {"roc_auc": roc_auc_score, "average_precision": average_precision_score}.items():
        values = np.array([score(y_train.iloc[i], npi.iloc[i]) for i in folds])
        metrics[f"cv_{name}_mean"] = float(values.mean())
        metrics[f"cv_{name}_std"] = float(values.std())
    return metrics


def train_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: dict[str, Any] | None = None,
    models: list[str] | None = None,
    feature_sets: list[str] | None = None,
) -> pd.DataFrame:
    """Evaluate the NPI and every model on every feature set, and log one MLflow run for each.

    Returns one row per run, best primary metric first.
    """
    cfg = cfg or load_config()
    rows = []

    def record(feature_set: str, model: str, params: dict[str, Any], metrics: dict[str, float]) -> None:
        run_id = log_run(
            run_name=f"{feature_set[0]}-{model}",
            params={"model": model, "feature_set": feature_set, "seed": cfg["project"]["seed"],
                    "cv_folds": cfg["cv"]["n_splits"], **params},
            metrics=metrics,
            tags={"phase": "5", "run_type": "baseline"},
        )
        rows.append({"feature_set": feature_set, "model": model, **metrics, "run_id": run_id})
        print(f"{feature_set:<32} {model:<20} ROC-AUC {metrics['cv_roc_auc_mean']:.3f} "
              f"+/- {metrics['cv_roc_auc_std']:.3f}")

    record(FEATURE_SET_A, NPI_MODEL, {}, evaluate_npi(X_train, y_train, cfg))
    for feature_set in feature_sets or list(FEATURE_SET_CODES.values()):
        for name in models or list(MODEL_CLASSES):
            pipeline = make_pipeline(name, feature_set, X_train, y_train, cfg)
            settings = pipeline["classifier"].get_params()
            settings = {f"model__{k}": v for k, v in settings.items() if v is not None}
            record(feature_set, name, settings, evaluate_cv(pipeline, X_train, y_train, cfg))

    primary = f"cv_{cfg['scoring']['primary']}_mean"
    return pd.DataFrame(rows).sort_values(primary, ascending=False, kind="stable").reset_index(drop=True)


def fit_best(
    results: pd.DataFrame, X_train: pd.DataFrame, y_train: pd.Series, cfg: dict[str, Any] | None = None
) -> tuple[str, Pipeline]:
    """Fit the best trained model of the results table (the NPI is not one) on the whole training set."""
    best = results[results["model"] != NPI_MODEL].iloc[0]
    pipeline = make_pipeline(best["model"], best["feature_set"], X_train, y_train, cfg)
    return f"{best['feature_set']} / {best['model']}", pipeline.fit(X_train, y_train)


def save_pipeline(pipeline: Pipeline, path: str | Path) -> Path:
    """Save a fitted pipeline (preprocessor + classifier in one file) with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def _mutation_columns(df: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    return [c for c in df.columns if c.endswith(cfg["data"]["mutation_suffix"])]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the baseline models and log them in MLflow.")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_CLASSES), help="default: all")
    parser.add_argument("--sets", nargs="+", choices=list(FEATURE_SET_CODES), help="default: B C")
    args = parser.parse_args(argv)

    cfg = load_config()
    X, y = load_processed(cfg=cfg)
    X_train, _, y_train, _ = split_data(X, y, cfg)                  # the test set is not used here
    print(f"Training set: {len(X_train)} patients, {int(y_train.sum())} deaths from breast cancer\n")

    init_mlflow(cfg)
    sets = [FEATURE_SET_CODES[code] for code in args.sets] if args.sets else None
    results = train_baselines(X_train, y_train, cfg, args.models, sets)

    shown = ["feature_set", "model", "cv_roc_auc_mean", "cv_roc_auc_std", "train_roc_auc_mean",
             "cv_average_precision_mean", "cv_recall_mean", "cv_f1_mean", "fit_time_s"]
    print("\n" + results[shown].round(3).to_string(index=False))

    name, pipeline = fit_best(results, X_train, y_train, cfg)
    path = save_pipeline(pipeline, get_path("models_dir", cfg) / cfg["training"]["baseline_file"])
    save_metrics("baseline", {
        f"{row['feature_set']} / {row['model']}": {m: row[m] for m in ("cv_roc_auc_mean", "cv_roc_auc_std")}
        for _, row in results.iterrows()}, cfg)
    print(f"\nBest model: {name}\nFitted on the whole training set and saved in {path}")


if __name__ == "__main__":
    main()
