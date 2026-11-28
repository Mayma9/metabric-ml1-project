"""The preprocessing pipeline (Phase 4, steps 4.8 to 4.12 of notebook 02).

The pipeline LEARNS from the training set (medians, means, categories). It must be fitted
on the training rows only, then applied to any other rows:

    pre = make_preprocessor(cfg, expr_cols=expr_cols, mut_keep=mut_keep)
    X_train_t = pre.fit_transform(X_train)     # learns, then transforms
    X_test_t = pre.transform(X_test)           # only transforms, never learns

    save_preprocessor(pre, "models/preprocessor.joblib")         # after training
    pre = load_preprocessor("models/preprocessor.joblib")        # at prediction time: no refit

Five blocks, one per type of column (the column lists come from configs/config.yaml):

    block   columns                          imputation                    then
    num     numerical + gene expression      median                        StandardScaler
    stage   tumor_stage                      median + "was missing" flag   StandardScaler
    ord     cellularity (Low<Moderate<High)  most frequent                 OrdinalEncoder
    nom     nominal categories               most frequent                 OneHotEncoder
    bin     0/1 flags                        none (no missing values)      passthrough

Input: a table produced by `build_features` (the engineered columns must exist).
Output: a DataFrame with named columns such as `num__tumor_size` or `nom__er_status_Positive`.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.config import load_config

FEATURE_SET_A = "A. NPI only"
FEATURE_SET_B = "B. Clinical"
FEATURE_SET_C = "C. Clinical + genes + mutations"


def column_groups(
    cfg: dict[str, Any] | None = None, expr_cols: Iterable[str] = (), mut_keep: Iterable[str] = ()
) -> dict[str, list[str]]:
    """The columns of each block. The gene-expression and kept-mutation columns are added here."""
    cfg = cfg or load_config()
    feats = cfg["features"]
    groups = {
        "num": list(feats["numerical"]) + list(expr_cols),
        "stage": list(feats["stage"]),
        "ord": list(feats["ordinal"]),
        "nom": list(feats["nominal"]),
        "bin": list(feats["binary"]) + list(mut_keep),
    }
    names = [c for cols in groups.values() for c in cols]
    duplicates = sorted({c for c in names if names.count(c) > 1})
    if duplicates:
        raise ValueError(
            f"Column(s) in more than one group: {', '.join(duplicates)}. "
            "expr_cols must come from the RAW column names (split_columns before build_features)."
        )
    return groups


def make_preprocessor(
    cfg: dict[str, Any] | None = None,
    expr_cols: Iterable[str] = (),
    mut_keep: Iterable[str] = (),
    keep: Iterable[str] | None = None,
) -> ColumnTransformer:
    """Build the (not yet fitted) preprocessor.

    expr_cols: the gene-expression columns (leave empty for a clinical-only model)
    mut_keep:  the frequent mutation columns, from `select_frequent_mutations` (training rows only)
    keep:      use only these input columns (a feature set); None means all of them
    """
    cfg = cfg or load_config()
    groups = column_groups(cfg, expr_cols, mut_keep)
    wanted = None if keep is None else set(keep)

    def pick(cols: list[str]) -> list[str]:
        return cols if wanted is None else [c for c in cols if c in wanted]

    ord_cols = pick(groups["ord"])
    ord_orders = [cfg["features"]["ordinal"][c] for c in ord_cols]   # explicit order: Low < Moderate < High

    blocks = [
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), pick(groups["num"])),
        ("stage", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scaler", StandardScaler())]), pick(groups["stage"])),
        ("ord", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OrdinalEncoder(categories=ord_orders))]), ord_cols),
        ("nom", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         pick(groups["nom"])),
        ("bin", "passthrough", pick(groups["bin"])),
    ]
    preprocessor = ColumnTransformer([b for b in blocks if len(b[2]) > 0], remainder="drop")
    return preprocessor.set_output(transform="pandas")


def make_feature_sets(
    cfg: dict[str, Any] | None = None, expr_cols: Iterable[str] = (), mut_keep: Iterable[str] = ()
) -> dict[str, list[str]]:
    """The three feature sets compared in Phase 5, as lists of input column names.

    A. NPI only: the single clinical score, used as the baseline
    B. Clinical: every clinical column, the NPI included (no genes, no mutations)
    C. Clinical + genes + mutations: B + expression + proliferation score + frequent mutations
    """
    cfg = cfg or load_config()
    groups = column_groups(cfg, expr_cols, mut_keep)
    score = cfg["features"]["proliferation_score_name"]
    omics = list(expr_cols) + [score] + list(mut_keep)
    omics_names = set(omics)
    clinical = [c for cols in groups.values() for c in cols if c not in omics_names]
    return {
        FEATURE_SET_A: list(cfg["features"]["npi_only"]),
        FEATURE_SET_B: clinical,
        FEATURE_SET_C: clinical + omics,
    }


def save_preprocessor(preprocessor: ColumnTransformer, path: str | Path) -> Path:
    """Save a FITTED preprocessor with joblib, so that prediction reuses it without refitting.

    Saving a pipeline that was never fitted is refused (sklearn's NotFittedError): it would
    have learned nothing, and the API would fail later with a less clear message.
    """
    check_is_fitted(preprocessor)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
    return path


def load_preprocessor(path: str | Path) -> ColumnTransformer:
    """Load a preprocessor saved by `save_preprocessor`, ready for `.transform()` (no `.fit()`)."""
    preprocessor = joblib.load(Path(path))
    check_is_fitted(preprocessor)
    return preprocessor
