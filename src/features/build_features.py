"""Row-wise feature engineering (Phase 4, steps 4.4 to 4.6 of notebook 02).

Every function here works on one patient at a time: the value it computes for a row
never depends on the other rows. That is why they can run BEFORE the train/test split
without any data leakage, and why an API can call them on a single patient.

What is learned from the training set (median, mean, categories, frequent genes) is not
here: see `select_frequent_mutations` (below) and `src/features/preprocessor.py`.

Usage:
    from src.features.build_features import build_features
    X = build_features(raw_patients)          # a new DataFrame, the input is not changed

Every function returns a copy and never modifies its input.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import load_config

# Values that mean "not mutated" in the raw file ("0") or after a numeric read ("0.0").
_NOT_MUTATED = ("0", "0.0")


def split_columns(
    columns: list[str], cfg: dict[str, Any] | None = None
) -> tuple[list[str], list[str], list[str]]:
    """Split the RAW column names into (clinical, expression, mutation).

    Call it on the columns of the table as read from the file, before dropping or adding
    any column: the clinical columns are found by their position.

    - clinical: the first `data.n_clinical_columns` columns of the file
    - mutation: the columns whose name ends with `data.mutation_suffix` (`_mut`)
    - expression: everything else
    """
    cfg = cfg or load_config()
    columns = list(columns)
    clinical = columns[: cfg["data"]["n_clinical_columns"]]
    mutation = [c for c in columns if c.endswith(cfg["data"]["mutation_suffix"])]
    expression = [c for c in columns if c not in clinical and c not in mutation]
    return clinical, expression, mutation


def binarize_mutations(df: pd.DataFrame, mut_cols: list[str]) -> pd.DataFrame:
    """Turn the mutation columns into 0/1 flags (1 = the gene is mutated in this patient).

    In the raw file a cell holds "0" when the gene is not mutated, and the mutation
    itself otherwise (for example "E545K"). A missing cell counts as "not mutated".
    Applying the function twice gives the same result as applying it once.
    """
    out = df.copy()
    if not mut_cols:
        return out
    values = out[mut_cols]
    mutated = values.notna() & ~values.astype(str).isin(_NOT_MUTATED)
    flags = mutated.astype(int)
    # concat instead of 173 column assignments: no "fragmented DataFrame" warning
    return pd.concat([out.drop(columns=mut_cols), flags], axis=1)[list(df.columns)]


def add_triple_negative(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Add the 0/1 column `triple_negative`: 1 when ER, PR and HER2 are all negative.

    A missing receptor status is not "Negative", so that patient gets 0.
    """
    cfg = cfg or load_config()
    rule = cfg["features"]["triple_negative"]
    _require_columns(df, rule["columns"])
    out = df.copy()
    out[rule["name"]] = (out[rule["columns"]] == rule["negative_value"]).all(axis=1).astype(int)
    return out


def add_proliferation_score(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Add `proliferation_score`: the mean expression of the proliferation genes.

    The genes come from `features.proliferation_genes` (AURKA, CCNB1, CDK1, CCNE1).
    A gene that is missing for a patient is skipped; if all of them are missing the
    score is missing and the imputer of the preprocessor fills it.
    """
    cfg = cfg or load_config()
    genes = cfg["features"]["proliferation_genes"]
    _require_columns(df, genes)
    out = df.copy()
    out[cfg["features"]["proliferation_score_name"]] = out[genes].mean(axis=1)
    return out


def categories_to_str(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Make the columns of `features.as_string` text, so that they are encoded as categories.

    `cohort` is stored as the numbers 1 to 5, but cohort 4 is not "twice" cohort 2.
    Numbers are written the same way whatever their type: 1, 1.0 and "1" all become "1.0",
    which is the category the preprocessor learned. A missing value stays missing.
    """
    cfg = cfg or load_config()
    out = df.copy()
    for col in cfg["features"]["as_string"]:
        if col not in out.columns:
            continue
        series = out[col]
        numbers = pd.to_numeric(series, errors="coerce")
        if numbers.notna().sum() == series.notna().sum():      # every filled cell is a number
            text = numbers.astype(float).astype(str)
        else:
            text = series.astype(str)
        out[col] = text.where(series.notna())
    return out


def build_features(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Apply all the row-wise steps, in the order of the notebook.

    1. mutation columns -> 0/1 flags (only if the table has some)
    2. `triple_negative`
    3. `proliferation_score`
    4. `cohort` -> text

    The columns to drop (identifier, leakage, redundant) and the target are handled
    earlier, by `src/data`: this function adds columns and never removes any.
    """
    cfg = cfg or load_config()
    _, _, mut_cols = split_columns(df.columns, cfg)
    out = binarize_mutations(df, mut_cols)
    out = add_triple_negative(out, cfg)
    out = add_proliferation_score(out, cfg)
    return categories_to_str(out, cfg)


def select_frequent_mutations(
    X_train: pd.DataFrame, mut_cols: list[str] | None = None, cfg: dict[str, Any] | None = None
) -> list[str]:
    """Names of the mutation columns kept as features, most frequent first.

    A gene is kept when it is mutated in at least `features.mutation_min_frequency`
    (5%) of the patients. Call it on the TRAINING rows only: the list is learned from
    the data, so using the test rows would leak information.
    """
    cfg = cfg or load_config()
    if mut_cols is None:
        _, _, mut_cols = split_columns(X_train.columns, cfg)
    flags = binarize_mutations(X_train, mut_cols)[mut_cols]
    frequency = flags.mean().sort_values(ascending=False, kind="stable")
    return frequency[frequency >= cfg["features"]["mutation_min_frequency"]].index.tolist()


def _require_columns(df: pd.DataFrame, needed: list[str]) -> None:
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing column(s) needed to build the features: {', '.join(missing)}")
