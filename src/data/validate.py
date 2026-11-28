"""Schema checks for the raw and the processed METABRIC tables.

A check never stops at the first problem: it collects all of them and raises ONE error that
lists them, so a broken file is fully explained in a single run.

Usage:
    from src.data.validate import validate_raw, validate_processed
    validate_raw(raw)            # before cleaning: shape, column groups, target values
    validate_processed(clean)    # after cleaning: no leakage column, binary target, 0/1 flags

The expected numbers (1,904 x 693, 31 / 489 / 173 columns, the target values) come from
configs/config.yaml.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import load_config
from src.features.build_features import split_columns


class DataValidationError(ValueError):
    """Raised when a table does not have the expected schema. `.problems` lists every issue."""

    def __init__(self, table: str, problems: list[str]):
        self.problems = problems
        super().__init__(f"The {table} table failed {len(problems)} check(s):\n- " + "\n- ".join(problems))


def raw_problems(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> list[str]:
    """Every problem found in the RAW table (an empty list means the table is valid)."""
    cfg = cfg or load_config()
    data, target = cfg["data"], cfg["data"]["target"]
    problems = []

    expected_shape = tuple(data["expected_shape"])
    if df.shape != expected_shape:
        problems.append(f"shape is {df.shape}, expected {expected_shape}")

    problems += _duplicate_columns(df)

    clinical, expression, mutation = split_columns(df.columns, cfg)
    groups = {
        "clinical": (len(clinical), data["n_clinical_columns"]),
        "expression": (len(expression), data["n_expression_columns"]),
        "mutation": (len(mutation), data["n_mutation_columns"]),
    }
    for group, (found, expected) in groups.items():
        if found != expected:
            problems.append(f"{found} {group} columns, expected {expected}")

    needed = [target["source_column"], *data["drop_rows"], *sum(data["drop_columns"].values(), [])]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        problems.append(f"missing column(s): {', '.join(missing)}")

    if target["source_column"] in df.columns:
        values = set(df[target["source_column"]].dropna().unique())
        unexpected = ", ".join(map(str, sorted(values - set(target["allowed_values"]), key=str)))
        if unexpected:
            problems.append(f"unexpected value(s) in {target['source_column']}: {unexpected}")
        if target["positive_value"] not in values:
            problems.append(f"no patient with {target['source_column']} = {target['positive_value']!r}")

    return problems


def processed_problems(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> list[str]:
    """Every problem found in the PROCESSED table (an empty list means the table is valid)."""
    cfg = cfg or load_config()
    data, feats = cfg["data"], cfg["features"]
    name = data["target"]["name"]
    problems = []

    if df.empty:
        problems.append("the table has no rows")

    problems += _duplicate_columns(df)

    left = [c for c in sum(data["drop_columns"].values(), []) if c in df.columns]
    if left:
        problems.append(f"leakage or redundant column(s) still present: {', '.join(left)}")

    if name not in df.columns:
        problems.append(f"target column {name!r} is missing")
    else:
        if df[name].isna().any():
            problems.append(f"target {name!r} has {int(df[name].isna().sum())} missing value(s)")
        values = set(df[name].dropna().unique())
        if not values <= {0, 1}:
            problems.append(f"target {name!r} must be 0/1, found {sorted(values, key=str)}")

    engineered = [feats["triple_negative"]["name"], feats["proliferation_score_name"]]
    missing = [c for c in engineered if c not in df.columns]
    if missing:
        problems.append(f"engineered column(s) missing: {', '.join(missing)}")

    mutation = [c for c in df.columns if c.endswith(data["mutation_suffix"])]
    not_binary = [c for c in mutation if not set(df[c].dropna().unique()) <= {0, 1}]
    if not_binary:
        problems.append(f"{len(not_binary)} mutation column(s) are not 0/1, e.g. {not_binary[0]}")

    return problems


def validate_raw(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> None:
    """Raise DataValidationError if the raw table does not have the expected schema."""
    problems = raw_problems(df, cfg)
    if problems:
        raise DataValidationError("raw", problems)


def validate_processed(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> None:
    """Raise DataValidationError if the processed table is not ready for modelling."""
    problems = processed_problems(df, cfg)
    if problems:
        raise DataValidationError("processed", problems)


def _duplicate_columns(df: pd.DataFrame) -> list[str]:
    duplicated = sorted(set(df.columns[df.columns.duplicated()]))
    return [f"duplicated column(s): {', '.join(duplicated)}"] if duplicated else []
