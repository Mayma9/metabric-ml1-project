"""Build data/processed/metabric_clean.csv from the raw file (Phases 2 and 4 of the notebooks).

Steps, each a small function (input -> output):

    load_raw -> validate_raw -> drop_rows (2 patients) -> make_target -> drop_columns (8)
             -> build_features -> validate_processed -> save

Command line (paths come from configs/config.yaml unless given):
    python -m src.data.make_dataset
    python -m src.data.make_dataset --raw data/raw/other.csv --out data/processed/other.csv

The numbers are read exactly (see `_read_csv`), so every machine writes the same values as the
file tracked by DVC. On Windows the file also gets Windows line endings, like notebook 02 wrote
it, so it is byte for byte the DVC version and `dvc status` stays clean.

For modelling:
    from src.data.make_dataset import load_processed, split_data
    X, y = load_processed()
    X_train, X_test, y_train, y_test = split_data(X, y)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DEFAULT_CONFIG_PATH, get_path, load_config
from src.data.validate import validate_processed, validate_raw
from src.features.build_features import build_features, categories_to_str


def load_raw(path: str | Path | None = None, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Read the raw CSV (default: `paths.raw_data`)."""
    cfg = cfg or load_config()
    return _read_csv(Path(path) if path else get_path("raw_data", cfg))


def drop_rows(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Remove the patients that cannot be used: no target value, or listed in `data.drop_rows`.

    On METABRIC this removes 2 patients: 1 without target and 1 Breast Sarcoma.
    """
    cfg = cfg or load_config()
    remove = df[cfg["data"]["target"]["source_column"]].isna()
    for column, values in cfg["data"]["drop_rows"].items():
        remove |= df[column].isin(values)
    return df[~remove].reset_index(drop=True)


def make_target(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.Series:
    """The binary target: 1 = died of the disease, 0 = alive or died of another cause."""
    cfg = cfg or load_config()
    target = cfg["data"]["target"]
    y = (df[target["source_column"]] == target["positive_value"]).astype(int)
    return y.rename(target["name"])


def drop_columns(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Remove the identifier, the 3 leakage columns and the 4 redundant columns (8 in total)."""
    cfg = cfg or load_config()
    return df.drop(columns=sum(cfg["data"]["drop_columns"].values(), []))


def make_dataset(raw: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """The processed table: clean rows, features, and the target as the last column."""
    cfg = cfg or load_config()
    rows = drop_rows(raw, cfg)
    clean = build_features(drop_columns(rows, cfg), cfg)
    clean[cfg["data"]["target"]["name"]] = make_target(rows, cfg).to_numpy()
    return clean


def split_xy(clean: pd.DataFrame, cfg: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the features X from the target y."""
    cfg = cfg or load_config()
    name = cfg["data"]["target"]["name"]
    return clean.drop(columns=[name]), clean[name]


def load_processed(
    path: str | Path | None = None, cfg: dict[str, Any] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Read the processed CSV (default: `paths.processed_data`) and return (X, y).

    A CSV does not keep types: `cohort` comes back as numbers, so it is turned into text again.
    """
    cfg = cfg or load_config()
    clean = _read_csv(Path(path) if path else get_path("processed_data", cfg))
    return split_xy(categories_to_str(clean, cfg), cfg)


def split_data(X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any] | None = None):
    """Train/test split with the settings of the config (20% test, stratified, seed 42)."""
    cfg = cfg or load_config()
    return train_test_split(
        X, y,
        test_size=cfg["split"]["test_size"],
        stratify=y if cfg["split"]["stratify"] else None,
        random_state=cfg["project"]["seed"],
    )


def run(
    raw_path: str | Path | None = None, out_path: str | Path | None = None, cfg: dict[str, Any] | None = None
) -> tuple[Path, pd.DataFrame]:
    """The whole pipeline. Nothing is written if a validation fails."""
    cfg = cfg or load_config()
    raw = load_raw(raw_path, cfg)
    validate_raw(raw, cfg)
    clean = make_dataset(raw, cfg)
    validate_processed(clean, cfg)
    out = Path(out_path) if out_path else get_path("processed_data", cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out, index=False, lineterminator="\n")     # same DVC hash on Windows and Linux
    return out, clean


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the processed METABRIC table from the raw CSV.")
    parser.add_argument("--raw", help="raw CSV (default: paths.raw_data of the config)")
    parser.add_argument("--out", help="output CSV (default: paths.processed_data of the config)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="YAML configuration file")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out, clean = run(args.raw, args.out, cfg)
    y = clean[cfg["data"]["target"]["name"]]
    print(f"Saved {out}")
    print(f"  {clean.shape[0]} patients x {clean.shape[1]} columns (target included)")
    print(f"  class 1 (died of disease): {int(y.sum())} ({y.mean():.1%})")


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV. Needs pandas >= 3.1 (see requirements.txt) for exact numbers.

    pandas 3.0 changes the last digit of some 17-digit numbers when it reads them
    (the raw value -0.27699999999999997 comes back as -0.2769999999999999), so the processed
    file would differ from one machine to another. pandas 3.1 reads every number exactly;
    tests/test_data.py checks it.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `dvc pull` to download the data.")
    return pd.read_csv(path, low_memory=False)


if __name__ == "__main__":
    main()
