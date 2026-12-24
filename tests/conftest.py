"""Shared test fixtures.

The tests never read the real METABRIC files (CI has no DVC data). They use `toy_patients`,
a small table with the same columns as the real one, built from configs/config.yaml.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config

N_TOY = 60
TOY_EXPRESSION = ["gene_a", "gene_b"]                       # + the proliferation genes from the config
TOY_MUTATIONS = {"pik3ca_mut": 0.40, "tp53_mut": 0.30, "rare_mut": 0.03, "never_mut": 0.0}


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def toy_patients(cfg) -> pd.DataFrame:
    """60 fake patients: 31 clinical columns, then expression columns, then mutation columns."""
    rng = np.random.default_rng(0)
    feats, data = cfg["features"], cfg["data"]
    to_drop = data["drop_columns"]["leakage"] + data["drop_columns"]["redundant"]

    clinical = {name: ["unused"] * N_TOY for name in to_drop}            # dropped before modelling
    engineered = {feats["triple_negative"]["name"], feats["proliferation_score_name"]}

    # like the real file: patient 0 has no target value, patient 1 must be removed (Breast Sarcoma)
    outcome = rng.choice(data["target"]["allowed_values"], N_TOY).astype(object)
    outcome[0] = np.nan
    clinical[data["target"]["source_column"]] = outcome
    for col, values in data["drop_rows"].items():
        clinical[col] = ["Breast Cancer"] + [values[0]] + ["Breast Cancer"] * (N_TOY - 2)

    for col in feats["numerical"]:
        if col not in engineered:
            clinical[col] = rng.normal(50, 10, N_TOY)
            clinical[col][rng.choice(N_TOY, 4, replace=False)] = np.nan
    stage = rng.integers(1, 5, N_TOY).astype(float)
    stage[rng.choice(N_TOY, 10, replace=False)] = np.nan
    clinical[feats["stage"][0]] = stage
    for col, levels in feats["ordinal"].items():
        values = rng.choice(levels, N_TOY).astype(object)
        values[rng.choice(N_TOY, 4, replace=False)] = np.nan
        clinical[col] = values
    for col in feats["nominal"]:
        clinical[col] = rng.choice(["x", "y", "z"], N_TOY)
    for col in feats["triple_negative"]["columns"]:
        clinical[col] = rng.choice(["Positive", "Negative"], N_TOY)
    for col in feats["as_string"]:
        clinical[col] = rng.integers(1, 6, N_TOY).astype(float)
    for col in feats["binary"]:
        if col not in engineered:
            clinical[col] = rng.integers(0, 2, N_TOY)

    expression = {g: rng.normal(0, 1, N_TOY) for g in feats["proliferation_genes"] + TOY_EXPRESSION}
    mutations = {
        gene: np.where(rng.random(N_TOY) < rate, "E545K", "0") for gene, rate in TOY_MUTATIONS.items()
    }

    df = pd.DataFrame({**clinical, **expression, **mutations})
    first_columns = df.columns.tolist()[: data["n_clinical_columns"]]
    assert first_columns == list(clinical), "the toy clinical columns do not match the config"
    return df


@pytest.fixture
def toy_features(toy_patients, cfg) -> pd.DataFrame:
    """The toy patients after dropping the leakage/redundant columns and building the features."""
    from src.features.build_features import build_features

    to_drop = cfg["data"]["drop_columns"]["leakage"] + cfg["data"]["drop_columns"]["redundant"]
    return build_features(toy_patients.drop(columns=to_drop), cfg)


@pytest.fixture
def toy_cfg(cfg, toy_patients) -> dict:
    """The project config with the expected sizes of the toy table instead of the real ones."""
    toy = load_config()                                                  # a separate copy: `cfg` is unchanged
    toy["data"]["expected_shape"] = list(toy_patients.shape)
    toy["data"]["n_expression_columns"] = len(cfg["features"]["proliferation_genes"]) + len(TOY_EXPRESSION)
    toy["data"]["n_mutation_columns"] = len(TOY_MUTATIONS)
    return toy
