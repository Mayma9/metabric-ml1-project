"""Check that src/features reproduces the numbers of notebook 02 on the real METABRIC file.

The raw file is tracked by DVC: when it has not been pulled (`dvc pull`), for example in CI,
these tests are skipped instead of failing.
"""

import pytest

from src.config import get_path, load_config
from src.data.make_dataset import load_raw, make_dataset, split_data, split_xy
from src.features.build_features import select_frequent_mutations, split_columns
from src.features.preprocessor import (
    FEATURE_SET_A,
    FEATURE_SET_B,
    FEATURE_SET_C,
    make_feature_sets,
    make_preprocessor,
)

RAW = get_path("raw_data")

pytestmark = pytest.mark.skipif(not RAW.exists(), reason="raw data not available (run `dvc pull`)")


@pytest.fixture(scope="module")
def real():
    """Rows, columns, target and split built as in notebook 02 (4.2 to 4.7), through src/data."""
    cfg = load_config()
    raw = load_raw(RAW, cfg)
    clinical, expr, mut = split_columns(raw.columns, cfg)
    X, y = split_xy(make_dataset(raw, cfg), cfg)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    return {
        "cfg": cfg, "X": X, "y": y, "X_train": X_train, "X_test": X_test,
        "columns": (len(clinical), len(expr), len(mut)), "expr": expr, "mut": mut,
    }


def test_the_raw_file_has_31_clinical_489_expression_and_173_mutation_columns(real):
    assert real["columns"] == (31, 489, 173)


def test_rows_and_target_match_the_notebook(real):
    assert len(real["X"]) == 1902
    assert int(real["y"].sum()) == 622


def test_engineered_features_match_the_notebook(real):
    assert int(real["X"]["triple_negative"].sum()) == 298
    correlation = real["X"]["proliferation_score"].corr(real["y"], method="spearman")
    assert correlation == pytest.approx(0.20, abs=0.005)


def test_split_sizes_match_the_notebook(real):
    assert (len(real["X_train"]), len(real["X_test"])) == (1521, 381)


def test_25_mutation_genes_are_kept(real):
    kept = select_frequent_mutations(real["X_train"], real["mut"], real["cfg"])
    assert len(kept) == 25
    assert kept[:2] == ["pik3ca_mut", "tp53_mut"]


def test_the_feature_sets_have_the_notebook_sizes_after_encoding(real):
    cfg, X_train = real["cfg"], real["X_train"]
    kept = select_frequent_mutations(X_train, real["mut"], cfg)
    sizes = {}
    for name, cols in make_feature_sets(cfg, real["expr"], kept).items():
        sizes[name] = make_preprocessor(cfg, real["expr"], kept, keep=cols).fit_transform(X_train).shape[1]
    assert sizes == {FEATURE_SET_A: 1, FEATURE_SET_B: 64, FEATURE_SET_C: 579}


def test_the_full_pipeline_leaves_no_missing_value(real):
    cfg, X_train, X_test = real["cfg"], real["X_train"], real["X_test"]
    kept = select_frequent_mutations(X_train, real["mut"], cfg)
    pre = make_preprocessor(cfg, real["expr"], kept)
    train_t, test_t = pre.fit_transform(X_train), pre.transform(X_test)
    assert train_t.shape == (1521, 579) and test_t.shape == (381, 579)
    assert train_t.isna().sum().sum() == 0 and test_t.isna().sum().sum() == 0
