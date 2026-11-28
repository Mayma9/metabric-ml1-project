"""Check src/data on the real METABRIC files: the raw schema and the processed file of notebook 02.

The files are tracked by DVC: when they have not been pulled (`dvc pull`), for example in CI,
these tests are skipped instead of failing.
"""

import pandas as pd
import pytest

from src.config import get_path, load_config
from src.data.make_dataset import load_processed, load_raw, make_dataset, split_data
from src.data.validate import raw_problems, validate_processed

RAW = get_path("raw_data")
PROCESSED = get_path("processed_data")

pytestmark = pytest.mark.skipif(not RAW.exists(), reason="raw data not available (run `dvc pull`)")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def raw(cfg):
    return load_raw(RAW, cfg)


@pytest.fixture(scope="module")
def clean(raw, cfg):
    return make_dataset(raw, cfg)


def test_the_raw_file_passes_every_check(raw, cfg):
    assert raw_problems(raw, cfg) == []


def test_the_processed_table_passes_every_check(clean, cfg):
    validate_processed(clean, cfg)


def test_2_patients_are_removed_and_622_died_of_the_disease(clean):
    assert clean.shape == (1902, 688)                              # 687 features + the target
    assert int(clean["target"].sum()) == 622


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed data not available (run `dvc pull`)")
def test_make_dataset_rebuilds_the_tracked_file_exactly(clean):
    """Same bytes as notebook 02's output (line endings aside: Git and Windows may change them)."""
    tracked = PROCESSED.read_bytes().replace(b"\r\n", b"\n")
    assert clean.to_csv(index=False, lineterminator="\n").encode() == tracked


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed data not available (run `dvc pull`)")
def test_the_split_matches_notebook_03(cfg):
    X, y = load_processed(PROCESSED, cfg)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    assert X.shape == (1902, 687)
    assert (len(X_train), int(y_train.sum()), len(X_test), int(y_test.sum())) == (1521, 497, 381, 125)
    assert isinstance(X["cohort"].iloc[0], str)
    pd.testing.assert_series_equal(y, y.astype(int))
