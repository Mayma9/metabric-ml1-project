"""Tests for src/data: loading, cleaning, validation and the command line.

They run on the 60 toy patients of conftest.py (CI has no DVC data). In the toy table, like in
the real one, patient 0 has no target value and patient 1 is a Breast Sarcoma.
"""

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.make_dataset import (
    drop_columns,
    drop_rows,
    load_processed,
    load_raw,
    main,
    make_dataset,
    make_target,
    run,
    split_data,
    split_xy,
)
from src.data.validate import (
    DataValidationError,
    processed_problems,
    raw_problems,
    validate_processed,
    validate_raw,
)


@pytest.fixture
def raw_csv(toy_patients, tmp_path):
    path = tmp_path / "raw.csv"
    toy_patients.to_csv(path, index=False)
    return path


@pytest.fixture
def clean(toy_patients, cfg):
    return make_dataset(toy_patients, cfg)


def _dropped(cfg):
    return sum(cfg["data"]["drop_columns"].values(), [])


# ---------------------------------------------------------------- load_raw


def test_load_raw_reads_the_csv(raw_csv, toy_patients, cfg):
    raw = load_raw(raw_csv, cfg)
    assert raw.shape == toy_patients.shape
    assert list(raw.columns) == list(toy_patients.columns)


@pytest.mark.parametrize("text", ["-0.27699999999999997", "-1.6950770180267947", "0.1", "1e-05"])
def test_load_raw_reads_every_number_exactly(tmp_path, cfg, text):
    """The first two values come back with a different last digit with pandas 3.0: use pandas >= 3.1."""
    path = tmp_path / "numbers.csv"
    path.write_text(f"x\n{text}\n2.5\n", encoding="utf-8")
    assert load_raw(path, cfg)["x"].iloc[0] == float(text)


def test_load_raw_explains_what_to_do_when_the_file_is_missing(tmp_path, cfg):
    with pytest.raises(FileNotFoundError, match="dvc pull"):
        load_raw(tmp_path / "absent.csv", cfg)


# ---------------------------------------------------------------- cleaning steps


def test_drop_rows_removes_the_patient_without_target_and_the_sarcoma(toy_patients, cfg):
    rows = drop_rows(toy_patients, cfg)
    assert len(rows) == len(toy_patients) - 2
    assert rows[cfg["data"]["target"]["source_column"]].notna().all()
    for col, values in cfg["data"]["drop_rows"].items():
        assert not rows[col].isin(values).any()
    assert list(rows.index) == list(range(len(rows)))              # index renumbered 0..n-1


@pytest.mark.parametrize("outcome, expected", [
    ("Died of Disease", 1),
    ("Died of Other Causes", 0),          # another cause of death is not the event we predict
    ("Living", 0),
])
def test_target_is_one_only_for_death_from_the_disease(cfg, outcome, expected):
    df = pd.DataFrame({cfg["data"]["target"]["source_column"]: [outcome]})
    y = make_target(df, cfg)
    assert y.tolist() == [expected]
    assert y.name == cfg["data"]["target"]["name"]


def test_drop_columns_removes_exactly_the_8_columns(toy_patients, cfg):
    out = drop_columns(toy_patients, cfg)
    assert len(_dropped(cfg)) == 8
    assert set(toy_patients.columns) - set(out.columns) == set(_dropped(cfg))
    assert list(out.columns) == [c for c in toy_patients.columns if c not in _dropped(cfg)]


# ---------------------------------------------------------------- make_dataset


def test_make_dataset_puts_the_target_last_and_keeps_only_usable_rows(clean, toy_patients, cfg):
    assert clean.columns[-1] == cfg["data"]["target"]["name"]
    assert len(clean) == len(toy_patients) - 2
    assert not set(_dropped(cfg)) & set(clean.columns)


def test_make_dataset_target_matches_the_outcome_of_each_patient(clean, toy_patients, cfg):
    expected = make_target(drop_rows(toy_patients, cfg), cfg)
    assert clean[cfg["data"]["target"]["name"]].tolist() == expected.tolist()


def test_make_dataset_builds_the_features(clean, cfg):
    assert cfg["features"]["triple_negative"]["name"] in clean.columns
    assert cfg["features"]["proliferation_score_name"] in clean.columns
    mutation = [c for c in clean.columns if c.endswith(cfg["data"]["mutation_suffix"])]
    assert set(np.unique(clean[mutation].to_numpy())) <= {0, 1}


def test_make_dataset_does_not_change_its_input(toy_patients, cfg):
    before = toy_patients.copy()
    make_dataset(toy_patients, cfg)
    pd.testing.assert_frame_equal(toy_patients, before)


def test_split_xy_separates_the_target(clean, cfg):
    X, y = split_xy(clean, cfg)
    assert cfg["data"]["target"]["name"] not in X.columns
    assert len(X) == len(y) == len(clean)


# ---------------------------------------------------------------- validate_raw


def test_the_toy_raw_table_is_valid(toy_patients, toy_cfg):
    assert raw_problems(toy_patients, toy_cfg) == []
    validate_raw(toy_patients, toy_cfg)                            # no error


def test_a_wrong_shape_is_reported(toy_patients, toy_cfg):
    with pytest.raises(DataValidationError, match="shape"):
        validate_raw(toy_patients.iloc[:10], toy_cfg)


def test_an_unknown_target_value_is_reported(toy_patients, toy_cfg):
    bad = toy_patients.copy()
    bad.loc[5, toy_cfg["data"]["target"]["source_column"]] = "Alive"
    problems = raw_problems(bad, toy_cfg)
    assert any("Alive" in p for p in problems)


def test_a_missing_target_column_is_reported(toy_patients, toy_cfg):
    source = toy_cfg["data"]["target"]["source_column"]
    problems = raw_problems(toy_patients.drop(columns=[source]), toy_cfg)
    assert any(source in p for p in problems)


def test_a_wrong_number_of_mutation_columns_is_reported(toy_patients, toy_cfg):
    problems = raw_problems(toy_patients.drop(columns=["rare_mut"]), toy_cfg)
    assert any("mutation columns" in p for p in problems)


def test_all_the_problems_are_reported_at_once(toy_patients, toy_cfg):
    bad = toy_patients.drop(columns=["rare_mut"]).copy()
    bad.loc[5, toy_cfg["data"]["target"]["source_column"]] = "Alive"
    with pytest.raises(DataValidationError) as error:
        validate_raw(bad, toy_cfg)
    assert len(error.value.problems) >= 3                          # shape + mutation count + target value


# ---------------------------------------------------------------- validate_processed


def test_the_processed_toy_table_is_valid(clean, cfg):
    assert processed_problems(clean, cfg) == []
    validate_processed(clean, cfg)


def test_a_leakage_column_left_is_reported(clean, toy_patients, cfg):
    leaked = clean.assign(overall_survival=toy_patients["overall_survival"].iloc[: len(clean)].to_numpy())
    with pytest.raises(DataValidationError, match="overall_survival"):
        validate_processed(leaked, cfg)


@pytest.mark.parametrize("bad_value", [np.nan, 2])
def test_a_target_that_is_not_0_1_is_reported(clean, cfg, bad_value):
    bad = clean.copy()
    bad[cfg["data"]["target"]["name"]] = bad[cfg["data"]["target"]["name"]].astype(float)
    bad.loc[0, cfg["data"]["target"]["name"]] = bad_value
    assert processed_problems(bad, cfg)


def test_a_mutation_column_still_in_text_is_reported(clean, toy_patients, cfg):
    bad = clean.assign(tp53_mut=toy_patients["tp53_mut"].iloc[: len(clean)].to_numpy())
    assert any("not 0/1" in p for p in processed_problems(bad, cfg))


def test_a_missing_engineered_column_is_reported(clean, cfg):
    problems = processed_problems(clean.drop(columns=[cfg["features"]["proliferation_score_name"]]), cfg)
    assert any("engineered" in p for p in problems)


# ---------------------------------------------------------------- split_data


def test_split_data_follows_the_config(clean, cfg):
    X, y = split_xy(clean, cfg)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    assert len(X_test) == pytest.approx(cfg["split"]["test_size"] * len(X), abs=1)
    assert not set(X_train.index) & set(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.1               # stratified: same share of class 1


def test_split_data_gives_the_same_split_every_time(clean, cfg):
    X, y = split_xy(clean, cfg)
    first, second = split_data(X, y, cfg), split_data(X, y, cfg)
    assert list(first[1].index) == list(second[1].index)


# ---------------------------------------------------------------- the whole pipeline


def test_run_writes_the_processed_csv(raw_csv, toy_patients, toy_cfg, tmp_path):
    out, clean = run(raw_csv, tmp_path / "processed" / "clean.csv", toy_cfg)
    assert out.exists()
    assert out.read_text() == make_dataset(toy_patients, toy_cfg).to_csv(index=False).replace("\r\n", "\n")


def test_run_writes_nothing_when_the_raw_file_is_invalid(raw_csv, cfg, tmp_path):
    out = tmp_path / "clean.csv"
    with pytest.raises(DataValidationError):
        run(raw_csv, out, cfg)                                     # real sizes expected, toy file given
    assert not out.exists()


def test_load_processed_gives_back_x_and_y_with_cohort_as_text(raw_csv, toy_cfg, tmp_path):
    out, _ = run(raw_csv, tmp_path / "clean.csv", toy_cfg)
    X, y = load_processed(out, toy_cfg)
    assert toy_cfg["data"]["target"]["name"] not in X.columns
    assert set(y.unique()) <= {0, 1}
    assert X["cohort"].dropna().map(type).eq(str).all()


def test_the_command_line_builds_the_file(raw_csv, toy_cfg, tmp_path, capsys):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(toy_cfg), encoding="utf-8")
    out = tmp_path / "clean.csv"
    main(["--raw", str(raw_csv), "--out", str(out), "--config", str(config_file)])
    assert out.exists()
    assert "Saved" in capsys.readouterr().out
