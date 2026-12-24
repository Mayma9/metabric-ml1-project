"""Tests for src/features/preprocessor.py: the fitted-on-train preprocessing pipeline."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.features.build_features import select_frequent_mutations, split_columns
from src.features.preprocessor import (
    FEATURE_SET_A,
    FEATURE_SET_B,
    FEATURE_SET_C,
    column_groups,
    load_preprocessor,
    make_feature_sets,
    make_preprocessor,
    save_preprocessor,
)

FORBIDDEN_IN_NAMES = set('[]<>{}",:')      # LightGBM refuses column names with these characters


@pytest.fixture
def parts(toy_patients, toy_features, cfg):
    """(train rows, test rows, expression columns, kept mutation columns) of the toy data."""
    _, expr, mut = split_columns(toy_patients.columns, cfg)        # on the RAW column names
    train, test = toy_features.iloc[:45], toy_features.iloc[45:]
    return train, test, expr, select_frequent_mutations(train, mut, cfg)


# ---------------------------------------------------------------- column groups


def test_column_groups_add_the_expression_and_mutation_columns(cfg):
    groups = column_groups(cfg, expr_cols=["gene_a"], mut_keep=["tp53_mut"])
    assert groups["num"] == cfg["features"]["numerical"] + ["gene_a"]
    assert groups["bin"] == cfg["features"]["binary"] + ["tp53_mut"]
    assert list(groups) == ["num", "stage", "ord", "nom", "bin"]


def test_a_column_in_two_groups_is_refused(cfg):
    """Passing the engineered `proliferation_score` as an expression column would count it twice."""
    with pytest.raises(ValueError, match="more than one group"):
        column_groups(cfg, expr_cols=["gene_a", cfg["features"]["proliferation_score_name"]])


# ---------------------------------------------------------------- the fitted pipeline


def test_every_column_of_the_config_exists_in_the_built_features(parts, toy_features, cfg):
    _, _, expr, mut_keep = parts
    used = [c for cols in column_groups(cfg, expr, mut_keep).values() for c in cols]
    assert set(used) <= set(toy_features.columns)


def test_no_missing_value_left_and_same_columns_for_train_and_test(parts, cfg):
    train, test, expr, mut_keep = parts
    pre = make_preprocessor(cfg, expr, mut_keep)
    train_t, test_t = pre.fit_transform(train), pre.transform(test)
    assert train_t.isna().sum().sum() == 0
    assert test_t.isna().sum().sum() == 0
    assert list(train_t.columns) == list(test_t.columns)
    assert len(train_t) == len(train) and len(test_t) == len(test)


def test_column_names_are_safe_for_lightgbm(parts, cfg):
    train, _, expr, mut_keep = parts
    names = make_preprocessor(cfg, expr, mut_keep).fit_transform(train).columns
    assert not [n for n in names if FORBIDDEN_IN_NAMES & set(n)]


def test_missing_values_of_the_test_set_are_filled_with_the_train_median(cfg):
    """No leakage: the test set never changes what the imputer and the scaler learned."""
    train = [10.0, 20.0, 90.0]                                         # median 20, mean 40 (they differ)
    pre = make_preprocessor(cfg, keep=["tumor_size"])
    pre.fit(pd.DataFrame({"tumor_size": train}))
    out = pre.transform(pd.DataFrame({"tumor_size": [np.nan, 1000.0]}))["num__tumor_size"]
    assert out.iloc[0] == pytest.approx((20 - 40) / np.std(train))     # NaN -> median 20, then scaled
    assert out.iloc[1] == pytest.approx((1000 - 40) / np.std(train))   # scaled with the TRAIN mean and std


def test_a_category_unseen_in_training_becomes_all_zeros(cfg):
    pre = make_preprocessor(cfg, keep=["er_status"])
    pre.fit(pd.DataFrame({"er_status": ["Positive", "Negative", "Positive"]}))
    out = pre.transform(pd.DataFrame({"er_status": ["Unknown"]}))
    assert out.shape == (1, 2)
    assert out.to_numpy().sum() == 0


def test_cellularity_is_encoded_in_the_order_low_moderate_high(cfg):
    pre = make_preprocessor(cfg, keep=["cellularity"])
    pre.fit(pd.DataFrame({"cellularity": ["High", "Low", "Moderate"]}))
    out = pre.transform(pd.DataFrame({"cellularity": ["High", "Low", "Moderate"]}))["ord__cellularity"]
    assert out.tolist() == [2.0, 0.0, 1.0]


def test_a_missing_tumor_stage_is_flagged_with_an_indicator_column(cfg):
    pre = make_preprocessor(cfg, keep=["tumor_stage"])
    out = pre.fit_transform(pd.DataFrame({"tumor_stage": [1.0, 2.0, np.nan, 3.0]}))
    indicator = [c for c in out.columns if "missingindicator" in c]
    assert len(indicator) == 1
    assert out[indicator[0]].idxmax() == 2                              # the row that was missing


def test_a_missing_column_raises_an_error(parts, cfg):
    train, _, expr, mut_keep = parts
    pre = make_preprocessor(cfg, expr, mut_keep)
    with pytest.raises(ValueError):
        pre.fit(train.drop(columns=["age_at_diagnosis"]))


def test_the_fitted_pipeline_gives_the_same_output_after_saving_and_loading(parts, cfg, tmp_path):
    """What the API needs: save the fitted pipeline with joblib, load it later, same result."""
    train, test, expr, mut_keep = parts
    pre = make_preprocessor(cfg, expr, mut_keep).fit(train)
    path = save_preprocessor(pre, tmp_path / "models" / "preprocessor.joblib")   # creates the folder
    assert path.exists()
    pd.testing.assert_frame_equal(load_preprocessor(path).transform(test), pre.transform(test))


def test_the_loaded_pipeline_is_not_refitted_on_new_data(parts, cfg, tmp_path):
    """No refit at prediction time: the medians learned on train stay the same."""
    train, test, expr, mut_keep = parts
    pre = make_preprocessor(cfg, expr, mut_keep).fit(train)
    loaded = load_preprocessor(save_preprocessor(pre, tmp_path / "pre.joblib"))
    loaded.transform(test)
    learned = loaded.named_transformers_["num"].named_steps["imputer"].statistics_
    np.testing.assert_array_equal(learned, pre.named_transformers_["num"].named_steps["imputer"].statistics_)


def test_an_unfitted_pipeline_cannot_be_saved(cfg, tmp_path):
    with pytest.raises(NotFittedError):
        save_preprocessor(make_preprocessor(cfg), tmp_path / "pre.joblib")
    assert not (tmp_path / "pre.joblib").exists()


def test_loading_a_file_that_is_not_a_fitted_pipeline_fails(cfg, tmp_path):
    path = tmp_path / "pre.joblib"
    joblib.dump(make_preprocessor(cfg), path)                          # saved without the check
    with pytest.raises(NotFittedError):
        load_preprocessor(path)


# ---------------------------------------------------------------- feature sets


def test_feature_set_a_is_the_npi_alone(parts, cfg):
    train, _, expr, mut_keep = parts
    sets = make_feature_sets(cfg, expr, mut_keep)
    assert sets[FEATURE_SET_A] == cfg["features"]["npi_only"]
    out = make_preprocessor(cfg, expr, mut_keep, keep=sets[FEATURE_SET_A]).fit_transform(train)
    assert out.shape[1] == 1


def test_feature_set_b_has_no_gene_no_mutation_and_no_proliferation_score(parts, cfg):
    _, _, expr, mut_keep = parts
    clinical = set(make_feature_sets(cfg, expr, mut_keep)[FEATURE_SET_B])
    assert not clinical & (set(expr) | set(mut_keep) | {cfg["features"]["proliferation_score_name"]})
    assert set(cfg["features"]["npi_only"]) <= clinical                 # B keeps the NPI


def test_feature_set_c_is_b_plus_the_omics_columns(parts, cfg):
    _, _, expr, mut_keep = parts
    sets = make_feature_sets(cfg, expr, mut_keep)
    extra = set(sets[FEATURE_SET_C]) - set(sets[FEATURE_SET_B])
    assert extra == set(expr) | set(mut_keep) | {cfg["features"]["proliferation_score_name"]}
    assert set(sets[FEATURE_SET_B]) <= set(sets[FEATURE_SET_C])


def test_the_full_preprocessor_equals_the_one_restricted_to_feature_set_c(parts, cfg):
    train, _, expr, mut_keep = parts
    everything = make_preprocessor(cfg, expr, mut_keep).fit_transform(train)
    set_c = make_feature_sets(cfg, expr, mut_keep)[FEATURE_SET_C]
    restricted = make_preprocessor(cfg, expr, mut_keep, keep=set_c).fit_transform(train)
    assert everything.shape == restricted.shape


def test_a_clinical_model_needs_no_expression_or_mutation_columns(toy_features, cfg):
    """The API serves feature set B: it must work on a table without any gene column."""
    clinical_set = make_feature_sets(cfg)[FEATURE_SET_B]
    patients = toy_features[clinical_set]
    pre = make_preprocessor(cfg, keep=clinical_set).fit(patients.iloc[:45])
    assert pre.transform(patients.iloc[45:]).isna().sum().sum() == 0
