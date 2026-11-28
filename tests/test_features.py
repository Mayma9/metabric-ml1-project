"""Tests for src/features/build_features.py: the row-wise feature steps."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import (
    add_proliferation_score,
    add_triple_negative,
    binarize_mutations,
    build_features,
    categories_to_str,
    select_frequent_mutations,
    split_columns,
)

# ---------------------------------------------------------------- split_columns


def test_split_columns_gives_clinical_expression_and_mutation(toy_patients, cfg):
    clinical, expression, mutation = split_columns(toy_patients.columns, cfg)
    assert len(clinical) == cfg["data"]["n_clinical_columns"]
    assert mutation == [c for c in toy_patients.columns if c.endswith(cfg["data"]["mutation_suffix"])]
    assert set(cfg["features"]["proliferation_genes"]) <= set(expression)
    assert len(clinical) + len(expression) + len(mutation) == toy_patients.shape[1]


# ---------------------------------------------------------------- binarize_mutations


def test_binarize_turns_mutation_text_into_flags():
    df = pd.DataFrame({"a_mut": ["0", "E545K", "0"], "b_mut": ["H1047R", "0", None], "age": [50, 60, 70]})
    out = binarize_mutations(df, ["a_mut", "b_mut"])
    assert out["a_mut"].tolist() == [0, 1, 0]
    assert out["b_mut"].tolist() == [1, 0, 0]          # a missing cell counts as "not mutated"
    assert out["age"].tolist() == [50, 60, 70]         # other columns are untouched
    assert list(out.columns) == list(df.columns)       # same column order


def test_binarize_reads_numeric_zero_as_not_mutated():
    df = pd.DataFrame({"g_mut": [0, 0.0, 1]})
    assert binarize_mutations(df, ["g_mut"])["g_mut"].tolist() == [0, 0, 1]


def test_binarize_twice_gives_the_same_result_as_once():
    df = pd.DataFrame({"a_mut": ["0", "E545K"], "b_mut": ["T1", "0"]})
    once = binarize_mutations(df, ["a_mut", "b_mut"])
    pd.testing.assert_frame_equal(once, binarize_mutations(once, ["a_mut", "b_mut"]))


def test_binarize_does_not_change_its_input():
    df = pd.DataFrame({"a_mut": ["0", "E545K"]})
    before = df.copy()
    binarize_mutations(df, ["a_mut"])
    pd.testing.assert_frame_equal(df, before)


def test_binarize_without_mutation_columns_returns_a_copy():
    df = pd.DataFrame({"age": [1, 2]})
    out = binarize_mutations(df, [])
    pd.testing.assert_frame_equal(out, df)
    assert out is not df


# ---------------------------------------------------------------- triple_negative


@pytest.mark.parametrize("er, pr, her2", list(product(["Negative", "Positive"], repeat=3)))
def test_triple_negative_is_one_only_when_all_three_are_negative(cfg, er, pr, her2):
    cols = cfg["features"]["triple_negative"]["columns"]
    df = pd.DataFrame({cols[0]: [er], cols[1]: [pr], cols[2]: [her2]})
    out = add_triple_negative(df, cfg)
    expected = int((er, pr, her2) == ("Negative",) * 3)
    assert out[cfg["features"]["triple_negative"]["name"]].tolist() == [expected]


def test_triple_negative_is_zero_when_a_status_is_missing(cfg):
    cols = cfg["features"]["triple_negative"]["columns"]
    df = pd.DataFrame({cols[0]: [None], cols[1]: ["Negative"], cols[2]: ["Negative"]})
    assert add_triple_negative(df, cfg)[cfg["features"]["triple_negative"]["name"]].tolist() == [0]


def test_triple_negative_needs_the_receptor_columns(cfg):
    with pytest.raises(KeyError, match="Missing column"):
        add_triple_negative(pd.DataFrame({"age": [1]}), cfg)


# ---------------------------------------------------------------- proliferation_score


def test_proliferation_score_is_the_mean_of_the_genes(cfg):
    genes = cfg["features"]["proliferation_genes"]
    df = pd.DataFrame({g: [v, 2.0] for g, v in zip(genes, [1.0, 3.0, 5.0, 7.0])})
    out = add_proliferation_score(df, cfg)
    assert out[cfg["features"]["proliferation_score_name"]].tolist() == [4.0, 2.0]


def test_proliferation_score_skips_a_missing_gene_and_stays_missing_if_all_are(cfg):
    genes = cfg["features"]["proliferation_genes"]
    df = pd.DataFrame({g: [np.nan, np.nan] for g in genes})
    df.loc[0, genes[1:]] = [2.0, 4.0, 6.0]
    score = add_proliferation_score(df, cfg)[cfg["features"]["proliferation_score_name"]]
    assert score.iloc[0] == pytest.approx(4.0)
    assert np.isnan(score.iloc[1])


def test_proliferation_score_needs_the_genes(cfg):
    with pytest.raises(KeyError, match="Missing column"):
        add_proliferation_score(pd.DataFrame({"age": [1]}), cfg)


# ---------------------------------------------------------------- categories_to_str


def test_cohort_has_the_same_text_for_int_and_float(cfg):
    from_ints = categories_to_str(pd.DataFrame({"cohort": [1, 2, 3]}), cfg)["cohort"].tolist()
    from_floats = categories_to_str(pd.DataFrame({"cohort": [1.0, 2.0, 3.0]}), cfg)["cohort"].tolist()
    assert from_ints == from_floats == ["1.0", "2.0", "3.0"]


def test_categories_to_str_keeps_a_missing_value_missing(cfg):
    out = categories_to_str(pd.DataFrame({"cohort": [1.0, np.nan]}), cfg)["cohort"]
    assert out.iloc[0] == "1.0"
    assert pd.isna(out.iloc[1])


def test_categories_to_str_keeps_text_as_it_is(cfg):
    out = categories_to_str(pd.DataFrame({"cohort": ["a", "b"]}), cfg)
    assert out["cohort"].tolist() == ["a", "b"]


def test_categories_to_str_ignores_a_column_that_is_not_there(cfg):
    df = pd.DataFrame({"age": [1, 2]})
    pd.testing.assert_frame_equal(categories_to_str(df, cfg), df)


# ---------------------------------------------------------------- build_features


def test_build_features_adds_the_two_engineered_columns_and_removes_none(toy_patients, cfg):
    out = build_features(toy_patients, cfg)
    new = {cfg["features"]["triple_negative"]["name"], cfg["features"]["proliferation_score_name"]}
    assert set(out.columns) - set(toy_patients.columns) == new
    assert set(toy_patients.columns) <= set(out.columns)
    assert len(out) == len(toy_patients)


def test_build_features_does_not_change_its_input(toy_patients, cfg):
    before = toy_patients.copy()
    build_features(toy_patients, cfg)
    pd.testing.assert_frame_equal(toy_patients, before)


def test_build_features_gives_the_same_row_alone_or_in_a_batch(toy_patients, cfg):
    """What the API needs: one patient sent alone is treated like the same patient in a batch."""
    batch = build_features(toy_patients, cfg)
    alone = build_features(toy_patients.iloc[[7]], cfg)
    pd.testing.assert_frame_equal(alone, batch.iloc[[7]])


def test_build_features_on_its_own_output_changes_nothing(toy_patients, cfg):
    once = build_features(toy_patients, cfg)
    pd.testing.assert_frame_equal(once, build_features(once, cfg))


def test_build_features_makes_mutation_columns_binary(toy_patients, cfg):
    out = build_features(toy_patients, cfg)
    _, _, mutation = split_columns(toy_patients.columns, cfg)
    assert set(np.unique(out[mutation].to_numpy())) <= {0, 1}


# ---------------------------------------------------------------- select_frequent_mutations


def test_a_gene_mutated_in_exactly_5_percent_is_kept(cfg):
    X = pd.DataFrame({
        "rare_mut": ["A1B"] * 4 + ["0"] * 96,      # 4%  -> dropped
        "edge_mut": ["C2D"] * 5 + ["0"] * 95,      # 5%  -> kept (threshold included)
        "common_mut": ["E3F"] * 50 + ["0"] * 50,   # 50% -> kept, listed first
    })
    assert select_frequent_mutations(X, cfg=cfg) == ["common_mut", "edge_mut"]


def test_select_frequent_mutations_accepts_flags_that_are_already_binary(cfg):
    X = pd.DataFrame({"a_mut": [1] * 10 + [0] * 10, "b_mut": [0] * 20})
    assert select_frequent_mutations(X, cfg=cfg) == ["a_mut"]


def test_select_frequent_mutations_depends_only_on_the_rows_it_receives(cfg):
    """A gene mutated only in the second half is rare in the first half (the 'train' rows)."""
    X = pd.DataFrame({"late_mut": ["0"] * 50 + ["X1Y"] * 50})
    assert select_frequent_mutations(X.iloc[:50], cfg=cfg) == []
    assert select_frequent_mutations(X, cfg=cfg) == ["late_mut"]
