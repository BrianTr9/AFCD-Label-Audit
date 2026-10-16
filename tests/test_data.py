import numpy as np
import pandas as pd
import pytest
from conftest import make_raw

from afcd_audit.data import build_dataset


def test_target_is_two_digit_prefix_and_small_groups_are_excluded(raw):
    ds = build_dataset(raw, min_class_size=7)
    assert set(ds.y) == {"10", "11", "12", "13"}
    assert ds.summary["out_of_scope_groups"] == ["99"]
    assert len(ds.y_out) == 1 and ds.y_out.iloc[0] == "99"


def test_missing_values_are_preserved_not_imputed(dataset):
    assert dataset.X.isna().any().any()


def test_feature_names_are_whitespace_normalised(dataset):
    assert "Nutrient 3 (g)" in dataset.X.columns
    assert not any("\n" in c for c in dataset.X.columns)


def test_exact_duplicate_feature_rows_are_dropped(raw):
    dup = raw.iloc[[0]].copy()
    dup["Public Food Key"] = "FDUP"
    ds = build_dataset(pd.concat([raw, dup], ignore_index=True), min_class_size=7)
    assert ds.summary["n_duplicates_dropped"] == 1
    assert ds.summary["duplicate_label_conflicts"] == 0
    assert len(ds.X) == len(ds.y) == len(ds.meta)


def test_duplicate_rows_with_conflicting_labels_are_reported(raw):
    donor = raw[raw["Classification"].astype(str).str.startswith("10")].iloc[0]
    clash = donor.copy()
    clash["Classification"] = 11000
    clash["Public Food Key"] = "FCLASH"
    ds = build_dataset(
        pd.concat([raw, clash.to_frame().T], ignore_index=True).astype(
            {c: float for c in raw.columns[4:]}
        ),
        min_class_size=7,
    )
    assert ds.summary["duplicate_label_conflicts"] == 1


def test_subcategory_is_three_digit_prefix(dataset):
    assert (dataset.subcategory == dataset.meta["code"].str[:3]).all()
    assert dataset.subcategory.str.len().eq(3).all()


def test_non_five_digit_codes_are_rejected():
    bad = make_raw()
    bad.loc[0, "Classification"] = 1234
    with pytest.raises(ValueError, match="5-digit"):
        build_dataset(bad)


def test_index_is_reset_so_positional_and_label_indexing_agree(dataset):
    assert (dataset.X.index == np.arange(len(dataset.X))).all()
    assert (dataset.y.index == dataset.X.index).all()
