import numpy as np
import pandas as pd

from afcd_audit.audit import inject_label_noise, noise_detection, review_queue
from afcd_audit.evaluate import (
    cluster_bootstrap_ci,
    evaluate,
    macro_f1_metric,
    make_splits,
    oof_proba,
    stack,
)
from afcd_audit.models import build_model


def _encoded(ds):
    classes = np.array(sorted(ds.y.unique()))
    return classes, np.searchsorted(classes, ds.y.to_numpy()), ds.subcategory.to_numpy()


def test_subcategory_split_never_shares_a_group_between_train_and_test(dataset):
    _, y, groups = _encoded(dataset)
    for train, test in make_splits("subcategory", y, groups, n_splits=4, seed=1):
        assert not set(groups[train]) & set(groups[test])


def test_group_splitter_is_deterministic_balanced_and_seed_dependent(dataset):
    _, y, groups = _encoded(dataset)
    first = make_splits("subcategory", y, groups, n_splits=4, seed=7)
    again = make_splits("subcategory", y, groups, n_splits=4, seed=7)
    other = make_splits("subcategory", y, groups, n_splits=4, seed=8)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, again, strict=True))
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(first, other, strict=True))
    sizes = [len(te) for _, te in first]
    assert max(sizes) - min(sizes) <= 0.2 * np.mean(sizes)


def test_every_row_is_tested_exactly_once(dataset):
    _, y, groups = _encoded(dataset)
    for scheme in ("random", "subcategory"):
        seen = np.concatenate([te for _, te in make_splits(scheme, y, groups, 4, 0)])
        assert sorted(seen) == list(range(len(y)))


def test_oof_probabilities_are_a_distribution_even_when_a_class_is_missing_from_a_fold(dataset):
    classes, y, groups = _encoded(dataset)
    splits = make_splits("subcategory", y, groups, 4, 0)
    proba = oof_proba(
        lambda: build_model("rf", "zero", n_jobs=1), dataset.X, y, splits, len(classes)
    )
    assert proba.shape == (len(y), len(classes))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_models_beat_chance_on_separable_synthetic_data(dataset):
    classes, y, groups = _encoded(dataset)
    df, probas = evaluate(
        lambda s: build_model("rf", "zero", seed=s, n_jobs=1),
        dataset.X,
        y,
        groups,
        len(classes),
        "random",
        n_repeats=2,
        n_splits=4,
    )
    assert df["accuracy"].min() > 0.8
    yy, pp = stack(y, probas)
    assert len(yy) == 2 * len(y) and pp.shape[0] == len(yy)


def test_evaluation_is_deterministic_for_a_fixed_seed(dataset):
    classes, y, groups = _encoded(dataset)

    def run():
        return evaluate(
            lambda s: build_model("rf", "zero", seed=s, n_jobs=1),
            dataset.X,
            y,
            groups,
            len(classes),
            "random",
            n_repeats=1,
            n_splits=4,
            seed=3,
        )[0]

    pd.testing.assert_frame_equal(run(), run())


def test_cluster_bootstrap_interval_contains_the_point_estimate(dataset):
    classes, y, groups = _encoded(dataset)
    proba = np.eye(len(classes))[y] * 0.9 + 0.1 / len(classes)
    lo, hi = cluster_bootstrap_ci(y, proba, groups, macro_f1_metric(len(classes)), n_boot=200)
    assert lo <= 1.0 <= hi + 1e-9


def test_noise_injection_flips_exact_count_and_always_changes_the_label():
    y = np.repeat(np.arange(4), 25)
    noisy, flipped = inject_label_noise(y, 0.10, 4, np.random.default_rng(0))
    assert flipped.sum() == 10
    assert (noisy[flipped] != y[flipped]).all()
    assert (noisy[~flipped] == y[~flipped]).all()


def test_noise_detection_ranks_flipped_labels_above_chance(dataset):
    classes, y, groups = _encoded(dataset)
    res = noise_detection(
        lambda s: build_model("rf", "zero", seed=s, n_jobs=1),
        dataset.X,
        y,
        groups,
        len(classes),
        rates=(0.10,),
        seeds=(0,),
        n_splits=4,
    )
    row = res.iloc[0]
    assert row["auroc"] > 0.9
    assert row["precision_at_k"] > 3 * row["chance_precision"]


def test_review_queue_lists_only_disagreements_sorted_by_margin(dataset):
    classes, y, _ = _encoded(dataset)
    proba = np.eye(len(classes))[y].copy()
    proba[0] = np.eye(len(classes))[(y[0] + 1) % len(classes)]
    queue = review_queue(dataset.meta, y, proba, classes)
    assert len(queue) == 1
    assert queue.loc[0, "key"] == dataset.meta.loc[0, "key"]
    assert queue["margin"].is_monotonic_decreasing
