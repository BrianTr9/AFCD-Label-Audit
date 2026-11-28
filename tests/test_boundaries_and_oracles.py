"""Boundary-value, tight-oracle and metamorphic tests.

These target behaviour that earlier tests only exercised with weak assertions (existence checks,
tautologies such as ``lo <= 1 <= hi``) or never at a boundary. Each test names the fault it guards.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import make_raw, write_workbook

from afcd_audit import metrics as M
from afcd_audit.audit import review_queue
from afcd_audit.benchmark import Config, run_all, single_split_baseline
from afcd_audit.cli import main
from afcd_audit.data import build_dataset, load_dataset
from afcd_audit.evaluate import cluster_bootstrap_ci, make_splits, oof_proba
from afcd_audit.labels import label
from afcd_audit.model_io import align_features, load_model, suggest
from afcd_audit.models import build_model
from afcd_audit.preprocess import log1p_nonneg


class StubPipeline:
    """Test double: canned probabilities and a chosen ``classes_`` (no fitting involved)."""

    def __init__(self, proba, classes_):
        self._proba = np.asarray(proba, dtype=float)
        self.classes_ = np.asarray(classes_)

    def predict_proba(self, X):
        return np.repeat(self._proba[:1], len(X), axis=0)


def _stub_artifact(proba, pipeline_classes, classes, **meta):
    return {
        "pipeline": StubPipeline(proba, pipeline_classes),
        "classes": classes,
        "feature_names": ["a"],
        "meta": meta,
    }


def _encoded(ds):
    classes = np.array(sorted(ds.y.unique()))
    return classes, np.searchsorted(classes, ds.y.to_numpy()), ds.subcategory.to_numpy()


# ---- needs_review: the automation-bias guard --------------------------------------------------


def test_needs_review_boundary_is_strict_at_the_threshold():
    """Fault: `<` mutated to `<=` would flag foods whose confidence equals the threshold exactly."""
    df = pd.DataFrame({"a": [1.0]})
    proba, classes = [[0.7, 0.2, 0.1]], ["10", "11", "12"]
    at = suggest(_stub_artifact(proba, [0, 1, 2], classes, review_threshold=0.7), df)
    above = suggest(
        _stub_artifact(proba, [0, 1, 2], classes, review_threshold=np.nextafter(0.7, 1.0)), df
    )
    assert at["probability_1"].iloc[0] == 0.7
    assert not at["needs_review"].iloc[0]  # confidence == threshold is accepted
    assert above["needs_review"].iloc[0]  # just below the threshold is flagged


def test_artifact_without_a_threshold_sends_every_food_to_review():
    """Fault: a missing/ignored threshold silently disabling abstention."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    out = suggest(_stub_artifact([[0.998, 0.001, 0.001]], [0, 1, 2], ["10", "11", "12"]), df)
    assert out["needs_review"].tolist() == [True, True, True]


def test_suggestions_use_pipeline_class_order_to_pick_labels():
    """The model may have seen only some classes; labels must follow `pipeline.classes_`."""
    df = pd.DataFrame({"a": [1.0]})
    artifact = _stub_artifact([[0.6, 0.4]], [2, 0], ["10", "11", "12"], review_threshold=0.0)
    out = suggest(artifact, df, top_k=2)
    assert out["suggestion_1"].iloc[0] == label("12")
    assert out["suggestion_2"].iloc[0] == label("10")
    assert out["probability_1"].iloc[0] == pytest.approx(0.6)
    assert out["probability_2"].iloc[0] == pytest.approx(0.4)


def test_top_k_larger_than_the_number_of_classes_is_clamped():
    """Fault: IndexError when a model knows fewer classes than the requested shortlist."""
    df = pd.DataFrame({"a": [1.0]})
    artifact = _stub_artifact([[0.7, 0.3]], [0, 1], ["10", "11"], review_threshold=0.0)
    out = suggest(artifact, df, top_k=3)
    assert [c for c in out.columns if c.startswith("suggestion_")] == [
        "suggestion_1",
        "suggestion_2",
    ]
    assert out["suggestion_1"].iloc[0] == label("10")


def test_train_threshold_equals_the_out_of_fold_threshold_for_the_requested_accuracy(tmp_path, raw):
    """Fault: threshold derived from the wrong quantity (e.g. 1 - confidence) but still stored."""
    xlsx = write_workbook(raw, tmp_path / "afcd.xlsx")
    model_path = tmp_path / "m.joblib"
    name, target = "Logistic regression C=0.1", 0.9
    argv = ["train", "--data", str(xlsx), "--model", name, "--out", str(model_path)]
    assert main([*argv, "--target-accuracy", str(target), "--seed", "0"]) == 0
    meta = load_model(model_path)["meta"]

    # Independent recomputation of the out-of-fold evidence the threshold must come from.
    from afcd_audit.benchmark import CONFIGS

    cfg = {c.name: c for c in CONFIGS}[name]
    ds = load_dataset(xlsx)
    classes, y, groups = _encoded(ds)
    proba = oof_proba(
        lambda: cfg.build(0), ds.X, y, make_splits("random", y, groups, 5, 0), len(classes)
    )
    correct, conf = proba.argmax(axis=1) == y, proba.max(axis=1)

    assert meta["review_threshold"] == pytest.approx(M.threshold_at_accuracy(correct, conf, target))
    assert meta["review_target_accuracy"] == target
    kept = conf >= meta["review_threshold"]
    assert meta["oof_coverage_at_threshold"] == pytest.approx(kept.mean())
    assert correct[kept].mean() >= target  # the promise the threshold makes


# ---- out-of-fold probabilities and audit ordering ----------------------------------------------


def test_oof_probabilities_land_in_the_columns_of_the_classes_the_model_saw(dataset):
    """Fault: remapping fold-local classes to the wrong global columns (sum is still 1)."""
    classes, y, _ = _encoded(dataset)
    idx = np.arange(len(y))
    seen = np.isin(y, [0, 2])  # classes 1 and 3 are absent from this fold's training data
    train, test = idx[seen & (idx % 2 == 0)], idx[seen & (idx % 2 == 1)]
    proba = oof_proba(
        lambda: build_model("logreg", "zero"), dataset.X, y, [(train, test)], len(classes)
    )
    assert (proba[test][:, [1, 3]] == 0).all()
    assert np.allclose(proba[test].sum(axis=1), 1.0)
    assert set(proba[test].argmax(axis=1)) <= {0, 2}
    assert (proba[test].argmax(axis=1) == y[test]).mean() > 0.75
    assert (proba[np.setdiff1d(idx, test)] == 0).all()  # untouched rows stay zero


def test_review_queue_is_ordered_by_decreasing_margin(dataset):
    """Fault: ascending sort puts the least contradictory entries first (needs >= 3 rows)."""
    classes, y, _ = _encoded(dataset)
    k = len(classes)
    proba = np.eye(k)[y].copy()
    for row, p_assigned in ((0, 0.0), (1, 0.45), (2, 0.2)):
        proba[row] = 0.0
        proba[row, y[row]] = p_assigned
        proba[row, (y[row] + 1) % k] = 1.0 - p_assigned
    queue = review_queue(dataset.meta, y, proba, classes)
    keys = dataset.meta["key"]
    assert queue["key"].tolist() == [keys[0], keys[2], keys[1]]
    assert queue["margin"].tolist() == pytest.approx([1.0, 0.6, 0.1])


# ---- statistics ---------------------------------------------------------------------------------


def test_cluster_bootstrap_interval_has_the_width_of_a_95_percent_interval():
    """Fault: wrong percentile levels. The mean of n Bernoulli(0.5) draws has a known spread."""
    rng = np.random.default_rng(1)
    n = 400
    p = rng.integers(0, 2, n).astype(float)
    proba, y = np.column_stack([p, 1 - p]), np.zeros(n, dtype=int)

    def mean_metric(_y, pp):
        return pp[:, 0].mean()

    lo, hi = cluster_bootstrap_ci(y, proba, np.arange(n), mean_metric, n_boot=3000, seed=0)
    expected_width = 2 * 1.96 * p.std() / np.sqrt(n)
    assert lo < p.mean() < hi
    assert (hi - lo) == pytest.approx(expected_width, rel=0.06)


def test_single_split_baseline_holds_out_about_fifteen_percent(dataset):
    """Fault: wrong validation/test proportions in the 70/15/15 reference protocol."""
    res = single_split_baseline(dataset)
    assert res["n_test"] == pytest.approx(0.15 * len(dataset.X), abs=1.5)
    assert res["accuracy"] > 0.8
    assert res["correct"] / res["n_test"] == pytest.approx(res["accuracy"])


# ---- run_all: model selection and paired comparison ---------------------------------------------


def test_run_all_selects_the_best_eligible_model_and_pairs_it_with_the_others(tmp_path, raw):
    """Faults: `max` mutated to `min`; paired-bootstrap branch never executed."""
    bad = "Bad: RF on missingness mask only"
    rf, hgb = "Random forest (zero-fill)", "Hist. gradient boosting (native NaN)"
    configs = [
        Config(rf, "rf", kwargs={"n_jobs": 1}),
        Config(bad, "rf", "mask_only", {"n_jobs": 1}),
        Config(hgb, "hgb", "native"),
    ]
    res = run_all(
        write_workbook(raw, tmp_path / "afcd.xlsx"),
        tmp_path / "out",
        n_repeats=1,
        n_splits=4,
        n_boot=20,
        noise_seeds=1,
        configs=configs,
        log=lambda _: None,
    )
    bench = pd.DataFrame(res["benchmark"])
    mean_f1 = bench.groupby("config")["macro_f1"].mean()
    primary = res["primary_model"]["name"]

    assert primary == mean_f1.idxmax()
    assert primary != bad and mean_f1[bad] < mean_f1[primary] - 0.2
    assert res["primary_model"]["mean_macro_f1_over_schemes"] == pytest.approx(mean_f1[primary])

    paired = pd.DataFrame(res["paired_vs_primary"])
    assert set(paired["versus"]) == {rf, hgb} - {primary}
    assert sorted(paired["scheme"]) == ["random", "subcategory"]
    assert (paired["primary"] == primary).all()
    assert (paired["ci_lo"] <= paired["ci_hi"]).all()


# ---- data cleaning boundaries -------------------------------------------------------------------


def _raw_with_group_sizes(sizes: dict[str, int]) -> pd.DataFrame:
    full = make_raw(n_groups=6, per_group=40, tiny=False)
    prefix = full["Classification"].astype(str).str[:2]
    parts = [full[prefix == p].head(n) for p, n in sizes.items()]
    return pd.concat(parts, ignore_index=True)


def test_groups_are_kept_from_seven_foods_and_dropped_at_six():
    """Boundary value analysis on the documented `min_class_size = 7` (6 | 7 | 8)."""
    raw = _raw_with_group_sizes({"10": 40, "11": 40, "14": 6, "15": 7})
    default = build_dataset(raw)
    assert default.summary["out_of_scope_groups"] == ["14"]
    assert set(default.y) == {"10", "11", "15"}
    assert (default.y == "15").sum() == 7

    assert build_dataset(raw, min_class_size=6).summary["out_of_scope_groups"] == []
    assert build_dataset(raw, min_class_size=8).summary["out_of_scope_groups"] == ["14", "15"]


def test_log1p_clips_negative_amounts_instead_of_producing_nan():
    """Equivalence class: negative input (assay artefact) must not yield NaN or -inf."""
    out = log1p_nonneg(np.array([[-5.0, 0.0, 3.0, np.nan]]))
    assert out[0, :3].tolist() == pytest.approx([0.0, 0.0, np.log(4.0)])
    assert np.isnan(out[0, 3])


# ---- predict-time robustness (malformed or unusual input) --------------------------------------


@pytest.fixture
def fitted_artifact(dataset):
    y = dataset.y.astype("category").cat.codes.to_numpy()
    return {
        "pipeline": build_model("logreg", "zero").fit(dataset.X, y),
        "classes": sorted(dataset.y.unique()),
        "feature_names": list(dataset.X.columns),
        "meta": {"review_threshold": 0.9},
    }


def test_foods_with_no_known_nutrients_still_get_valid_suggestions(fitted_artifact, dataset):
    n_classes = len(fitted_artifact["classes"])
    all_missing = pd.DataFrame(np.nan, index=[0, 1], columns=dataset.X.columns)
    unknown_only = pd.DataFrame({"Mystery compound (mg)": [1.0, 2.0]})
    for frame in (all_missing, unknown_only):
        out = suggest(fitted_artifact, frame)
        assert len(out) == 2
        assert out["probability_1"].between(1 / n_classes, 1.0).all()
        assert (out["probability_1"] >= out["probability_2"]).all()


def test_non_numeric_nutrient_values_are_rejected_not_silently_coerced(dataset):
    bad = pd.DataFrame({dataset.X.columns[0]: ["n/a"]})
    with pytest.raises(ValueError):
        align_features(bad, list(dataset.X.columns))


# ---- metamorphic relations -----------------------------------------------------------------------


def test_metrics_are_invariant_to_the_order_of_rows():
    """MR (permutation/invariance): shuffling foods must not change any aggregate metric."""
    rng = np.random.default_rng(3)
    k, n = 5, 300
    y = rng.integers(0, k, n)
    proba = rng.dirichlet(np.ones(k), n)
    base = M.summarize(y, proba)
    order = rng.permutation(n)
    shuffled = M.summarize(y[order], proba[order])
    assert shuffled == pytest.approx(base)


def test_suggestions_do_not_depend_on_the_column_order_of_the_input(fitted_artifact, dataset):
    """MR (invariance): CSV columns may arrive in any order; align_features must restore it."""
    frame = dataset.X.head(6)
    reordered = frame[list(reversed(frame.columns))]
    pd.testing.assert_frame_equal(
        suggest(fitted_artifact, frame), suggest(fitted_artifact, reordered)
    )
