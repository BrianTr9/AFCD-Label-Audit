import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, top_k_accuracy_score

from afcd_audit import metrics as M


@pytest.fixture
def case():
    rng = np.random.default_rng(0)
    k, n = 5, 400
    y = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k)) + 2.0 * np.eye(k)[y]
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return y, proba, k


def test_f1_and_accuracy_match_scikit_learn(case):
    y, proba, k = case
    pred = proba.argmax(axis=1)
    cm = M.confusion(y, pred, k)
    assert M.macro_f1(cm) == pytest.approx(f1_score(y, pred, average="macro"))
    assert M.weighted_f1(cm) == pytest.approx(f1_score(y, pred, average="weighted"))
    assert M.balanced_accuracy(cm) == pytest.approx(balanced_accuracy_score(y, pred))
    assert M.accuracy(cm) == pytest.approx((pred == y).mean())


def test_top_k_matches_scikit_learn(case):
    y, proba, k = case
    assert M.top_k_accuracy(y, proba, 3) == pytest.approx(top_k_accuracy_score(y, proba, k=3))


def test_top_k_ties_do_not_inflate_the_score():
    proba = np.full((4, 4), 0.25)
    y = np.array([0, 1, 2, 3])
    assert M.top_k_accuracy(y, proba, 1) == 0.0
    assert M.top_k_accuracy(y, proba, 4) == 1.0


def test_macro_f1_ignores_classes_absent_from_ground_truth():
    cm = np.array([[3, 0, 0], [0, 2, 0], [0, 0, 0]])
    assert M.macro_f1(cm) == pytest.approx(1.0)


def test_ece_is_zero_for_perfect_and_large_for_overconfident_wrong_predictions():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0], [0, 1.0], [1.0, 0], [0, 1.0]])
    wrong = 1.0 - perfect
    assert M.expected_calibration_error(y, perfect) == pytest.approx(0.0)
    assert M.expected_calibration_error(y, wrong) == pytest.approx(1.0)


def test_nll_is_finite_when_true_class_has_zero_probability():
    assert np.isfinite(M.nll(np.array([0]), np.array([[0.0, 1.0]])))


def test_risk_coverage_and_threshold():
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([True, True, True, False, False])
    cov, acc = M.risk_coverage(correct, conf)
    assert acc.tolist() == pytest.approx([1, 1, 1, 0.75, 0.6])
    assert M.coverage_at_accuracy(correct, conf, 1.0) == pytest.approx(0.6)
    assert M.threshold_at_accuracy(correct, conf, 1.0) == pytest.approx(0.7)
    assert M.threshold_at_accuracy(np.zeros(3, dtype=bool), np.array([0.9, 0.8, 0.7]), 0.9) > 1.0
    assert M.aurc(correct, conf) == pytest.approx(np.mean([0, 0, 0, 0.25, 0.4]))


def test_reliability_bins_counts_sum_to_n(case):
    y, proba, _ = case
    assert M.reliability_bins(y, proba)[:, 2].sum() == len(y)
