import numpy as np
import pytest

from afcd_audit.evaluate import macro_f1_metric, paired_bootstrap_diff, wilson_interval


def test_wilson_interval_matches_scipy_and_stays_in_bounds():
    from scipy.stats import binomtest

    ref = binomtest(219, 236).proportion_ci(confidence_level=0.95, method="wilson")
    lo, hi = wilson_interval(219, 236)
    assert lo == pytest.approx(ref.low, abs=1e-4) and hi == pytest.approx(ref.high, abs=2e-4)
    assert 0.0 <= wilson_interval(0, 10)[0] <= wilson_interval(0, 10)[1] <= 1.0
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_paired_bootstrap_detects_a_clearly_better_model():
    rng = np.random.default_rng(0)
    k, n = 4, 200
    y = rng.integers(0, k, n)
    good = np.eye(k)[y] * 0.9 + 0.025
    bad = np.full((n, k), 1 / k)
    bad[np.arange(n), (y + 1) % k] = 0.4
    bad /= bad.sum(axis=1, keepdims=True)
    point, lo, hi = paired_bootstrap_diff(
        y, good, bad, np.arange(n), macro_f1_metric(k), n_boot=200
    )
    assert point > 0.5 and lo > 0.0 and lo <= point <= hi


def test_paired_bootstrap_of_a_model_against_itself_is_zero():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([[0.8, 0.2], [0.3, 0.7]] * 3)
    point, lo, hi = paired_bootstrap_diff(y, p, p, np.arange(6), macro_f1_metric(2), n_boot=50)
    assert (point, lo, hi) == (0.0, 0.0, 0.0)
