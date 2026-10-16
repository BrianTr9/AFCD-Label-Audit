"""Classification, calibration and selective-prediction metrics on integer-encoded labels."""

from __future__ import annotations

import numpy as np


def confusion(y: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    return np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)


def macro_f1(cm: np.ndarray) -> float:
    """Unweighted mean F1 over classes that occur in the ground truth."""
    return float(per_class_f1(cm)[cm.sum(axis=1) > 0].mean())


def weighted_f1(cm: np.ndarray) -> float:
    support = cm.sum(axis=1)
    return float((per_class_f1(cm) * support).sum() / support.sum())


def balanced_accuracy(cm: np.ndarray) -> float:
    return float(per_class_recall(cm)[cm.sum(axis=1) > 0].mean())


def accuracy(cm: np.ndarray) -> float:
    return float(np.diag(cm).sum() / cm.sum())


def top_k_accuracy(y: np.ndarray, proba: np.ndarray, k: int = 3) -> float:
    """Ties count against the model, so 0/1 leaf probabilities cannot inflate the score."""
    true_p = proba[np.arange(len(y)), y]
    rank = (proba >= true_p[:, None]).sum(axis=1) - 1
    return float((rank < k).mean())


def nll(y: np.ndarray, proba: np.ndarray, eps: float = 1e-6) -> float:
    return float(-np.log(np.clip(proba[np.arange(len(y)), y], eps, 1.0)).mean())


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(ece)


def reliability_bins(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Rows of (mean confidence, accuracy, count) for non-empty confidence bins."""
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = [
        (conf[bins == b].mean(), correct[bins == b].mean(), (bins == b).sum())
        for b in range(n_bins)
        if (bins == b).any()
    ]
    return np.array(rows)


def summarize(y: np.ndarray, proba: np.ndarray) -> dict:
    k = proba.shape[1]
    cm = confusion(y, proba.argmax(axis=1), k)
    return {
        "accuracy": accuracy(cm),
        "balanced_accuracy": balanced_accuracy(cm),
        "macro_f1": macro_f1(cm),
        "weighted_f1": weighted_f1(cm),
        "top3_accuracy": top_k_accuracy(y, proba, 3),
        "nll": nll(y, proba),
        "ece": expected_calibration_error(y, proba),
    }


def risk_coverage(correct: np.ndarray, conf: np.ndarray):
    """Accuracy of the most confident c% of predictions, for every coverage level c."""
    order = np.argsort(-conf, kind="stable")
    n = np.arange(1, len(conf) + 1)
    acc_at = np.cumsum(correct[order]) / n
    return n / len(conf), acc_at


def aurc(correct: np.ndarray, conf: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    _, acc_at = risk_coverage(correct, conf)
    return float((1.0 - acc_at).mean())


def coverage_at_accuracy(correct: np.ndarray, conf: np.ndarray, target: float) -> float:
    """Largest fraction of items that can be auto-labelled while keeping accuracy >= target."""
    coverage, acc_at = risk_coverage(correct, conf)
    ok = np.flatnonzero(acc_at >= target)
    return float(coverage[ok.max()]) if ok.size else 0.0


def threshold_at_accuracy(correct: np.ndarray, conf: np.ndarray, target: float) -> float:
    """Smallest confidence that still yields accuracy >= target above it; > 1 if unreachable."""
    order = np.argsort(-conf, kind="stable")
    _, acc_at = risk_coverage(correct, conf)
    ok = np.flatnonzero(acc_at >= target)
    return float(conf[order][ok.max()]) if ok.size else 1.01
