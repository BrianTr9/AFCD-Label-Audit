"""Cross-validated evaluation with leakage-aware splits and cluster-bootstrap intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import metrics as M

# random      - stratified K-fold; a new food may have close relatives (same sub-category) in training
# subcategory - stratified group K-fold on the 3-digit code prefix; the whole sub-category is unseen,
#               i.e. a novel food type with no near-relatives in the database
SCHEMES = ("random", "subcategory")


def stratified_group_folds(
    y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Assign whole groups to folds, balancing per-class proportions and fold sizes.

    Greedy: groups are visited most class-skewed first (random tie-break); each goes to the fold that
    keeps class fractions and fold sizes most even. Implemented here instead of using scikit-learn's
    StratifiedGroupKFold because that splitter changed behaviour between releases (1.6 vs 1.9), which
    moved the reported unseen-sub-category scores by ~0.08 macro-F1. Only numpy's seeded RNG is used.
    """
    rng = np.random.default_rng(seed)
    _, y_idx = np.unique(y, return_inverse=True)
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups, n_classes = inverse.max() + 1, y_idx.max() + 1
    counts = np.zeros((n_groups, n_classes))
    np.add.at(counts, (inverse, y_idx), 1)
    totals = counts.sum(axis=0)
    ideal = counts.sum() / n_splits

    order = np.lexsort((rng.random(n_groups), -counts.std(axis=1)))
    fold_counts = np.zeros((n_splits, n_classes))
    assignment = np.empty(n_groups, dtype=int)
    for g in order:
        costs = []
        for f in range(n_splits):
            trial = fold_counts.copy()
            trial[f] += counts[g]
            class_cost = (trial / totals).std(axis=0).mean()
            size_cost = trial.sum(axis=1).std() / ideal
            costs.append(round(class_cost + size_cost, 12))
        best = np.flatnonzero(np.array(costs) == min(costs))
        choice = int(rng.choice(best))
        assignment[g] = choice
        fold_counts[choice] += counts[g]

    fold_of_row = assignment[inverse]
    rows = np.arange(len(y))
    return [(rows[fold_of_row != f], rows[fold_of_row == f]) for f in range(n_splits)]


def make_splits(scheme: str, y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 0):
    placeholder = np.zeros(len(y))
    if scheme == "random":
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        return list(cv.split(placeholder, y))
    if scheme == "subcategory":
        return stratified_group_folds(y, groups, n_splits, seed)
    raise ValueError(f"Unknown scheme: {scheme}")


def oof_proba(
    build: Callable, X: pd.DataFrame, y: np.ndarray, splits, n_classes: int
) -> np.ndarray:
    """Out-of-fold class probabilities; a class absent from a training fold gets probability 0."""
    proba = np.zeros((len(y), n_classes))
    for train, test in splits:
        model = build()
        model.fit(X.iloc[train], y[train])
        proba[np.ix_(test, model.classes_)] = model.predict_proba(X.iloc[test])
    return proba


def evaluate(
    build: Callable[[int], object],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    scheme: str,
    n_repeats: int = 3,
    n_splits: int = 5,
    seed: int = 0,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Repeat K-fold with different split/model seeds; returns per-repeat metrics and OOF probabilities."""
    rows, probas = [], []
    for r in range(n_repeats):
        splits = make_splits(scheme, y, groups, n_splits, seed + r)
        proba = oof_proba(lambda r=r: build(seed + r), X, y, splits, n_classes)
        rows.append(M.summarize(y, proba))
        probas.append(proba)
    return pd.DataFrame(rows), probas


def cluster_bootstrap_ci(
    y: np.ndarray,
    proba: np.ndarray,
    groups: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI that resamples whole groups, so correlated siblings are not treated as independent."""
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[g] for g in pick])
        stats[b] = metric(y[idx], proba[idx])
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_diff(
    y: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    groups: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """metric(A) - metric(B) on shared group resamples: (point estimate, CI low, CI high)."""
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[g] for g in pick])
        diffs[b] = metric(y[idx], proba_a[idx]) - metric(y[idx], proba_b[idx])
    point = metric(y, proba_a) - metric(y, proba_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def macro_f1_metric(n_classes: int) -> Callable[[np.ndarray, np.ndarray], float]:
    return lambda yy, pp: M.macro_f1(M.confusion(yy, pp.argmax(axis=1), n_classes))


def stack(y: np.ndarray, probas: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pool repeats so pooled accuracy / per-class recall equal the mean over repeats."""
    return np.tile(y, len(probas)), np.vstack(probas)
