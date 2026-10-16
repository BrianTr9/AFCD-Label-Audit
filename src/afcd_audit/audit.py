"""Label auditing: rank database entries whose assigned group disagrees with the model, and validate it."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .evaluate import make_splits, oof_proba
from .labels import label


def review_queue(
    meta: pd.DataFrame, y: np.ndarray, proba: np.ndarray, classes: np.ndarray
) -> pd.DataFrame:
    """Entries whose out-of-fold prediction differs from the assigned group, most contradictory first."""
    rows = np.arange(len(y))
    pred = proba.argmax(axis=1)
    queue = pd.DataFrame(
        {
            "key": meta["key"].to_numpy(),
            "food_name": meta["name"].to_numpy(),
            "derivation": meta["derivation"].to_numpy(),
            "assigned": [label(classes[i]) for i in y],
            "predicted": [label(classes[i]) for i in pred],
            "p_assigned": proba[rows, y],
            "p_predicted": proba[rows, pred],
        }
    )
    queue["margin"] = queue["p_predicted"] - queue["p_assigned"]
    return queue[pred != y].sort_values("margin", ascending=False).reset_index(drop=True)


def inject_label_noise(y: np.ndarray, rate: float, n_classes: int, rng: np.random.Generator):
    """Reassign `rate` of the labels uniformly to a different class; returns (noisy labels, flipped mask)."""
    n_flip = int(round(rate * len(y)))
    idx = rng.choice(len(y), n_flip, replace=False)
    noisy = y.copy()
    noisy[idx] = (y[idx] + rng.integers(1, n_classes, size=n_flip)) % n_classes
    flipped = np.zeros(len(y), dtype=bool)
    flipped[idx] = True
    return noisy, flipped


def noise_detection(
    build: Callable[[int], object],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    rates=(0.02, 0.05, 0.10),
    seeds=(0, 1, 2),
    n_splits: int = 5,
) -> pd.DataFrame:
    """How well does 'low out-of-fold probability of the assigned label' find synthetically flipped labels?

    The model is trained on the corrupted labels, as it would be on a real database with errors.
    Natural disagreements on the uncorrupted data count as false positives, so numbers are conservative.
    """
    rows = []
    for rate in rates:
        for seed in seeds:
            rng = np.random.default_rng(1000 * seed + int(rate * 1000))
            noisy, flipped = inject_label_noise(y, rate, n_classes, rng)
            splits = make_splits("random", noisy, groups, n_splits, seed)
            proba = oof_proba(lambda s=seed: build(s), X, noisy, splits, n_classes)
            score = 1.0 - proba[np.arange(len(y)), noisy]
            k = int(flipped.sum())
            top = np.argsort(-score, kind="stable")[:k]
            flagged = proba.argmax(axis=1) != noisy
            rows.append(
                {
                    "noise_rate": rate,
                    "seed": seed,
                    "n_flipped": k,
                    "auroc": roc_auc_score(flipped, score),
                    "precision_at_k": float(flipped[top].mean()),
                    "chance_precision": k / len(y),
                    "flag_rate": float(flagged.mean()),
                    "flag_precision": float(flipped[flagged].mean()) if flagged.any() else 0.0,
                    "flag_recall": float(flagged[flipped].mean()),
                }
            )
    return pd.DataFrame(rows)
