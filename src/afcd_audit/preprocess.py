"""Leakage-safe preprocessing steps, designed to be fitted inside cross-validation folds."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class ObservedVarianceFilter(BaseEstimator, TransformerMixin):
    """Drop columns with fewer than `min_distinct` distinct observed (non-NaN) training values."""

    def __init__(self, min_distinct: int = 2):
        self.min_distinct = min_distinct

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        distinct = np.array([np.unique(col[~np.isnan(col)]).size for col in arr.T])
        self.keep_ = distinct >= self.min_distinct
        if not self.keep_.any():
            raise ValueError("No column has enough distinct observed values")
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = getattr(
                self, "feature_names_in_", [f"x{i}" for i in range(self.n_features_in_)]
            )
        return np.asarray(input_features, dtype=object)[self.keep_]


def log1p_nonneg(X):
    """log(1 + x) for non-negative nutrient amounts spanning ~7 orders of magnitude; keeps NaN."""
    return np.log1p(np.clip(X, 0.0, None))


def missing_mask(X):
    """1.0 where a nutrient was not reported for the food, else 0.0."""
    return np.isnan(np.asarray(X, dtype=float)).astype(float)


def missing_mask_names(transformer, input_features):
    return np.asarray([f"{name}__missing" for name in input_features], dtype=object)
