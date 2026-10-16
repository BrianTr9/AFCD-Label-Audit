"""Model zoo: every model is a full pipeline so that preprocessing is fitted on training folds only."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .preprocess import ObservedVarianceFilter, log1p_nonneg, missing_mask, missing_mask_names

# How missing nutrient values are presented to the model:
#   zero      - impute 0 ("not reported" = negligible)
#   zero_mask - impute 0 and append a "was missing" indicator per column
#   native    - leave NaN to tree models that learn a default split direction
#   mask_only - ONLY the missingness pattern (diagnostic: how much label signal is in it?)
MISSING_STRATEGIES = ("zero", "zero_mask", "native", "mask_only")
SCALED_MODELS = {"logreg", "knn"}
NATIVE_NAN_MODELS = {"dt", "rf", "hgb"}


def _estimator(name: str, seed: int, n_jobs: int, logreg_c: float = 1.0):
    if name == "majority":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegression(C=logreg_c, max_iter=3000, class_weight="balanced")
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, weights="distance")
    if name == "dt":
        return DecisionTreeClassifier(random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=n_jobs)
    if name == "rf_bal":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=n_jobs
        )
    if name == "et":
        return ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=n_jobs)
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed
        )
    raise ValueError(f"Unknown model: {name}")


def build_model(
    name: str, missing: str = "zero", seed: int = 0, n_jobs: int = -1, logreg_c: float = 1.0
) -> Pipeline:
    if missing not in MISSING_STRATEGIES:
        raise ValueError(f"Unknown missing strategy: {missing}")
    if missing == "native" and name not in NATIVE_NAN_MODELS:
        raise ValueError(f"{name} cannot handle NaN natively")

    steps: list = [("filter", ObservedVarianceFilter())]
    if missing == "mask_only":
        steps.append(
            ("mask", FunctionTransformer(missing_mask, feature_names_out=missing_mask_names))
        )
    elif missing in ("zero", "zero_mask"):
        steps.append(
            (
                "impute",
                SimpleImputer(
                    strategy="constant", fill_value=0.0, add_indicator=missing == "zero_mask"
                ),
            )
        )
    if name in SCALED_MODELS:
        steps += [
            ("log1p", FunctionTransformer(log1p_nonneg, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    steps.append(("model", _estimator(name, seed, n_jobs, logreg_c)))
    return Pipeline(steps)
