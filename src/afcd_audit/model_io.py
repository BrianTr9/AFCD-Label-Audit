"""Persist a trained model with provenance, and predict group suggestions for new foods."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .labels import label


def save_model(path: str | Path, pipeline, classes, feature_names, meta: dict) -> None:
    payload = {
        "pipeline": pipeline,
        "classes": list(classes),
        "feature_names": list(feature_names),
        "meta": {**meta, "sklearn": sklearn.__version__},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)


def load_model(path: str | Path) -> dict:
    """Only load artefacts you trained yourself: joblib files are pickles and can run arbitrary code."""
    return joblib.load(path)


def align_features(df: pd.DataFrame, feature_names) -> tuple[pd.DataFrame, list[str]]:
    """Normalise column whitespace and reindex to the training columns; absent nutrients become NaN."""
    df = df.copy()
    df.columns = [" ".join(str(c).split()) for c in df.columns]
    unknown = [c for c in df.columns if c not in set(feature_names)]
    return df.reindex(columns=list(feature_names)).astype(float), unknown


def suggest(artifact: dict, df: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    X, _ = align_features(df, artifact["feature_names"])
    proba = artifact["pipeline"].predict_proba(X)
    classes = np.asarray(artifact["classes"])[artifact["pipeline"].classes_]
    top_k = min(top_k, proba.shape[1])
    order = np.argsort(-proba, axis=1)[:, :top_k]
    out = pd.DataFrame(index=df.index)
    for r in range(top_k):
        out[f"suggestion_{r + 1}"] = [label(classes[i]) for i in order[:, r]]
        out[f"probability_{r + 1}"] = proba[np.arange(len(df)), order[:, r]]
    threshold = artifact["meta"].get("review_threshold", 1.01)
    out["needs_review"] = out["probability_1"] < threshold
    return out
