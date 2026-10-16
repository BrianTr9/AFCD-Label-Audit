"""Load and clean the AFCD Release 3 nutrient workbook."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SHEET = "All solids & liquids per 100 g"
HEADER_ROW = 2
KEY, CODE, DERIVATION, NAME = "Public Food Key", "Classification", "Derivation", "Food Name"


@dataclass
class Dataset:
    """Cleaned feature matrix plus the rows excluded for having too few examples."""

    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    X_out: pd.DataFrame
    y_out: pd.Series
    meta_out: pd.DataFrame
    summary: dict

    @property
    def subcategory(self) -> pd.Series:
        """3-digit classification prefix; items sharing it are close relatives (e.g. apple varieties)."""
        return self.meta["code"].str[:3]


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path: str | Path) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=SHEET, header=HEADER_ROW)


def build_dataset(raw: pd.DataFrame, min_class_size: int = 7) -> Dataset:
    """Derive the 2-digit food-group target and clean the nutrient matrix.

    Missing values are kept as NaN: whether to impute is a modelling decision (see models.py).
    """
    code = raw[CODE].astype(str).str.strip()
    if not code.str.fullmatch(r"\d{5}").all():
        raise ValueError("Classification codes must be 5-digit strings")

    feature_cols = [c for c in raw.select_dtypes("number").columns if c != CODE]
    group = code.str[:2].rename("food_group")
    X_all = raw[feature_cols].astype(float)
    X_all.columns = [" ".join(str(c).split()) for c in feature_cols]
    if X_all.columns.duplicated().any():
        raise ValueError("Feature names collide after whitespace normalisation")
    meta_all = pd.DataFrame(
        {"key": raw[KEY], "code": code, "derivation": raw[DERIVATION], "name": raw[NAME]}
    )

    counts = group.value_counts()
    small = sorted(counts[counts < min_class_size].index)
    out = group.isin(small)

    X_in, y_in, meta_in = X_all[~out], group[~out], meta_all[~out]
    dup = X_in.duplicated()
    row_hash = pd.util.hash_pandas_object(X_in, index=False)
    repeated = X_in.duplicated(keep=False)
    conflicts = int(y_in[repeated].groupby(row_hash[repeated]).nunique().gt(1).sum())

    def tidy(obj):
        return obj.reset_index(drop=True)

    keep = ~dup
    summary = {
        "n_raw": int(len(raw)),
        "n_numeric_columns": len(feature_cols),
        "out_of_scope_groups": small,
        "n_out_of_scope": int(out.sum()),
        "n_duplicates_dropped": int(dup.sum()),
        "duplicate_label_conflicts": conflicts,
        "n_rows": int(keep.sum()),
        "n_groups": int(y_in[keep].nunique()),
    }
    return Dataset(
        X=tidy(X_in[keep]),
        y=tidy(y_in[keep]),
        meta=tidy(meta_in[keep]),
        X_out=tidy(X_all[out]),
        y_out=tidy(group[out]),
        meta_out=tidy(meta_all[out]),
        summary=summary,
    )


def load_dataset(path: str | Path, min_class_size: int = 7) -> Dataset:
    return build_dataset(load_raw(path), min_class_size=min_class_size)
