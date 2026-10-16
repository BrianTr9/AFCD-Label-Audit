"""Synthetic AFCD-shaped data so tests run without the real workbook."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

N_NUTRIENTS = 12


def make_raw(
    n_groups: int = 4, per_group: int = 40, seed: int = 0, tiny: bool = True
) -> pd.DataFrame:
    """Groups differ in nutrient means; each group has several 3-digit sub-categories."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        center = rng.uniform(5, 50, N_NUTRIENTS)
        for i in range(per_group):
            sub = i % 4
            code = f"{10 + g}{sub}{i % 7}{i % 3}".ljust(5, "0")[:5]
            vals = np.abs(center + rng.normal(0, 2.0, N_NUTRIENTS))
            vals[rng.random(N_NUTRIENTS) < 0.25] = np.nan
            rows.append(
                [
                    f"F{g:02d}{i:04d}",
                    int(code),
                    rng.choice(["Analysed", "Recipe"]),
                    f"Food {g}-{i}",
                    *vals,
                ]
            )
    if tiny:
        rows.append(["FTINY1", 99001, "Analysed", "Rare thing", *np.full(N_NUTRIENTS, 1.0)])
    cols = [
        "Public Food Key",
        "Classification",
        "Derivation",
        "Food Name",
        *[f"Nutrient {j}\n(g)" for j in range(N_NUTRIENTS)],
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["Nutrient 0\n(g)"] = df["Nutrient 0\n(g)"].fillna(0.0)
    return df


@pytest.fixture
def raw():
    return make_raw()


def write_workbook(raw: pd.DataFrame, path):
    """Write `raw` in the AFCD layout: two junk rows above the header row."""
    sheet = "All solids & liquids per 100 g"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame([[None] * len(raw.columns)] * 2).to_excel(
            writer, sheet_name=sheet, header=False, index=False
        )
        raw.to_excel(writer, sheet_name=sheet, startrow=2, index=False)
    return path


@pytest.fixture
def dataset(raw):
    from afcd_audit.data import build_dataset

    return build_dataset(raw, min_class_size=7)
