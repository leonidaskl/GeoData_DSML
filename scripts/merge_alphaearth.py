"""Merge the three downloaded AlphaEarth-per-year CSVs into a single
(n, 192) feature matrix, aligned with the labels CSV via `row_id`.

Usage:
    python scripts/merge_alphaearth.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

YEARS = [2017, 2020, 2024]
EMBEDDING_BANDS = [f"A{i:02d}" for i in range(64)]

LABELS_CSV = REPO_ROOT / "data" / "labels_2024_n1000_s300_with_biome.csv"


def main() -> None:
    labels = pd.read_csv(LABELS_CSV).reset_index(drop=True)
    n = len(labels)
    print(f"Labels CSV: {n:,} rows")

    X = np.full((n, 64 * len(YEARS)), np.nan, dtype=np.float32)
    found_all = True

    for yi, year in enumerate(YEARS):
        # Drive sometimes appends `_n<count>` to the prefix; accept both.
        candidates = list((REPO_ROOT / "data").glob(f"alphaearth_{year}*.csv"))
        if not candidates:
            print(f"  year {year}: missing CSV in data/ ; download from Drive")
            found_all = False
            continue
        ae = pd.read_csv(candidates[0])
        print(f"  year {year}: loaded {len(ae):,} rows from {candidates[0].name}")
        # Re-index by row_id to be safe; sampleRegions can drop rows where the
        # point is outside the mosaic footprint (rare for AlphaEarth).
        ae = ae.set_index("row_id")
        for rid, row in ae.iterrows():
            vals = np.array([row[b] for b in EMBEDDING_BANDS], dtype=np.float32)
            X[int(rid), yi * 64 : (yi + 1) * 64] = vals

    valid = ~np.isnan(X).any(axis=1)
    print(f"\nValid (all years non-NaN): {valid.sum():,}/{n:,} ({100*valid.mean():.1f}%)")

    if not found_all:
        print("Not all year CSVs present yet -- output not written.")
        return

    out = REPO_ROOT / "data" / "alphaearth_stack.npz"
    np.savez_compressed(
        out,
        X=X,
        y=labels["label"].astype(np.int8).to_numpy(),
        biome=labels["biome"].to_numpy(),
        lon=labels["lon"].to_numpy(),
        lat=labels["lat"].to_numpy(),
        years=np.array(YEARS, dtype=np.int32),
        valid=valid,
    )
    print(f"\nWrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
