"""Fetch TESSERA features (multi-year stack) for every point in a CSV.

Usage:
    # Smoke test on first 100 points
    python scripts/fetch_tessera.py data/labels_2024_n1000_s300_with_biome.csv --n 100

    # Full run (overnight)
    python scripts/fetch_tessera.py data/labels_2024_n1000_s300_with_biome.csv

Output:
    data/features_<csv_stem>.npz
        contains:
            X        (n, 384)  float32  -- stacked TESSERA features
            y        (n,)      int8     -- DW class labels
            biome    (n,)      float    -- RESOLVE BIOME_NUM, NaN if no biome
            lon, lat (n,)      float    -- coordinates
            years    (3,)      int      -- the years that were stacked
            valid    (n,)      bool     -- True if all years' features are non-NaN
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.tessera_features import fetch_features_for_points  # noqa: E402

YEARS = [2017, 2020, 2024]
PATCH_SIZE = 30  # 30x30 px = 300x300 m, matches Track A's 300m DW sampling


def main(csv_path: Path, n_subsample: int | None) -> None:
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} rows from {csv_path.name}")
    per_class = df["label"].value_counts().min()
    if n_subsample and n_subsample < len(df):
        # Stratified subsample: same #points per label class.
        per_class = max(1, n_subsample // df["label"].nunique())
        parts = [g.sample(min(len(g), per_class), random_state=42)
                 for _, g in df.groupby("label")]
        df = pd.concat(parts, ignore_index=True)
        print(f"Subsampled to {len(df):,} rows ({per_class}/class, stratified)")

    print(f"Fetching TESSERA features for years {YEARS}, patch={PATCH_SIZE}x{PATCH_SIZE} px ...")
    t0 = time.time()
    X = fetch_features_for_points(
        df[["lon", "lat"]],
        years=YEARS,
        verbose=True,
        max_workers=8,
        patch_size=PATCH_SIZE,
    )
    elapsed = time.time() - t0
    print(f"\nFetch completed in {elapsed/60:.1f} min ({elapsed/len(df):.2f} s/point average)")

    valid = ~np.isnan(X).any(axis=1)
    print(f"Valid (all-years non-NaN): {valid.sum():,}/{len(df):,} "
          f"({100*valid.mean():.1f}%)")
    print(f"Per-class valid counts (out of {per_class}):")
    print(df.loc[valid, "label"].value_counts().sort_index().to_string())

    out_path = REPO_ROOT / "data" / f"features_{csv_path.stem}.npz"
    np.savez_compressed(
        out_path,
        X=X.astype(np.float32),
        y=df["label"].astype(np.int8).to_numpy(),
        biome=df["biome"].to_numpy(),
        lon=df["lon"].to_numpy(),
        lat=df["lat"].to_numpy(),
        years=np.array(YEARS, dtype=np.int32),
        valid=valid,
    )
    print(f"\nWrote {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--n", type=int, default=None,
                   help="If set, subsample to N rows (stratified) for a smoke test")
    args = p.parse_args()
    main(args.csv, args.n)
