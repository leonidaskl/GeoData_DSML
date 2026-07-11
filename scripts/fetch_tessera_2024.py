"""Fetch TESSERA-2024 features (128-D) for the AlphaEarth-valid subset of
the labels CSV. Stratified subsample by label to fit within disk budget on E:.

Usage:
    python scripts/fetch_tessera_2024.py            # 7000 stratified points
    python scripts/fetch_tessera_2024.py --n 5000   # smaller, faster

Output:
    data/tessera_2024_features.npz
        X        (n, 128)  float32 -- TESSERA features at row indices subset_idx
        subset_idx (n,)    int32   -- indices into the original labels CSV
        valid    (n,)      bool    -- True if TESSERA-2024 gave non-NaN features
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.tessera_features import fetch_features_for_points  # noqa: E402

LABELS_CSV = REPO_ROOT / "data" / "labels_2024_n1000_s300_with_biome.csv"
AE_NPZ = REPO_ROOT / "data" / "alphaearth_stack.npz"
PATCH_SIZE = 30


def main(n_total: int, max_workers: int) -> None:
    labels = pd.read_csv(LABELS_CSV).reset_index(drop=True)
    ae = np.load(AE_NPZ)
    ae_valid = ae["valid"]
    print(f"Labels: {len(labels):,}  AE-valid: {ae_valid.sum():,}")

    # Restrict to AlphaEarth-valid rows: no point fetching TESSERA where AE failed.
    pool = labels[ae_valid].copy()
    pool["_orig_idx"] = np.where(ae_valid)[0]
    print(f"Pool (AE-valid): {len(pool):,}")

    # Stratified subsample by label class.
    per_class = max(1, n_total // pool["label"].nunique())
    parts = [g.sample(min(len(g), per_class), random_state=42)
             for _, g in pool.groupby("label")]
    subset = pd.concat(parts, ignore_index=True)
    print(f"Subsample: {len(subset):,} rows ({per_class}/class, stratified)")
    print(f"Per-class counts:\n{subset['label'].value_counts().sort_index().to_string()}")

    print(f"\nFetching TESSERA-2024 (128-D, patch={PATCH_SIZE}x{PATCH_SIZE} px) ...")
    print("Cache retained on disk (delete_after=False) -- enable with the "
          "--stream flag if disk is tight.")
    t0 = time.time()
    X = fetch_features_for_points(
        subset[["lon", "lat"]],
        years=2024,
        verbose=True,
        max_workers=max_workers,
        patch_size=PATCH_SIZE,
        delete_after=args.stream,
    )
    elapsed = time.time() - t0
    print(f"\nFetch completed in {elapsed/60:.1f} min ({elapsed/len(subset):.2f} s/point)")

    valid = ~np.isnan(X).any(axis=1)
    print(f"Valid: {valid.sum():,}/{len(subset):,} ({100*valid.mean():.1f}%)")

    out = REPO_ROOT / "data" / "tessera_2024_features.npz"
    np.savez_compressed(
        out,
        X=X.astype(np.float32),
        subset_idx=subset["_orig_idx"].astype(np.int32).to_numpy(),
        y=subset["label"].astype(np.int8).to_numpy(),
        biome=subset["biome"].to_numpy(),
        lon=subset["lon"].to_numpy(),
        lat=subset["lat"].to_numpy(),
        valid=valid,
    )
    print(f"\nWrote {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=7000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--stream", action="store_true",
                   help="Delete each tile from disk after extracting its features. "
                        "Use this if disk space is tight; otherwise the cache is "
                        "kept so re-runs are instant.")
    args = p.parse_args()
    main(args.n, args.workers)
