"""Diagnose why so many TESSERA features come back NaN.

Loads the saved features npz, breaks down NaN by year and by class, then
inspects a few raw tiles to see the actual NaN distribution.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")

from src.tessera_features import make_tessera_client  # noqa: E402
from config import DW_CLASSES  # noqa: E402

NPZ = REPO_ROOT / "data" / "features_labels_2024_n1000_s300_with_biome.npz"

print(f"Loading {NPZ.name} ...")
data = np.load(NPZ, allow_pickle=True)
X = data["X"]                # (n, 384)  -- 3 years x 128
y = data["y"]
years = data["years"].tolist()
lon = data["lon"]
lat = data["lat"]
print(f"X shape: {X.shape}, years: {years}")
print(f"X overall: {(~np.isnan(X).any(axis=1)).sum()}/{len(X)} fully valid")

# Per-year breakdown
print("\nPer-year validity (a row is valid if no NaN in that year's 128 dims):")
for i, yr in enumerate(years):
    block = X[:, i * 128 : (i + 1) * 128]
    valid_this_year = (~np.isnan(block).any(axis=1)).sum()
    print(f"  {yr}: {valid_this_year}/{len(X)} valid")

# Per-class x per-year
print("\nPer-class x per-year valid counts:")
for cls in sorted(set(y.tolist())):
    name = DW_CLASSES[int(cls)]
    counts = []
    total = (y == cls).sum()
    for i, yr in enumerate(years):
        block = X[y == cls, i * 128 : (i + 1) * 128]
        counts.append((~np.isnan(block).any(axis=1)).sum())
    print(f"  {int(cls):>1d} {name:<20s}  total={total}  per-year valid: " +
          "  ".join(f"{yr}={c}" for yr, c in zip(years, counts)))

# Inspect one tile per year for NaN content
print("\nInspecting raw tile NaN coverage at Athens (lon=23.73, lat=37.98):")
gt = make_tessera_client()
for yr in years:
    try:
        emb, crs, tr = gt.fetch_embedding(lon=23.7333, lat=37.9755, year=yr)
        # NaN summary
        is_nan_pixel = np.isnan(emb).any(axis=2)
        nan_pct = 100 * is_nan_pixel.mean()
        all_nan_pixel_pct = 100 * np.isnan(emb).all(axis=2).mean()
        print(f"  year {yr}: shape={emb.shape}  "
              f"any-NaN-in-pixel: {nan_pct:5.1f}%  "
              f"all-128-dims-NaN: {all_nan_pixel_pct:5.1f}%  "
              f"dtype: {emb.dtype}")
    except Exception as e:
        print(f"  year {yr}: ERROR {type(e).__name__}: {e}")
