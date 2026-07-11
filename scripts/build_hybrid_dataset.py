"""Build the hybrid (AlphaEarth + TESSERA-2024) training dataset.

Joins the two feature matrices on the original labels CSV row index, keeps
only rows where BOTH features are valid, and writes a single npz holding the
training-ready (X, y, biome, lon, lat).

Output: data/hybrid_dataset.npz
    X       (n, 320)  float32  -- [AE_2017_64, AE_2020_64, AE_2024_64, TESSERA_2024_128]
    y       (n,)      int8     -- DW class label (0..8)
    biome   (n,)      float    -- RESOLVE BIOME_NUM, NaN if no biome
    lon,lat (n,)      float64  -- coordinates
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "data"

ae = np.load(DATA / "alphaearth_stack.npz")
te = np.load(DATA / "tessera_2024_features.npz")

print(f"AlphaEarth stack: {ae['X'].shape}, valid={ae['valid'].sum():,}/{len(ae['X']):,}")
print(f"TESSERA-2024:     {te['X'].shape}, valid={te['valid'].sum():,}/{len(te['X']):,}")

# The TESSERA file stores subset_idx pointing back into the labels CSV / AE arrays.
te_idx = te["subset_idx"].astype(np.int64)
te_valid = te["valid"]
ae_valid = ae["valid"]

# Final mask: row i is usable if it's in the TESSERA subset AND TESSERA is valid AND AE was valid at that original index.
both_valid_in_subset = te_valid & ae_valid[te_idx]
n = int(both_valid_in_subset.sum())
print(f"Intersection (both AE and TESSERA valid): {n:,} points")

# Subset everything to the valid intersection.
ae_block = ae["X"][te_idx][both_valid_in_subset]                         # (n, 192)
te_block = te["X"][both_valid_in_subset]                                  # (n, 128)
X = np.concatenate([ae_block, te_block], axis=1).astype(np.float32)       # (n, 320)
y = te["y"][both_valid_in_subset].astype(np.int8)
biome = te["biome"][both_valid_in_subset]
lon = te["lon"][both_valid_in_subset]
lat = te["lat"][both_valid_in_subset]

print(f"\nFinal X shape: {X.shape}  (192 AlphaEarth + 128 TESSERA = 320 D)")
print(f"Class balance:")
for cls in sorted(set(y.tolist())):
    print(f"  {cls}: {(y == cls).sum():>5,}")

out = DATA / "hybrid_dataset.npz"
np.savez_compressed(out, X=X, y=y, biome=biome, lon=lon, lat=lat,
                    feature_layout=np.array(["AE_2017", "AE_2020", "AE_2024", "TESSERA_2024"]))
print(f"\nWrote {out}  ({out.stat().st_size/1e6:.2f} MB)")
