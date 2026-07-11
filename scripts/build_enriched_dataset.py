"""Build the enriched hybrid dataset for the final model.

Starts from data/hybrid_dataset.npz (320-D) and appends:
  - 64-D AlphaEarth temporal delta (AE_2024 - AE_2017)
  - 2-D normalized geographic features (lat/90, lon/180)
  - 15-D RESOLVE biome one-hot (14 biomes + 1 "no biome")

Output: data/hybrid_dataset_enriched.npz with X shape (n, 401).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

d = np.load(DATA / "hybrid_dataset.npz")
X = d["X"]            # (n, 320) = [AE_2017 (64), AE_2020 (64), AE_2024 (64), TESSERA_2024 (128)]
y = d["y"]
biome = d["biome"]
lon = d["lon"]
lat = d["lat"]
n = len(X)
print(f"Loaded baseline hybrid dataset: X={X.shape}")

# 1) AlphaEarth temporal delta -- captures multi-year change in latent space
ae_2017 = X[:, 0:64]
ae_2024 = X[:, 128:192]
ae_delta = (ae_2024 - ae_2017).astype(np.float32)
print(f"  + AE delta (2017 -> 2024): {ae_delta.shape}")

# 2) Geographic features (normalised to roughly [-1, 1])
geo = np.column_stack([lat / 90.0, lon / 180.0]).astype(np.float32)
print(f"  + geo (lat/90, lon/180):   {geo.shape}")

# 3) Biome one-hot. 14 RESOLVE biomes + 1 "no biome" column for water/coastal.
N_BIOMES = 14
biome_oh = np.zeros((n, N_BIOMES + 1), dtype=np.float32)
nan_mask = np.isnan(biome)
biome_oh[nan_mask, -1] = 1.0
valid = ~nan_mask
biome_ids = biome[valid].astype(int)
in_range = (biome_ids >= 1) & (biome_ids <= N_BIOMES)
rows_valid = np.where(valid)[0][in_range]
biome_oh[rows_valid, biome_ids[in_range] - 1] = 1.0
biome_oh[np.where(valid)[0][~in_range], -1] = 1.0
print(f"  + biome one-hot ({N_BIOMES + 1} cols): {biome_oh.shape}")
print(f"    coverage: {(biome_oh.sum(axis=1) == 1).sum()}/{n}")

X_enriched = np.concatenate([X, ae_delta, geo, biome_oh], axis=1).astype(np.float32)
print(f"\nEnriched X: {X_enriched.shape}  (= 320 + 64 + 2 + {N_BIOMES + 1})")

# Feature group offsets for later interpretability
groups = {
    "AE_2017": (0, 64),
    "AE_2020": (64, 128),
    "AE_2024": (128, 192),
    "TESSERA_2024": (192, 320),
    "AE_delta_2017_2024": (320, 384),
    "geo": (384, 386),
    "biome_onehot": (386, 386 + N_BIOMES + 1),
}

out = DATA / "hybrid_dataset_enriched.npz"
np.savez_compressed(
    out,
    X=X_enriched,
    y=y, biome=biome, lon=lon, lat=lat,
    group_names=np.array(list(groups.keys())),
    group_ranges=np.array(list(groups.values()), dtype=np.int32),
)
print(f"\nWrote {out}  ({out.stat().st_size / 1e6:.2f} MB)")
