"""Quick ablation on XGBoost to isolate which enrichment helps / hurts.

Variants:
  A) baseline 320-D                                        (the original)
  B) + AE temporal delta (320 -> 384)
  C) + AE delta + geo (lat/lon)            (384 -> 386)
  D) + AE delta + geo + biome one-hot      (386 -> 401)  == full enriched
  E) full enriched + class-balanced sample weights        (same as train_enriched.py)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import make_xgb, drop_nan_rows  # noqa: E402
from src.evaluate import evaluate  # noqa: E402

DATA = ROOT / "data"

# Load both datasets
base = np.load(DATA / "hybrid_dataset.npz")
en = np.load(DATA / "hybrid_dataset_enriched.npz")
X_base = base["X"]                # (n, 320)
X_en = en["X"]                    # (n, 401)
y = en["y"]; biome = en["biome"]

# Drop NaN once on the wide one (also drops corresponding base rows by alignment)
mask = ~np.isnan(X_en).any(axis=1)
X_base = X_base[mask]; X_en = X_en[mask]; y = y[mask]; biome = biome[mask]
print(f"Aligned dataset: {len(X_en):,} samples")

# Feature group ranges from build_enriched_dataset.py
DELTA_COLS = slice(320, 384)   # 64 dims
GEO_COLS = slice(384, 386)     # 2 dims
BIOME_COLS = slice(386, 401)   # 15 dims


def stratified_split(X):
    return train_test_split(X, y, biome, test_size=0.2, random_state=42, stratify=y)


def run(name: str, X: np.ndarray, class_weights: bool = False):
    Xtr, Xte, ytr, yte, btr, bte = stratified_split(X)
    model = make_xgb(num_class=9)
    sw = compute_sample_weight("balanced", ytr) if class_weights else None
    t0 = time.time()
    if sw is not None:
        model.fit(Xtr, ytr, sample_weight=sw)
    else:
        model.fit(Xtr, ytr)
    m = evaluate(model, Xte, yte, biomes_test=bte)
    print(f"{name:<50s}  dim={X.shape[1]:>4d}  "
           f"OA={m['overall_accuracy']:.4f}  F1m={m['macro_f1']:.4f}  "
           f"trained in {time.time()-t0:.1f}s")
    return m


print()
print(f"{'variant':<50s}  {'dim':>4s}  {'OA':>6s}      {'F1m':>6s}")
print("-" * 95)

# A: baseline 320-D, no class weights
run("A) baseline 320-D                                    ", X_base, class_weights=False)

# B: + temporal delta
Xb = np.concatenate([X_base, X_en[:, DELTA_COLS]], axis=1)
run("B) + AE delta (320 -> 384)                           ", Xb, class_weights=False)

# C: + delta + geo
Xc = np.concatenate([X_base, X_en[:, DELTA_COLS], X_en[:, GEO_COLS]], axis=1)
run("C) + AE delta + geo (lat/lon) (320 -> 386)           ", Xc, class_weights=False)

# D: full enriched (401-D)
run("D) full enriched 401-D                                 ", X_en, class_weights=False)

# E: full enriched + class weights
run("E) full enriched 401-D + class-balanced weights         ", X_en, class_weights=True)

# Extra variants to isolate single additions
# F: baseline + geo only
Xf = np.concatenate([X_base, X_en[:, GEO_COLS]], axis=1)
run("F) baseline + geo only (320 -> 322)                    ", Xf, class_weights=False)

# G: baseline + biome only
Xg = np.concatenate([X_base, X_en[:, BIOME_COLS]], axis=1)
run("G) baseline + biome one-hot only (320 -> 335)          ", Xg, class_weights=False)

# H: baseline + class weights only (no new features)
run("H) baseline 320-D + class weights only                  ", X_base, class_weights=True)
