"""Show per-biome counts in the test set to explain the min_n=30 filter."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluate import BIOME_NAMES

d = np.load(ROOT / "data" / "test_predictions.npz")
biome = d["biome"]
counts = pd.Series(biome[~pd.isna(biome)].astype(int)).value_counts().sort_index()

print("Per-biome counts in the 1,261-point test set:")
print(f"  {'#':>3} {'n':>5}  {'shown?':>7}  biome")
for bid in range(1, 15):
    n = int(counts.get(bid, 0))
    shown = "yes" if n >= 30 else "NO"
    marker = "+" if n >= 30 else "-"
    name = BIOME_NAMES.get(bid, "?")
    print(f"  {bid:>3} {n:>5}  {shown:>7}  {marker} {name}")
print()
print(f"Without biome (mostly water class): {int(pd.isna(biome).sum())}")
