"""Probe per-year TESSERA availability for a small globally-distributed sample.

For each year in YEARS_TO_TEST, fetch features for the same N stratified
points and report what fraction comes back valid (non-NaN, all 128 dims).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
load_dotenv(REPO_ROOT / ".env")

from src.tessera_features import fetch_features_for_points  # noqa: E402

YEARS_TO_TEST = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
N_PER_CLASS = 5  # very small for speed; 45 points total

csv_path = REPO_ROOT / "data" / "labels_2024_n1000_s300_with_biome.csv"
df = pd.read_csv(csv_path)
parts = [g.sample(N_PER_CLASS, random_state=42) for _, g in df.groupby("label")]
df = pd.concat(parts, ignore_index=True)
print(f"Testing {len(df)} stratified points ({N_PER_CLASS}/class)\n")

results = {}
for year in YEARS_TO_TEST:
    t0 = time.time()
    X = fetch_features_for_points(df[["lon", "lat"]], years=year, verbose=False, max_workers=8)
    valid = (~np.isnan(X).any(axis=1)).sum()
    elapsed = time.time() - t0
    results[year] = (valid, len(df), elapsed)
    print(f"  {year}: {valid:>3}/{len(df)} valid ({100*valid/len(df):5.1f}%)   "
          f"[{elapsed:5.1f}s]")

print("\nSummary:")
print(f"  {'year':>6}  {'valid':>10}  {'pct':>6}")
for yr, (v, n, _) in results.items():
    print(f"  {yr:>6}  {v:>4}/{n:<4}  {100*v/n:5.1f}%")
