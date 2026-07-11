"""Pull TESSERA features for a few hand-picked Greek locations + their
Dynamic World annual mode label. Validates the batch extractor end-to-end.

Each point should classify as a sensible Dynamic World class:
    0=water, 1=trees, 2=grass, 3=flooded_vegetation, 4=crops,
    5=shrub_and_scrub, 6=built, 7=bare, 8=snow_and_ice
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.tessera_features import fetch_features_for_points  # noqa: E402
from config import DW_CLASSES  # noqa: E402

POINTS = pd.DataFrame(
    [
        # (lon, lat, expected_label_human)
        (23.7333, 37.9755, "Syntagma (built)"),
        (24.5500, 37.5000, "Aegean Sea (water)"),
        (22.9700, 39.4500, "Mt Pelion forest (trees)"),
        (22.4000, 39.5300, "Thessalian plain (crops)"),
        (25.1300, 35.3400, "Heraklion (built)"),
    ],
    columns=["lon", "lat", "name"],
)

YEAR = 2023


def get_dw_labels(df: pd.DataFrame, year: int) -> list[int]:
    """One EE call per point to get Dynamic World mode label for the year."""
    labels = []
    for _, row in df.iterrows():
        pt = ee.Geometry.Point([float(row.lon), float(row.lat)])
        dw = (
            ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            .filterBounds(pt)
            .select("label")
            .mode()
        )
        labels.append(int(dw.sample(pt, scale=10).first().toDictionary().getInfo()["label"]))
    return labels


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    ee.Initialize(project=os.environ["EE_PROJECT"])

    print(f"Fetching DW labels for {len(POINTS)} points ...")
    POINTS["label"] = get_dw_labels(POINTS, YEAR)
    POINTS["label_name"] = POINTS["label"].map(DW_CLASSES)

    print("\nPoints + Dynamic World annual mode class:")
    print(POINTS[["name", "label", "label_name"]].to_string(index=False))

    t0 = time.time()
    print("\nFetching TESSERA features (single year) ...")
    feats_b = fetch_features_for_points(POINTS, years=YEAR)
    print(f"  done in {time.time() - t0:.1f}s; shape={feats_b.shape}")

    print("\nFetching TESSERA features (multi-year stack 2020..2023) ...")
    t0 = time.time()
    feats_c = fetch_features_for_points(POINTS, years=[2020, 2021, 2022, 2023])
    print(f"  done in {time.time() - t0:.1f}s; shape={feats_c.shape}")

    print("\nPer-point summary (single-year vector):")
    for i, row in POINTS.iterrows():
        v = feats_b[i]
        n_nan = int(np.isnan(v).sum())
        msg = f" [WARN {n_nan} NaN]" if n_nan else ""
        print(f"  {row['name']:35s} class={row.label} ({row.label_name:>18s})  "
              f"mean={v.mean():+.2f} std={v.std():.2f}{msg}")


if __name__ == "__main__":
    main()
