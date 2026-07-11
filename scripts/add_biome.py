"""Attach RESOLVE biome IDs to a downloaded samples CSV.

The global sampling export skips biome to avoid an EE timeout. This script
takes the resulting CSV, looks up the biome (BIOME_NUM, 1-14) for each point
via a single `sampleRegions` call on a rasterized biome image, and writes
a new CSV with a `biome` column.

Usage:
    python scripts/add_biome.py data/samples_2023.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import ee
import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from config import ECOREGIONS_ASSET  # noqa: E402


def main(csv_in: Path) -> None:
    load_dotenv(REPO_ROOT / ".env")
    ee.Initialize(project=os.environ["EE_PROJECT"])

    df = pd.read_csv(csv_in)
    print(f"Loaded {len(df):,} rows from {csv_in}")
    if "biome" in df.columns and df["biome"].notna().all():
        print("All rows already have a biome value; nothing to do.")
        return

    # Rasterize RESOLVE biomes once, with an explicit projection at 1km.
    biome_img = (
        ee.FeatureCollection(ECOREGIONS_ASSET)
        .reduceToImage(properties=["BIOME_NUM"], reducer=ee.Reducer.first())
        .rename("biome")
        .toByte()
        .reproject("EPSG:4326", None, 1000)
    )

    # Build a small FeatureCollection of just (row_id, lon, lat).
    df = df.reset_index().rename(columns={"index": "row_id"})
    features = [
        ee.Feature(ee.Geometry.Point([row.lon, row.lat]), {"row_id": int(row.row_id)})
        for row in df.itertuples()
    ]
    fc = ee.FeatureCollection(features)

    print("Sampling biome at every point via sampleRegions ...")
    sampled = biome_img.sampleRegions(collection=fc, scale=1000, geometries=False)

    # Pull back row_id -> biome
    rows = sampled.toList(sampled.size()).getInfo()
    biome_map = {int(r["properties"]["row_id"]): r["properties"].get("biome") for r in rows}

    df["biome"] = df["row_id"].map(biome_map)
    df = df.drop(columns=["row_id"])
    out = csv_in.with_name(csv_in.stem + "_with_biome.csv")
    df.to_csv(out, index=False)

    print(f"Wrote {out} with biome column.")
    print(f"Biome value counts:\n{df['biome'].value_counts(dropna=False).sort_index()}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/add_biome.py <samples.csv>")
    main(Path(sys.argv[1]))
