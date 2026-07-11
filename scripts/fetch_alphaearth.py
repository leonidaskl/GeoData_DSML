"""Fetch AlphaEarth Foundations 64-D embeddings via Earth Engine for every
point in a CSV, for the years 2017, 2020, 2024 (the hybrid AE stack).

Submits one batch export per year to Google Drive. After the three exports
finish, run `merge_alphaearth.py` to assemble the 9000 x 192 feature matrix.

Usage:
    python scripts/fetch_alphaearth.py data/labels_2024_n1000_s300_with_biome.csv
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
load_dotenv(REPO_ROOT / ".env")

ALPHAEARTH_ASSET = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
EMBEDDING_BANDS = [f"A{i:02d}" for i in range(64)]
YEARS = [2017, 2020, 2024]


def main(csv_path: Path) -> None:
    ee.Initialize(project=os.environ["EE_PROJECT"])

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} rows from {csv_path.name}")

    # Build a FeatureCollection of points carrying their row_id so we can
    # match the exported AE samples back to the labels CSV after download.
    features = [
        ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]),
                   {"row_id": int(i)})
        for i, r in df.iterrows()
    ]
    fc = ee.FeatureCollection(features)

    for year in YEARS:
        mosaic = (
            ee.ImageCollection(ALPHAEARTH_ASSET)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            .mosaic()
            .select(EMBEDDING_BANDS)
        )
        sampled = mosaic.sampleRegions(
            collection=fc,
            scale=10,
            geometries=False,
            tileScale=4,
        )
        description = f"alphaearth_{year}_n{len(df)}"
        task = ee.batch.Export.table.toDrive(
            collection=sampled,
            description=description,
            folder="EarthEngineExports",
            fileNamePrefix=description,
            fileFormat="CSV",
            selectors=["row_id", *EMBEDDING_BANDS],
        )
        task.start()
        print(f"submitted {description}: id={task.id}")

    print("\nMonitor with: python scripts/poll_tasks.py")
    print("When all 3 are COMPLETED, download CSVs from Drive into data/, then:")
    print("  python scripts/merge_alphaearth.py")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/fetch_alphaearth.py <labels_csv>")
    main(Path(sys.argv[1]))
