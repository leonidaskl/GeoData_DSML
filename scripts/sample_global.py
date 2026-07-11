"""Submit a global stratified-sampling job to Earth Engine as a batch export.

Interactive `getInfo()` calls have a 5-minute hard limit; global sampling +
biome spatial join blows past that. Batch exports run on dedicated resources
with hours of runtime budget, and the result lands in your Google Drive as
a CSV that you can download manually.

Usage:
    python scripts/sample_global.py                       # 2023, n=1000, scale=300
    python scripts/sample_global.py 2023 1000 300         # explicit
    python scripts/sample_global.py 2023 2000 100         # original-aggressive (RISKY)

The script kicks off the task and prints its ID. You can:
    - Watch it in the EE Code Editor: https://code.earthengine.google.com/tasks
    - Or `python scripts/poll_tasks.py` (helper added below) to monitor in CLI.

The CSV will appear in your Drive at:
    EarthEngineExports/samples_<year>.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import ee
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.sampling import stratified_sample  # noqa: E402


def main(year: int, n_per_class: int, scale: int, tile_scale: int) -> None:
    load_dotenv(REPO_ROOT / ".env")
    ee.Initialize(project=os.environ["EE_PROJECT"])

    fc = stratified_sample(
        year=year, n_per_class=n_per_class, scale=scale, tile_scale=tile_scale,
    )
    description = f"labels_{year}_n{n_per_class}_s{scale}"
    # Light schema: just label + coordinates. Biome attached locally afterwards.
    selectors = ["lon", "lat", "year", "label"]

    task = ee.batch.Export.table.toDrive(
        collection=fc,
        description=description,
        folder="EarthEngineExports",
        fileNamePrefix=description,
        fileFormat="CSV",
        selectors=selectors,
    )
    task.start()
    print(f"Submitted task: {description}  id={task.id}")
    print("Monitor:")
    print("  - https://code.earthengine.google.com/tasks")
    print("  - or: python scripts/poll_tasks.py")
    print("Result will land in Drive: EarthEngineExports/samples_{year}.csv")


if __name__ == "__main__":
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    n_per_class = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    scale = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    tile_scale = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    print(f"Config (labels-only): year={year}, n_per_class={n_per_class}, "
          f"scale={scale}m, tileScale={tile_scale}")
    main(year, n_per_class, scale, tile_scale)
