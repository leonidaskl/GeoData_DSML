"""Globally stratified sampling of Dynamic World class labels.

We only use Earth Engine to source ground-truth land-cover labels; features
come from TESSERA, fetched separately by `src/tessera_features.py`. Each
output feature is a Point with lon, lat, year, label, plus a biome column
attached locally afterwards (see `scripts/add_biome.py`).
"""
from __future__ import annotations

import ee

from config import DYNAMIC_WORLD_ASSET, ECOREGIONS_ASSET


_DW_CLASS_BANDS = [
    "water", "trees", "grass", "flooded_vegetation", "crops",
    "shrub_and_scrub", "built", "bare", "snow_and_ice",
]


def label_image(year: int) -> ee.Image:
    """Dynamic World label for the given year, via quality mosaic over JJA.

    Earlier attempts used `mode()` over the full calendar year. EE workers
    OOM'd because mode() holds ~50-100 timestamps per pixel for the histogram.
    Switched to:
      1. A 3-month window (Jun-Aug, Northern-Hemisphere summer / clearest
         tropical dry season for much of the world) -> 10-15 timestamps/pixel.
      2. `qualityMosaic` on a derived 'top_prob' band (max of the 9 class
         probability bands) -- picks ONE timestamp per pixel where the DW
         classifier was most confident. Lighter than mode() and produces
         comparable label quality.

    Trade-off: SH crops/grass are captured during their winter so they may
    look more like bare/grass than crops. Documented in the report.
    """
    start, end = f"{year}-06-01", f"{year}-08-31"

    def add_top_prob(img: ee.Image) -> ee.Image:
        top = img.select(_DW_CLASS_BANDS).reduce(ee.Reducer.max()).rename("top_prob")
        return img.addBands(top)

    return (
        ee.ImageCollection(DYNAMIC_WORLD_ASSET)
        .filterDate(start, end)
        .map(add_top_prob)
        .qualityMosaic("top_prob")
        .select("label")
        .rename("label")
        .toByte()
    )


def biome_image() -> ee.Image:
    """Rasterize RESOLVE 2017 biomes into a single-band image (BIOME_NUM)."""
    return (
        ee.FeatureCollection(ECOREGIONS_ASSET)
        .reduceToImage(properties=["BIOME_NUM"], reducer=ee.Reducer.first())
        .rename("biome")
        .toByte()
    )


def global_region() -> ee.Geometry:
    """Planar global bbox excluding polar caps.

    Dynamic World has no coverage above ~75N or below ~60S, and EE chokes
    on projection transforms near the poles when no explicit region is set.
    """
    return ee.Geometry.BBox(-180, -60, 180, 75)


def stratified_sample(
    year: int,
    n_per_class: int = 1000,
    scale: int = 300,
    seed: int = 42,
    tile_scale: int = 16,
    region: ee.Geometry | None = None,
) -> ee.FeatureCollection:
    """Globally stratified random sample by Dynamic World class.

    - `scale=300`: labels are class-stable at 300m and keeps the export
      tractable in EE batch (smaller `scale` values triggered repeated OOMs).
    - `tile_scale=16`: split the computation across more workers.
    - Explicit `region`: planar bbox avoids antimeridian/projection ambiguity.
    """
    samples = label_image(year).stratifiedSample(
        numPoints=n_per_class,
        classBand="label",
        region=region or global_region(),
        scale=scale,
        seed=seed,
        tileScale=tile_scale,
        geometries=True,
        dropNulls=True,
    )

    # Add lon/lat/year only -- cheap, server-side. Biome lookup is done after
    # the CSV is downloaded (see scripts/add_biome.py).
    def annotate(f: ee.Feature) -> ee.Feature:
        coords = f.geometry().coordinates()
        return f.set({
            "lon": coords.get(0),
            "lat": coords.get(1),
            "year": year,
        })

    return samples.map(annotate)
