"""Batch extract TESSERA embeddings at a set of (lon, lat) points.

Key design point: TESSERA tiles are ~130 MB each (1100 x 900 x 128 float32).
Naive per-point fetching would download and decode each tile O(points-per-tile)
times. We group points by their approximate tile center (rounded to 0.1°),
fetch each tile once, extract all the relevant pixels, then drop the tile.

For Track C (multi-year stacking), pass a list of years; the function returns
a concatenated feature vector per point.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence
from urllib.error import HTTPError

import numpy as np
import pandas as pd
from geotessera import GeoTessera
from pyproj import Transformer

# Directory where TESSERA tile data persists. geotessera defaults to the
# current working directory, which would dump 100s of GB into the project root.
# We force the dedicated cache on the 886 GB drive -- override per call if needed.
DEFAULT_EMBEDDINGS_DIR = Path("D:/geotessera_cache")


def make_tessera_client(embeddings_dir: str | Path | None = None) -> GeoTessera:
    """Construct a GeoTessera with the cache pinned to the second SSD."""
    return GeoTessera(embeddings_dir=str(embeddings_dir or DEFAULT_EMBEDDINGS_DIR))

TESSERA_DIM = 128
TILE_STEP_DEG = 0.1  # TESSERA tile spacing

# At 10 m/pixel, a 30x30 patch is 300x300 m -- matches Track A's DW sampling
# resolution. Override per-call to do ablations.
DEFAULT_PATCH_SIZE = 30


def _tile_key(lon: float, lat: float, step: float = TILE_STEP_DEG) -> tuple[float, float]:
    """Approximate tile center for a point, snapping to the TESSERA 0.1° grid.

    The actual tile returned by `gt.fetch_embedding(lon, lat, year)` is whichever
    tile contains the input point, so this is only used to *group* points for
    efficient batching. Mis-grouped points fall back to individual fetches.
    """
    return (round(lon / step) * step, round(lat / step) * step)


def _extract_pixel(
    embedding: np.ndarray,
    crs: str,
    transform,
    lon: float,
    lat: float,
    patch_size: int = 1,
) -> np.ndarray | None:
    """Return the 128-D vector at (lon, lat) within the given tile.

    If `patch_size > 1`, returns the mean over a `patch_size x patch_size`
    pixel window centered on (lon, lat) (clipped to the tile boundary).
    Returns None only if the center pixel falls outside the tile.
    """
    to_tile = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = to_tile.transform(lon, lat)
    col, row = ~transform * (x, y)
    col_i, row_i = int(col), int(row)
    h, w = embedding.shape[:2]
    if not (0 <= row_i < h and 0 <= col_i < w):
        return None
    if patch_size <= 1:
        return embedding[row_i, col_i].astype(np.float32)
    half = patch_size // 2
    r0, r1 = max(0, row_i - half), min(h, row_i - half + patch_size)
    c0, c1 = max(0, col_i - half), min(w, col_i - half + patch_size)
    # nanmean: TESSERA masks ocean pixels with NaN. Without nanmean a single
    # masked pixel in the 30x30 window would poison the whole 128-D mean.
    patch = embedding[r0:r1, c0:c1].astype(np.float32)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(patch, axis=(0, 1))
    # If every pixel in the patch was NaN (point inland of mostly water, etc.),
    # return None so the caller treats this point as unresolvable.
    if np.all(np.isnan(out)):
        return None
    return out


def _process_tile(
    group: pd.DataFrame,
    year: int,
    gt: GeoTessera,
    patch_size: int,
    delete_after: bool = False,
    embeddings_dir: Path | None = None,
) -> tuple[dict[int, np.ndarray], list[int]]:
    """Fetch one tile, extract patches for every point in `group`. Returns
    {row_id: vec} for the points we resolved, and a list of misgrouped row_ids
    whose actual tile differed.

    If `delete_after=True`, the tile's cached files are removed after extraction
    so disk usage stays bounded (essential for large globally-distributed runs).
    """
    first = group.iloc[0]
    embedding = crs = transform = None
    for attempt in range(4):
        try:
            embedding, crs, transform = gt.fetch_embedding(
                lon=float(first.lon), lat=float(first.lat), year=year
            )
            break
        except HTTPError:
            # Land-free tile (ocean-only); no embedding available.
            return {}, []
        except FileExistsError:
            # Race with another worker that just finished downloading the same
            # tile. The cached file is now ready -- retry will read it from
            # disk instead of re-downloading.
            time.sleep(0.3 * (attempt + 1))
            continue
        except Exception:
            time.sleep(0.5 * (attempt + 1))
            continue
    if embedding is None:
        return {}, []

    resolved: dict[int, np.ndarray] = {}
    misgrouped: list[int] = []
    for _, pt in group.iterrows():
        vec = _extract_pixel(
            embedding, crs, transform,
            float(pt.lon), float(pt.lat), patch_size=patch_size,
        )
        if vec is None:
            misgrouped.append(int(pt.row_id))
        else:
            resolved[int(pt.row_id)] = vec

    if delete_after and embeddings_dir is not None:
        _delete_tile_cache(embeddings_dir, year,
                            float(first.lon), float(first.lat))

    return resolved, misgrouped


def _fetch_year(
    df: pd.DataFrame,
    year: int,
    gt: GeoTessera,
    verbose: bool,
    max_workers: int = 8,
    patch_size: int = DEFAULT_PATCH_SIZE,
    delete_after: bool = False,
    embeddings_dir: Path | None = None,
) -> np.ndarray:
    """Return an (n, 128) array of TESSERA features for the points in df,
    for the given year. Groups by tile and fetches tiles in parallel.
    """
    n = len(df)
    out = np.full((n, TESSERA_DIM), np.nan, dtype=np.float32)

    work = df.reset_index(drop=False).rename(columns={"index": "row_id"})
    work["_tile_key"] = list(zip(work.lon.map(lambda v: round(v / TILE_STEP_DEG) * TILE_STEP_DEG),
                                  work.lat.map(lambda v: round(v / TILE_STEP_DEG) * TILE_STEP_DEG)))

    groups = [g for _, g in work.groupby("_tile_key")]
    if verbose:
        print(f"  year {year}: {len(groups)} tile groups for {n} points, "
              f"max_workers={max_workers}")

    missed: list[int] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_process_tile, g, year, gt, patch_size, delete_after, embeddings_dir): g for g in groups}
        for fut in as_completed(futures):
            resolved, misgrouped = fut.result()
            for row_id, vec in resolved.items():
                out[row_id] = vec
            missed.extend(misgrouped)
            completed += 1
            if verbose and (completed % max(1, len(groups) // 20) == 0 or completed == len(groups)):
                print(f"    {completed}/{len(groups)} tiles done")

    # Retry misgrouped points individually.
    if missed:
        if verbose:
            print(f"  year {year}: retrying {len(missed)} misgrouped points individually")
        for row_id in missed:
            pt = work.iloc[row_id]
            try:
                embedding, crs, transform = gt.fetch_embedding(
                    lon=float(pt.lon), lat=float(pt.lat), year=year
                )
            except (HTTPError, FileExistsError):
                continue
            vec = _extract_pixel(
                embedding, crs, transform,
                float(pt.lon), float(pt.lat), patch_size=patch_size,
            )
            if vec is not None:
                out[row_id] = vec
            del embedding
            if delete_after and embeddings_dir is not None:
                _delete_tile_cache(embeddings_dir, year,
                                    float(pt.lon), float(pt.lat))

    return out


def fetch_features_for_points(
    df: pd.DataFrame,
    years: int | Sequence[int],
    gt: GeoTessera | None = None,
    verbose: bool = True,
    max_workers: int = 8,
    patch_size: int = DEFAULT_PATCH_SIZE,
    delete_after: bool = False,
    embeddings_dir: Path | None = None,
) -> np.ndarray:
    """Return TESSERA features for every row in `df`.

    Args:
        df: must have `lon` and `lat` columns (floats, WGS84).
        years: int (Track B, single year) or iterable of ints (Track C, stacked).
        gt: an optional pre-constructed GeoTessera instance (reuses the cache).

    Returns:
        np.ndarray of shape (len(df), 128 * n_years). The features for the
        n-th year occupy columns n*128 : (n+1)*128.
    """
    if isinstance(years, int):
        years = [years]
    years = list(years)
    gt = gt or make_tessera_client()

    n = len(df)
    d = TESSERA_DIM * len(years)
    out = np.empty((n, d), dtype=np.float32)
    eff_emb_dir = embeddings_dir or (Path(gt.embeddings_dir) if hasattr(gt, "embeddings_dir") else DEFAULT_EMBEDDINGS_DIR)
    for yi, year in enumerate(years):
        if verbose:
            print(f"[tessera] fetching year {year} ({yi + 1}/{len(years)}) "
                  f"patch={patch_size}x{patch_size} px ({patch_size * 10} m)  "
                  f"delete_after={delete_after}")
        block = _fetch_year(
            df, year, gt,
            verbose=verbose, max_workers=max_workers, patch_size=patch_size,
            delete_after=delete_after, embeddings_dir=eff_emb_dir,
        )
        out[:, yi * TESSERA_DIM : (yi + 1) * TESSERA_DIM] = block
    return out
