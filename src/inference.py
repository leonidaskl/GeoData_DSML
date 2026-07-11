"""Apply a trained classifier to a user-drawn polygon.

Inference pipeline (the offline, deployment-friendly path):
    polygon (GeoJSON) ->
    regular lat/lon grid at `spacing_m` ->
    TESSERA-2024 features (geotessera, 128-D) ->
    classifier.predict ->
    RGBA raster ready for folium.ImageOverlay

We use the TESSERA-only model (`models/xgb_tessera_only.joblib`) here because
it does not require any Earth Engine calls -- the live demo keeps working
even when EE billing is disabled or the network to EE is slow. The hybrid
320-D model is used for the headline accuracy numbers in the report and the
metrics dashboard.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from shapely.geometry import Point, shape

try:
    from shapely import contains_xy as _contains_xy  # shapely 2.x vectorised
except ImportError:                                    # pragma: no cover
    _contains_xy = None

from src.tessera_features import fetch_features_for_points, make_tessera_client

TESSERA_YEAR = 2024
N_CLASSES = 9

# DW class palette (same as config.DW_PALETTE), parsed to (R, G, B) tuples.
DW_PALETTE_RGB = [
    (0x41, 0x9B, 0xDF),  # 0 water
    (0x39, 0x7D, 0x49),  # 1 trees
    (0x88, 0xB0, 0x53),  # 2 grass
    (0x7A, 0x87, 0xC6),  # 3 flooded_vegetation
    (0xE4, 0x96, 0x35),  # 4 crops
    (0xDF, 0xC3, 0x5A),  # 5 shrub_and_scrub
    (0xC4, 0x28, 0x1B),  # 6 built
    (0xA5, 0x9B, 0x8F),  # 7 bare
    (0xB3, 0x9F, 0xE1),  # 8 snow_and_ice
]


@dataclass
class AOIPrediction:
    bbox: tuple[float, float, float, float]   # (lon_min, lat_min, lon_max, lat_max)
    grid_lon: np.ndarray                       # 2-D, shape (n_rows, n_cols)
    grid_lat: np.ndarray                       # 2-D, shape (n_rows, n_cols)
    pred: np.ndarray                           # 2-D int8, -1 = invalid
    n_grid: int                                # total cells in the grid (rows * cols)
    n_in_polygon: int                          # cells that fell inside the polygon
    n_valid: int                               # cells with all features non-NaN
    class_counts: dict[int, int]               # how many cells per predicted class
    polygon_geom: dict | None = None           # GeoJSON polygon used for the AOI


def _meters_per_degree(lat: float) -> tuple[float, float]:
    """Approximate meters per degree at a given latitude."""
    lat_rad = np.radians(lat)
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = 111_320.0 * np.cos(lat_rad)
    return m_per_deg_lat, max(m_per_deg_lon, 1.0)


def _build_grid(polygon_geom, spacing_m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    """Return (grid_lon_2d, grid_lat_2d, in_polygon_2d_bool, bbox).

    Grid is a regular lat/lon mesh at `spacing_m` covering the polygon bbox.
    `in_polygon_2d_bool` flags which mesh cells are actually inside the polygon
    (so for non-rectangular polygons we render only the relevant cells).
    """
    poly = shape(polygon_geom)
    minx, miny, maxx, maxy = poly.bounds
    avg_lat = 0.5 * (miny + maxy)
    m_per_lat, m_per_lon = _meters_per_degree(avg_lat)
    step_lat = spacing_m / m_per_lat
    step_lon = spacing_m / m_per_lon

    lat_axis = np.arange(miny + step_lat / 2, maxy + step_lat / 2, step_lat)
    lon_axis = np.arange(minx + step_lon / 2, maxx + step_lon / 2, step_lon)
    # Top of image = max lat; PIL row 0 is top.
    lat_axis = lat_axis[::-1]

    lon_grid, lat_grid = np.meshgrid(lon_axis, lat_axis)

    # Polygon membership test
    if _is_axis_rectangle(polygon_geom):
        in_polygon = np.ones_like(lon_grid, dtype=bool)
    elif _contains_xy is not None:
        # Shapely 2.x vectorised; ~100x faster than the Python loop fallback
        in_polygon = _contains_xy(poly, lon_grid, lat_grid)
    else:
        in_polygon = np.zeros_like(lon_grid, dtype=bool)
        for r in range(lon_grid.shape[0]):
            for c in range(lon_grid.shape[1]):
                in_polygon[r, c] = poly.contains(Point(lon_grid[r, c], lat_grid[r, c]))

    return lon_grid, lat_grid, in_polygon, (minx, miny, maxx, maxy)


def _is_axis_rectangle(geom) -> bool:
    """Heuristic: an axis-aligned rectangle has 4 unique corners on its bbox."""
    coords = geom["coordinates"][0]
    if len(coords) < 4:
        return False
    lons = set(round(c[0], 6) for c in coords)
    lats = set(round(c[1], 6) for c in coords)
    return len(lons) == 2 and len(lats) == 2


def predict_aoi(polygon_geom, model, spacing_m: int = 300, gt=None) -> AOIPrediction:
    """End-to-end prediction for a user-drawn AOI using TESSERA-only features.

    `polygon_geom` is a GeoJSON geometry (dict with `type` and `coordinates`).
    `model` MUST be a classifier trained on the 128-D TESSERA-2024 feature
    block (see `scripts/train_tessera_only.py` and
    `models/xgb_tessera_only.joblib`).
    """
    if gt is None:
        gt = make_tessera_client()

    lon_g, lat_g, in_poly, bbox = _build_grid(polygon_geom, spacing_m)
    flat_lon = lon_g.flatten()
    flat_lat = lat_g.flatten()
    flat_in = in_poly.flatten()

    # Classify the WHOLE bbox uniformly. The polygon (hexagon) is applied at
    # display time as an alpha mask. Sampling beyond the polygon edges keeps
    # the colored region clean -- no jaggy missing cells where the hexagon
    # boundary cuts a grid cell. Extra compute is ~33 % vs hexagon-only since
    # bbox area / hexagon area = 2*sqrt(3) / (3*sqrt(3)/2) ≈ 1.33.
    df = pd.DataFrame({"lon": flat_lon, "lat": flat_lat})

    if len(df) == 0:
        empty_pred = np.full(lon_g.shape, -1, dtype=np.int8)
        return AOIPrediction(bbox, lon_g, lat_g, empty_pred, lon_g.size, 0, 0, {})

    # TESSERA-2024 features only -- no Earth Engine calls.
    # max_workers=16 doubles the parallel download/decode throughput on
    # multi-tile AOIs; race conditions are handled by the retry loop in
    # `_process_tile`.
    X = fetch_features_for_points(
        df, years=TESSERA_YEAR, gt=gt, verbose=False, max_workers=16,
    )                                                                                # (n, 128)
    X = X.astype(np.float32)

    valid_mask = ~np.isnan(X).any(axis=1)

    # Predict only where features are valid
    preds_flat = np.full(len(df), -1, dtype=np.int8)
    if valid_mask.sum() > 0:
        preds_flat[valid_mask] = model.predict(X[valid_mask]).astype(np.int8)

    pred_2d = preds_flat.reshape(lon_g.shape)

    # Stats reported to the user are restricted to the polygon interior; the
    # outside-polygon cells get classified but are hidden by the display mask.
    in_poly_valid = flat_in & valid_mask
    pred_in_poly = preds_flat[in_poly_valid]
    class_counts = {
        int(c): int((pred_in_poly == c).sum())
        for c in range(N_CLASSES) if (pred_in_poly == c).any()
    }

    return AOIPrediction(
        bbox=bbox,
        grid_lon=lon_g, grid_lat=lat_g, pred=pred_2d,
        n_grid=lon_g.size,
        n_in_polygon=int(flat_in.sum()),
        n_valid=int(in_poly_valid.sum()),
        class_counts=class_counts,
        polygon_geom=polygon_geom,
    )


def predictions_to_png(
    pred: np.ndarray,
    scale: int = 8,
    polygon_geom: dict | None = None,
    bbox: tuple[float, float, float, float] | None = None,
) -> bytes:
    """Convert the AOIPrediction.pred 2-D array to a PNG with the DW palette.

    `scale` upsamples the per-cell raster (NEAREST) so the image looks crisp
    when stretched to the AOI bbox.

    If `polygon_geom` AND `bbox` are passed, the alpha channel is masked by
    the polygon outline -- this hides the rasterisation fringe outside the
    hexagon (a square mask in raster space becomes a clean hexagon edge).
    """
    h, w = pred.shape
    img = np.zeros((h, w, 4), dtype=np.uint8)
    for cls in range(N_CLASSES):
        mask = pred == cls
        if mask.any():
            r, g, b = DW_PALETTE_RGB[cls]
            img[mask, 0] = r
            img[mask, 1] = g
            img[mask, 2] = b
            img[mask, 3] = 220  # alpha
    pil = Image.fromarray(img, mode="RGBA")
    if scale > 1:
        pil = pil.resize((w * scale, h * scale), Image.NEAREST)

    # Crisp polygon mask in PNG pixel space
    if polygon_geom is not None and bbox is not None:
        W, H = pil.size  # (width, height)
        lon_min, lat_min, lon_max, lat_max = bbox
        pix_coords = []
        for c in polygon_geom["coordinates"][0]:
            lon, lat = c[0], c[1]
            px = (lon - lon_min) / (lon_max - lon_min) * W
            py = (lat_max - lat) / (lat_max - lat_min) * H  # flip Y (PIL row 0 = top)
            pix_coords.append((px, py))
        mask_img = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask_img).polygon(pix_coords, fill=255)
        arr = np.array(pil)
        mask_arr = np.array(mask_img)
        arr[..., 3] = np.minimum(arr[..., 3], mask_arr)
        pil = Image.fromarray(arr, mode="RGBA")

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()
