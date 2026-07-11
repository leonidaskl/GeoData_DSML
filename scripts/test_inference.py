"""Quick end-to-end test of src.inference.predict_aoi on a small Athens AOI."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.inference import predict_aoi, predictions_to_png  # noqa: E402

# Small ~3 km x 3 km rectangle around Syntagma Square, Athens
geom = {
    "type": "Polygon",
    "coordinates": [[
        [23.71, 37.97],
        [23.75, 37.97],
        [23.75, 38.00],
        [23.71, 38.00],
        [23.71, 37.97],
    ]],
}

model = joblib.load(REPO_ROOT / "models" / "xgb_tessera_only.joblib")
t0 = time.time()
r = predict_aoi(geom, model, spacing_m=300)
print(f"Took {time.time() - t0:.1f}s")
print(f"bbox: {r.bbox}")
print(f"grid: {r.pred.shape}")
print(f"n_grid={r.n_grid}  n_in_polygon={r.n_in_polygon}  n_valid={r.n_valid}")
print(f"class counts:")
from config import DW_CLASSES
for cls, cnt in sorted(r.class_counts.items(), key=lambda x: -x[1]):
    print(f"  {cls} {DW_CLASSES[cls]:>20s}  {cnt:>4d}")

png = predictions_to_png(r.pred)
print(f"PNG size: {len(png):,} bytes  (shape {r.pred.shape})")
out = REPO_ROOT / "data" / "test_aoi_athens.png"
out.write_bytes(png)
print(f"saved preview: {out}")
