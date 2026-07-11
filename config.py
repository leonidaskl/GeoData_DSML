"""Central configuration for the planetary-scale mapping project."""
from __future__ import annotations

# Earth Engine asset paths
DYNAMIC_WORLD_ASSET = "GOOGLE/DYNAMICWORLD/V1"
ECOREGIONS_ASSET = "RESOLVE/ECOREGIONS/2017"

# TESSERA embedding dimension (Cambridge 2025 model)
TESSERA_DIM = 128

# Dynamic World v1 class taxonomy
DW_CLASSES = {
    0: "water",
    1: "trees",
    2: "grass",
    3: "flooded_vegetation",
    4: "crops",
    5: "shrub_and_scrub",
    6: "built",
    7: "bare",
    8: "snow_and_ice",
}
DW_PALETTE = [
    "419BDF", "397D49", "88B053", "7A87C6", "E49635",
    "DFC35A", "C4281B", "A59B8F", "B39FE1",
]

RANDOM_SEED = 42
