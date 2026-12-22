"""Shared settings. Pick a region with the FIRELINE_REGION environment variable."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# name: (south, north, west, east, Geofabrik OSM zone, forest type). Box edges are our choice.
REGIONS = {
    "nilgiris": (11.1, 12.0, 76.0, 77.2, "southern-zone", "Western Ghats tropical, hilly"),
    "uttarakhand": (29.2, 30.1, 78.6, 79.8, "central-zone", "Himalayan pine and temperate"),
    "central": (21.8, 22.7, 80.4, 81.6, "central-zone", "tropical deciduous"),
    "mizoram": (23.0, 23.9, 92.4, 93.3, "north-eastern-zone", "north-east evergreen and bamboo"),
}
REGION = os.getenv("FIRELINE_REGION", "nilgiris")
SOUTH, NORTH, WEST, EAST, OSM_ZONE, FOREST_TYPE = REGIONS[REGION]

# Large data files stay git-ignored (repo data/ when present; otherwise ~/fireline-data).
# Override with FIRELINE_DATA.
REPO = Path(__file__).resolve().parents[1]
_LOCAL_DATA = REPO / "data"
_DEFAULT_DATA = _LOCAL_DATA if _LOCAL_DATA.exists() else Path.home() / "fireline-data"
DATA = Path(os.getenv("FIRELINE_DATA", _DEFAULT_DATA))
RAW = DATA / "raw"
OUT = DATA / "processed" / REGION
RESULTS = REPO / "human-facing" / "research" / "results"

CRS = f"EPSG:{32601 + int((WEST + EAST) / 2 + 180) // 6}"  # local UTM zone, metres
FINE_M = 100  # spread simulator
COARSE_M = 1000  # risk model
BLOCK = COARSE_M // FINE_M

SEASON_MONTHS = (1, 2, 3, 4, 5)
TRAIN_YEARS = range(2012, 2021)
VAL_YEARS = range(2021, 2023)
TEST_YEARS = range(2023, 2026)
ALL_YEARS = range(2012, 2026)
SEED = 7
