"""Biome patches for cross-biome training and leave-one-biome-out (LOBO) validation.

Each patch is a ~100 km box around a well-known forest. Nilgiris keeps the box from app/config.py.
Boxes are lat/lon, (south, north, west, east); the grid CRS is the UTM zone of the box centre.
"""
from dataclasses import dataclass

from app.config import EAST, NORTH, SOUTH, WEST


@dataclass(frozen=True)
class Patch:
    name: str
    biome: str
    forest: str
    centre: tuple  # (lat, lon), approximate
    box: tuple  # (south, north, west, east)
    epsg: int
    firms_country: str  # name in the FIRMS country archive file
    role: str  # "primary" or "transfer"


PATCHES = {p.name: p for p in (
    Patch("nilgiris", "mountainous / tropical moist deciduous", "Nilgiris, Mudumalai, Bandipur, Wayanad",
          (11.4, 76.7), (SOUTH, NORTH, WEST, EAST), 32643, "India", "primary"),
    Patch("kutai", "tropical evergreen", "Kutai National Park, Borneo",
          (0.37, 117.27), (-0.08, 0.82, 116.82, 117.72), 32650, "Indonesia", "transfer"),
    Patch("simlipal", "tropical deciduous", "Simlipal National Park, Odisha",
          (21.83, 86.33), (21.38, 22.28, 85.85, 86.82), 32645, "India", "transfer"),
    Patch("blue_mountains", "temperate", "Blue Mountains National Park, NSW",
          (-33.62, 150.46), (-34.07, -33.17, 149.92, 151.0), 32756, "Australia", "transfer"),
    Patch("wood_buffalo", "boreal / conifer", "Wood Buffalo National Park, Alberta / NWT",
          (59.38, -112.98), (58.93, 59.83, -113.87, -112.1), 32612, "Canada", "transfer"),
    Patch("kumaon", "mountainous / Himalayan foothills", "Kumaon, Uttarakhand",
          (29.6, 79.7), (29.15, 30.05, 79.18, 80.22), 32644, "India", "transfer"),
)}

FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_{c}.csv"


def contains(patch, lat, lon):
    s, n, w, e = patch.box
    return s <= lat <= n and w <= lon <= e
