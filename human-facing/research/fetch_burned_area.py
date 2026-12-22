"""Fetch Nilgiris windows of MODIS MCD64A1 and the Global Fire Atlas (issue #2).

No login or key needed:
  MCD64A1 v6.1     Microsoft Planetary Computer COGs (anonymous signing endpoint)
  Atlas v20260408  Zenodo record 17669692 (CC-BY-4.0), read remotely by HTTP range
Writes small clipped files under data/raw/{mcd64a1,atlas}/nilgiris/ (git-ignored).
Safe to re-run: existing files are kept.

    python human-facing/research/fetch_burned_area.py [--years 2012 2013 ...] [--only mcd64a1 rasters ignitions]
"""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import rasterio
import requests
import shapefile  # pyshp
from rasterio.env import Env
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw"
BOX = (76.0, 11.1, 77.2, 12.0)  # west, south, east, north: same box as patches/nilgiris
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
ZENODO = "https://zenodo.org/records/17669692/files/{z}.zip?download=1"
ATLAS_LAYERS = {"day_of_burn": "GeoTIFF_day_of_burn", "speed": "GeoTIFF_speed",
                "direction": "GeoTIFF_direction", "fire_line": "GeoTIFF_fire_line"}
MCD_ASSETS = ("Burn_Date", "Burn_Date_Uncertainty", "QA")


def clip(src_path, out_path):
    """Clip a sinusoidal raster to BOX and write a small GeoTIFF."""
    with rasterio.open(src_path) as s:
        b = transform_bounds("EPSG:4326", s.crs, *BOX)
        w = from_bounds(*b, s.transform).round_offsets().round_lengths()
        a = s.read(1, window=w)
        prof = s.profile
        prof.update(height=a.shape[0], width=a.shape[1], transform=s.window_transform(w),
                    compress="deflate", tiled=False)
        for k in ("blockxsize", "blockysize"):
            prof.pop(k, None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **prof) as d:
        d.write(a, 1)


def fetch_mcd64a1(years):
    out = DATA / "mcd64a1" / "nilgiris"
    for y in years:
        r = requests.post(STAC, json={"collections": ["modis-64A1-061"], "bbox": list(BOX),
                                      "datetime": f"{y}-01-01/{y}-12-31", "limit": 100}, timeout=120)
        r.raise_for_status()
        for f in sorted(r.json()["features"], key=lambda f: f["id"]):
            ym = f["properties"]["start_datetime"][:7].replace("-", "")
            for a in MCD_ASSETS:
                dst = out / f"{a}_{ym}.tif"
                if dst.exists():
                    continue
                href = requests.get(SIGN, params={"href": f["assets"][a]["href"]}, timeout=60).json()["href"]
                clip(href, dst)
            print("mcd64a1", ym, flush=True)


class RangeFile(io.RawIOBase):
    """Seekable HTTP-range file so zipfile can read single members of a remote zip."""

    def __init__(self, url):
        self.u, self.pos = url, 0
        self.n = int(requests.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.n + o
        return self.pos

    def readinto(self, b):
        e = min(self.n - 1, self.pos + len(b) - 1)
        if e < self.pos:
            return 0
        d = requests.get(self.u, headers={"Range": f"bytes={self.pos}-{e}"}, timeout=120).content
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def fetch_atlas_rasters(years):
    out = DATA / "atlas" / "nilgiris"
    with Env(GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=2, CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".zip"):
        for layer, z in ATLAS_LAYERS.items():
            url = ZENODO.format(z=z)
            names = zipfile.ZipFile(io.BufferedReader(RangeFile(url), 1 << 16)).namelist()
            for y in years:
                dst = out / f"{layer}_{y}.tif"
                if dst.exists():
                    continue
                inner = next(n for n in names if n.endswith(f"_{layer}_{y}.tif"))
                clip(f"/vsizip/{{/vsicurl/{url}}}/{inner}", dst)
                print("atlas", layer, y, flush=True)


def fetch_atlas_ignitions(years, local_zip=None):
    """Ignition points inside BOX, one csv for all years (yearly shapefile read from the zip)."""
    dst = DATA / "atlas" / "nilgiris" / "ignitions.csv"
    if dst.exists():
        return
    # Range reads of the Zenodo zip failed with BadZipFile, so a plain download (--ignitions-zip) is the reliable path
    src = local_zip or io.BufferedReader(RangeFile(ZENODO.format(z="SHP_ignitions")), 1 << 16)
    zf = zipfile.ZipFile(src)
    rows, fields = [], None
    for y in years:
        parts = {e: io.BytesIO(zf.read(f"GFA_v20260408_ignitions_{y}.{e}")) for e in ("shp", "dbf", "shx")}
        r = shapefile.Reader(**parts)
        fields = ["year"] + [f[0] for f in r.fields[1:]] + ["x", "y"]
        for sr in r.iterShapeRecords():
            x, yy = sr.shape.points[0]  # lon/lat degrees (checked against the .prj)
            if BOX[0] <= x <= BOX[2] and BOX[1] <= yy <= BOX[3]:
                rows.append([y, *sr.record, x, yy])
        print("ignitions", y, len(rows), flush=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ignitions-zip", help="local SHP_ignitions.zip (plain download from Zenodo)")
    ap.add_argument("--years", nargs="+", type=int, default=[2012, 2013, 2014, 2015, 2016])
    ap.add_argument("--only", nargs="+", choices=["mcd64a1", "rasters", "ignitions"],
                    default=["mcd64a1", "rasters", "ignitions"])
    a = ap.parse_args()
    if "mcd64a1" in a.only:
        fetch_mcd64a1(a.years)
    if "rasters" in a.only:
        fetch_atlas_rasters(a.years)
    if "ignitions" in a.only:
        fetch_atlas_ignitions(a.years, a.ignitions_zip)
