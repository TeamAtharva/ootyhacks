"""Download raw inputs for the five transfer patches. No API key is needed. Safe to re-run: existing files are kept.

    python -m app.data.fetch_patches                 # everything, all transfer patches
    python -m app.data.fetch_patches --only kutai --sources dem worldcover
    python -m app.data.fetch_patches --sources weather   # slow: Open-Meteo free limit is 5,000 calls per hour

Files go to RAW/patches/<patch>/: dem.tif, worldcover.tif, osm_roads.json, weather/<year>.csv.
"""
import argparse
import json
import math
import time

import httpx
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge

from app.config import ALL_YEARS, RAW
from app.data.fetch import DAILY, METEO
from app.data.patches import PATCHES

DEM = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{t}_00_DEM/"
       "Copernicus_DSM_COG_10_{t}_00_DEM.tif")
WORLDCOVER = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
              "ESA_WorldCover_10m_2021_v200_{t}_Map.tif")
OVERPASS = "https://overpass-api.de/api/interpreter"
UA = {"User-Agent": "fireline-hackathon-data-fetch/0.1"}
ROADS = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|track|living_street"
         "|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link")

# Fire-season weather windows, chosen from the FIRMS monthly cell-days in hackathon/MISSION.md. The first month
# is warm-up so soil and drought state settle before the fire months. A window may cross the new year; the
# season label is the year the window ends in.
WINDOWS = {  # patch: (first month, last month)
    "kutai": (6, 11),           # fire peaks Sep to Oct
    "simlipal": (1, 5),         # peak Mar
    "kumaon": (1, 6),           # peak Apr to May
    "wood_buffalo": (4, 9),     # peak Jun to Jul
    "blue_mountains": (8, 3),   # peak Dec, crosses the new year
    "nilgiris": (11, 4),        # FIRMS cell-days Dec to Apr, peak Feb to Mar; Nov is warm-up; crosses the new year
}
TZ = {"kutai": "Asia/Makassar", "simlipal": "Asia/Kolkata", "kumaon": "Asia/Kolkata",
      "wood_buffalo": "America/Edmonton", "blue_mountains": "Australia/Sydney", "nilgiris": "Asia/Kolkata"}


def dem_tiles(box):
    s, n, w, e = box
    names = []
    for la in range(math.floor(s), math.floor(n) + 1):
        for lo in range(math.floor(w), math.floor(e) + 1):
            names.append(f"{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
    return names


def worldcover_tiles(box):
    s, n, w, e = box
    names = []
    for la in range(3 * math.floor(s / 3), 3 * math.floor(n / 3) + 1, 3):
        for lo in range(3 * math.floor(w / 3), 3 * math.floor(e / 3) + 1, 3):
            names.append(f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
    return names


def clip_cogs(urls, box, out):
    """Read only the box from remote Cloud Optimised GeoTIFFs and write one local file."""
    if out.exists():
        return
    s, n, w, e = box
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5",
                      GDAL_HTTP_RETRY_DELAY="3", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        srcs = [rasterio.open(u) for u in urls]
        try:
            arr, tf = merge(srcs, bounds=(w, s, e, n))
            prof = {"driver": "GTiff", "height": arr.shape[1], "width": arr.shape[2], "count": arr.shape[0],
                    "dtype": arr.dtype, "crs": srcs[0].crs, "transform": tf, "compress": "deflate",
                    "tiled": True, "blockxsize": 512, "blockysize": 512, "nodata": srcs[0].nodata}
        finally:
            for d in srcs:
                d.close()
    tmp = out.with_suffix(".part")
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(arr)
    tmp.replace(out)
    print("wrote", out, arr.shape, flush=True)


def fetch_dem(p):
    urls = [DEM.format(t=t) for t in dem_tiles(p.box)]
    clip_cogs(urls, p.box, RAW / "patches" / p.name / "dem.tif")


def fetch_worldcover(p):
    urls = [WORLDCOVER.format(t=t) for t in worldcover_tiles(p.box)]
    clip_cogs(urls, p.box, RAW / "patches" / p.name / "worldcover.tif")


def overpass(query):
    for attempt in range(8):
        try:
            r = httpx.post(OVERPASS, data={"data": query}, headers=UA, timeout=300)
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                return r.json()
            print("overpass", r.status_code, "retry", attempt, flush=True)
        except httpx.HTTPError as e:
            print("overpass", type(e).__name__, "retry", attempt, flush=True)
        time.sleep(20 * (attempt + 1))
    raise RuntimeError("overpass failed")


def fetch_osm(p, step=0.25):
    """Roads and settlements, queried in 0.25 degree cells so no single query times out."""
    out = RAW / "patches" / p.name / "osm_roads.json"
    if out.exists():
        return
    s, n, w, e = p.box
    ways, places = {}, {}
    for a in np.arange(s, n, step):
        for o in np.arange(w, e, step):
            bb = f"{a:.4f},{o:.4f},{min(a + step, n):.4f},{min(o + step, e):.4f}"
            q = (f'[out:json][timeout:240];(way["highway"~"^({ROADS})$"]({bb});'
                 f'node["place"~"^(city|town|village|hamlet)$"]({bb}););out geom tags;')
            for el in overpass(q)["elements"]:
                t = el.get("tags", {})
                if el["type"] == "way":
                    ways[el["id"]] = {"id": el["id"], "highway": t.get("highway"), "surface": t.get("surface"),
                                      "tracktype": t.get("tracktype"), "name": t.get("name"),
                                      "coords": [[g["lon"], g["lat"]] for g in el.get("geometry", []) if g]}
                elif el["type"] == "node":
                    places[el["id"]] = {"id": el["id"], "place": t.get("place"), "name": t.get("name"),
                                        "population": t.get("population"), "lat": el["lat"], "lon": el["lon"]}
            time.sleep(2)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_text(json.dumps({"patch": p.name, "box": p.box, "ways": list(ways.values()),
                               "places": list(places.values())}), encoding="utf-8")
    tmp.replace(out)
    print("wrote", out, len(ways), "ways", len(places), "places", flush=True)


def weather_points(box):
    """3 by 3 points at 10, 50 and 90 percent of the box, close to the 0.25 degree ERA5 spacing."""
    s, n, w, e = box
    lats = np.linspace(s + 0.1 * (n - s), n - 0.1 * (n - s), 3)
    lons = np.linspace(w + 0.1 * (e - w), e - 0.1 * (e - w), 3)
    return [(round(float(a), 3), round(float(o), 3)) for a in lats for o in lons]


def season_dates(name, year):
    m0, m1 = WINDOWS[name]
    y0 = year if m0 <= m1 else year - 1
    last = pd.Timestamp(year=year, month=m1, day=1) + pd.offsets.MonthEnd(0)
    return f"{y0}-{m0:02d}-01", last.strftime("%Y-%m-%d")


def weather_season(p, year):
    path = RAW / "patches" / p.name / "weather" / f"{year}.csv"
    if path.exists():
        return
    pts = weather_points(p.box)
    start, end = season_dates(p.name, year)
    params = {"latitude": ",".join(str(a) for a, _ in pts), "longitude": ",".join(str(o) for _, o in pts),
              "start_date": start, "end_date": end, "daily": ",".join(DAILY), "timezone": TZ[p.name]}
    for attempt in range(40):
        try:
            r = httpx.get(METEO, params=params, timeout=60)
            if r.status_code == 429:
                reason = r.json().get("reason", "")
                if "daily" in reason.lower():
                    raise SystemExit(f"Open-Meteo daily limit reached at {p.name} {year}. Re-run tomorrow.")
                wait = 65 if "inute" in reason else 300
                print("weather", p.name, year, f"rate limit, wait {wait} s:", reason[:60], flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            break
        except httpx.HTTPError as e:
            print("weather", p.name, year, "retry", attempt, type(e).__name__, flush=True)
            time.sleep(15)
    else:
        raise RuntimeError(f"weather {p.name} {year} failed")
    frames = []
    for i, (loc, pt) in enumerate(zip(r.json(), pts)):
        d = pd.DataFrame(loc["daily"])
        d.insert(0, "point", i)
        d["plat"], d["plon"], d["pelev"] = pt[0], pt[1], loc["elevation"]
        frames.append(d)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(path, index=False)
    print("wrote", path, flush=True)
    time.sleep(1)


def fetch_weather(p):
    for y in ALL_YEARS:
        weather_season(p, y)


STEPS = {"dem": fetch_dem, "worldcover": fetch_worldcover, "osm": fetch_osm, "weather": fetch_weather}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[n for n in PATCHES if n in WINDOWS])
    ap.add_argument("--sources", nargs="*", default=list(STEPS), choices=list(STEPS))
    a = ap.parse_args()
    for name in a.only:
        for src in a.sources:
            print("==", name, src, flush=True)
            STEPS[src](PATCHES[name])


if __name__ == "__main__":
    main()
