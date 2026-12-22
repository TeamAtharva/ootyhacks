"""Download every raw input for one region. No API key is needed. Existing files are kept."""
import math
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from app.config import ALL_YEARS, EAST, NORTH, OSM_ZONE, RAW, REGION, SOUTH, WEST

FIRMS = "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_India.csv"
DEM = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{t}_00_DEM/"
       "Copernicus_DSM_COG_10_{t}_00_DEM.tif")
WORLDCOVER = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
              "ESA_WorldCover_10m_2021_v200_{t}_Map.tif")
OSM = "https://download.geofabrik.de/asia/india/{zone}-latest.osm.pbf"
METEO = "https://archive-api.open-meteo.com/v1/archive"
DAILY = ["temperature_2m_max", "relative_humidity_2m_min", "wind_speed_10m_max",
         "wind_direction_10m_dominant", "precipitation_sum", "vapour_pressure_deficit_max",
         "et0_fao_evapotranspiration", "soil_moisture_0_to_7cm_mean"]


def download(url, path, attempts=30):
    """Fetch url to path, resuming a partial file if the connection drops."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    for attempt in range(attempts):
        done = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={done}-"} if done else {}
        try:
            with httpx.stream("GET", url, headers=headers, timeout=60, follow_redirects=True) as r:
                r.raise_for_status()
                with open(tmp, "ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
            tmp.replace(path)
            return
        except httpx.HTTPError as e:
            print(path.name, "retry", attempt, type(e).__name__, flush=True)
            time.sleep(5)
    raise RuntimeError(f"download failed: {url}")


def tiles(step):
    """Names of the step x step degree tiles that cover the box."""
    for lat in range(math.floor(SOUTH / step) * step, math.ceil(NORTH), step):
        for lon in range(math.floor(WEST / step) * step, math.ceil(EAST), step):
            yield lat, lon


def dem_paths():
    return [RAW / f"dem_N{a:02d}_00_E{o:03d}.tif" for a, o in tiles(1)]


def cover_paths():
    return [RAW / f"wc_N{a:02d}E{o:03d}.tif" for a, o in tiles(3)]


def fetch_firms():
    """Country-wide files, shared by every region."""
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(lambda y: download(FIRMS.format(y=y), RAW / "firms" / f"india_{y}.csv"), ALL_YEARS))


def weather_points():
    """Weather grid: 0.25 degrees on the testbed, 0.4 elsewhere to respect the free API's limits."""
    step = 0.25 if REGION == "nilgiris" else 0.4
    lats, lons = np.arange(SOUTH + 0.1, NORTH, step), np.arange(WEST + 0.1, EAST, step)
    return [(round(a, 2), round(o, 2)) for a in lats for o in lons]


def weather_season(year):
    """One season, December to May, so drought state is warmed up before January."""
    path = RAW / "weather" / REGION / f"{year}.csv"
    if path.exists():
        return
    pts = weather_points()
    params = {"latitude": ",".join(str(p[0]) for p in pts),
              "longitude": ",".join(str(p[1]) for p in pts),
              "start_date": f"{year - 1}-12-01", "end_date": f"{year}-05-31",
              "daily": ",".join(DAILY), "timezone": "Asia/Kolkata"}
    for attempt in range(20):
        wait = 10
        try:
            r = httpx.get(METEO, params=params, timeout=45)
            if r.status_code == 429:
                print("weather", year, r.json().get("reason"), flush=True)
                wait = 65
            r.raise_for_status()
            break
        except httpx.HTTPError:  # rate limit or weak wifi
            time.sleep(wait)
    else:
        raise RuntimeError(f"weather {year} failed")
    frames = []
    for i, (loc, p) in enumerate(zip(r.json(), pts)):
        d = pd.DataFrame(loc["daily"])
        d.insert(0, "point", i)
        d["plat"], d["plon"], d["pelev"] = p[0], p[1], loc["elevation"]
        frames.append(d)
    pd.concat(frames).to_csv(path, index=False)


def fetch_weather():
    (RAW / "weather" / REGION).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(weather_season, ALL_YEARS))


def main():
    fetch_firms()
    for (a, o), path in zip(tiles(1), dem_paths()):
        download(DEM.format(t=f"N{a:02d}_00_E{o:03d}"), path)
    for (a, o), path in zip(tiles(3), cover_paths()):
        download(WORLDCOVER.format(t=f"N{a:02d}E{o:03d}"), path)
    fetch_weather()
    download(OSM.format(zone=OSM_ZONE), RAW / f"{OSM_ZONE}.osm.pbf")
    print(REGION, "raw data complete")


if __name__ == "__main__":
    main()
