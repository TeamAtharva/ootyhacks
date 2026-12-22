"""Patch-aware version of the risk table: one row per wildland 1 km cell per fire-season day.

Same columns for every biome patch, so one model can train on five patches and test on the sixth
(leave-one-biome-out). Differences from app/data/features.py: the patch box, UTM zone, local time zone
and season window come from the Patch, there is no village distance (OSM place data exists only for
Nilgiris), and the label comes from the FIRMS country files.

Season label = the year the weather window ends in (see app/data/fetch_patches.py WINDOWS). The first
month of each window is warm-up for the fire-weather indices and is dropped from the table.
Fire history and recent-fire features only ever look at earlier days.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform, transform_bounds
from scipy.ndimage import distance_transform_edt

from app.config import BLOCK, COARSE_M, DATA, FINE_M, REPO
from app.data import fwi
from app.data.fetch_patches import TZ
from app.data.patches import PATCHES

OUT = DATA / "processed_patches"  # separate from the single-region pipeline in processed/
FIRMS_DIR = DATA / "raw" / "firms_country"
NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built"}
SEASON_YEARS = range(2012, 2026)


def patch_dir(name):
    """Raw files for a patch; Nilgiris was fetched into the repo copy only."""
    for root in (DATA / "raw" / "patches", REPO / "data" / "raw" / "patches"):
        if (root / name / "dem.tif").exists():
            return root / name
    raise FileNotFoundError(f"no raw files for patch {name}")


def frame(patch):
    """Largest 1 km-aligned rectangle inside the lat/lon box, in the patch UTM zone."""
    s, n, w, e = patch.box
    crs = f"EPSG:{patch.epsg}"
    x, y = transform("EPSG:4326", crs, [w, w, e, e], [s, n, s, n])
    up, down = lambda v: int(np.ceil(v / COARSE_M) * COARSE_M), lambda v: int(v // COARSE_M * COARSE_M)
    return up(max(x[:2])), up(max(y[0], y[2])), down(min(x[2:])), down(min(y[1], y[3]))


def read_layer(path, crs, resampling, dtype, shape, tf):
    out = np.zeros(shape, dtype)
    with rasterio.open(path) as src:
        window = src.window(*transform_bounds(crs, src.crs, *rasterio.transform.array_bounds(*shape, tf),
                                              densify_pts=21)).round_offsets().round_lengths()
        window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        reproject(src.read(1, window=window), out, src_transform=src.window_transform(window),
                  src_crs=src.crs, dst_transform=tf, dst_crs=crs, resampling=resampling)
    return out


def densify(coords, step=0.0008):
    """Add points along a way so no gap is longer than ~90 m (step in degrees)."""
    pts = np.asarray(coords, float)
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(int(np.ceil(np.abs(b - a).max() / step)), 1)
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.concatenate(out)


def road_points(path):
    ways = json.loads(Path(path).read_text())["ways"]
    return np.concatenate([densify(w["coords"]) for w in ways if len(w["coords"]) > 1]) if ways else np.empty((0, 2))


def to_rc(lat, lon, crs, x0, y1, size):
    x, y = transform("EPSG:4326", crs, list(lon), list(lat))
    return ((y1 - np.array(y)) // size).astype(int), ((np.array(x) - x0) // size).astype(int)


def block(a, f=np.mean):
    h, w = a.shape
    return f(a.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK), axis=(1, 3))


def cells_table(patch):
    """Static 1 km table: terrain, cover, road distance, wild flag."""
    raw, crs = patch_dir(patch.name), f"EPSG:{patch.epsg}"
    x0, y0, x1, y1 = frame(patch)
    shape = ((y1 - y0) // FINE_M, (x1 - x0) // FINE_M)
    tf = from_origin(x0, y1, FINE_M, FINE_M)
    dem = read_layer(raw / "dem.tif", crs, Resampling.average, "float32", shape, tf)
    fuel = read_layer(raw / "worldcover.tif", crs, Resampling.mode, "uint8", shape, tf)
    dzdy, dzdx = np.gradient(dem, FINE_M)
    dzdy = -dzdy  # rows run north to south
    pts = road_points(raw / "osm_roads.json")
    mask = np.ones(shape, bool)
    if len(pts):
        r, c = to_rc(pts[:, 1], pts[:, 0], crs, x0, y1, FINE_M)
        ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
        mask[r[ok], c[ok]] = False
    road_km = (distance_transform_edt(mask) * FINE_M / 1000).astype("float32") if not mask.all() \
        else np.full(shape, np.nan, "float32")
    norm = np.hypot(dzdx, dzdy) + 1e-6
    t = {"elev": block(dem), "relief": block(dem, np.ptp), "slope": block(np.degrees(np.arctan(norm - 1e-6))),
         "south_facing": block(dzdy / norm), "west_facing": block(dzdx / norm), "road_km": block(road_km)}
    for code, name in NAMES.items():
        t[name] = block((fuel == code).astype("float32"))
    h, w = t["elev"].shape
    rr, cc = np.mgrid[:h, :w]
    df = pd.DataFrame({k: v.ravel().astype("float32") for k, v in t.items()})
    df.insert(0, "row", rr.ravel())
    df.insert(1, "col", cc.ravel())
    lon, lat = transform(crs, "EPSG:4326", x0 + (df.col + .5) * COARSE_M, y1 - (df.row + .5) * COARSE_M)
    df["lat"], df["lon"] = lat, lon
    df["wild"] = (df.tree + df.shrub + df.grass) >= 0.5
    return df, (x0, y1), (h, w)


def load_fires(patch, years):
    """VIIRS vegetation fires in the box, dated in the patch's local time zone."""
    s, n, w, e = patch.box
    cols = ["latitude", "longitude", "acq_date", "acq_time", "type"]
    paths = [FIRMS_DIR / f"viirs-snpp_{y}_{patch.firms_country}.csv" for y in years]
    d = pd.concat(pd.read_csv(p, usecols=cols) for p in paths if p.exists())
    d = d[(d.type == 0) & d.latitude.between(s, n) & d.longitude.between(w, e)]
    utc = pd.to_datetime(d.acq_date) + pd.to_timedelta(d.acq_time // 100 * 60 + d.acq_time % 100, "min")
    local = utc.dt.tz_localize("UTC").dt.tz_convert(TZ[patch.name]).dt.tz_localize(None)
    return d.assign(date=local.dt.normalize())


def fire_cube(fires, dates, shape, patch, origin):
    """Boolean (days, rows, cols): was a fire seen in this cell on this day."""
    cube = np.zeros((len(dates), *shape), bool)
    f = fires[fires.date.isin(dates)]
    if len(f):
        r, c = to_rc(f.latitude, f.longitude, f"EPSG:{patch.epsg}", *origin, COARSE_M)
        t = dates.get_indexer(f.date)
        ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
        cube[t[ok], r[ok], c[ok]] = True
    return cube


def around(a):
    """Sum over each cell's 3x3 neighbourhood (last two axes)."""
    p = np.pad(a.astype("float32"), [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)])
    return sum(p[..., 1 + i:p.shape[-2] - 1 + i, 1 + j:p.shape[-1] - 1 + j]
               for i in (-1, 0, 1) for j in (-1, 0, 1))


def season_weather(patch, year):
    """Arrays (days, points) over the weather window, plus point coordinates."""
    d = pd.read_csv(patch_dir(patch.name) / "weather" / f"{year}.csv", parse_dates=["time"])
    wide = lambda c: d.pivot(index="time", columns="point", values=c).ffill().bfill()
    t, h = wide("temperature_2m_max"), wide("relative_humidity_2m_min")
    wind, rain = wide("wind_speed_10m_max"), wide("precipitation_sum")
    out = {"tmax": t, "rhmin": h, "wind": wind, "rain": rain,
           "vpd": wide("vapour_pressure_deficit_max"), "et0": wide("et0_fao_evapotranspiration"),
           "soil": wide("soil_moisture_0_to_7cm_mean"),
           "rain_7": rain.rolling(7, min_periods=1).sum(), "rain_30": rain.rolling(30, min_periods=1).sum()}
    dry = np.zeros(rain.shape, "float32")
    for i in range(len(rain)):
        dry[i] = np.where(rain.values[i] < 1.0, (dry[i - 1] if i else 0) + 1, 0)
    index = fwi.run(t.values, h.values, wind.values, rain.values)
    arrays = {k: v.values.astype("float32") for k, v in out.items()}
    arrays["dry_days"] = dry
    arrays["wind_from"] = wide("wind_direction_10m_dominant").values.astype("float32")
    arrays.update({k: v.astype("float32") for k, v in index.items()})
    pts = d.drop_duplicates("point").sort_values("point")[["plat", "plon"]].to_numpy()
    return t.index, arrays, pts


def keep_days(days):
    """Drop the first month of the window (warm-up for the fire-weather indices)."""
    return days >= (days.min().to_period("M") + 1).to_timestamp()


def year_table(patch, year, cells, fires, shape, origin, history):
    days, weather, pts = season_weather(patch, year)
    keep = np.asarray(keep_days(days))
    wild = cells[cells.wild]
    r, c = wild.row.to_numpy(), wild.col.to_numpy()
    nearest = np.argmin((wild.lat.to_numpy()[:, None] - pts[:, 0]) ** 2
                        + (wild.lon.to_numpy()[:, None] - pts[:, 1]) ** 2, axis=1)
    cube = fire_cube(fires, days, shape, patch, origin)
    near = around(cube)
    recent = sum(np.concatenate([np.zeros((k, *shape), "float32"), near[:-k]]) for k in (1, 2, 3))
    n_days, n_cells = int(keep.sum()), len(wild)
    table = {"date": np.repeat(days[keep], n_cells), "row": np.tile(r, n_days), "col": np.tile(c, n_days),
             "doy": np.repeat(days[keep].dayofyear.to_numpy("float32"), n_cells)}
    for col in wild.columns.drop(["row", "col", "lat", "lon", "wild"]):
        table[col] = np.tile(wild[col].to_numpy("float32"), n_days)
    for name, a in weather.items():
        table[name] = a[keep][:, nearest].ravel()
    table["hist_rate"] = np.tile(history[r, c] if history is not None else np.full(n_cells, np.nan),
                                 n_days).astype("float32")
    table["recent_near"] = recent[keep][:, r, c].ravel().astype("float32")
    table["fire"] = cube[keep][:, r, c].ravel().astype("int8")
    return pd.DataFrame(table), around(cube[keep].sum(axis=0))


def build(name, years=SEASON_YEARS):
    patch, folder = PATCHES[name], OUT / name / "days"
    folder.mkdir(parents=True, exist_ok=True)
    cells, origin, shape = cells_table(patch)
    cells.to_parquet(OUT / name / "cells.parquet")
    fires = load_fires(patch, range(min(years) - 1, max(years) + 1))
    past = []
    for year in years:
        history = np.mean(past, axis=0) if past else None
        table, seen = year_table(patch, year, cells, fires, shape, origin, history)
        past.append(seen)
        table.to_parquet(folder / f"{year}.parquet", index=False)
        print(name, year, len(table), "rows,", int(table.fire.sum()), "fire cell-days", flush=True)


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:] or PATCHES:
        build(n)
