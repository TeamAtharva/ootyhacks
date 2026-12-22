"""Build the static landscape: 100 m layers for the simulator, 1 km table for the risk model."""
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform, transform_bounds
from scipy.ndimage import distance_transform_edt

from app.config import BLOCK, COARSE_M, CRS, EAST, FINE_M, NORTH, OUT, SOUTH, WEST
from app.data.fetch import cover_paths, dem_paths

NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built"}


def frame():
    """Largest 1 km-aligned rectangle inside the lat/lon box."""
    x, y = transform("EPSG:4326", CRS, [WEST, WEST, EAST, EAST], [SOUTH, NORTH, SOUTH, NORTH])
    up, down = lambda v: int(np.ceil(v / COARSE_M) * COARSE_M), lambda v: int(v // COARSE_M * COARSE_M)
    x0, x1, y0, y1 = up(max(x[:2])), down(min(x[2:])), up(max(y[0], y[2])), down(min(y[1], y[3]))
    return x0, y0, x1, y1


def load(paths, resampling, dtype, shape, tf):
    out = np.zeros(shape, dtype)
    for p in paths:
        with rasterio.open(p) as src:
            window = src.window(*transform_bounds(CRS, src.crs, *rasterio.transform.array_bounds(*shape, tf),
                                                  densify_pts=21)).round_offsets().round_lengths()
            window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            tmp = np.zeros(shape, dtype)
            reproject(src.read(1, window=window), tmp, src_transform=src.window_transform(window),
                      src_crs=src.crs, dst_transform=tf, dst_crs=CRS, resampling=resampling)
            out = np.where(tmp != 0, tmp, out)
    return out


def to_rc(lat, lon, x0, y1, size):
    x, y = transform("EPSG:4326", CRS, list(lon), list(lat))
    return ((y1 - np.array(y)) // size).astype(int), ((np.array(x) - x0) // size).astype(int)


def block(a, f=np.mean):
    h, w = a.shape
    return f(a.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK), axis=(1, 3))


def distance_km(lat, lon, shape, x0, y1):
    r, c = to_rc(lat, lon, x0, y1, FINE_M)
    ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    mask = np.ones(shape, bool)
    mask[r[ok], c[ok]] = False
    return (distance_transform_edt(mask) * FINE_M / 1000).astype("float32")


def main():
    x0, y0, x1, y1 = frame()
    shape = ((y1 - y0) // FINE_M, (x1 - x0) // FINE_M)
    tf = from_origin(x0, y1, FINE_M, FINE_M)
    dem = load(dem_paths(), Resampling.average, "float32", shape, tf)
    fuel = load(cover_paths(), Resampling.mode, "uint8", shape, tf)
    dzdy, dzdx = np.gradient(dem, FINE_M)
    dzdy = -dzdy  # rows run north to south
    roads, places = pd.read_parquet(OUT / "roads.parquet"), pd.read_parquet(OUT / "places.parquet")
    road_km = distance_km(roads.lat, roads.lon, shape, x0, y1)
    place_km = distance_km(places.lat, places.lon, shape, x0, y1)
    np.savez_compressed(OUT / "fine.npz", dem=dem, fuel=fuel, dzdx=dzdx.astype("float32"),
                        dzdy=dzdy.astype("float32"), road_km=road_km, place_km=place_km,
                        origin=np.array([x0, y1]))

    t = {"elev": block(dem), "relief": block(dem, np.ptp),
         "slope": block(np.degrees(np.arctan(np.hypot(dzdx, dzdy)))),
         "south_facing": block(dzdy / (np.hypot(dzdx, dzdy) + 1e-6)),
         "west_facing": block(dzdx / (np.hypot(dzdx, dzdy) + 1e-6)),
         "road_km": block(road_km), "place_km": block(place_km)}
    for code, name in NAMES.items():
        t[name] = block((fuel == code).astype("float32"))
    h, w = t["elev"].shape
    rr, cc = np.mgrid[:h, :w]
    df = pd.DataFrame({k: v.ravel().astype("float32") for k, v in t.items()})
    df.insert(0, "row", rr.ravel())
    df.insert(1, "col", cc.ravel())
    lon, lat = transform(CRS, "EPSG:4326", x0 + (df.col + .5) * COARSE_M, y1 - (df.row + .5) * COARSE_M)
    df["lat"], df["lon"] = lat, lon
    # Wildland only: farm-waste burning is a different problem from forest fire.
    df["wild"] = (df.tree + df.shrub + df.grass) >= 0.5
    df.to_parquet(OUT / "cells.parquet")
    print("fine", shape, "coarse", (h, w), "wild cells", int(df.wild.sum()),
          "elev", dem.min(), dem.max(), "fuel", dict(zip(*np.unique(fuel, return_counts=True))))


if __name__ == "__main__":
    main()
