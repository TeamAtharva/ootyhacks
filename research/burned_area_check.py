"""Day-level check of NASA FIRMS (VIIRS) detections against MODIS MCD64A1 burn dates, Nilgiris 2012-2016.

Inputs : data/raw/firms/viirs-snpp_{year}_India.csv, data/raw/mcd64a1/nilgiris/Burn_Date_YYYYMM.tif
Output : research/results/burned_area_check.json
Method : each FIRMS detection (type 0, vegetation fire) is matched to the MCD64A1 pixel it falls in, or the
         8 neighbours (tolerance 1 pixel = 463 m). A match needs a burn date within +-WINDOW days of the
         detection date. Control: the same test with locations shuffled between detections (dates kept).
Run    : python research/burned_area_check.py
"""
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_transform

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "research" / "results" / "burned_area_check.json"
BOX = (76.0, 11.1, 77.2, 12.0)  # west, south, east, north
WINDOW = 8  # MCD64A1 is a monthly product with per-pixel date; VIIRS overpass can differ by days
YEARS = range(2012, 2017)


def load_burn_dates():
    """Return {YYYYMM: (array of day-of-year, transform)}, plus the raster CRS."""
    out, crs = {}, None
    for f in sorted((RAW / "mcd64a1" / "nilgiris").glob("Burn_Date_2*.tif")):
        with rasterio.open(f) as r:
            out[f.stem[-6:]] = (r.read(1), r.transform)
            crs = r.crs
    return out, crs


def burn_dates_near(arr, tr, x, y, rad=1):
    c, r = ~tr * (x, y)
    c, r = int(c), int(r)
    win = arr[max(0, r - rad):r + rad + 1, max(0, c - rad):c + rad + 1]
    return win[win > 0]


def match(dets, bd, xs, ys, shift):
    """Count detections whose date has a burned pixel in range. shift = days added to each detection date."""
    hits = 0
    for d, x, y, s in zip(dets, xs, ys, shift):
        d = d + timedelta(days=int(s))
        # check the detection month and the neighbours, because the window can cross a month edge
        for ym in {(d + timedelta(days=k)).strftime("%Y%m") for k in (-WINDOW, 0, WINDOW)}:
            if ym not in bd:
                continue
            arr, tr = bd[ym]
            doys = burn_dates_near(arr, tr, x, y)
            if len(doys) == 0:
                continue
            y0 = int(ym[:4])
            bdates = [date(y0, 1, 1) + timedelta(days=int(v) - 1) for v in doys]
            if any(abs((b - d).days) <= WINDOW for b in bdates):
                hits += 1
                break
    return hits


def main():
    bd, crs = load_burn_dates()
    assert len(bd) == 60, f"expected 60 monthly rasters, found {len(bd)}"
    f = pd.concat([pd.read_csv(RAW / "firms" / f"viirs-snpp_{y}_India.csv",
                               usecols=["latitude", "longitude", "acq_date", "type", "confidence"])
                   for y in YEARS])
    w, s, e, n = BOX
    f = f[(f.type == 0) & f.latitude.between(s, n) & f.longitude.between(w, e)]
    f = f.drop_duplicates(["latitude", "longitude", "acq_date"])
    dets = [date.fromisoformat(d) for d in f.acq_date]
    xs, ys = warp_transform("EPSG:4326", crs, f.longitude.tolist(), f.latitude.tolist())
    rng = np.random.default_rng(11)
    n_det = len(f)
    real = match(dets, bd, xs, ys, np.zeros(n_det))
    xa, ya = np.array(xs), np.array(ys)
    # control: keep each date, move the detection to another detection's location (fire-season and land mix kept)
    nulls = []
    for _ in range(5):
        p = rng.permutation(n_det)
        nulls.append(match(dets, bd, xa[p], ya[p], np.zeros(n_det)))
    res = {
        "detections": n_det,
        "window_days": WINDOW,
        "pixel_tolerance": 1,
        "matched": int(real),
        "share_matched": round(real / n_det, 4),
        "control_shuffled_locations_share_mean": round(float(np.mean(nulls)) / n_det, 4),
        "control_runs": [round(v / n_det, 4) for v in nulls],
        "lift_vs_control": round((real / n_det) / max(np.mean(nulls) / n_det, 1e-9), 1),
        "note": "FIRMS VIIRS 375 m vs MCD64A1 463 m; MCD64A1 misses small and cloud-covered burns, so a low "
                "share does not mean the detection is wrong. Not an accuracy of either product.",
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
