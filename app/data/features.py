"""One row per wildland 1 km cell per fire-season day: what we knew that morning, and the label.

Weather for the day is ERA5 reanalysis, i.e. it stands in for a perfect forecast.
Fire history and recent-fire features only ever look at earlier days.
"""
import numpy as np
import pandas as pd

from app.config import (ALL_YEARS, COARSE_M, EAST, NORTH, OUT, RAW, REGION, SEASON_MONTHS, SOUTH,
                        WEST)
from app.data import fwi
from app.data.grid import to_rc

FWI_COLS = ["ffmc", "dmc", "dc", "isi", "bui", "fwi"]


def load_fires():
    """VIIRS vegetation fires in the box, dated in Indian time (the files are UTC)."""
    cols = ["latitude", "longitude", "acq_date", "acq_time", "type", "frp"]
    d = pd.concat(pd.read_csv(p, usecols=cols) for p in sorted((RAW / "firms").glob("india_*.csv")))
    d = d[(d.type == 0) & d.latitude.between(SOUTH, NORTH) & d.longitude.between(WEST, EAST)]
    utc = pd.to_datetime(d.acq_date) + pd.to_timedelta(d.acq_time // 100 * 60 + d.acq_time % 100, "min")
    return d.assign(date=(utc + pd.Timedelta("5h30m")).dt.normalize())


def fire_cube(fires, dates, shape, x0, y1):
    """Boolean (days, rows, cols): was a fire seen in this cell on this day."""
    cube = np.zeros((len(dates), *shape), bool)
    f = fires[fires.date.isin(dates)]
    if len(f):
        r, c = to_rc(f.latitude, f.longitude, x0, y1, COARSE_M)
        t = dates.get_indexer(f.date)
        ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
        cube[t[ok], r[ok], c[ok]] = True
    return cube


def around(a):
    """Sum over each cell's 3x3 neighbourhood (last two axes)."""
    p = np.pad(a.astype("float32"), [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)])
    return sum(p[..., 1 + i:p.shape[-2] - 1 + i, 1 + j:p.shape[-1] - 1 + j]
               for i in (-1, 0, 1) for j in (-1, 0, 1))


def season_weather(year):
    """Arrays (days, points) from 1 December to 31 May, plus point coordinates."""
    d = pd.read_csv(RAW / "weather" / REGION / f"{year}.csv", parse_dates=["time"])
    wide = lambda c: d.pivot(index="time", columns="point", values=c).ffill().bfill()
    t, h = wide("temperature_2m_max"), wide("relative_humidity_2m_min")
    wind, rain = wide("wind_speed_10m_max"), wide("precipitation_sum")
    out = {"tmax": t, "rhmin": h, "wind": wind, "rain": rain,
           "vpd": wide("vapour_pressure_deficit_max"), "et0": wide("et0_fao_evapotranspiration"),
           "soil": wide("soil_moisture_0_to_7cm_mean"),
           "rain_7": rain.rolling(7, min_periods=1).sum(),
           "rain_30": rain.rolling(30, min_periods=1).sum()}
    dry = np.zeros(rain.shape, "float32")
    for i in range(len(rain)):
        dry[i] = np.where(rain.values[i] < 1.0, (dry[i - 1] if i else 0) + 1, 0)
    index = fwi.run(t.values, h.values, wind.values, rain.values)
    arrays = {k: v.values.astype("float32") for k, v in out.items()}
    arrays["dry_days"] = dry
    arrays["wind_from"] = wide("wind_direction_10m_dominant").values.astype("float32")  # degrees
    arrays.update({k: v.astype("float32") for k, v in index.items()})
    pts = d.drop_duplicates("point").sort_values("point")[["plat", "plon"]].to_numpy()
    return t.index, arrays, pts


def year_table(year, cells, fires, shape, x0, y1, history):
    days, weather, pts = season_weather(year)
    keep = np.isin(days.month, SEASON_MONTHS) & (days.year == year)
    wild = cells[cells.wild]
    r, c = wild.row.to_numpy(), wild.col.to_numpy()
    nearest = np.argmin((wild.lat.to_numpy()[:, None] - pts[:, 0]) ** 2
                        + (wild.lon.to_numpy()[:, None] - pts[:, 1]) ** 2, axis=1)
    cube = fire_cube(fires, days, shape, x0, y1)
    near = around(cube)
    recent = sum(np.concatenate([np.zeros((k, *shape), "float32"), near[:-k]]) for k in (1, 2, 3))
    n_days, n_cells = keep.sum(), len(wild)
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


def main():
    cells = pd.read_parquet(OUT / "cells.parquet")
    x0, y1 = np.load(OUT / "fine.npz")["origin"]
    shape = (int(cells.row.max()) + 1, int(cells.col.max()) + 1)
    fires = load_fires()
    folder = OUT / "days"
    folder.mkdir(parents=True, exist_ok=True)
    past = []
    for year in ALL_YEARS:
        history = np.mean(past, axis=0) if past else None
        table, seen = year_table(year, cells, fires, shape, x0, y1, history)
        past.append(seen)
        table.to_parquet(folder / f"{year}.parquet", index=False)
        print(year, len(table), "rows,", int(table.fire.sum()), "fire cell-days", flush=True)


if __name__ == "__main__":
    main()
