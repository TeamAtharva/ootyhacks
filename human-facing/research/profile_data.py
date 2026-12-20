"""Read-only profile of data/ patches. Writes only to human-facing/research/results/.

Answers: Q1 coverage, Q2 signal (monthly), Q3 transfer similarity, Q4 design.
Usage: python human-facing/research/profile_data.py
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

PATCHES = ["simlipal", "kumaon", "kutai", "blue_mountains", "wood_buffalo"]
WC_NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built",
            60: "bare", 70: "snow", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss"}
BURNABLE = {10, 20, 30, 40, 90, 95, 100}
MAX_PX = 1500  # decimate large rasters for speed


def read_small(path, resampling):
    with rasterio.open(path) as src:
        scale = max(src.width, src.height) / MAX_PX
        shape = (max(1, int(src.height / scale)), max(1, int(src.width / scale))) if scale > 1 else (src.height, src.width)
        arr = src.read(1, out_shape=shape, resampling=resampling)
        return arr, src.bounds, src.nodata


def km_per_deg(lat):
    return 111.32 * math.cos(math.radians(lat)), 110.57


def dem_stats(p):
    arr, b, nodata = read_small(p, Resampling.average)
    arr = arr.astype("float64")
    if nodata is not None:
        arr[arr == nodata] = np.nan
    lat0 = (b.top + b.bottom) / 2
    kx, ky = km_per_deg(lat0)
    area = (b.right - b.left) * kx * (b.top - b.bottom) * ky
    dx = (b.right - b.left) * kx * 1000 / arr.shape[1]
    dy = (b.top - b.bottom) * ky * 1000 / arr.shape[0]
    gy, gx = np.gradient(arr, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    valid = arr[np.isfinite(arr)]
    s = slope[np.isfinite(slope)]
    return {
        "area_km2": round(area), "lat_c": round(lat0, 2), "lon_c": round((b.left + b.right) / 2, 2),
        "elev_p5": np.percentile(valid, 5), "elev_p50": np.percentile(valid, 50),
        "elev_p95": np.percentile(valid, 95), "elev_std": valid.std(),
        "slope_p50": np.percentile(s, 50), "slope_p95": np.percentile(s, 95),
        "slope_mean": s.mean(),
    }


def wc_stats(p):
    arr, _, _ = read_small(p, Resampling.nearest)
    vals, cnt = np.unique(arr[arr > 0], return_counts=True)
    tot = cnt.sum()
    out = {f"pct_{WC_NAMES.get(int(v), int(v))}": 100 * c / tot for v, c in zip(vals, cnt)}
    out["pct_burnable"] = 100 * sum(c for v, c in zip(vals, cnt) if int(v) in BURNABLE) / tot
    return out


def osm_stats(p, area_km2):
    if not p.exists():
        return {"osm": "no"}
    j = json.loads(p.read_text(encoding="utf-8"))
    ways, places = j.get("ways", []), j.get("places", [])
    pts = []
    km = 0.0
    for w in ways:
        c = np.asarray(w.get("coords", []), dtype="float64")
        if len(c) < 2:
            continue
        kx, ky = km_per_deg(c[:, 1].mean())
        km += np.hypot(np.diff(c[:, 0]) * kx, np.diff(c[:, 1]) * ky).sum()
        pts.append(c)
    out = {"osm": "yes", "n_ways": len(ways), "n_places": len(places), "road_km": round(km),
           "road_km_per_km2": km / area_km2 if area_km2 else np.nan}
    if pts:
        allp = np.vstack(pts)
        kx, ky = km_per_deg(allp[:, 1].mean())
        tree = cKDTree(np.c_[allp[:, 0] * kx, allp[:, 1] * ky])
        lo, hi = allp.min(0), allp.max(0)
        rng = np.random.default_rng(0)
        g = np.c_[rng.uniform(lo[0], hi[0], 5000) * kx, rng.uniform(lo[1], hi[1], 5000) * ky]
        d, _ = tree.query(g)
        out.update({"dist_road_p50_km": np.percentile(d, 50), "dist_road_p90_km": np.percentile(d, 90)})
    return out


def weather_load(patch):
    files = sorted((DATA / "raw" / "patches" / patch / "weather").glob("*.csv"))
    df = pd.concat([pd.read_csv(f, parse_dates=["time"]) for f in files], ignore_index=True)
    df["year"], df["month"] = df.time.dt.year, df.time.dt.month
    return df


def main():
    firms = pd.read_csv(DATA / "labels" / "firms_patch_counts.csv")
    cards, monthly, corr_rows = [], [], []
    fig_fire, axes = plt.subplots(len(PATCHES), 1, figsize=(8, 2 * len(PATCHES)), sharex=True)
    fig_cov, ax_cov = plt.subplots(figsize=(8, 4))
    for i, p in enumerate(PATCHES):
        base = DATA / "raw" / "patches" / p
        row = {"patch": p}
        row.update(dem_stats(base / "dem.tif"))
        row.update(wc_stats(base / "worldcover.tif"))
        row.update(osm_stats(base / "osm_roads.json", row["area_km2"]))
        w = weather_load(p)
        row["weather_points"] = w.point.nunique()
        row["weather_months"] = ",".join(str(m) for m in sorted(w.month.unique()))
        row["weather_years"] = f"{w.year.min()}-{w.year.max()}"
        row["precip_max_mm"] = w.precipitation_sum.max()
        row["precip_p99_mm"] = w.precipitation_sum.quantile(0.99)
        row["null_cells"] = int(w.isna().sum().sum())

        f = firms[firms.patch == p]
        mo_tot = f.groupby("month").cell_days.sum()
        fire_months = mo_tot[mo_tot >= 0.1 * mo_tot.max()].index.tolist()
        row["fire_months"] = ",".join(map(str, fire_months))
        wm = set(w.month.unique())
        row["weather_covers_fire_cell_days_pct"] = 100 * mo_tot[mo_tot.index.isin(wm)].sum() / mo_tot.sum()
        yr = f.groupby("year").detections.sum()
        row["fires_per_year_median"] = yr.median()
        spikes = yr[yr > 3 * yr.median()]
        row["spike_years"] = ";".join(f"{y}:{int(v)}" for y, v in spikes.items())
        row["spike_share_pct"] = 100 * spikes.sum() / yr.sum()
        row["zero_fire_years"] = ";".join(str(y) for y in range(2012, 2026) if y not in yr.index)
        cards.append(row)

        wmo = w.groupby(["year", "month"]).agg(
            vpd=("vapour_pressure_deficit_max", "mean"), rh_min=("relative_humidity_2m_min", "mean"),
            temp=("temperature_2m_max", "mean"), rain=("precipitation_sum", "sum"),
            wind=("wind_speed_10m_max", "mean"), soil=("soil_moisture_0_to_7cm_mean", "mean"),
            ndays=("time", "nunique")).reset_index()
        wmo["rain_per_day"] = wmo.rain / wmo.ndays / w.point.nunique()
        m = wmo.merge(f[["year", "month", "detections", "cell_days"]], on=["year", "month"], how="left").fillna({"detections": 0, "cell_days": 0})
        m.insert(0, "patch", p)
        monthly.append(m)
        for var in ["vpd", "rh_min", "temp", "rain_per_day", "wind", "soil"]:
            r, pv = spearmanr(m[var], m["cell_days"])
            corr_rows.append({"patch": p, "var": var, "spearman_vs_cell_days": r, "p": pv, "n_months": len(m)})

        cal = f.groupby("month").cell_days.sum().reindex(range(1, 13), fill_value=0)
        axes[i].bar(range(1, 13), cal.values, color="tab:red")
        for mth in wm:
            axes[i].axvspan(mth - 0.5, mth + 0.5, color="tab:blue", alpha=0.12)
        axes[i].set_ylabel(p, fontsize=7)
    axes[-1].set_xlabel("month (blue = weather available)")
    fig_fire.suptitle("Fire cell-days by month")
    fig_fire.tight_layout()
    fig_fire.savefig(OUT / "fire_calendar.png", dpi=110)

    cards_df = pd.DataFrame(cards)
    wcols = [c for c in cards_df.columns if c.startswith("pct_") and c != "pct_burnable"]
    cards_df[wcols] = cards_df[wcols].fillna(0)
    cards_df.round(2).to_csv(OUT / "patch_cards.csv", index=False)
    pd.concat(monthly).round(3).to_csv(OUT / "weather_vs_fire_monthly.csv", index=False)
    corr = pd.DataFrame(corr_rows)
    corr.round(3).to_csv(OUT / "weather_fire_correlation.csv", index=False)

    keep = [c for c in ["pct_tree", "pct_shrub", "pct_grass", "pct_crop", "pct_built", "pct_bare", "pct_water"] if c in cards_df]
    cards_df.set_index("patch")[keep].plot.bar(stacked=True, ax=ax_cov)
    ax_cov.set_ylabel("% of patch")
    ax_cov.set_title("WorldCover mix")
    fig_cov.tight_layout()
    fig_cov.savefig(OUT / "landcover_bars.png", dpi=110)
    print(cards_df.round(1).T.to_string())
    print(corr.pivot(index="patch", columns="var", values="spearman_vs_cell_days").round(2).to_string())


if __name__ == "__main__":
    main()
