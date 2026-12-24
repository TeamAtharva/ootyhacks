"""Read-only. Builds the figures and numbers used by research/DATASET_INFO.md.

Inputs: research/results/*.json|csv, data/raw/{patches,firms,mcd64a1,atlas}.
Outputs: research/results/figures/*.png and research/results/dataset_summary.json.
Usage: python research/make_dataset_report.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform

RESEARCH = Path(__file__).resolve().parents[0]
ROOT = RESEARCH.parents[1]
RES = RESEARCH / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RAW = ROOT / "data" / "raw"

PATCHES = ["nilgiris", "kumaon", "simlipal", "kutai", "blue_mountains", "wood_buffalo"]
BOX = (76.0, 11.1, 77.2, 12.0)  # west, south, east, north
WC = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare",
      70: "snow", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss"}
COL = {"tree": "#2f7d32", "shrub": "#a3b86c", "grass": "#e0c341", "crop": "#d98b3a",
       "built": "#8a8a8a", "bare": "#c9b8a0", "water": "#3b7dd8", "wetland": "#6cc3c3",
       "snow": "#eeeeee", "mangrove": "#1f5f4a", "moss": "#7a9a6a"}
summary = {}


def small(path, resampling, max_px=1200):
    with rasterio.open(path) as s:
        k = max(s.width, s.height) / max_px
        shape = (max(1, int(s.height / k)), max(1, int(s.width / k))) if k > 1 else (s.height, s.width)
        return s.read(1, out_shape=shape, resampling=resampling), s.nodata, s.bounds


# 1. Land cover mix and elevation per patch -----------------------------------
mix, elev = {}, {}
for p in PATCHES:
    wc, _, _ = small(RAW / "patches" / p / "worldcover.tif", Resampling.nearest)
    vals, cnt = np.unique(wc[wc > 0], return_counts=True)
    mix[p] = {WC.get(int(v), str(v)): c / cnt.sum() * 100 for v, c in zip(vals, cnt)}
    dem, nd, _ = small(RAW / "patches" / p / "dem.tif", Resampling.average)
    d = dem.astype("float64")
    if nd is not None:
        d[d == nd] = np.nan
    elev[p] = d[np.isfinite(d)].ravel()
mixdf = pd.DataFrame(mix).T.fillna(0)
summary["landcover_pct"] = mixdf.round(1).to_dict("index")
summary["elevation_m"] = {p: {"min": float(v.min()), "p50": float(np.median(v)),
                               "p95": float(np.percentile(v, 95)), "max": float(v.max())}
                          for p, v in elev.items()}

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
bottom = np.zeros(len(mixdf))
for c in [c for c in COL if c in mixdf.columns]:
    ax[0].bar(mixdf.index, mixdf[c], bottom=bottom, label=c, color=COL[c])
    bottom += mixdf[c].values
ax[0].set_ylabel("% of patch"); ax[0].set_title("Land cover (ESA WorldCover 2021)")
ax[0].legend(ncol=2, fontsize=8); ax[0].tick_params(axis="x", rotation=30)
ax[1].boxplot([elev[p] for p in PATCHES], showfliers=False, tick_labels=PATCHES)
ax[1].set_ylabel("elevation (m)"); ax[1].set_title("Terrain (Copernicus GLO-30)")
ax[1].tick_params(axis="x", rotation=30)
fig.tight_layout(); fig.savefig(FIG / "01_landcover_terrain.png", dpi=140); plt.close(fig)

# 2. Fire detections by patch and year ----------------------------------------
fc = pd.read_csv(RES / "firms_patch_counts.csv")
yr = fc.pivot_table(index="patch", columns="year", values="cell_days", aggfunc="sum").reindex(PATCHES).fillna(0)
summary["firms_cell_days_total"] = {p: int(yr.loc[p].sum()) for p in PATCHES}
summary["firms_detections_total"] = {p: int(fc[fc.patch == p].detections.sum()) for p in PATCHES}
fig, ax = plt.subplots(figsize=(11, 3.8))
im = ax.imshow(np.log10(yr.values + 1), aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(yr.columns)), yr.columns, rotation=45); ax.set_yticks(range(len(yr)), yr.index)
for i in range(yr.shape[0]):
    for j in range(yr.shape[1]):
        ax.text(j, i, f"{int(yr.values[i, j]):,}", ha="center", va="center", fontsize=6)
ax.set_title("FIRMS VIIRS fire cell-days per year (colour = log10)")
fig.colorbar(im, ax=ax, label="log10(cell-days+1)"); fig.tight_layout()
fig.savefig(FIG / "02_firms_by_year.png", dpi=140); plt.close(fig)

# 3. Seasonality heatmap (share of each patch's cell-days per month) ----------
mo = fc.pivot_table(index="patch", columns="month", values="cell_days", aggfunc="sum").reindex(PATCHES).fillna(0)
mo = mo.reindex(columns=range(1, 13), fill_value=0)
share = mo.div(mo.sum(axis=1), axis=0) * 100
summary["peak_month"] = {p: int(share.loc[p].idxmax()) for p in PATCHES}
fig, ax = plt.subplots(figsize=(9, 3.6))
im = ax.imshow(share.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(12), [f"{m}" for m in range(1, 13)]); ax.set_yticks(range(len(share)), share.index)
for i in range(share.shape[0]):
    for j in range(12):
        ax.text(j, i, f"{share.values[i, j]:.0f}", ha="center", va="center", fontsize=7)
ax.set_xlabel("month"); ax.set_title("Fire season: % of each patch's cell-days by month")
fig.colorbar(im, ax=ax, label="%"); fig.tight_layout()
fig.savefig(FIG / "03_fire_season.png", dpi=140); plt.close(fig)

# 4. Weather vs fire Spearman heatmap -----------------------------------------
wc_ = pd.read_csv(RES / "weather_fire_correlation.csv")
piv = wc_.pivot(index="patch", columns="var", values="spearman_vs_cell_days")
piv = piv.reindex([p for p in PATCHES if p in piv.index])[["vpd", "rh_min", "soil", "temp", "wind", "rain_per_day"]]
fig, ax = plt.subplots(figsize=(8, 3.4))
im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(len(piv)), piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i, j]:+.2f}", ha="center", va="center", fontsize=8)
ax.set_title("Monthly weather vs fire cell-days (Spearman)")
fig.colorbar(im, ax=ax); fig.tight_layout()
fig.savefig(FIG / "04_weather_vs_fire.png", dpi=140); plt.close(fig)

# 5. Nilgiris map + burned-area cross-check -----------------------------------
f_all = pd.concat([pd.read_csv(RAW / "firms" / f"viirs-snpp_{y}_India.csv",
                               usecols=["latitude", "longitude", "acq_date", "type", "frp"])
                   for y in range(2012, 2017)])
w, s, e, n = BOX
nil = f_all[(f_all.type == 0) & f_all.latitude.between(s, n) & f_all.longitude.between(w, e)].copy()
nil["ym"] = nil.acq_date.str[:4] + nil.acq_date.str[5:7]
summary["nilgiris_firms_2012_16_detections"] = int(len(nil))

mc = {}
for f in sorted((RAW / "mcd64a1" / "nilgiris").glob("Burn_Date_*.tif")):
    with rasterio.open(f) as r:
        mc[f.stem[-6:]] = (r.read(1), r.transform, r.crs)
months = sorted(mc)
crs = next(iter(mc.values()))[2]
xs, ys = transform("EPSG:4326", crs, nil.longitude.tolist(), nil.latitude.tolist())
nil["x"], nil["y"] = xs, ys


def burned(ym, x, y, rad=1):
    arr, tr, _ = mc[ym]
    c, r_ = ~tr * (x, y)
    c, r_ = int(c), int(r_)
    if not (0 <= r_ < arr.shape[0] and 0 <= c < arr.shape[1]):
        return False
    return bool((arr[max(0, r_ - rad):r_ + rad + 1, max(0, c - rad):c + rad + 1] > 0).any())


nil = nil[nil.ym.isin(months)]
hit = np.array([burned(m, x, y) for m, x, y in zip(nil.ym, nil.x, nil.y)])
rng = np.random.default_rng(7)
null = []
for _ in range(5):
    rm = rng.choice(months, len(nil))
    null.append(np.mean([burned(m, x, y) for m, x, y in zip(rm, nil.x, nil.y)]))
tot_burn = {m: int((mc[m][0] > 0).sum()) for m in months}
summary["burned_area_check"] = {
    "detections_checked": int(len(nil)),
    "share_on_or_next_to_mcd64a1_burn_same_month": round(float(hit.mean()), 4),
    "shuffled_month_null_mean": round(float(np.mean(null)), 4),
    "mcd64a1_burned_pixels_total_2012_16": int(sum(tot_burn.values())),
    "note": "preliminary: 1-pixel (463 m) tolerance, same calendar month; null = random month",
}

dem, nd, b = small(RAW / "patches" / "nilgiris" / "dem.tif", Resampling.average, 900)
fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
ax[0].imshow(dem, extent=(b.left, b.right, b.bottom, b.top), cmap="terrain")
ax[0].scatter(nil.longitude, nil.latitude, s=3, c="red", alpha=.35, label=f"FIRMS 2012-16 ({len(nil):,})")
ax[0].set_title("Nilgiris: elevation and VIIRS detections"); ax[0].legend(loc="lower right", fontsize=8)
bx, by = [], []
for m in months:
    arr, tr, _ = mc[m]
    rr, cc = np.where(arr > 0)
    if len(rr):
        px, py = tr * (cc + .5, rr + .5)
        lo, la = transform(crs, "EPSG:4326", list(px), list(py))
        bx += lo; by += la
ax[1].imshow(dem, extent=(b.left, b.right, b.bottom, b.top), cmap="Greys", alpha=.5)
ax[1].scatter(nil.longitude, nil.latitude, s=3, c="red", alpha=.3, label="FIRMS detection")
ax[1].scatter(bx, by, s=22, marker="s", c="black", label=f"MCD64A1 burned px ({len(bx)})")
ax[1].set_title("Same box: MODIS burned-area pixels, 2012-16"); ax[1].legend(loc="lower right", fontsize=8)
for a in ax:
    a.set_xlabel("lon"); a.set_ylabel("lat")
fig.tight_layout(); fig.savefig(FIG / "05_nilgiris_map_burned_area.png", dpi=140); plt.close(fig)

# 6. Global Fire Atlas speed in Nilgiris --------------------------------------
sp = []
for f in sorted((RAW / "atlas" / "nilgiris").glob("speed_*.tif")):
    with rasterio.open(f) as r:
        a = r.read(1)
        sp += a[a > 0].ravel().tolist()
summary["atlas_speed_2012_16"] = {"pixels": len(sp),
                                  "median": round(float(np.median(sp)), 3) if sp else None,
                                  "max": round(float(max(sp)), 3) if sp else None}

# 7. Model result charts -------------------------------------------------------
risk_doc = json.load(open(RES / "risk_nilgiris.json"))
if "weather" in risk_doc:  # six-patch result (current canonical file)
    rk = risk_doc["weather"]["same_day"]["results"]
    risk_title = "Nilgiris risk model (six-patch, same-day): what each data layer adds"
else:  # historical four-region result
    rk = risk_doc["results"]
    risk_title = "Nilgiris risk model: what each data layer adds"
names = list(rk)
caught = [rk[k]["caught_top5"] * 100 for k in names]
roc = [rk[k]["roc_auc"] for k in names]
colors = ["#999" if k.startswith("baseline") else "#c0392b" for k in names]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].barh(names[::-1], caught[::-1], color=colors[::-1])
for i, v in enumerate(caught[::-1]):
    ax[0].text(v + .5, i, f"{v:.0f}%", va="center", fontsize=8)
ax[0].set_xlabel("% of fire cells inside daily top 5%"); ax[0].set_title(risk_title)
ax[1].barh(names[::-1], roc[::-1], color=colors[::-1]); ax[1].set_xlim(.6, .92)
ax[1].set_xlabel("ROC-AUC"); ax[1].set_yticklabels([]); ax[1].set_title("Same models, ROC-AUC")
fig.tight_layout(); fig.savefig(FIG / "06_risk_ablation.png", dpi=140); plt.close(fig)

tr = json.load(open(RES / "risk_transfer.json"))
fig, ax = plt.subplots(figsize=(10, 4.6))
if "regions" in tr:  # historical four-region result
    regs = tr["regions"]
    rows = [("own region", "#c0392b", "Own region"), ("other regions only", "#e67e22", "Other regions only"),
            ("fire history only", "#999", "Fire history only")]
    vals_for = lambda r, k: tr["results"][r][k]["caught_top5"] * 100
    title = "Transfer: a model that never saw the region still beats its fire history"
else:  # six-patch leave-one-patch-out result
    regs = list(tr)
    rows = [("own patch only", "#c0392b", "Own patch only"),
            ("transfer, 0% of own days", "#e67e22", "Other five, 0% own days"),
            ("transfer, 0% of own days + own history", "#f1c40f", "Other five + own history"),
            ("baseline: own fire history only", "#999", "Own fire history only")]
    vals_for = lambda r, k: tr[r][k]["caught_top5"] * 100
    title = "Transfer (six-patch leave-one-patch-out): mixed results"
wd = .8 / len(rows)
for i, (k, c, label) in enumerate(rows):
    vals = [vals_for(r, k) for r in regs]
    xs_ = np.arange(len(regs)) + (i - (len(rows) - 1) / 2) * wd
    ax.bar(xs_, vals, wd, label=label, color=c)
    for x, v in zip(xs_, vals):
        ax.text(x, v + .5, f"{v:.0f}", ha="center", fontsize=7)
ax.set_xticks(range(len(regs)), regs); ax.set_ylabel("% fire cells in top 5%")
ax.set_title(title); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(FIG / "07_transfer.png", dpi=140); plt.close(fig)

iou = json.load(open(RES / "spread_nilgiris.json"))["iou_at_400m"]
corr = json.load(open(RES / "spread_correction_nilgiris.json"))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.barh(list(iou.keys())[::-1], list(iou.values())[::-1], color=["#999", "#999", "#c0392b"])
for i, v in enumerate(list(iou.values())[::-1]):
    ax.text(v + .002, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlabel("IoU at 400 m (higher is better)"); ax.set_title("Spread: simulator does not beat simple guesses")
fig.tight_layout(); fig.savefig(FIG / "08_spread.png", dpi=140); plt.close(fig)

json.dump(summary, open(RES / "dataset_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
