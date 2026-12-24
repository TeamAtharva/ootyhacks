"""Download the lightweight satellite datasets used by issue #18.

Writes only under <repo>/data/vision/ (git-ignored):
  ndws/                    Next Day Wildfire Spread zarr zips
  sfsu_unet/              SFSU 1.93M U-Net baseline weights
  modis13q1/nilgiris/    clipped Terra MOD13Q1 NDVI/EVI GeoTIFFs + manifest.json
"""
from pathlib import Path
import json
import os
import time

import httpx
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
VISION = ROOT / "data" / "vision"
HF_TOKEN = os.environ.get("HF_TOKEN")


# --- 1. NDWS (about 1.58 GB) and SFSU baseline weights (MIT, about 24 MB) ---
def download_huggingface():
    if not HF_TOKEN:
        print("HF_TOKEN is not set; downloading anonymously (may hit rate limits).", flush=True)

    ndws = VISION / "ndws"
    sfsu = VISION / "sfsu_unet"
    ndws.mkdir(parents=True, exist_ok=True)
    sfsu.mkdir(parents=True, exist_ok=True)

    print("Downloading NDWS ->", ndws, flush=True)
    snapshot_download(
        "TheRootOf3/next-day-wildfire-spread",
        repo_type="dataset",
        local_dir=str(ndws),
        allow_patterns=["README.md", "data/*.zarr.zip"],
        token=HF_TOKEN,
    )

    print("Downloading SFSU U-Net ->", sfsu, flush=True)
    snapshot_download(
        "sfsu-wildfire-spread/ndws-next-day-fire-spread",
        local_dir=str(sfsu),
        token=HF_TOKEN,
    )


# --- 2. MODIS MOD13Q1 Terra NDVI/EVI for Nilgiris, 2012-2025 ---
def download_modis13q1():
    out = VISION / "modis13q1" / "nilgiris"
    out.mkdir(parents=True, exist_ok=True)

    box = (76.0, 11.1, 77.2, 12.0)  # west, south, east, north
    stac = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    sign = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
    assets = ("250m_16_days_NDVI", "250m_16_days_EVI")

    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    client = httpx.Client(timeout=120, follow_redirects=True)

    for year in range(2012, 2026):
        body = {
            "collections": ["modis-13Q1-061"],
            "bbox": list(box),
            "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
            "limit": 1000,
        }
        r = client.post(stac, json=body)
        r.raise_for_status()
        feats = [f for f in r.json()["features"] if f["id"].startswith("MOD13Q1.")]
        print(year, "Terra items:", len(feats), flush=True)

        for f in sorted(feats, key=lambda x: x["id"]):
            for asset in assets:
                dst = out / f"{f['id']}__{asset}.tif"
                if dst.exists():
                    continue
                href = f["assets"][asset]["href"]
                signed = client.get(sign, params={"href": href}).json()["href"]
                with rasterio.open(signed) as src:
                    b = transform_bounds("EPSG:4326", src.crs, *box)
                    w = from_bounds(*b, src.transform).round_offsets().round_lengths()
                    arr = src.read(1, window=w)
                    prof = src.profile.copy()
                    prof.update(
                        height=arr.shape[0],
                        width=arr.shape[1],
                        transform=src.window_transform(w),
                        compress="deflate",
                        tiled=False,
                    )
                    for k in ("blockxsize", "blockysize"):
                        prof.pop(k, None)
                with rasterio.open(dst, "w", **prof) as d:
                    d.write(arr, 1)
                manifest[dst.name] = {
                    "item_id": f["id"],
                    "asset": asset,
                    "datetime": f["properties"].get("start_datetime") or f["properties"].get("datetime"),
                    "href": href,
                    "scale": 0.0001,
                    "offset": 0.0,
                }
            manifest_path.write_text(json.dumps(manifest, indent=1))
            time.sleep(0.05)

    print("MODIS MOD13Q1 files:", len(manifest), flush=True)


if __name__ == "__main__":
    VISION.mkdir(parents=True, exist_ok=True)
    download_huggingface()
    download_modis13q1()
    print("Done. Files are under", VISION)