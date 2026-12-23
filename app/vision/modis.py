"""MODIS MOD13Q1 NDVI/EVI reader for the Nilgiris patch grid (issue #18).

Reads the cached GeoTIFFs + manifest.json under data/vision/modis13q1/nilgiris,
masks nodata (-3000), applies scale/offset, and reprojects from MODIS Sinusoidal
to the Nilgiris 1 km patch grid (EPSG:32643, same frame as app/data/dataset.py).

Acquisition time and availability time are kept separate. The availability time
is the Collection 6.1 production timestamp encoded in the item id
(``...A<YYYYDDD>.h<hh>v<vv>.061.<YYYYDDDHHMMSS>``), falling back to the end of
the 16-day composite window if it cannot be parsed. Imagery available after a
requested cutoff is rejected.

MODIS MOD13Q1 is a 250 m, 16-day optical vegetation product, not fire-detection
imagery. Its output is vegetation/fuel context only.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from app.vision.evidence import (
    FutureImageryError,
    build_vegetation_evidence,
    check_available_by_cutoff,
    iso_time,
    parse_time,
)

ASSET_KEYS = {
    "250m_16_days_NDVI": "ndvi",
    "250m_16_days_EVI": "evi",
}
DEFAULT_NODATA = -3000.0
COMPOSITE_DAYS = 16
LABEL = "external dataset / synthetic-style demonstration, not PS1 CAL01 evidence"
PRODUCTION_RE = re.compile(
    r"^MOD13Q1\.A(\d{4})(\d{3})\.h(\d{2})v(\d{2})\.(\d{3})\.(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})$"
)


def production_time(item_id):
    """Parse the production timestamp from a MOD13Q1 item id, or return None."""
    match = PRODUCTION_RE.match(str(item_id))
    if not match:
        return None
    year, doy, _h, _v, _ver, p_year, p_doy, hh, mm, ss = (int(v) for v in match.groups())
    try:
        base = datetime(p_year, 1, 1, tzinfo=timezone.utc) + timedelta(days=p_doy - 1)
        return base.replace(hour=hh, minute=mm, second=ss)
    except ValueError:
        return None


def load_items(modis_dir):
    """Group manifest.json entries by MOD13Q1 item, sorted by acquisition time."""
    modis_dir = Path(modis_dir)
    manifest = json.loads((modis_dir / "manifest.json").read_text(encoding="utf-8"))
    grouped = {}
    for filename, meta in manifest.items():
        asset = meta.get("asset")
        if asset not in ASSET_KEYS:
            continue
        item_id = meta["item_id"]
        dt = parse_time(meta["datetime"])
        item = grouped.setdefault(item_id, {
            "item_id": item_id,
            "acquisition_time": dt,
            "assets": {},
            "hrefs": {},
        })
        # Manifest entries for one item share the acquisition datetime.
        if dt < item["acquisition_time"]:
            item["acquisition_time"] = dt
        item["assets"][ASSET_KEYS[asset]] = {
            "filename": filename,
            "path": str(modis_dir / filename),
            "asset": asset,
            "scale": float(meta.get("scale", 0.0001)),
            "offset": float(meta.get("offset", 0.0)),
            "nodata": DEFAULT_NODATA,
        }
        if meta.get("href"):
            item["hrefs"][asset] = meta["href"]

    for item in grouped.values():
        prod = production_time(item["item_id"])
        if prod is not None:
            item["available_time"] = max(prod, item["acquisition_time"])
            item["availability_basis"] = "item_id_production_timestamp"
        else:
            item["available_time"] = item["acquisition_time"] + timedelta(days=COMPOSITE_DAYS)
            item["availability_basis"] = "composite_window_end_fallback"
    return sorted(grouped.values(), key=lambda it: (it["acquisition_time"], it["item_id"]))


def select_available(items, cutoff):
    """Return (available, rejected) lists split at the requested cutoff."""
    cut = parse_time(cutoff)
    available = [it for it in items if it["available_time"] <= cut]
    rejected = [it for it in items if it["available_time"] > cut]
    return available, rejected


def grid_for(patch_name="nilgiris", cell_size_m=None):
    """1 km target grid from app/data/dataset.py::frame (read-only reuse)."""
    from app.config import COARSE_M
    from app.data.dataset import frame
    from app.data.patches import PATCHES

    if patch_name not in PATCHES:
        raise ValueError(f"unknown patch {patch_name!r}")
    patch = PATCHES[patch_name]
    size = int(cell_size_m or COARSE_M)
    x0, y0, x1, y1 = frame(patch)
    rows = (y1 - y0) // size
    cols = (x1 - x0) // size
    if rows <= 0 or cols <= 0:
        raise ValueError(f"empty grid for patch {patch_name}")
    return {
        "patch": patch.name,
        "crs": f"EPSG:{patch.epsg}",
        "epsg": int(patch.epsg),
        "cell_size_m": size,
        "rows": int(rows),
        "cols": int(cols),
        "origin_x": int(x0),
        "origin_y": int(y1),
        "bounds": [int(x0), int(y0), int(x1), int(y1)],
    }


def read_raster(path, grid, scale=0.0001, offset=0.0, nodata=DEFAULT_NODATA):
    """Read one int16 GeoTIFF, mask nodata, scale, and reproject to ``grid``."""
    with rasterio.open(path) as src:
        raw = src.read(1).astype(np.float32)
        src_nodata = float(src.nodata) if src.nodata is not None else float(nodata)
        invalid = (raw == src_nodata) | (raw == nodata) | ~np.isfinite(raw)
        values = raw * np.float32(scale) + np.float32(offset)
        values[invalid] = np.nan
        dst = np.full((grid["rows"], grid["cols"]), np.nan, dtype=np.float32)
        dst_transform = from_origin(
            grid["origin_x"], grid["origin_y"], grid["cell_size_m"], grid["cell_size_m"]
        )
        reproject(
            source=values,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=grid["crs"],
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    return dst


def read_item(modis_dir, item, cutoff, grid=None):
    """Read one item's NDVI/EVI at ``cutoff``; reject future availability."""
    check_available_by_cutoff(item["available_time"], cutoff)
    if grid is None:
        grid = grid_for("nilgiris")
    missing = [name for name in ("ndvi", "evi") if name not in item["assets"]]
    if missing:
        raise ValueError(f"item {item['item_id']} is missing assets {missing}")
    arrays = {}
    for name in ("ndvi", "evi"):
        meta = item["assets"][name]
        path = Path(modis_dir) / meta["filename"] if not Path(meta["path"]).exists() else Path(meta["path"])
        if not path.exists():
            raise FileNotFoundError(path)
        arrays[name] = read_raster(path, grid, meta["scale"], meta["offset"], meta["nodata"])
    return {
        "ndvi": arrays["ndvi"],
        "evi": arrays["evi"],
        "acquisition_time": iso_time(item["acquisition_time"]),
        "available_time": iso_time(item["available_time"]),
        "cutoff": iso_time(cutoff),
        "item_id": item["item_id"],
    }


def build_check(modis_dir, cutoff, patch="nilgiris", grid=None):
    """Select the latest item available at cutoff, read it, and build evidence."""
    modis_dir = Path(modis_dir)
    cut = iso_time(cutoff)
    items = load_items(modis_dir)
    available, rejected = select_available(items, cut)
    if not available:
        raise ValueError(f"no MODIS MOD13Q1 item is available at or before {cut}")
    grid = grid or grid_for(patch)
    selected = max(available, key=lambda it: (it["acquisition_time"], it["item_id"]))
    arrays = read_item(modis_dir, selected, cut, grid=grid)
    first = selected["assets"]["ndvi"]
    provenance = {
        "provider": "NASA LP DAAC MODIS Terra MOD13Q1 Collection 6.1 via Microsoft Planetary Computer STAC",
        "collection": "modis-13Q1-061",
        "item_id": selected["item_id"],
        "files": {k: selected["assets"][k]["filename"] for k in ("ndvi", "evi")},
        "assets": {k: selected["assets"][k]["asset"] for k in ("ndvi", "evi")},
        "hrefs": selected["hrefs"],
        "scale": first["scale"],
        "offset": first["offset"],
        "nodata": first["nodata"],
        "availability_basis": selected["availability_basis"],
        "processing": [
            "masked nodata -3000 and applied scale/offset to int16 values",
            "reprojected MODIS Sinusoidal -> Nilgiris 1 km grid (EPSG:32643) with bilinear resampling",
        ],
    }
    record = build_vegetation_evidence(
        arrays["ndvi"],
        arrays["evi"],
        acquisition_time=selected["acquisition_time"],
        available_time=selected["available_time"],
        cutoff=cut,
        provenance=provenance,
        grid=grid,
        global_flags=("not_fire_detection", "no_10min_fire_state", "vegetation_fuel_context_only"),
    )
    latest_available = max(it["available_time"] for it in available)
    record["check"] = {
        "label": LABEL,
        "external_dataset_only": True,
        "not_ps1_data": True,
        "evidence_type": "vegetation_fuel_context",
        "fire_detection_capable": False,
        "can_support_10min_fire_state": False,
        "requested_cutoff": cut,
        "items_in_manifest": len(items),
        "items_available_at_cutoff": len(available),
        "items_rejected_after_cutoff": len(rejected),
        "selected_item_id": selected["item_id"],
        "selected_acquisition_time": iso_time(selected["acquisition_time"]),
        "selected_available_time": iso_time(selected["available_time"]),
        "latest_available_time_at_or_before_cutoff": iso_time(latest_available),
        "no_leakage_past_cutoff": latest_available <= parse_time(cut),
        "valid_fraction": record["uncertainty"]["valid_fraction"],
        "ndvi_mean": record["uncertainty"]["ndvi_mean"],
        "evi_mean": record["uncertainty"]["evi_mean"],
        "note": (
            "MODIS MOD13Q1 is a 250 m, 16-day optical vegetation composite: vegetation/fuel "
            "context only, not fire-detection imagery and not PS1 CAL01 evidence."
        ),
    }
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description="MODIS MOD13Q1 Nilgiris vegetation/fuel context check")
    parser.add_argument("--modis-dir", default="data/vision/modis13q1/nilgiris")
    parser.add_argument("--cutoff", required=True, help="ISO-8601 UTC cutoff, e.g. 2025-06-01T00:00:00Z")
    parser.add_argument("--patch", default="nilgiris")
    parser.add_argument("--out", default=None, help="write evidence JSON here")
    args = parser.parse_args(argv)
    record = build_check(args.modis_dir, args.cutoff, patch=args.patch)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1, allow_nan=False), encoding="utf-8")
    check = record["check"]
    print(
        f"MOD13Q1 {check['selected_item_id']}: acquired {check['selected_acquisition_time']}, "
        f"available {check['selected_available_time']} <= cutoff {check['requested_cutoff']}; "
        f"{check['items_available_at_cutoff']} available, {check['items_rejected_after_cutoff']} rejected; "
        f"grid {record['grid']['rows']}x{record['grid']['cols']} {record['grid']['crs']}; "
        f"valid {check['valid_fraction']:.3f}, NDVI mean {check['ndvi_mean']}, EVI mean {check['evi_mean']} "
        f"[{LABEL}; vegetation/fuel context only]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
