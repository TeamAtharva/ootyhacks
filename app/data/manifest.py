"""Reproducible Mission 01 six-patch data manifest (#19).

Run: python -m app.data.manifest [--out PATH]
Default output: human-facing/research/results/dataset_manifest.json
The manifest records the grid/schema contract, raw source coverage and gaps, provenance notes
and an explicit usable-patch decision. It never copies raw data into Git.
"""
import argparse
import json
from pathlib import Path

from app.config import DATA, REPO, TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from app.data import dataset
from app.data.patches import PATCHES

OUT = REPO / "human-facing" / "research" / "results" / "dataset_manifest.json"
VERSION = 1
YEARS = list(range(2012, 2026))

SCHEMA = {
    "version": VERSION,
    "grid": {"fine_m": 100, "coarse_m": 1000, "block": 10, "crs": "per-patch UTM (EPSG from patches.py)"},
    "cells_columns": ["row", "col", "elev", "relief", "slope", "south_facing", "west_facing",
                      "road_km", "tree", "shrub", "grass", "crop", "built", "lat", "lon", "wild"],
    "days_columns": ["date", "row", "col", "doy", "elev", "relief", "slope", "south_facing",
                     "west_facing", "road_km", "tree", "shrub", "grass", "crop", "built", "tmax",
                     "rhmin", "wind", "rain", "vpd", "et0", "soil", "rain_7", "rain_30", "dry_days",
                     "wind_from", "ffmc", "dmc", "dc", "isi", "bui", "fwi", "hist_rate",
                     "recent_near", "fire"],
    "label_definition": "FIRMS VIIRS-SNPP type==0 detection inside the patch box on that local day",
    "split_years": {"train": list(TRAIN_YEARS), "val": list(VAL_YEARS), "test": list(TEST_YEARS)},
}

SOURCES = {
    "firms": {
        "name": "NASA FIRMS VIIRS-SNPP country archive",
        "url": "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_{country}.csv",
        "provenance": "NASA FIRMS open archive; type==0 vegetation-fire detections",
        "licence": "NASA open data; confirm redistribution terms before release",
    },
    "dem": {
        "name": "Copernicus DEM GLO-30",
        "url": "https://copernicus-dem-30m.s3.amazonaws.com/",
        "provenance": "Copernicus DEM 30 m tiles, per-patch clipped COG",
        "licence": "Copernicus open data; confirm attribution before release",
    },
    "worldcover": {
        "name": "ESA WorldCover 2021 v200",
        "url": "https://esa-worldcover.s3.eu-central-1.amazonaws.com/",
        "provenance": "10 m land-cover map, one 2021 snapshot",
        "licence": "CC BY 4.0 (confirm before release)",
    },
    "weather": {
        "name": "Open-Meteo historical archive",
        "url": "https://archive-api.open-meteo.com/v1/archive",
        "provenance": "Daily reanalysis weather, Dec-May season window per patch",
        "licence": "CC BY 4.0 (confirm before release)",
    },
    "osm": {
        "name": "OpenStreetMap / Geofabrik extracts",
        "url": "https://download.geofabrik.de/",
        "provenance": "Roads and places from per-patch Overpass queries",
        "licence": "ODbL 1.0 (attribution/share-alike; confirm before release)",
    },
    "fwi": {
        "name": "Fire Weather Index",
        "url": "local app/data/fwi.py",
        "provenance": "Derived from daily weather inputs using our implementation",
        "licence": "project code",
    },
}

USABLE = {
    "nilgiris": "usable (primary patch; use for primary risk/spread/crew and trust evidence)",
    "kumaon": "usable for risk/transfer; high fire counts, transfer weak in some rows",
    "simlipal": "usable for risk/transfer and trust coverage evidence",
    "kutai": "usable for risk/transfer with season gap (weather Jun-Nov covers 68% of fire cell-days)",
    "blue_mountains": "usable for risk/transfer only with low-power caveat (215 test fire cell-days; 100% low-support/untrusted trust split)",
    "wood_buffalo": "usable for risk/transfer with episodic-year caveat; insufficient for trust Platt calibration (no validation cut positives)",
}


def _processed_summary(folder):
    if not (folder / "cells.parquet").exists():
        return {"processed": False}
    import pandas as pd

    cells = pd.read_parquet(folder / "cells.parquet")
    day_files = sorted((folder / "days").glob("*.parquet"))
    per_year, zero_years, rows_total, fires_total = {}, [], 0, 0
    for f in day_files:
        t = pd.read_parquet(f, columns=["fire"])
        year = int(f.stem)
        n_rows, n_fire = int(len(t)), int(t.fire.sum())
        per_year[str(year)] = {"rows": n_rows, "fire_cell_days": n_fire}
        rows_total += n_rows
        fires_total += n_fire
        if n_fire == 0:
            zero_years.append(year)
    return {
        "processed": True,
        "cells_shape": list(cells.shape),
        "cells_columns": list(cells.columns),
        "cells_nan_columns": [c for c in cells.columns if cells[c].isna().any()],
        "day_files": len(day_files),
        "day_years": sorted(int(f.stem) for f in day_files),
        "day_rows_total": rows_total,
        "fire_cell_days_total": fires_total,
        "fire_by_year": per_year,
        "zero_fire_years": zero_years,
    }


def build_manifest(data_root=None):
    root = Path(data_root) if data_root is not None else DATA
    raw = root / "raw"
    patches = {}
    for name, patch in PATCHES.items():
        pdir = raw / "patches" / name
        weather_years = sorted(int(f.stem) for f in (pdir / "weather").glob("*.csv")) if (pdir / "weather").exists() else []
        raw_files = {}
        for rel in ("dem.tif", "worldcover.tif", "osm_roads.json"):
            p = pdir / rel
            raw_files[rel] = {"present": p.exists(), "bytes": p.stat().st_size if p.exists() else 0}
        firms_dir = raw / "firms_country"
        firms_files = {str(y): (firms_dir / f"viirs-snpp_{y}_{patch.firms_country}.csv").exists() for y in YEARS}
        gaps = []
        missing_weather = [y for y in YEARS if y not in weather_years]
        missing_firms = [y for y, ok in firms_files.items() if not ok]
        missing_raw = [rel for rel, info in raw_files.items() if not info["present"]]
        if missing_weather:
            gaps.append(f"missing weather years: {missing_weather}")
        if missing_firms:
            gaps.append(f"missing FIRMS country years: {missing_firms}")
        if missing_raw:
            gaps.append(f"missing patch raw files: {missing_raw}")
        processed = _processed_summary(root / "processed_patches" / name)
        if processed.get("zero_fire_years"):
            gaps.append(f"zero fire cell-days in years: {processed['zero_fire_years']}")
        patches[name] = {
            "biome": patch.biome,
            "forest": patch.forest,
            "role": patch.role,
            "box_south_north_west_east": list(patch.box),
            "epsg": patch.epsg,
            "firms_country": patch.firms_country,
            "raw_files": raw_files,
            "weather_years": weather_years,
            "expected_years": YEARS,
            "firms_files": firms_files,
            "gaps": gaps,
            "processed": processed,
            "usable_decision": USABLE[name],
        }
    return {
        "manifest_version": VERSION,
        "pipeline": "Mission 01 six-patch dataset (app/data/dataset.py); separate from four-region app/config.py and PS1",
        "schema": SCHEMA,
        "provenance_licensing": SOURCES,
        "patches": patches,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the Mission 01 dataset manifest")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    manifest = build_manifest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
