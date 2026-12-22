# `app/data` architecture: inputs, grids and feature tables

This record describes what the data package actually does. It is separate from the proposed six-biome dataset plan.

## Scope and status

Implemented: download helpers, per-region grid construction, OSM extraction, Fire Weather Index calculation, cell-day feature tables, six-patch inventory/download/profile utilities.

- **Regional pipeline:** controlled by `FIRELINE_REGION` in `app/config.py`; four regions are defined (`nilgiris`, `uttarakhand`, `central`, `mizoram`).
- **Six-patch inventory:** `patches.py` defines Nilgiris, Kutai, Simlipal, Blue Mountains, Wood Buffalo and Kumaon for cross-biome planning. `fetch_patches.py` and `firms_check.py` operate on those patches, but no unified six-patch dataset (`dataset.py`) or leave-one-biome-out evaluation (`app/eval/lobo.py`) exists.
- Raw and processed data live outside Git under `FIRELINE_DATA` (default `~/fireline-data`).

## Flow

1. **`fetch.py`** downloads NASA FIRMS country-year files, Copernicus GLO-30 DEM tiles, ESA WorldCover tiles, Open-Meteo weather and the Geofabrik OSM zone extract for the selected region.
2. **`osm.py`** reads the PBF with `osmium`, keeps road ways and place nodes inside the region box, and writes `roads.parquet` and `places.parquet`.
3. **`grid.py`** aligns DEM and WorldCover to a 100 m UTM grid, derives elevation/slope/aspect proxies and distances to roads/places, writes `fine.npz`, and aggregates a 1 km cell table `cells.parquet` with `wild` and land-cover fractions.
4. **`fwi.py`** implements the Van Wagner/Pickett Fire Weather Index steps (`ffmc`, `dmc`, `dc`, `isi`, `bui`, `fwi`).
5. **`features.py`** reads FIRMS detections, builds a daily fire cube, joins weather to the nearest weather point, adds fire-history features and writes one Parquet table per year (`days/{year}.parquet`).
6. **`__main__.py`** runs `osm.main()`, `grid.main()` and `features.main()` in sequence.

The six-patch utilities share the DEM/WorldCover/weather download helpers but are not wired into `__main__.py`.

## Inputs and outputs

| Stage | Inputs | Outputs |
|---|---|---|
| `fetch.py` | `.env` settings, region box from `app/config.py` | `RAW/firms/india_*.csv`, DEM and WorldCover GeoTIFFs, `RAW/weather/{region}/{year}.csv`, `RAW/{zone}.osm.pbf` |
| `osm.py` | OSM PBF | `OUT/roads.parquet`, `OUT/places.parquet` |
| `grid.py`, `fwi.py` | Raw rasters, roads/places, weather | `OUT/fine.npz` (DEM, fuel, slope components, road/place distance), `OUT/cells.parquet` |
| `features.py` | `cells.parquet`, `fine.npz`, FIRMS CSVs, weather CSVs | `OUT/days/{year}.parquet` with static features, weather/FWI, `hist_rate`, `recent_near`, `fire` |
| `fetch_patches.py` | Patch boxes in `patches.py` | Per-patch DEM, WorldCover, OSM, weather under `RAW/patches/<patch>/` where run |
| `firms_check.py` | FIRMS country CSVs | Patch/year/month detection and cell-day counts |
| `profile_data.py`, `fetch_burned_area.py`, `make_dataset_report.py` | Available raw/profile files | Research CSV/JSON/figures under `human-facing/research/results/` |

`OUT` is `FIRELINE_DATA/processed/{FIRELINE_REGION}`. `RESULTS` is fixed to `human-facing/research/results/` in the repo, regardless of `FIRELINE_DATA`.

## Commands

```powershell
# Setup
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Set FIRELINE_REGION and FIRELINE_DATA as needed.

# Download raw inputs, extract OSM, build grid and yearly feature tables
python -m app.data.fetch
python -m app.data

# Six-patch FIRMS inventory (raw country files required)
python -m app.data.firms_check
# Patch downloads (optional; check function arguments/main before running)
python -m app.data.fetch_patches
```

Do not run `python -I`; the package uses local imports.

## Evidence and validation

- Static checks performed during this audit: `python -m compileall -q app tests docs/ps1_blackout/m1_cellular_automaton docs/ps1_blackout/m2_ml_blend docs/ps1_blackout/pipeline` passed; `import app.config` succeeded.
- Unit-test intent: `tests/test_fwi.py` checks a published FWI first-day example and rain response; `tests/test_features.py` checks neighbourhood sums and daily top-k capture; `tests/test_patches.py` checks patch count, centres, UTM zone, size and non-overlap.
- Full execution was **not** verified in this environment: `lightgbm`, `rasterio`, `osmium`, `pyarrow`, `pytest` and the raw data are not installed/present locally.
- Dataset evidence and caveats: `human-facing/research/FINDINGS.md`, `LIMITATIONS.md`, `DATA_CARDS.md`, `docs/DATASET_INFO.md`.

## Known limitations and inconsistencies

- Weather fetch is Dec-May (with December from the previous year for warm-up), while `SEASON_MONTHS` is Jan-May; earlier Nilgiris profile notes say Nov-Apr. These seasons have not been reconciled.
- `fetch_patches.py` uses patch-specific weather months; the six-patch weather coverage gaps (for example Kutai) are documented in `LIMITATIONS.md`.
- Weather is reanalysis, not forecast, and coarse; FIRMS samples overpass heat, misses small/cloudy fires and includes non-forest burning.
- The six-patch inventory has no shared feature table, no unified labels and no transfer results. Do not conflate it with the four-region risk/transfer outputs.
- FIRMS country downloads and API use require confirming current endpoint/key terms; licences are marked `TODO: confirm` in data cards.

## History

Data/fetch/grid/risk modules arrived in `dc63a1e` (2026-12-20). The dataset report and profile outputs were added in `8f39e11`, `91d63af` and `85b5e47`. PS1 data and scripts arrived separately in `b1fae33` (2026-12-22). See `docs/ARCHITECTURE_HISTORY.md`.
