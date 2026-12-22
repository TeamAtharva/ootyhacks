# Dataset catalog

Canonical inventory of datasets referenced in this project. Each entry records source, format, scope, licence status and whether the data is downloaded/processed in this repository.

Licences marked `TODO: confirm` have not been verified on the source page; do not assume they are correct. Raw and processed data are git-ignored under `FIRELINE_DATA` (default repo `data/` when present, otherwise `~/fireline-data`). This catalog records what the code *can* fetch and what has been *measured*; it does not grant redistribution rights.

## A. Core sources used by the implemented pipelines

| ID | Dataset | Source / access | Format & scope | Licence (verify) | Used for | Status in repo |
|---|---|---|---|---|---|---|
| DS-01 | NASA FIRMS VIIRS S-NPP, India 2012-2025 | `firms.modaps.eosdis.nasa.gov` country yearly CSVs; archive download asks for email; API needs `MAP_KEY` | CSV, ~6 files for India; latitude, longitude, brightness, scan, track, acq_date, acq_time, satellite, confidence, type | NASA open data; `TODO: confirm` terms | Fire labels (ignition/detection cell-days) | Downloaded by `app/data/fetch.py` for selected region; six-patch counts by `firms_check.py` |
| DS-02 | Open-Meteo historical weather (ERA5 / ERA5-Land) | `archive-api.open-meteo.com/v1/archive` | JSON/CSV per point; daily max/min temp, humidity, wind, rain, VPD, ET0, soil moisture; 0.25° (0.4° outside Nilgiris) | Free for non-commercial; `TODO: confirm` | Weather features, Fire Weather Index | Fetched by `app/data/fetch.py` and `fetch_patches.py` for season Dec-May (Nov-Apr for patches) |
| DS-03 | Copernicus DEM GLO-30 | AWS open data `copernicus-dem-30m.s3.amazonaws.com` | Cloud-Optimized GeoTIFF, 30 m tiles | Copernicus licence; `TODO: confirm` attribution | Elevation, slope, aspect, relief | Downloaded by `fetch.py` / `fetch_patches.py`; resampled to 100 m |
| DS-04 | ESA WorldCover 2021 v200 | AWS/ESA; 10 m land-cover classes | GeoTIFF, 11 classes | CC BY 4.0 | Fuel map, land-cover fractions | Downloaded and clipped; majority class per 100 m cell |
| DS-05 | OpenStreetMap India zone extracts | Geofabrik `download.geofabrik.de/asia/india.html` | OSM PBF; southern/central/north-eastern zone | ODbL 1.0 | Roads, settlements, rail, power lines, land use | Pulled by `fetch.py`; `osm.py` extracts ways/places inside box |
| DS-06 | Next Day Wildfire Spread (NDWS) | Hugging Face `TheRootOf3/next-day-wildfire-spread` (Zarr, 1.58 GB) | 18,545 samples, 64x64 km at 1 km; elevation, wind, temp, humidity, precip, drought index, vegetation, population, ERC, prev fire mask | CC BY 4.0 (dataset card); `TODO: confirm` | Planned pretraining / benchmark for spread correction | Not downloaded; Kaggle mirror also available |
| DS-07 | MODIS MCD64A1 v6.1 burned area | Microsoft Planetary Computer STAC `modis-64A1-061` | Monthly 500 m GeoTIFF; burn date, uncertainty, QA | Open; `TODO: confirm` | Independent label cross-check, spread calibration | Fetched for Nilgiris 2012-2016 by `fetch_burned_area.py`; 180 tiles on disk. `burned_area_check.py`: 16.1% of 4,450 FIRMS detections match a burn date within 8 days (5.9% with shuffled locations, 2.7x lift); older month-shuffle 15.8%/0.4% (37x) is retired as too weak |
| DS-08 | Global Fire Atlas v20260408 | Zenodo record 17669692 | Yearly 500 m rasters: ignition, speed, direction, fire line | CC BY 4.0 (record); `TODO: confirm` | Fire event speed/direction for simulator calibration | Four layers clipped for Nilgiris 2012-2016; ignition table: 46 Nilgiris events in `results/atlas_ignitions_nilgiris.json` (30 in 2012), speed median 0.72 / max 2.86 (unit `TODO: confirm`, believed km/day) |

## B. Reference / candidate sources (not yet used by runnable code)

| ID | Dataset | Source | Format / notes | Licence | Why listed |
|---|---|---|---|---|---|
| DS-09 | CHIRPS v2.0 daily rainfall | NOAA ERDDAP / CHG | 0.05° daily precip 1981-present | CC0 | Finer rainfall than ERA5; dryness features |
| DS-10 | SRTM GL1 (NASA) | Earthdata | 1 arc-sec (~30 m) DEM | Open | Backup if Copernicus tiles missing |
| DS-11 | Sentinel-2 Level-2A | Copernicus Data Space | 10/20/60 m, 13 bands | Free | NDVI, NBR, burn scars; clouds in monsoon |
| DS-12 | Forest Survey of India fire counts | data.gov.in | State/UT quarterly 2019-20 to 2023-24 | Gov Open Data | Context numbers only; no locations |
| DS-13 | WildfireSpreadTS (NeurIPS 2023) | Zenodo 8006177 | 48.4 GB, 607 US fires, daily multi-modal | CC BY 4.0 | Too large for venue; spread time series |
| DS-14 | Mesogeos datacube | Zenodo 8036851 | Mediterranean 1 km daily, 19 vars | CC BY 4.0 | Datacube template; code cloned only |
| DS-15 | UCI Forest Fires (Montesinho) | UCI ML repo | 517 rows, 12 features, burned area | CC BY 4.0 | Tiny baseline / SHAP demo |
| DS-16 | Algerian Forest Fires | UCI ML repo | 244 rows, 14 features | CC BY 4.0 | Second small baseline |
| DS-17 | HLS Burn Scars (IBM-NASA) | Hugging Face `ibm-nasa-geospatial/hls_burn_scars` | 804 scenes 512x512, 6 bands | CC BY 4.0 | Prithvi burn-scar checkpoint |
| DS-18 | D-Fire | gaiasd.github.io/DFireDataset | 21,527 images, YOLO boxes | Unverified | Smoke/fire detection (only if images appear) |
| DS-19 | FLAME 2/3 | IEEE DataPort / arXiv | Aerial RGB/thermal, 43 GB | CC BY 4.0 | Drone fire detection; too large |
| DS-20 | Pyro-SDIS | HF `pyronear/pyro-sdis` | ~12k camera images, YOLO boxes | Apache-2.0 | Smoke detection |
| DS-21 | FIgLib (HPWREN) | arXiv 2112.08598 | 24,800 ground-camera sequences | CC BY-NC 4.0 | Smoke detection |
| DS-22 | Sen2Fire | Zenodo 10881058 | Sentinel-2 512x512, 14% fire | `TODO: confirm` | Active-fire segmentation |
| DS-23 | CEMS-HLS | arXiv 2401.11519 context | 439 HLS scenes | Unverified | Burn-scar masks |
| DS-24 | Land8Fire | MDPI 2072-4292/17/16/2776 | Landsat, human-annotated | `TODO: confirm` | Fire segmentation |
| DS-25 | California Sentinel-2 Active-Fire | arXiv 2609.16199 | 2,148 pairs, 20 m | `TODO: confirm` | Active-fire segmentation |
| DS-26 | Sentinel-3 burn scar | arXiv 2609.34596 | 246 CEMS activations | `TODO: confirm` | Burn-scar temporal modelling |
| DS-27 | Satellite Burned Area (CIKM) | ACM 3511808.3557528 | 73 Sentinel-2 images, 10 m | `TODO: confirm` | Burn delineation + severity |
| DS-28 | ERA5 hourly single levels | Copernicus CDS | Hourly wind u/v, temp, dewpoint, precip | CC-BY | Hourly wind for spread; download queue slow |
| DS-29 | GFWED | GEE community catalog | ~50 km daily FWI 1980-present | NASA, not copyrighted | Ready-made FWI; very coarse |

## C. PS1 Blackout organizer data (Mission 01 bonus task)

| ID | File | Description | Source |
|---|---|---|---|
| PS1-01 | `thermal_packets.csv` | ~60,500 rows; thermal_value, quality_hint, source_id, cell_id, event_step, available_step | Organizer zip `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` |
| PS1-02 | `weather_packets.csv` | ~4,087 rows; wind speed/direction, units mixed, invalid values | Same zip |
| PS1-03 | `terrain.csv` | 4,186 cells; elevation (feet/m), fuel_density, fuel_moisture, -999 sentinel | Same zip |
| PS1-04 | `sensor_sources.csv` | Source reliability drifting across checkpoints | Same zip |
| PS1-05 | `checkpoints.csv` | Cutoffs 18/30/42/54/66; horizons 3 and 6 | Same zip |
| PS1-06 | `scenario_catalog.csv` | CAL01, BLIND01, BLIND02; ignition cell C2015 | Same zip |
| PS1-07 | `calibration_truth.csv` | Ground truth for CAL01 per cell/cutoff | Same zip |
| PS1-08 | `core_reference/terrain.csv` | Reference terrain (duplicates, feet, -999) | Same zip |
| PS1-09 | `core_reference/weather.csv` | Reference weather | Same zip |
| PS1-10 | `core_reference/resources.csv` | 6 units U1-U6 with speed, capacity, start_cell | Same zip |
| PS1-11 | `core_reference/historical_transitions.csv` | 12,120 rows; fuel, moisture, slope, wind toward target, distance, ignited_next_step | Same zip |

## D. Region / patch inventory

| Patch | Box (S,N,W,E) | EPSG | FIRMS country | Role | Data status |
|---|---|---|---|---|---|
| nilgiris | 11.1, 12.0, 76.0, 77.2 | 32643 | India | primary | DEM, WorldCover, OSM, weather (Nov-Apr) fetched; FIRMS 6,680 cell-days |
| kumaon | 29.15, 30.05, 79.18, 80.22 | 32644 | India | transfer | DEM, WorldCover, weather (Jan-Jun) fetched |
| simlipal | 21.38, 22.28, 85.85, 86.82 | 32645 | India | transfer | DEM, WorldCover, weather (Jan-May) fetched |
| kutai | -0.08, 0.82, 116.82, 117.72 | 32650 | Indonesia | transfer | DEM, WorldCover, weather (Jun-Nov) fetched; fires all year |
| blue_mountains | -34.07, -33.17, 149.92, 151.0 | 32756 | Australia | transfer | DEM, WorldCover, weather (Jan-Mar, Aug-Dec) fetched |
| wood_buffalo | 58.93, 59.83, -113.87, -112.1 | 32612 | Canada | transfer | DEM, WorldCover, weather (Apr-Sep) fetched; OSM 44 ways, no places |

| Region (app/config.py) | Box | EPSG | OSM zone | Status |
|---|---|---|---|---|
| nilgiris | 11.1, 12.0, 76.0, 77.2 | 32643 | southern-zone | Full pipeline runnable |
| uttarakhand | 29.2, 30.1, 78.6, 79.8 | 32644 | central-zone | Region defined; raw data not fetched in this checkout |
| central | 21.8, 22.7, 80.4, 81.6 | 32644 | central-zone | Region defined; raw data not fetched in this checkout |
| mizoram | 23.0, 23.9, 92.4, 93.3 | 32646 | north-eastern-zone | Region defined; raw data not fetched in this checkout |

## E. Processing notes and known gaps

- FIRMS: overpass-time only; misses small/cloudy fires; includes crop/non-forest burning; type==0 filter for vegetation fires.
- Weather: ERA5 reanalysis (not forecast), coarse resolution; FWI computed from daily extremes (standard uses noon readings).
- DEM: Copernicus GLO-30 is a surface model (includes canopy); slope/aspect derived from it.
- WorldCover: single 2021 snapshot; fuel changes over time not captured.
- OSM: mapping completeness varies (e.g., Wood Buffalo has 44 road ways, no places).
- MCD64A1: 500 m, misses small fires that FIRMS catches; 15.8% month/pixel overlap with FIRMS on Nilgiris 2012-2016 (preliminary).
- Global Fire Atlas: ends 2016; ignition table not downloaded; speed/direction layers clipped only for Nilgiris.
- NDWS: US-only, 1 km / 24 h, no biome/geo metadata; cannot do leave-one-biome-out on it.
- Six-patch weather coverage: Kutai only 68% (fires all year, weather Jun-Nov); Blue Mountains 89%; others 95-99%.
- Calendar-year splits leak multi-week fire episodes in episodic patches (Wood Buffalo, Blue Mountains).
- Licences and attribution text for all sources remain `TODO: confirm` unless explicitly noted.

## F. Cross-references

- Raw download scripts: `app/data/fetch.py`, `app/data/fetch_patches.py`, `human-facing/research/fetch_burned_area.py`
- Profile / inventory outputs: `human-facing/research/profile_data.py`, `human-facing/research/make_dataset_report.py`, `human-facing/research/burned_area_check.py`
- Six-patch dataset builder: `app/data/dataset.py` (writes `FIRELINE_DATA/processed_patches/{patch}/`)
- Six-patch risk evaluation: `app/risk/evaluate.py`, `app/risk/tables.py`, `app/risk/transfer.py`
- Data cards (per-dataset details): `human-facing/research/DATA_CARDS.md`
- Findings and limitations: `human-facing/research/FINDINGS.md`, `human-facing/research/LIMITATIONS.md`
- Disclosure log (what was actually used): `human-facing/hackathon/submission/DISCLOSURE.md`
- Source spreadsheets: `human-facing/research/attachments/Wildfire_Datasets_Master.xlsx` (28 rows), `human-facing/hackathon/inputs/Fireline_Datasets.xlsx` (22 + starter pack), `human-facing/hackathon/inputs/Fireline_Datasets_1.xlsx` (updated 22 Dec handover copy: 23 rows, adds "How the size was found"), `docs/ps1_blackout/Fireline_Benchmark_Model_Downloads.xlsx` (17 benchmark rows)

## G. Local dataset checkout (22 Dec 2026)

The local, git-ignored `data/` folder now holds the deduplicated dataset handover from Praneeth's `ooty_hacks_PENDRIVE` copy (320 original files plus `data/README.md`):

| Folder | Contents |
|---|---|
| `data/labels/` | `firms_patch_counts.csv` |
| `data/raw/firms/` | 5 India FIRMS VIIRS-SNPP CSVs (2012-2016) + `.done` |
| `data/raw/patches/` | 6 patches × (`dem.tif`, `worldcover.tif`, `osm_roads.json`, `weather/2012..2025.csv`) |
| `data/raw/mcd64a1/nilgiris/` | 180 monthly GeoTIFFs (2012-2016) |
| `data/raw/atlas/nilgiris/` | 21 files (day_of_burn, direction, fire_line, speed, ignitions.csv) |
| `data/ps1/` | PS1 organizer packet: `calibration_truth.csv`, `checkpoints.csv`, `scenario_catalog.csv`, `sensor_sources.csv`, `thermal_packets.csv`, `weather_packets.csv`, `core_reference/{historical_transitions,resources,terrain,weather}.csv` |
| `data/ps2/` | 6 CSVs extracted from `FINAL_ALL_DATASETS.zip` (`detector_outputs.csv`, `habitat_by_wave.csv`, `reference_occupancy.csv`, `sites.csv`, `species.csv`, `surveys.csv`); not used by current Fireline/PS1 code |

`data/` is git-ignored (`/data/` in `.gitignore`) and is not part of commits. The handover archives `datasets_all.zip` and `FINAL_ALL_DATASETS.zip`, the duplicate `_team_repo_latest_code/` copy, and duplicate `m1/`, `m2/`, `hackathon/`, `research/` folders were **not** copied. Unique extras from the handover were placed outside `data/`: `app/ps1/mm/wfm_adapter.py`, `docs/ps1_blackout/m2_ml_blend/m2_wfm_weights.py`, `human-facing/hackathon/inputs/Fireline_Datasets_1.xlsx`, and `human-facing/hackathon/reference/PS2_THE_GHOST_POPULATION_Participant_Mission.pdf`. The nested `PS2_THE_GHOST_POPULATION_Datasets_Final.zip` was not copied because its 6 CSVs are extracted as `data/ps2/`.

Path gaps in the handover: `app/data/dataset.py` expects `data/raw/firms_country/viirs-snpp_{year}_{country}.csv`, but the handover has only `data/raw/firms/viirs-snpp_{2012..2016}_India.csv` (no Indonesia/Australia/Canada, no 2017-2025). The earlier `app/data/features.py` expects `data/raw/firms/india_{year}.csv`. Nothing was renamed or copied twice; see `data/README.md`.
