# Mission 01 multi-biome data foundation (#19)

Scope: six-patch patch-aware dataset in `app/data/dataset.py`; separate from the four-region
prototype (`app/config.py`, `data/processed/`) and from PS1/CAL01 evidence. Raw and processed
data stay under `FIRELINE_DATA` (git-ignored `data/`); only the manifest and documentation are
committed.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m app.data.dataset <patch>       # nilgiris, kutai, simlipal, blue_mountains, wood_buffalo, kumaon
.\.venv\Scripts\python.exe -m app.data.manifest              # writes human-facing/research/results/dataset_manifest.json
```

`dataset_manifest.json` is the versioned schema + coverage manifest. `tests/test_dataset.py`,
`tests/test_patches.py` and `tests/test_data_manifest.py` cover geometry, warm-up dropping,
causal fire-cube placement and the manifest/schema contract.

## Grid and schema (version 1)

- Per-patch local UTM CRS from `app/data/patches.py`; 100 m landscape layers (`fine.npz`),
  1 km coarse cells (`cells.parquet`, 16 columns: `row, col, elev, relief, slope, south_facing,
  west_facing, road_km, tree, shrub, grass, crop, built, lat, lon, wild`).
- Daily tables `days/<year>.parquet` (35 columns): identifiers `date, row, col, doy`; static
  terrain/cover/road features; 17 weather/FWI features; causal history `hist_rate, recent_near`;
  label `fire` (FIRMS VIIRS-SNPP `type == 0` in the cell on that local day).
- Season label = year the weather window ends in; first warm-up month is dropped
  (`dataset.keep_days`); fire history uses earlier seasons/days only.
- Splits: train 2012-2020, validation 2021-2022, test 2023-2025 (fixed in `app/config.py`).

## Per-patch coverage built on 23-24 Dec 2026 (`data/raw` -> `data/processed_patches`)

| Patch | Raw files | Weather years | Build cells shape | Day rows (2012-2025) | Test fire cell-days | Gaps / caveats |
|---|---:|---|---|---:|---:|---|
| nilgiris | 17 | 2012-2025 | (12642, 16) | 22,569,408 | 1,391 | primary; no missing files |
| kutai | 17 | 2012-2025 | (9800, 16) | 17,279,514 | 1,383 | weather window Jun-Nov misses fire months (about 68% of cell-days covered) |
| simlipal | 17 | 2012-2025 | (9702, 16) | 10,947,684 | 2,618 | none in files; weak label season peak Mar |
| blue_mountains | 17 | 2012-2025 | (9312, 16) | 26,111,992 | 215 | low test positives; episodic 2020 |
| wood_buffalo | 17 | 2012-2025 | (9216, 16) | 19,031,670 | 12,564 | zero fire cell-days in 2020 and 2021; episodic 2012/2015/2019/2023 |
| kumaon | 17 | 2012-2025 | (9702, 16) | 19,929,088 | 7,311 | none in files; high total fire counts |

All six cells tables have no NaN columns; all six day-file sets have 14 files covering 2012-2025.
FIRMS country files: 56/56 expected files (2012-2025 x India/Indonesia/Australia/Canada).

## Provenance and licensing notes

| Source | Use | Provenance / licence note |
|---|---|---|
| NASA FIRMS VIIRS-SNPP country archive | labels | open NASA archive (`firms.modaps.eosdis.nasa.gov/data/country/...`); confirm redistribution terms |
| Copernicus DEM GLO-30 | elevation, slope, aspect | Copernicus open data; confirm attribution before release |
| ESA WorldCover 2021 v200 | land cover | CC BY 4.0 (confirm before release); single 2021 snapshot |
| Open-Meteo historical archive | daily weather/FWI | CC BY 4.0 (confirm before release); reanalysis, not forecast |
| OpenStreetMap / Geofabrik / Overpass | roads, places | ODbL 1.0 (attribution/share-alike; confirm before release) |
| Fire Weather Index | derived feature | local implementation `app/data/fwi.py` |

## Honest usable-patch decisions

- **All six patches** are usable for risk evaluation and leave-one-patch-out transfer screening,
  with the caveats recorded in `dataset_manifest.json`.
- **Nilgiris** is the primary patch for risk/spread/crew and trust evidence.
- **Kutai** is usable for risk/transfer with the documented weather-season coverage gap; it is
  not a full-year weather model.
- **Blue Mountains** is low-power for test metrics (215 test fire cell-days) and its validation
  split is 100% low-support/untrusted in the trust report; use with wide uncertainty.
- **Wood Buffalo** is episodic (zero fire cell-days in 2020 and 2021) and is **not usable for
  Platt trust calibration** (no validation calibration-fit positives); usable for risk/transfer
  with low-power caveat.
- These are six design patches across four countries, not guaranteed independent biomes; results
  remain Mission 01 evidence, never PS1/CAL01 claims.
