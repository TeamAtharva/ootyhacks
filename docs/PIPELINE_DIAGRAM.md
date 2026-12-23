# Pipeline Diagram, Datasets and Storage

Team 0TY141, Mission 01 "The Fireline". Written 20 Dec 2026. Linked from [`PROBLEM_STATEMENT_CONCRETE_FINAL.md`](PROBLEM_STATEMENT_CONCRETE_FINAL.md). Stage detail is in [`SOLUTION_APPROACH_CONCRETE_FINAL.md`](SOLUTION_APPROACH_CONCRETE_FINAL.md). Items marked `TODO: confirm` are not decided yet.

## 1. End-to-end pipeline

```mermaid
flowchart TD
    subgraph SRC["0. Sources (all free)"]
        S1["Copernicus GLO-30 DEM"]
        S2["ESA WorldCover 2021"]
        S3["OpenStreetMap roads and places"]
        S4["Open-Meteo daily weather"]
        S5["NASA FIRMS fire detections"]
    end

    subgraph ING["1. Ingest (app/data/fetch_patches.py)"]
        I1["Raw files per patch<br/>data/raw/patches/PATCH/"]
    end

    subgraph GRID["2. Grid and features (app/data/grid.py, features.py, fwi.py)"]
        G1["Common grid, EPSG per patch"]
        G2["Static features: elevation, slope, aspect,<br/>land cover, distance to road, settlement"]
        G3["Dynamic features: weather, FWI danger indices,<br/>days since rain"]
        G4["Labels: FIRMS cell-day fire flag<br/>TODO: confirm label source"]
        G5["Cell-day table, Parquet"]
    end

    subgraph RISK["3. Risk (app/risk/)"]
        R1["LightGBM ignition risk"]
        R2["SHAP feature importance"]
        R3["Leave-one-biome-out test<br/>time split 2012-20 / 2021-22 / 2023-25"]
    end

    subgraph TRUST["4. Trust"]
        T1["Prior-shift calibration"]
        T2["Split conformal sets"]
        T3["Untrusted flag u(c,t)"]
    end

    subgraph SPREAD["5. Spread (app/spread/)"]
        P1["Rothermel cellular automaton"]
        P2["U-Net residual correction"]
        P3["6 to 24 h burn probability"]
    end

    subgraph DISP["6. Dispatch (app/crew/)"]
        D1["Scenarios from spread model"]
        D2["CVaR mixed-integer program, OR-Tools"]
        D3["Crew positions and routes"]
    end

    subgraph OUT["7. Agent and interface (app/agent, app/api, ui/)"]
        A1["LLM orchestrator with tools<br/>hosted model, not trained"]
        A2["FastAPI, one endpoint per stage"]
        A3["Streamlit map for the officer"]
    end

    subgraph EVAL["8. Evaluation (app/eval/)"]
        E1["Transfer gap table"]
        E2["Label-recovery curve 10/25/100 percent"]
        E3["Coverage table, where the flag holds or fails"]
        E4["CVaR vs do-nothing vs greedy"]
    end

    S1 --> I1
    S2 --> I1
    S3 --> I1
    S4 --> I1
    S5 --> I1
    I1 --> G1
    G1 --> G2
    G1 --> G3
    G1 --> G4
    G2 --> G5
    G3 --> G5
    G4 --> G5
    G5 --> R1
    R1 --> R2
    R1 --> R3
    R1 --> T1
    T1 --> T2
    T2 --> T3
    R1 --> P1
    G5 --> P1
    P1 --> P2
    P2 --> P3
    T3 --> D1
    P3 --> D1
    D1 --> D2
    D2 --> D3
    R1 --> A2
    T3 --> A2
    P3 --> A2
    D3 --> A2
    A2 --> A1
    A1 --> A3
    R3 --> E1
    R3 --> E2
    T2 --> E3
    D2 --> E4
```

### 1.1 What each stage hands to the next

| Stage | Input | Output | Stored as |
|---|---|---|---|
| 1 Ingest | Public sources | Raw rasters, JSON, CSV per patch | `data/raw/` (GeoTIFF, JSON, CSV) |
| 2 Grid and features | Raw files | One row per cell and day | `data/processed/*.parquet` |
| 3 Risk | Cell-day table | Probability per cell and day, SHAP values | `data/models/` (model files), `research/results/` (tables) |
| 4 Trust | Risk probabilities | Calibrated probabilities, conformal sets, flag | `data/processed/` (Parquet) |
| 5 Spread | Fire mask, terrain, weather | Burn probability at 6, 12, 24 h | `data/processed/` (Parquet or GeoTIFF) |
| 6 Dispatch | Scenarios, road network | Crew positions and routes | `research/results/` (CSV, GeoJSON) |
| 7 Agent and UI | Outputs of 3 to 6 | Answers and map | Not stored; built on demand |
| 8 Evaluation | Held-out predictions | Tables and figures | `research/results/` |

## 2. Build order

1. Data and labels (blocked until a label source is chosen).
2. Cell-day table and baselines (fire-history rate, weather index).
3. Risk model and leave-one-biome-out test.
4. Trust layer.
5. Spread model.
6. Dispatch.
7. Agent, API, map.

The cut rule from the solution approach still holds: at noon on Sunday we drop to four patches if the data is not ready.

## 3. Datasets we hold now

All files live under `data\`, which is git-ignored (`.gitignore` line `/data/`). Total about 370 MB. Six patches, each about 10,000 km².

| Dataset | Source | Format | Per patch | Used for | Status |
|---|---|---|---|---|---|
| Elevation (DEM) | Copernicus GLO-30 | GeoTIFF `dem.tif`, about 30 m | 31 to 46 MB | Slope, aspect, spread terrain | Six patches on disk |
| Land cover | ESA WorldCover 2021 | GeoTIFF `worldcover.tif`, 10 m, classes | 3 to 11 MB | Fuel map, burnable share | Six patches on disk |
| Roads and places | OpenStreetMap via Overpass | JSON `osm_roads.json` (`ways`, `places`) | 0.01 to 39 MB | Ignition proxy, crew access, routing | Six patches on disk; Wood Buffalo has only 44 ways and no places |
| Weather | Open-Meteo daily, 3 x 3 points | CSV `weather/YEAR.csv`, 14 files | 1 to 3 MB | Danger indices, dryness | Fire-season months only (see 3.1) |
| Fire counts | NASA FIRMS, summarised | CSV `labels/firms_patch_counts.csv` (patch, year, month, detections, cell_days) | under 1 MB in total | Season shape, spike years, month-level checks | 745 rows, six patches including Nilgiris |
| Fire detections with coordinates | NASA FIRMS | Not on disk | n/a | The training labels | **Missing.** Needs a FIRMS key or a burned-area product (`TODO: confirm`) |

Patch folder sizes: blue_mountains 85 MB, nilgiris 81 MB, kumaon 63 MB, wood_buffalo 52 MB, simlipal 47 MB, kutai 42 MB.

### 3.1 Weather months held per patch

| Patch | Months held | Share of fire cell-days covered |
|---|---|---|
| simlipal | Jan to May | 98.0% |
| kumaon | Jan to Jun | 95.2% |
| kutai | Jun to Nov | 68.3% |
| blue_mountains | Jan to Mar, Aug to Dec | 88.8% |
| wood_buffalo | Apr to Sep | 98.6% |
| nilgiris | Nov to Apr | Not measured yet (fire peak Dec to Apr) |

Kutai fires in every month, so its weather needs a refetch if we keep it in the training set.

### 3.2 Other inputs we do not hold yet

| Item | Why we need it | Status |
|---|---|---|
| FIRMS detections with lat, lon, date | Cell-day labels | Missing, blocked on a key |
| NDWS benchmark | External spread benchmark, isolated `app/vision/` experiment | Downloaded locally under git-ignored `data/vision/ndws/data/` (train/eval/test 14,979/1,877/1,689 tiles, 64x64, CC BY 4.0); **not a PS1 input**, not wired into replay/API/UI, never PS1/CAL01 evidence |
| Satellite replay of a past fire | Second spread check | Not chosen |
| Crew locations, speeds | Dispatch inputs | None exist; we assume values and state them |

## 4. Does Apache Parquet work for our data?

**Short answer: yes for the tables, no for the rasters.**

We tested it on our own files with `pyarrow 25.0.1` (`pandas.to_parquet`, compression `snappy` and `zstd`). Test files were written outside the repo and not committed. Sizes are exact; timings vary by about 20% between runs (two runs shown as ranges).

### 4.1 Results on real data

| Data | Rows | Original | Parquet (zstd) | Size change | Read time |
|---|---|---|---|---|---|
| Weather, all 84 CSV files, six patches | 141,516 | 9.8 MB | 1.4 MB | 7 times smaller | 0.02 to 0.03 s vs 0.27 to 0.31 s for CSV |
| OSM ways, Simlipal | 4,521 | 3.2 MB JSON | 1.7 MB | 1.9 times smaller | 0.04 s vs 0.05 s for JSON |
| OSM ways, Nilgiris | 67,753 | 29.3 MB JSON | 11.9 MB | 2.5 times smaller | 0.2 s vs 0.5 s for JSON |

The weather columns were stored as `float32` and `int8`, which also saves space. The first Parquet read in a process was slower (0.45 s with snappy) because of start-up cost.

### 4.2 Test on a table the size we will build

A full cell-day table is large. With 500 m cells (about 40,000 per patch) and 150 days over 14 years, one patch has about 84 million rows. We could not build that without labels, so we tested a synthetic table of 5 million rows and 23 columns (random numbers).

| | CSV | Parquet (zstd) |
|---|---|---|
| File size | 1,157 MB | 443 MB |
| Write time | 65 s | not timed separately |
| Full read | 11 to 12 s | 0.3 to 0.4 s |
| Read two columns only | 11 to 12 s (reads everything) | 0.03 to 0.07 s |

Random numbers compress badly. Real features repeat and are smoother, so real Parquet files should come out smaller than this. That is an expectation, not a measurement. Scaled to 84 million rows, the CSV would be about 19 GB and the Parquet file about 7 GB, which is why CSV is not an option at that size.

### 4.3 What it means

- **Use Parquet for** the processed cell-day tables, labels, model predictions, and the flattened OSM roads. It is smaller, reads faster, and lets us load only the columns a stage needs (for example `cell` and `y`).
- **Do not use Parquet for** the DEM and WorldCover. These are rasters; they stay GeoTIFF. A cloud-optimised GeoTIFF is the format to move to if we need windowed reads (`TODO: confirm`).
- **Keep CSV for** small result tables that people open in a spreadsheet (`research/results/*.csv`).
- **Partition** large tables by patch and year (`patch=simlipal/year=2021/`) so a leave-one-biome-out run reads only the patches it needs.
- **Memory.** 84 million rows by 23 `float32` columns is about 7.7 GB in memory, which is tight on 24 GB RAM with training running. Train on a sample of the no-fire cells (the risk plan already uses a ratio of 30 no-fire to 1 fire) and read in chunks.
- **One caution.** Parquet stores types. Dates must be written as dates, and cell IDs as integers, or two stages may disagree about what they read.

### 4.4 Proposed layout

```
data/
  raw/patches/<patch>/        dem.tif, worldcover.tif, osm_roads.json, weather/*.csv   (as fetched)
  labels/                     firms_patch_counts.csv, FIRMS detections (when we have them)
  processed/
    static/<patch>.parquet            one row per cell
    celldays/patch=<p>/year=<y>/*.parquet   one row per cell and day
    predictions/<run_id>/*.parquet
  models/                     LightGBM files, U-Net weights
```

`data/` stays out of git. The code, docs and small result tables are what we push. `TODO: confirm` where the full data is shared with the teammate (cloud folder or a Kaggle dataset).

## 5. Changes this document makes to the project

- Adds `pyarrow` to the planned libraries (already installed; to be listed in `DISCLOSURE.md` when the code first writes Parquet).
- Fixes the storage rule: Parquet for tables, GeoTIFF for rasters, CSV for small result tables.
