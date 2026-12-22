# Dataset information and analysis summary

> Note: paths such as `research/results/...` and `research/*.py` name files in the team's research record, which is not part of this repository. Raw result files, scripts and the underlying datasets are not included here (`TODO: confirm` what the submission will include).

Team 0TY141, Mission 01 "The Fireline". This file lists every dataset we hold, every analysis we have run on them, and what the results say. Every number comes from a file in `research/results/` or from `research/make_dataset_report.py`. Anything we could not check is marked `TODO: confirm`.

To rebuild every figure and `research/results/dataset_summary.json`, run `python research/make_dataset_report.py` from the repo root.

## 1. At a glance

| Item | Count |
|---|---|
| Data sources in use | 7 (FIRMS, Open-Meteo, Copernicus DEM, ESA WorldCover, OpenStreetMap, MODIS MCD64A1, Global Fire Atlas) |
| Data source planned, not processed | 1 (NDWS next-day wildfire spread, for the neural spread model) |
| Derived dataset | 1 (Fire Weather Index, computed by us in `app/data/fwi.py`) |
| Study regions with raw data on this machine | 6 (Nilgiris, Kumaon, Simlipal, Kutai, Blue Mountains, Wood Buffalo) |
| Regions with modelling results | 4 Indian regions (Nilgiris, Uttarakhand, Central India, Mizoram) |
| Analyses completed | 10 (listed in section 4) |
| Models evaluated | 8 risk models on Nilgiris, 4 regions x 3 transfer setups, 3 spread methods plus 2 learned corrections, 5 crew-planning methods |
| Fire detections analysed | 232,903 VIIRS detections in the 6 patches, forming 115,825 fire cell-days (section 3.1) |

Plain summary: we have profiled six fire regions across four continents, built and tested a fire-risk model, a fire-spread simulator and a crew planner on Nilgiris, tested whether the risk model transfers to regions it has never seen, and started cross-checking our fire labels against two independent burned-area datasets. The risk model is the strong result. The spread simulator and the optimised crew planner did not beat simple baselines, and we report that openly.

## 2. Datasets we hold

| Dataset | What it gives us | Coverage on disk | Licence / access | Known weakness |
|---|---|---|---|---|
| NASA FIRMS VIIRS S-NPP | Fire detections (label: "a fire burned here on this day") | India CSVs 2012-2016 on disk (209 MB); 2012-2025 used in earlier results | NASA open data; download needs a key (`TODO: confirm` terms) | Satellite passes twice a day. Clouds and small or short fires are missed. Crop-residue burns are filtered with `type == 0` but some remain |
| Open-Meteo archive | Daily temperature, humidity, wind, rain, vapour pressure deficit, evapotranspiration, soil moisture | 6 patches, one CSV per year | CC BY 4.0 (`TODO: confirm`) | Reanalysis, about 25 km (0.4 degree outside Nilgiris), not station data |
| Fire Weather Index | Standard fire danger rating from weather | Computed for Nilgiris | our own code, tested | Built from reanalysis weather |
| Copernicus DEM GLO-30 | 30 m elevation, slope, aspect | 6 patches (`dem.tif`) | free, AWS open data | Measures canopy top, not bare ground |
| ESA WorldCover 2021 v200 | 10 m land cover (tree, grass, crop, built, water, ...) | 6 patches (`worldcover.tif`) | CC BY 4.0 | One year only; land cover change is not tracked |
| OpenStreetMap (Geofabrik) | Roads and villages | 6 patches (`osm_roads.json`) | ODbL | Wood Buffalo has only 44 road segments; completeness varies by country |
| MODIS MCD64A1 v061 | Monthly burned-area map at 463 m (independent of FIRMS) | Nilgiris, Jan 2012 to Dec 2016, 60 months x 3 layers | open, no login (Microsoft Planetary Computer) | 463 m pixels; misses small burns |
| Global Fire Atlas | Individual fire events: day of burn, spread speed, direction, fire line | Nilgiris clip, 2012-2016, 4 layers x 5 years | open (Zenodo record 17669692) | Built from MODIS, so inherits its resolution. The ignition-point table (`ignitions.csv`) has not downloaded yet |
| NDWS (Next Day Wildfire Spread) | Training data for a neural spread correction | not downloaded | CC BY 4.0 | US only, which may not transfer to India |

Regions with results but no raw data on this machine: Uttarakhand, Central India and Mizoram. Their transfer numbers are in `research/results/risk_transfer.json`. Re-running them needs the data re-downloaded.

### 2.1 The six study patches

Each patch is about 1,000 km2 (roughly 100 km x 100 km). Fire season, climate and vegetation differ on purpose, so a model that works across them is genuinely general.

| Patch | Country | Fire season | Peak month | Median elevation (m) | Main cover |
|---|---|---|---|---|---|
| Nilgiris | India | Dec-Apr | March | 798 | tree 63%, grass 19%, crop 14% |
| Kumaon | India | Apr-May | April | 1,410 | tree 77%, grass 17% |
| Simlipal | India | Feb-Apr | March | 311 | tree 57%, crop 32% |
| Kutai | Indonesia | Sep-Nov | October | 52 | tree 75%, water 15% |
| Blue Mountains | Australia | Oct-Jan | December | 468 | tree 78%, grass 15%, built 5% |
| Wood Buffalo | Canada | Jun-Aug | July | 278 | tree 60%, grass 24%, shrub 10% |

![Land cover and terrain per patch](figures/01_landcover_terrain.png)

An alternate WorldCover-only summary is retained as [WorldCover mix](figures/landcover_bars.png).

## 3. What the data shows

### 3.1 Fire detections: how much, when

| Patch | VIIRS detections 2012-2025 | Fire cell-days | Concentration in a few years |
|---|---|---|---|
| Nilgiris | 9,722 | 6,680 | not checked |
| Kumaon | 56,090 | 39,535 | not checked |
| Simlipal | 20,804 | 15,585 | 2021 holds 24% |
| Kutai | 23,178 | 16,711 | 2015 holds 31% |
| Blue Mountains | 53,362 | 17,124 | 2013 and 2019 hold 85% |
| Wood Buffalo | 69,747 | 20,190 | 2012, 2015, 2019, 2023 hold 90%; 2020 and 2021 had none |

A "cell-day" is one grid cell with at least one detection on one day. Wood Buffalo and Blue Mountains are driven by a few extreme years. That makes a random train/test split misleading there, so we split by year.

![Fire cell-days per year](figures/02_firms_by_year.png)

![Fire season by month](figures/03_fire_season.png)

The month-by-month fire-calendar view for the six-patch inventory is retained as [fire calendar](figures/fire_calendar.png).

### 3.2 Weather: what predicts fire

We correlated monthly weather with monthly fire counts (Spearman, 5 patches; Nilgiris is not in this table yet).

- Dry fuel and dry air drive fire everywhere: soil moisture (-0.54 to -0.85 in four patches, -0.59 to -0.63 in the others), minimum humidity (-0.31 to -0.77), and vapour pressure deficit (+0.17 to +0.77).
- Temperature and wind are weaker and change sign between regions. Wind is nearly useless in Simlipal (-0.03).
- Blue Mountains has the weakest vapour pressure deficit link (+0.17). Fire there depends on rare extreme days.
- Share of fire days that have weather data: Simlipal 98%, Kumaon 95%, Blue Mountains 89%, Wood Buffalo 99%, Kutai 68%. Kutai has gaps, so its results are less trustworthy.

![Weather vs fire correlation](figures/04_weather_vs_fire.png)

### 3.3 Nilgiris close-up: do our fire labels agree with an independent source?

Our labels come from FIRMS satellite detections. We compared 4,450 Nilgiris detections (2012-2016) against MODIS burned-area pixels for the same month, allowing one pixel (463 m) of slack.

| Check | Result |
|---|---|
| FIRMS detections checked | 4,450 |
| Detections on or next to a MODIS burned pixel in the same month | 15.8% |
| Same test with the month shuffled at random (null, mean of 5 shuffles) | 0.4% |
| MODIS burned pixels seen in Nilgiris, 2012-2016 | 883 |
| Stricter test (`human-facing/research/burned_area_check.py`): burn date within 8 days of the detection, 1-pixel slack | 16.1% (717 of 4,450) |
| Same strict test with locations shuffled between detections, dates kept (mean of 5) | 5.9% |

Reading: the month-shuffle null (0.4%) is weak, because a fire in the wrong month can never match. The fairer null moves each detection to another detection's location and keeps its date: 5.9%. Against that, the 16.1% day-level match is 2.7 times better than chance. So the two sources agree on where fires happened, but less strongly than the first figure suggested. Most detections have no matching burn. MODIS at 463 m misses small burns, and many Nilgiris fires are small grass or plantation fires. This is preliminary: one region, one tolerance, five shuffles. It is not yet a full validation (`TODO`: sweep the tolerance, report per-fire recall, run on other regions).

The Global Fire Atlas rasters for Nilgiris contain 898 pixels with a recorded spread speed in 2012-2016: median 1.23, maximum 6.89 (the unit is km per day according to the dataset description, `TODO: confirm`). This is an independent check on the spread rate our simulator fitted, which hit its lowest allowed value (5 m/h) and may be too slow.

![Nilgiris map with FIRMS and MODIS burned area](figures/05_nilgiris_map_burned_area.png)

## 4. Analyses completed

| # | Analysis | Data used | Where the result is |
|---|---|---|---|
| 1 | Patch profile: area, elevation, slope, land cover, roads, weather coverage | 5 patches (Nilgiris added by this report) | `results/patch_cards.csv`, figure 01 |
| 2 | FIRMS counts by patch, year and month | FIRMS, 6 patches | `results/firms_patch_counts.csv`, figures 02, 03 |
| 3 | Weather vs fire correlation | Open-Meteo + FIRMS, 5 patches | `results/weather_fire_correlation.csv`, figure 04 |
| 4 | CSV vs Parquet storage and speed | weather, OSM, synthetic 5M rows | `research/FINDINGS.md` |
| 5 | Nilgiris risk model, 8-step ablation | all layers, train 2012-20, test 2023-25 | `results/risk_nilgiris.json`, figure 06 |
| 6 | Transfer to unseen regions | 4 Indian regions | `results/risk_transfer.json`, figure 07 |
| 7 | Spread simulator vs baselines | 40 held-out Nilgiris fires | `results/spread_nilgiris.json`, figure 08 |
| 8 | Learned correction of the simulator | 221 Nilgiris fires (177 train, 4 validation, 40 test) | `results/spread_correction_nilgiris.json` |
| 9 | Crew placement, 5 methods, 3 scenario counts | 60 fire days | `results/crew_nilgiris_{60,150,300}.json` |
| 10 | FIRMS vs MODIS burned-area cross-check and Atlas speeds | Nilgiris 2012-2016 | `results/dataset_summary.json`, figure 05 |

## 5. Model results

### 5.1 Fire risk (Nilgiris, test years 2023-2025)

The test set has 4,837,824 wildland cell-days and 1,409 fire cell-days (0.03%). Fires are extremely rare, so we report how many real fires fall inside the 5% of cells we flag each day (higher is better; 5% by chance) next to ROC-AUC.

| Model | Fires caught in top 5% | ROC-AUC |
|---|---|---|
| Baseline: FWI only | 6% | 0.690 |
| Baseline: fire history only | 28% | 0.774 |
| Weather + FWI | 15% | 0.794 |
| + terrain | 16% | 0.797 |
| + land cover | 27% | 0.837 |
| + roads and villages | 29% | 0.852 |
| + past seasons | 32% | 0.867 |
| + fires in the last 3 days | 46% | 0.892 |

What this tells us:
- The standard Fire Weather Index tells you which days are dangerous, not which places. Alone it catches 6%.
- Land cover is the biggest single static gain, much bigger than terrain.
- The best model flags 5% of the map and catches 46% of real fires, about 9 times chance and 1.6 times the fire-history baseline. Precision stays low (PR-AUC 0.0163 against a base rate of 0.0003), so it ranks areas for attention. It does not predict individual fires.

![Risk ablation](figures/06_risk_ablation.png)

### 5.2 Does it transfer to a region it has never seen?

We trained on the other regions only and tested on each held-out region, and compared with that region's own fire history.

| Held-out region | Trained on own region | Trained on other regions only | Fire history only |
|---|---|---|---|
| Nilgiris | 46% | 36% | 28% |
| Uttarakhand | 25% | 20% | 10% |
| Central India | 24% | 25% | 14% |
| Mizoram | 21% | 20% | 18% |

In every case a model that never saw the region beats the fire-history baseline, and in Central India it matches the local model. Limits: only four Indian regions, all VIIRS labels. This is not evidence for other continents.

![Transfer results](figures/07_transfer.png)

### 5.3 Fire spread (negative result)

IoU at 400 m on 40 held-out Nilgiris fires (higher is better):

| Method | IoU |
|---|---|
| Cellular-automaton simulator | 0.155 |
| Fire stays as it was (persistence) | 0.167 |
| Circle grown by 200 m | 0.172 |
| Learned correction (no physics) | 0.113 |
| Learned correction + simulator | 0.106 |

The simulator beat the plain circle on only 15% of fires, and the learned correction made things worse. The fitted spread rate hit its lower bound, so the physics is not calibrated for Nilgiris. We keep this result because it is true and it shows where to work next (calibrate with the Atlas speeds, then try the NDWS-pretrained model).

![Spread comparison](figures/08_spread.png)

### 5.4 Crew placement (partly negative)

5 crews, 60 fire days, 348 real fire cells, 45 minute response limit, assumed speeds (25 km/h road, 3 km/h foot, `TODO: confirm` against real crews).

| Method | Real fires reachable | Simulated mean damage (lower is better) |
|---|---|---|
| Greedy | 47% | 94.0 |
| Risk-averse (CVaR) optimiser, 60 scenarios | 41% | 107.2 |
| Risk-averse optimiser, 300 scenarios | 34% | 103.9 |
| Fixed hotspots | 39% | 113.9 |
| Random | 10% | 134.0 |
| No crews | 0% | 150.5 |

Every planner beats random and no crews by a wide margin. The optimiser's apparent edge when scored on its own training scenarios (damage 75.6) vanishes at 300 scenarios (94.5 against greedy 95.4), so it was overfitting. Greedy is our honest best method today.

## 6. Not done yet

- Trust layer (calibrated probabilities, confidence intervals): planned, not built.
- AI agent and map UI: planned, not built.
- Six-patch transfer test (only four Indian regions tested so far).
- Weather correlation and profile for Nilgiris at the same depth as the other patches.
- Global Fire Atlas ignition table and per-fire speed comparison.
- NDWS data download and neural spread model on the RTX 5060.
- Burned-area cross-check on the other five patches.

## 7. Limits to remember

- Labels are satellite detections, not ground truth. Cloud cover and small fires are undercounted.
- Weather is reanalysis at about 25 km, which hides local slope and valley effects.
- Fires are extremely rare per cell-day, so precision is low even when ranking is good.
- A few extreme years dominate several regions, so every test splits by year.
- Crew speeds and response time are assumptions.

Full list: `research/LIMITATIONS.md`. Raw findings: `research/FINDINGS.md`. Source cards: `research/DATA_CARDS.md`.
