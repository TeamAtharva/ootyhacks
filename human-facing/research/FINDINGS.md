# Findings

## Risk model (Nilgiris, test years 2023-2025)
4,837,824 wildland cell-days, 1,409 with a fire (0.03%). Trained 2012-2020, calibrated 2021-2022. Full output: `results/risk_nilgiris.json`.

| Model | PR-AUC | ROC-AUC | Fire cells caught in top 5% each day |
|---|---|---|---|
| Baseline: Fire Weather Index only | 0.0005 | 0.690 | 6% |
| Baseline: fire history only | 0.0015 | 0.774 | 28% |
| Weather + FWI | 0.0011 | 0.794 | 15% |
| + terrain | 0.0014 | 0.797 | 16% |
| + land cover | 0.0025 | 0.837 | 27% |
| + roads and villages | 0.0030 | 0.852 | 29% |
| + past seasons | 0.0035 | 0.867 | 32% |
| + fires in last 3 days | 0.0163 | 0.892 | 46% |

## Spread simulator (Nilgiris, next-day detections)
Rate and threshold fitted on 20 events from 2012-2020, scored on 40 events from 2023-2025. Full output: `results/spread_nilgiris.json`.

| Method | IoU at 400 m |
|---|---|
| Cellular automaton | 0.155 |
| Same as today (persistence) | 0.167 |
| Today's area grown by 200 m | 0.172 |

The physics simulator does **not** yet beat the simple guesses. It did better on only 15% of events.

## Transfer to an unseen forest (test years 2023-2025)
Each cell shows "fire cells caught in top 5% / PR-AUC". "Other regions only" never trained on the region it is scored on. Full output: `results/risk_transfer.json`.

| Scored on | Fire cell-days | Trained on own region | Trained on other regions only | Fire history only |
|---|---|---|---|---|
| nilgiris | 1,409 | 46% / 0.0163 | 36% / 0.0180 | 28% / 0.0015 |
| uttarakhand | 6,415 | 25% / 0.0267 | 20% / 0.0128 | 10% / 0.0022 |
| central | 2,930 | 24% / 0.0159 | 25% / 0.0146 | 14% / 0.0018 |
| mizoram | 6,612 | 21% / 0.0253 | 20% / 0.0145 | 18% / 0.0040 |

The transferred model still uses the region's own fire-history features as inputs; only the training rows come from elsewhere.

## Learned spread correction (Nilgiris, same 40 test events)
| Method | IoU at 400 m |
|---|---|
| Today's area grown by 200 m | 0.172 |
| LightGBM on local features | 0.113 |
| LightGBM on local features + simulator output | 0.106 |

A negative result: neither beats the buffer, and adding the simulator changes nothing. The decision cut-off was first picked on 4 validation events, then re-picked on training plus validation events; both runs lost to the buffer.

## Crew placement (Nilgiris, 5 crews, 60 fire days from 2023-2025)
"Real fires" is the share of 348 detected fire cells within 45 minutes of a crew placed that morning. Damage is from fresh simulated fires, in weighted hectares (lower is better). Travel speeds and weights are assumptions. Full output: `results/crew_nilgiris_*.json`.

| Plan | Real fires within reach | Mean damage | Worst 10% damage |
|---|---|---|---|
| Greedy on today's risk map | 47% | 94.0 | 286.5 |
| CVaR optimiser, 60 sampled fires | 41% | 107.2 | 287.4 |
| CVaR optimiser, 150 sampled fires | 41% | 104.3 | 288.6 |
| CVaR optimiser, 300 sampled fires | 34% | 103.9 | 286.6 |
| Fixed past hotspots | 39% | 113.2 | 299.4 |
| Random | 10% | 136.6 | 305.5 |
| No crews | 0% | 150.5 | 309.6 |

Baseline rows are from the 300-sample run; they shift slightly between runs.

A negative result for the optimiser: it does not beat the greedy plan. Its advantage on its own samples shrank from 75.6 vs 96.3 (60 samples) to 94.5 vs 95.4 (300), so the early gain was overfitting. Greedy covers the whole risk map instead of a sample. The solver had a 20 second limit per day and we did not record whether it finished.

## Key observations
- The Fire Weather Index alone is close to useless for picking which cell burns (6% caught). It says which days are dangerous, not which places.
- Land cover adds more than terrain: caught fires go from 16% to 27%.
- Recent nearby fires are the strongest signal. Much of the final score is following fires already burning, not predicting new ones.
- The fitted spread rate landed on the lowest value tried (5 m/h): from one day's detections to the next, fires here rarely appear to travel far.
- 20 Dec: FIRMS VIIRS-SNPP has detections in all six design patches for 2012 to 2025 (Wood Buffalo has none in 2020 and 2021). Nilgiris has 6,680 cell-days, the fewest of the six. Source: `results/firms_patch_counts.csv`.
- 20 Dec: fire is episodic in Wood Buffalo (13,269 cell-days in 2023 against at most 1,735 in other years) and Blue Mountains (11,254 in 2019).

## Unique insights
- Risk learned in other Indian forests transfers: trained only elsewhere, the model still beats local fire history in every region tested.
- "Which day" and "which place" are different problems. Weather answers the first; fuel, people and history answer the second.
- Satellite detections are too sparse in time to validate a spread model alone; a learned correction on local detections did not help, so it needs denser data such as Next Day Wildfire Spread.
- 20 Dec, `profile_data.py` (read-only, month-level, 5 patches, outputs in `results/`): weather tracks monthly fire. Spearman vs fire cell-days: soil moisture -0.53 to -0.85 and min humidity -0.31 to -0.77 in all five patches; vapour pressure deficit +0.49 to +0.77 in four (Blue Mountains 0.16). Strongest in Kumaon (VPD 0.77, soil -0.85). Only 52 to 70 months per patch, so these are rough signals.
- 20 Dec: weather months cover 68% of Kutai fire cell-days (fires in every month, weather Jun to Nov only), 89% of Blue Mountains, 95 to 99% of the other three.
- 20 Dec: spike years hold most detections in Wood Buffalo (90%) and Blue Mountains (86%), 31% in Kutai, 24% in Simlipal, none in Kumaon. Terrain differs widely: median slope 0.7 (Wood Buffalo) to 22 degrees (Kumaon). Nilgiris terrain, cover and weather are not on disk, so patch similarity to Nilgiris is unmeasured.
- 20 Dec: Wood Buffalo OSM has 44 ways and no places, so road features carry no information there.
- 20 Dec: Nilgiris fetched (box 11.1-12.0 N, 76.0-77.2 E). DEM 0-2632 m, mean 831 m. WorldCover: tree 63%, grass 19%, crop 14%, built 2%. Weather 9 points, Nov-Apr (months 11,12,1-4), 2011-11 to 2025-04, 22,842 rows, no nulls. OSM 67,753 ways, 1,032 places. Not yet profiled against the five patches.

- 20 Dec, `human-facing/research/burned_area_check.py`: MCD64A1 (MODIS burned area) was fetched for Nilgiris 2012 to 2016 (60 months, no login via Planetary Computer). Of 4,450 FIRMS VIIRS detections, 16.1% (717) have a burn date within 8 days on or next to their pixel. Shuffling locations between detections gives 5.9%, so agreement is 2.7 times chance. The first check used a month-shuffle null (0.4%, "37 times") that was too easy; that figure is retired. Global Fire Atlas speeds: 898 pixels, median 1.23, max 6.89 (unit TODO: confirm).
- 20 Dec, Global Fire Atlas ignitions (`human-facing/research/results/atlas_ignitions_nilgiris.json`): 46 Nilgiris fires in 2012 to 2016 (30 in 2012, 2 to 5 a year after, so later years look under-counted). Median size 1.5 km2, median duration 4 days, 63% in February. Speed is km/day (unit TODO: confirm): median 0.72, p90 about 1.4, max 2.86. That is about 30 m/h median and 119 m/h max over a day. Our simulator fit chose 5 m/h, its lowest allowed value, so the Atlas says the fit is probably too slow; 40 m/h is closer. Not yet re-run with a calibrated rate.

## Added visual evidence

- The canonical submission figure set includes land-cover/terrain, FIRMS by year, fire season, weather correlations, Nilgiris FIRMS/MODIS coverage, risk ablation, regional transfer, and spread comparison.
- Additional inventory plots retain a WorldCover-only bar chart and a six-patch fire calendar. Both are in `docs/figures/`; neither adds a measured benchmark beyond the findings above.

## Parquet vs CSV/JSON on our data (20 Dec)

- Weather, 84 CSVs, 141,516 rows: 9.8 MB to 1.4 MB (zstd), read about 10x faster.
- OSM Nilgiris, 67,753 ways: 29.3 MB JSON to 11.9 MB; Simlipal 3.2 MB to 1.7 MB.
- Synthetic 5M x 23 table: CSV 1,157 MB, Parquet 443 MB; full read 11 s vs 0.3 s; two columns 0.03 to 0.07 s.
- Verdict: Parquet for processed tables, GeoTIFF for rasters, CSV for small result tables. See [`../DATA_AND_PIPELINE.md`](../DATA_AND_PIPELINE.md); the benchmark is partly synthetic.

## Architecture audit observations (22 Dec 2026)

### Contradictions and stale material found

- **Trust layer vs PS1 calibration confusion**: `docs/SOLUTION_APPROACH_CONCRETE_FINAL.md`, `docs/PIPELINE_DIAGRAM.md`, `docs/PROBLEM_STATEMENT_CONCRETE_FINAL.md` and `docs/SUBMISSION_DOSSIER.md` describe a Stage 2 trust layer (temperature scaling, split conformal, untrusted flag) as "planned, not built" for the Mission 01 four-region prototype. Separately, `app/ps1/pipeline.py` implements cross-fitted *isotonic* calibration for PS1 forecasts. These are different systems for different tasks; the Mission 01 trust layer remains unimplemented.
- **Four-region vs six-patch scope**: `app/config.py` defines four Indian regions; `app/data/patches.py` defines six cross-biome patches. The four-region transfer table (FINDINGS lines 28-38) is measured. The six-patch FIRMS inventory and month-level profile are a separate screening dataset. Do not describe the four-region results as six-biome leave-one-biome-out, or vice versa.
- **Calibration/conformal status vs code**: `docs/PIPELINE_DIAGRAM.md` shows "Temperature scaling" and "Split conformal sets" as pipeline stages; `docs/DATASET_INFO.md` and `docs/SOLUTION_APPROACH_CONCRETE_FINAL.md` mark them "planned, not built". The code under `app/risk/model.py` fits isotonic calibration per ladder model, not temperature scaling, and no conformal sets are produced.
- **Season/month discrepancies**: `app/data/fetch.py` fetches Open-Meteo Dec–May (with Dec from previous year); `app/data/features.py` uses `SEASON_MONTHS = (1,2,3,4,5)` (Jan–May); earlier Nilgiris profile notes (FINDINGS line 82) say weather was fetched Nov–Apr. These have not been reconciled.
- **FIRMS labels missing**: `docs/PIPELINE_DIAGRAM.md` and `docs/DATASET_INFO.md` list "Fire detections with coordinates" as "Missing, blocked on a key", yet the four-region risk pipeline runs and produces scores. The labels used are FIRMS country CSVs (type 0 vegetation fires), which were downloaded without a key via the archive endpoint; the "missing" note refers to coordinate-level daily labels for all patches, not the four-region pipeline.
- **MCD64A1 cross-check status**: `docs/SOLUTION_APPROACH_CONCRETE_FINAL.md` marks the MCD64A1 cross-check "Not run", while `docs/DATASET_INFO.md` and `human-facing/research/FINDINGS.md` report the fetch complete and a preliminary 15.8% month/pixel overlap measured.
- **PS1 blind performance claims**: `docs/ps1_blackout/README.md` and `reports/PS1_FULL_REPORT.md` state blind predicted new-affected totals run 5–35% high vs CAL01 truth, and the CNN is not in `blind_predictions_v2.csv`. Older `app/ps1/results.md` and `app/ps1/PS1_FULL_REPORT.md` report different numbers (v1 only) and claim crew/GUI not built. The docs/ps1_blackout versions are newer and canonical.
- **Figure duplicates**: 8 files in `docs/figures/` are byte-identical to `human-facing/research/results/figures/`; `landcover_bars.png` in `docs/figures/` is also identical to the older research copy. `docs/figures/05_nilgiris_map_burned_area.png` and `docs/figures/fire_calendar.png` are newer/different and canonical in `docs/`.
- **Archive paths**: `human-facing/archive/received_20261222/README.md` references an `app_ps1/` folder that does not exist in the current tree; the received zip contents are only under `hackathon/`, `munder_auditor_hackathon/`, `research/`, plus the PS1 dataset zip.
- **Legacy issue references (resolved in current planning docs)**: older research snapshots refer to Saireddy21072007/ooty_hacks issues and an external `fireline-ml-handoff`; those are not TeamAtharva issue numbers or verified local code. Current TeamAtharva ownership is tracked in root `ISSUE_STATUS.md`/`ISSUE_WORKFLOW.md` (#12–#15 core, #17–#23 extensions). Retain external pilot numbers only as explicitly unverified historical evidence.

### Verified implementations

- `app/data`: fetch, grid, FWI, features, patches, OSM — runnable; produces `fine.npz`, `cells.parquet`, yearly `days` Parquet.
- `app/risk`: LightGBM ablation ladder, isotonic calibration, transfer experiment — runnable; produces `risk_{region}.json`, `risk_transfer.json`.
- `app/spread`: CA simulator, evaluation against persistence/buffer, learned correction — runnable; produces `spread_{region}.json`, `spread_correction_{region}.json`.
- `app/crew`: CVaR optimiser, greedy baseline, evaluation on real/simulated fires — runnable; produces `crew_{region}_{N}.json`.
- `app/ps1`: PS1 cleaning, prior/assimilation, Stage A/B LightGBM, isotonic calibration, blind predictions, greedy crew, corruption test — runnable from `app/ps1/`; canonical outputs in `docs/ps1_blackout/outputs/` and reports in `docs/ps1_blackout/reports/`.
- `docs/ps1_blackout/m1_cellular_automaton`: GPU ensemble, LOCO tuning, improvement sweeps, sanity tests — hand-run experiments; retained results in `RESULTS.md`.
- `docs/ps1_blackout/m2_ml_blend`: boost features, blend v2 (LGBM+MLP+ET), CNN U-Net, CNN+blend rank-avg, augmentation, corruption tests — hand-run experiments; retained results in `RESULTS.md`.
- Tests: `test_fwi.py`, `test_features.py`, `test_patches.py`, `test_spread.py`, `test_crew.py` — syntax valid; not executed (missing deps/data).
