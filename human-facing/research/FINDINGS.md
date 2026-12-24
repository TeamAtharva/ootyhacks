# Findings

## Mission 01 full rebuild, fixes and committed outputs, 24 Dec 2026

Raw inputs were restored and the pipelines were re-run end to end (CPU only, pinned `.venv`):
- **Built data** (git-ignored `data/`): four regions (`data/processed/{nilgiris,uttarakhand,central,mizoram}` — 82 files, 1,291,418,978 B; each has `fine.npz`, `cells.parquet`, `roads.parquet`, `places.parquet`, `days/2012..2025.parquet`) and six patches (`data/processed_patches/*` — 91 files, 1,545,157,658 B; 14 day parquet + `cells.parquet` each, no NaN columns). Six-patch cells: nilgiris 12,642; kutai 9,800; simlipal 9,702; blue_mountains 9,312; wood_buffalo 9,216; kumaon 9,702. Test fire cell-days: four-region nilgiris 1,409, uttarakhand 6,415, central 2,930, mizoram 6,612; six-patch nilgiris 1,391 / kutai 1,383 / simlipal 2,618 / blue_mountains 215 / wood_buffalo 12,564 / kumaon 7,311.
- **Six-patch risk**: `risk_nilgiris.json` re-run reproduced same-day 4,837,824 rows / 1,391 fire cell-days / 454 days, top-5% 46.2976%, PR-AUC 0.01579033, ROC-AUC 0.892344; lag-1 4,805,856 / 1,391 / 451, 46.1538% / 0.01744750 / 0.888427. `risk_transfer.json` fresh run reproduced every documented LOBO headline value exactly; non-headline CIs and 10%/25% few-shot rows differed because of resume-RNG consumption order. `app/risk/transfer.py` now uses independent per-fold RNG seeds (`fold_rng`) so future fresh/resumed runs are reproducible; the committed `risk_transfer.json` remains the verified earlier run (headline values unaffected).
- **Trust**: `trust_report.json` (`partial`, 5 of 6 patches measured; wood_buffalo insufficient) and `trust_nilgiris.json` (`measured`) reproduced every metric exactly; only metadata/build-prerequisites changed.
- **Four-region risk/spread/crew**: new outputs committed for uttarakhand, central and mizoram (`risk_*.json`, `spread_*.json`, `spread_correction_*.json`, `crew_*_300.json`). Nilgiris spread and spread-correction reproduced committed files exactly. Fixed `app/spread/evaluate.py` so an event on 31 May whose tomorrow (1 June) is outside the Dec-May weather index is skipped rather than raising `KeyError: np.datetime64('2012-06-01')`; uttarakhand `spread.evaluate` (IoU simulator 0.041422 / persistence 0.031505 / buffer 0.055374) and `spread.correct` (buffer 0.055374 / learned 0.053273 / learned+physics 0.053755) now succeed. New 300-sample crew runs (CVaR mean damage vs greedy): uttarakhand 102.436 vs 90.501 (reach 20.64% vs 33.12%), central 104.128 vs 99.376 (11.15% vs 15.74%), mizoram 96.318 vs 88.256 (15.59% vs 22.50%); the retained 20 Dec nilgiris file is 103.891 vs 93.960 (34.20% vs 47.13%), while a fresh nilgiris run gave 103.619 vs 93.618 (40.80% vs 48.28%) — the negative conclusion (CVaR loses to greedy) is unchanged; solver/model variability is noted in `LIMITATIONS.md`.
- **Issue #19/#20 deliverables**: `app/data/manifest.py` + `results/dataset_manifest.json` (schema, coverage/gaps, provenance/licensing, usable-patch decisions) and `MISSION01_DATA_FOUNDATION.md`; `app/risk/biome_eval.py` + `results/biome_fold_manifest.json` (fixed LOBO fold manifest) and `tests/test_biome_eval.py` (held-out isolation/leakage tests); limitations section in `MISSION01_TRANSFER.md`. Issues #19, #20 and #21 are closed as completed.
- **`make_dataset_report.py`**: fixed repo-root path resolution and updated it to read the current six-patch `risk_nilgiris.json` / `risk_transfer.json` schemas (and matplotlib pinned in `requirements.txt`); verified in a temp run (exit 0, `dataset_summary.json` byte-identical to committed). Figures were not overwritten in the repo.
- **Tests**: focused Mission 01 subset 41 passed, 3 warnings; full suite 308 passed, 3 skipped, 9 warnings.

## Read-only verification, 23 Dec 2026

Verification at HEAD `8991418` was read-only: the committed JSON result files were read back and match the values reported below. No Mission 01 pipeline command was re-run, and the historical tables in this file are unchanged.

- Six-patch committed files: `results/risk_nilgiris.json` (same-day 4,837,824 rows, 1,391 fire cell-days, 454 days; final step top-5% 0.4629762760603882 = 46.3%, PR-AUC 0.015790331499628545 = 0.01579, ROC-AUC 0.8923444339200569 = 0.8923; lag-1 4,805,856 rows, 1,391 fires, 451 days, 46.2% / 0.01745 / 0.8884) and `results/risk_transfer.json` (six-patch LOBO fractions in the table below).
- Trust files: `results/trust_report.json` is `partial`, generated `2026-12-22T17:32:59Z`, measured on nilgiris, kutai, simlipal, blue_mountains and kumaon with wood_buffalo `insufficient_data`; `results/trust_nilgiris.json` is `measured`, generated `2026-12-22T17:34:16Z`. Both self-identify as six-patch (`app/data/dataset.py` → `app/risk/evaluate.py`/`tables.py`), not four-region.
- Retained four-region-era files still match the historical tables: `results/spread_nilgiris.json` (simulator 0.15472606150210627 = 0.155, persistence 0.16676742952052548 = 0.167, 200 m buffer 0.17176858839137715 = 0.172, simulator beats buffer on 0.15 of events); `results/spread_correction_nilgiris.json` (buffer 0.172, learned 0.11299075507053755 = 0.113, learned + physics 0.10600677381910825 = 0.106); `results/crew_nilgiris_300.json` (optimised mean damage 103.89094444444444 = 103.9 vs greedy 93.96033333333334 = 94.0; real fires within reach 0.34195402298850575 = 34% optimised vs 0.47126436781609193 = 47% greedy; 60 days, 5 crews, 300 scenarios per day, 348 real fire cells).
- Focused Mission 01 tests printed `35 passed, 3 warnings in 1.36s`; the full pinned-`.venv` suite printed `232 passed, 8 warnings in 769.64s (12:49)` on the verifying machine (timings vary between machines; counts are stable).
- Evidence separation is unchanged: CAL01 is one fire also used for tuning; synthetic scores are synthetic-only; saved-model replay scores differ from experiment-script scores; Mission 01 four-region, six-patch and PS1 results stay separate. Blind truth is unavailable; scoring metric and ignition-cell rule remain `TODO: confirm`.

## PS1 forecast checks (#14), 23 Dec 2026

CAL01 is one fire that was also used for tuning. Synthetic fires come from our own simulator and are not real-fire evidence. [Full tables and commands](../../docs/ps1_blackout/README.md).

- **Damaged sensors:** left-out PR-AUC for burning now fell from .454 to .402 under heavy damage. Physics fell from .383 to .343.
- **New fires on CAL01:** over all burnable cells the trained model did not beat physics at 30 minutes (.257 vs .279) and was slightly behind at 60 minutes (.411 vs .417).
- **Left out:** source trust (+.002 mean PR-AUC on CAL01), local wind (+.009 on CAL01, lower on synthetic fires) and calibration (synthetic Brier for affected now did not fall).
- **Wildfire-FM:** every blend weight lowered the older CAL01 blend. Not used.
- The shipped weights did not change.

## PS1 M7 follow-up (#25) — synthetic only

Across eight new test fires (seven with burning and spread positives), raw M7 averaged 0.115689 / 0.215620 spread PR-AUC at 30 / 60 minutes. Width-44 U-Net averaged 0.110378 / 0.200527 and the refitted blend 0.101678 / 0.194165. M7's mean spread advantage over both remained positive after removing any one eligible fire. The blend won current-burning PR-AUC (0.371450 vs 0.356437). Calibration fitted on four separate fires lowered all four M7 Brier scores under standard conditions. It increased 60-minute Brier under both damage levels. [Run record and full tables](../../docs/ps1_blackout/neural_spread/RESULTS.md) separate the one tuned CAL01 diagnostic. No change to the live model.

**Three-run and bounded follow-ups (synthetic only).** On the later three-run protocol, raw M7 averaged 0.094894 / 0.178208 spread PR-AUC vs the refit blend 0.104449 / 0.200047. Four bounded follow-ups also missed the predeclared +0.020 gate: validation-selected checkpoints (0.112153 / 0.199201), prevalence-weighted BCE + soft-Dice loss (0.107825 / 0.193875, worse calibration), full 64×64 training windows (0.111399 / 0.198887), and OneCycleLR + EMA(0.99) over 1,000 steps — the best M7 result at **0.114469 / 0.207577** (gains +0.010020 / +0.007529; 20/25 and 15/25 wins; 60-min run 1 lacked majority; ECE .003199 / .002952). All are synthetic simulator evidence only, never real-fire or PS1/CAL01 evidence; M7 stays `skip` and experimental, outside replay.

## Risk model (Nilgiris, test years 2023-2025)
> **22 Dec 2026 note:** the current `results/risk_nilgiris.json` was regenerated by the newer six-patch pipeline (`app/data/dataset.py` + `app/risk/evaluate.py`, commit `7381a17`). The table in this section is the earlier four-region pipeline run and is retained as history; the current numbers are in "22 Dec 2026 update" below.

4,837,824 wildland cell-days, 1,409 with a fire (0.03%). Trained 2012-2020, calibrated 2021-2022. Full output: `results/risk_nilgiris.json` (older run; current file replaced by the six-patch pipeline).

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
> **22 Dec 2026 note:** the current `results/risk_transfer.json` was rewritten by the six-patch leave-one-biome-out `app/risk/transfer.py` (commit `7381a17`). The four-region table below is the earlier run; current six-patch numbers are in "22 Dec 2026 update".

Each cell shows "fire cells caught in top 5% / PR-AUC". "Other regions only" never trained on the region it is scored on. Full output: `results/risk_transfer.json` (older run).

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

## 22 Dec 2026 update: six-patch risk evaluation and PS1 saved model

### Mission 01: six-patch patch-aware risk evaluation (current `results/risk_nilgiris.json`)

Commit `7381a17` added `app/data/dataset.py`, `app/risk/evaluate.py`, `app/risk/tables.py`, rewrote `app/risk/transfer.py` for six-patch leave-one-biome-out (LOBO), and regenerated `results/risk_nilgiris.json` and `results/risk_transfer.json`.

Nilgiris (`python -m app.risk.evaluate nilgiris`), 2023-2025 test years:
- **Same-day weather:** 4,837,824 wildland cell-days, **1,391** fire cell-days, 454 test days. Final ladder step (+last 3 days): top-5% capture **46.3%**, PR-AUC **0.01579**, ROC-AUC **0.8923**. Baselines: fire history only 28.5% / 0.00146; FWI only 5.8% / 0.00093; persistence (3x3 in last 3 days) 29.7% / 0.01748. Calibration: ECE 0.000158, Brier 0.0002856, Brier skill 0.0063.
- **Ladder (same-day), top-5% / PR-AUC:** weather+FWI 8.8% / 0.00086; +terrain 21.4% / 0.00181; +land cover+roads 25.8% / 0.00247; +past seasons 26.0% / 0.00390; +last 3 days 46.3% / 0.01579.
- **Lag-1 weather (yesterday's weather, deployable):** 4,805,856 rows, 1,391 fires, 451 days. Final step: top-5% **46.2%**, PR-AUC **0.01745**, ROC-AUC **0.8884**; Brier 0.000288, Brier skill 0.0037.

Six-patch LOBO transfer (`python -m app.risk.transfer`, lag-1 weather, no `recent_near`, no `place_km`, no `doy`):

| Held-out patch | Fire cell-days | Own patch only | Other five, 0% own days | Other five + own history | Own fire history only |
|---|---|---|---|---|---|
| nilgiris | 1,391 | 23.5% | 3.9% | 5.9% | 28.4% |
| kutai | 1,383 | 33.7% | 4.7% | 13.6% | 35.8% |
| simlipal | 2,618 | 9.1% | 8.9% | 11.1% | 12.2% |
| blue_mountains | 215 | 10.2% | 9.8% | 14.4% | 0.0% |
| wood_buffalo | 12,564 | 3.5% | 5.1% | 2.7% | 2.9% |
| kumaon | 7,311 | 9.8% | 5.8% | 6.7% | 8.7% |

- The JSON also contains 10%, 25% and 100% own-day few-shot rows, with and without own `hist_rate`, plus 95% day-bootstrap CIs.
- Reading: unlike the earlier four-region table, this is **not** a uniform transfer win. Zero-shot transfer (+own history) does not beat own history on Nilgiris, Kutai or Kumaon; Simlipal and Blue Mountains favour transfer; Wood Buffalo is weak and episodic. Blue Mountains has only 215 fire cell-days, so low power.
- Current JSON files overwrote the earlier four-region values; the four-region table above cannot be reproduced from the current `transfer.py`.

### PS1 "The Blackout": current supported replay path

The supported command is `python app/ps1/replay.py --data data/ps1 --out out` (saved weights `app/ps1/weights/tabular.joblib` and `cnn.pt`). `app/ps1/forecast.py` runs the model; `app/ps1/tactical.py` plans crews with cooldown and position carry-over; `app/api/main.py` serves the results read-only; `app/ui/build_map.py` writes an offline HTML map.

**Saved model (CAL01 LOCO, `python app/ps1/train.py --data data/ps1 --check`):**
- `burning_now` **0.454**, `affected_now` **0.957**.
- New-fire PR-AUC depends on the counting mask: `.525 / .665` on cells truly not affected yet with `given_unaffected=True`; `.365 / .521` default on truly unaffected cells; `.257 / .411` default on all burnable cells; `.132 / .236` on all burnable cells without the `(1 - affected_now)` factor.
- Experiment record (hand-run scripts, not saved model): blend v2 `.450/.522/.666`; blend v2 + 30% CNN `.446/.547/.698`; blend v2 + 30% augmented CNN `.448/.554/.696`; naive `.177/.166/.259`. These count new fire only on cells truly unaffected. Seed noise about ±.01; 3-seed mean about `.546/.691`.
- The organizers have not stated which mask/metric they use (`TODO: confirm`); never quote `.525/.665` without "counted only on cells truly not affected yet".

**Crew policies (CAL01, 1,693 newly affected cells; same budget and seeds 0-9):**

Current output: `docs/ps1_blackout/outputs/crew_policies.json`, produced by
`python app/ps1/tactical.py --data data/ps1 --out docs/ps1_blackout/outputs/crew_policies.json`.
All policies share the same 6 units, travel/arrival window, capacity, cooldown and no-double-treatment rules; "reached" = distinct treated cells truly newly affected within 60 minutes at the same checkpoint. This is our own assumed crew semantics (organizers allow own logic); plans are advice only. CAL01 is the only fire with truth and was also used for tuning, so **all crew numbers are optimistic, not held-out**. Outputs also report distinct cells treated, units used, cell-treatment visits and straight-line travel distance (no road data exist in the organizer inputs). CAL01 has only five checkpoint truth snapshots, so policy-specific burned cells/area and containment time are **not defined** and marked unavailable in the JSON; observed truth context is 2,920 affected cells (2,920 ha) at cutoff 66, not a policy counterfactual.

| Policy | Physics-only trips / units / treated / travel km / cells reached (10-seed mean, range) | Saved-model trips / units / treated / travel km / cells reached (10-seed mean, range) |
|---|---|---|
| No action | 0 / 0 / 0 / 0.0 / 0 | 0 / 0 / 0 / 0.0 / 0 |
| Random | 28 / 6 / 252.8 / 54.0 / 44.4 (30-61) | 30 / 6 / 275.6 / 56.3 / 34.7 (18-57) |
| Nearest first | 28 / 6 / 111 / 16.4 / 27 | 30 / 6 / 75 / 2.6 / 10 |
| Greedy on first forecast only | 20 / 4 / 62 / 16.5 / 21 | 30 / 6 / 109 / 29.2 / 25 |
| Adaptive, replans each checkpoint | 28 / 6 / 268 / 57.8 / 125 (~7%) | 30 / 6 / 286 / 59.7 / 219 (~13%) |
| CVaR, 200 sampled futures (alpha 0.9, risk weight 0.5) | 28 / 6 / 268.2 / 57.0 / 120.8 (108-129) | 30 / 6 / 285.8 / 59.0 / 210.6 (199-221) |

- **Saved-model forecasts on CAL01 are in-sample/optimistic** because the saved weights were trained and tuned on CAL01; they check the planner path, not held-out crew performance.
- **Uncertainty-aware CVaR is a negative result vs Adaptive** on both forecast sources (121 vs 125 physics; 211 vs 219 saved model), though it beats Random, Nearest and Greedy. This matches the Mission 01 finding that CVaR did not beat greedy. The CVaR policy samples 200 independent Bernoulli fire futures from forecast probabilities and maximises 0.5 × mean saved cells + 0.5 × lower-tail CVaR (worst 10%). It is slower than greedy.
- **Why reach is low (CAL01 physics):** Adaptive treats 268 distinct cells out of 1,693 truth cells, so even an oracle with the same budget caps reach at 15.8%; 125 of 268 treated cells were truly affected (~47% hit precision). It makes 28 of at most 30 trips (6 units x 5 checkpoints). Low reach is mostly the small treatment budget vs the fire footprint plus imperfect ranking. On synthetic fires reach is even lower (<5%), where the forecasts generalise worse.
- **Two reasoned improvements (kept separate under `policy_improvements`):** `Adaptive+Stage` repositions a unit within the same 36-min window toward the highest-probability cell when no target is reachable (no treatment/cooldown); on CAL01 physics it uses the two missing trips and raises reach 125 -> 132 (+7) with travel 57.8 -> 63.9 km, and ties Adaptive at 219 (59.7 km) on the saved model. `Adaptive+Urgency` discounts target mass by arrival wait and is a **negative result** (physics 97 vs 125, saved model 165 vs 219; travel 33.2/27.9 km).
- **Held-out synthetic-fire crew check (synthetic only):** SYN006-009, 1,273 truth cells, same budget and seeds 0-9 (`docs/ps1_blackout/outputs/crew_policies_synthetic.json`, command `python app/ps1/tactical.py --data data/ps1 --synthetic 4 --out docs/ps1_blackout/outputs/crew_policies_synthetic.json`). Physics-only mean cells reached: No action 0, Random 22.6 (8-44), Nearest 40, Greedy 52, Adaptive 30, CVaR 27.9 (23-33). Saved-model mean: No action 0, Random 34.3 (20-45), Nearest 32, Greedy 56, Adaptive 16, CVaR 16.1 (8-21). SYN006 had no new affected cells. Greedy leads on this synthetic check; Adaptive and CVaR are much lower and reach stays below 5%. Synthetic only, not real-fire evidence; saved weights were trained on CAL01. Resource metrics: Adaptive uses 24 unit-fire deployments (6 per fire x 4), treats 883/958 distinct cells and travels 183.5/194.2 km physics/saved; Greedy uses 13/14 deployments, treats 179/237 cells, travels 47.0/52.1 km. `Adaptive+Stage` reaches 34/19 (120 trips, full maximum; 232.9/233.6 km); `Adaptive+Urgency` reaches 23/25 (negative physics, saved still below Greedy).
- **Controlled-fire synthetic comparison (G11, synthetic only, Option A best case):** same plans/fire futures/seed; baseline No Action burns 2,468 of 4,096 cells (2,468 ha; SYN006 1, SYN007 1,331, SYN008 675, SYN009 461) over the 720-min horizon. Burned cells (10-seed mean; range; saved vs No Action), physics / saved model: No action 2,468 / 2,468; Random 2,086.7 (1850-2234; 381.3 saved) / 2,093.1 (1936-2212; 374.9 saved); Nearest 2,258 (210) / 2,399 (69); Greedy 1,994 (474) / 1,996 (472); Adaptive 1,950 (518) / 1,989 (479); CVaR 1,937.9 (1845-2023; 530.1) / 1,940.7 (1838-2028; 527.3); Adaptive+Stage 1,824 (644) / 1,834 (634); Adaptive+Urgency 2,017 (451) / 1,918 (550). Deterministic policies have zero seed spread by construction; Random/CVaR vary with policy RNG. Containment: 3 of 4 fires are still burning at 720 min under every policy; SYN006 is contained at 10 min for all, so aggregate `containment_time_min` is **null** for every policy (1/4 fires contained) — containment cannot distinguish policies in this horizon. CVaR has the lowest burned count among standard policies despite lower reach; Adaptive+Stage best on both burned and reach. Plans are not re-planned on mitigated fire and treatment is all-or-nothing, so this is an optimistic synthetic one-pass check, not real-fire evidence.
- The older v1 greedy result (`157 of 1,693` vs `42` random) used a different pipeline; the current table supersedes it.

**Other 22 Dec results and audit findings (from `SUMMARYOFWORK.TXT`, `WHAT_ALL_YOU_NEED_TO_IMPROVE.md`, and code inspection):**
- M5 image input: M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored (fixed 22 Dec; detector → cleaning test added).
- M5 trained on real thermal pictures (23 Dec, FLAME 3 subset, one Oregon burn, not PS1 evidence): SegFormer-B0 F1 .769 and U-Net F1 .766, against .131 for a brightness rule. False fire appeared in 18 and 25 of 27 no-fire pictures; our limit was 5%. Second attempt with a whole-picture fire check, on the same test pictures: SegFormer-B0 F1 .782, false fire in 3 of 27 (11.1%), 1 of 82 fire pictures missed. Still over the limit, so M5 is not connected. Source: `docs/vision/m5_eval.json`, `docs/vision/m5_gate_eval.json`.
- Router/replay are separate paths: `replay.py` does not use `app/ps1/mm/`; `mm/plugins.py::m2_blend_cnn` looks up stored rows in `app/ps1/blind_predictions_v3.csv`.
- Unseen synthetic-fire scores (6 train, 4 test fires, one test fire had almost no fire): mean PR-AUC burning .339 / affected .695 / new in 30 min .093 / new in 60 min .189, against .068 / .641 / .018 / .036 for the physics fallback. Synthetic only, never to be mixed with CAL01 numbers.
- `source_trust.py` and `wind.py` are not used by the saved forecast model. Both were measured on 23 Dec and left out.
- Tests: pinned `.venv` on 23 Dec 2026, `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)**; plain collection gave **232 tests collected in 4.08s** (`pytest.ini`). `tests/test_crew.py` and `tests/test_api/test_api.py` both run locally. Earlier 101/129 counts are historical.
- Organizer answers (22 Dec): deadline 24 Dec; no fixed input/output format; use provided datasets; own crew logic allowed; core simulation offline. Still `TODO: confirm`: scoring metric and whether the known ignition cell may be used for blind scenarios (`docs/ps1_blackout/ORGANIZER_QUESTIONS.md`).

## Architecture audit observations (22 Dec 2026)

### Contradictions and stale material found

- **Trust layer vs PS1 calibration confusion**: `docs/SOLUTION_APPROACH_CONCRETE_FINAL.md`, `docs/PIPELINE_DIAGRAM.md`, `docs/PROBLEM_STATEMENT_CONCRETE_FINAL.md` and `docs/SUBMISSION_DOSSIER.md` describe a Stage 2 trust layer (temperature scaling, split conformal, untrusted flag) as "planned, not built" for the Mission 01 four-region prototype. Separately, `app/ps1/pipeline.py` implements cross-fitted *isotonic* calibration for PS1 forecasts. These are different systems for different tasks. As of the later 22 Dec #21 update, Mission 01 Stage 2 code exists in `app/risk/trust.py` and real per-patch trust metrics exist for five of six patches (Wood Buffalo insufficient), while PS1 calibration is unchanged.
- **Four-region vs six-patch scope**: `app/config.py` defines four Indian regions; `app/data/patches.py` defines six cross-biome patches. The four-region transfer table (FINDINGS lines 28-38) is measured. The six-patch FIRMS inventory and month-level profile are a separate screening dataset. Do not describe the four-region results as six-biome leave-one-biome-out, or vice versa.
- **Calibration/conformal status vs code**: `docs/PIPELINE_DIAGRAM.md` shows "Temperature scaling" and "Split conformal sets" as pipeline stages; `docs/DATASET_INFO.md` and `docs/SOLUTION_APPROACH_CONCRETE_FINAL.md` mark them "planned, not built". The older four-region `app/risk/model.py` still fits isotonic calibration per ladder model; the newer #21 trust layer in `app/risk/trust.py` implements prior-shift + Platt/logit calibration, split-conformal sets/intervals and OOD/low-support flags, and has been measured on five per-patch six-patch tables (Wood Buffalo insufficient).
- **Season/month discrepancies**: `app/data/fetch.py` fetches Open-Meteo Dec–May (with Dec from previous year); `app/data/features.py` uses `SEASON_MONTHS = (1,2,3,4,5)` (Jan–May); earlier Nilgiris profile notes (FINDINGS line 82) say weather was fetched Nov–Apr. These have not been reconciled.
- **FIRMS labels missing**: `docs/PIPELINE_DIAGRAM.md` and `docs/DATASET_INFO.md` list "Fire detections with coordinates" as "Missing, blocked on a key", yet the four-region risk pipeline runs and produces scores. The labels used are FIRMS country CSVs (type 0 vegetation fires), which were downloaded without a key via the archive endpoint; the "missing" note refers to coordinate-level daily labels for all patches, not the four-region pipeline.
- **MCD64A1 cross-check status**: `docs/SOLUTION_APPROACH_CONCRETE_FINAL.md` marks the MCD64A1 cross-check "Not run", while `docs/DATASET_INFO.md` and `human-facing/research/FINDINGS.md` report the fetch complete and a preliminary 15.8% month/pixel overlap measured.
- **PS1 blind performance claims**: `docs/ps1_blackout/README.md` and `reports/PS1_FULL_REPORT.md` state blind predicted new-affected totals run 5–35% high vs CAL01 truth, and the CNN is not in `blind_predictions_v2.csv`. Older `app/ps1/results.md` and `app/ps1/PS1_FULL_REPORT.md` report different numbers (v1 only) and claim crew/GUI not built. The docs/ps1_blackout versions are newer and canonical.
- **Figure duplicates**: 8 files in `docs/figures/` are byte-identical to `human-facing/research/results/figures/`; `landcover_bars.png` in `docs/figures/` is also identical to the older research copy. `docs/figures/05_nilgiris_map_burned_area.png` and `docs/figures/fire_calendar.png` are newer/different and canonical in `docs/`.
- **Archive paths**: `human-facing/archive/received_20261222/README.md` references an `app_ps1/` folder that does not exist in the current tree; the received zip contents are only under `hackathon/`, `munder_auditor_hackathon/`, `research/`, plus the PS1 dataset zip.
- **Legacy issue references (resolved in current planning docs)**: older research snapshots refer to Saireddy21072007/ooty_hacks issues and an external `fireline-ml-handoff`; those are not TeamAtharva issue numbers or verified local code. Current TeamAtharva ownership is tracked in root `ISSUE_STATUS.md`/`ISSUE_WORKFLOW.md` (#12–#15 core, #17–#23 extensions). Retain external pilot numbers only as explicitly unverified historical evidence.

### Verified implementations

- `app/data`: fetch, grid, FWI, features, patches, OSM — runnable; produces `fine.npz`, `cells.parquet`, yearly `days` Parquet.
- `app/risk`: LightGBM ablation ladder, isotonic calibration, transfer experiment — runnable on processed data; produces `risk_{region}.json`, `risk_transfer.json`. Newer six-patch `trust.py` (#21) ran on processed tables built under git-ignored `data/` and wrote `trust_report.json` (`status: partial`, five patches measured, Wood Buffalo insufficient) and `trust_nilgiris.json`; LightGBM/rasterio/pyarrow are installed here, FIRMS 2012-2025 files downloaded (2011 unavailable/404).
- `app/spread`: CA simulator, evaluation against persistence/buffer, learned correction — runnable; produces `spread_{region}.json`, `spread_correction_{region}.json`.
- `app/crew`: CVaR optimiser, greedy baseline, evaluation on real/simulated fires — runnable; produces `crew_{region}_{N}.json`.
- `app/ps1`: PS1 cleaning, prior/assimilation, Stage A/B LightGBM, isotonic calibration, blind predictions, greedy crew, corruption test — runnable from `app/ps1/`; canonical outputs in `docs/ps1_blackout/outputs/` and reports in `docs/ps1_blackout/reports/`.
- `docs/ps1_blackout/m1_cellular_automaton`: GPU ensemble, LOCO tuning, improvement sweeps, sanity tests — hand-run experiments; retained results in `RESULTS.md`.
- `docs/ps1_blackout/m2_ml_blend`: boost features, blend v2 (LGBM+MLP+ET), CNN U-Net, CNN+blend rank-avg, augmentation, corruption tests — hand-run experiments; retained results in `RESULTS.md`.
- Tests: pinned `.venv` on 23 Dec 2026, `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)**; `tests/test_risk_trust.py` has **16 passed**, `tests/test_crew.py` and `tests/test_api/test_api.py` run, and `tests/test_ps1_tactical.py` has **17 passed**. Plain collection gives **232 tests collected in 4.08s**. Earlier 101/129 counts are historical.

## Mission 01 trust layer (#21): measured on five of six patches (later 22 Dec 2026)

`app/risk/trust.py` implements the Mission 01 risk trust/calibration stage. It is separate from PS1's isotonic calibration and does not edit `app/ps1/`.

**Implemented behaviour**
- Validation-only calibration: `prior_shift` (same 1:30 negative-sampling formula as `evaluate.py`) and `fit_platt` (smooth Platt/logit scaling on validation rows). Isotonic regression is not the default on the ~0.03% rare-event labels.
- `calibration_report`: equal-frequency reliability bins, ECE, Brier, constant-rate no-skill Brier (training-rate and test-rate baselines), Brier skill.
- Split-conformal binary prediction sets (`SplitConformalSets`) and absolute-residual probability intervals (`SplitConformalInterval`) at default target coverages 0.90 and 0.95, reporting realised coverage, coverage shortfall, set size/empty rate/both-class rate, mean interval width and fire-class inclusion separately.
- `FeatureSupportDetector`: robust median/IQR scaled Euclidean distance fitted on training features with a 0.99-quantile threshold; `TrustLayer` combines OOD with low-support flags (fewer than 30 fit/conformal positives or `group_support=False`) into an explicit `untrusted` flag and uncertainty outputs.
- `TrustLayer.evaluate` reports `coverage_by_trust[coverage]` for **both** calibration methods (`prior_shift` and `platt`), each with `trusted` and `untrusted` subsets giving `n`, `coverage` and `fire_class_inclusion`; empty subsets report `n=0` with `None` metrics. The pre-existing top-level `trusted`/`untrusted` keys are kept as Platt aliases so consumers do not break.
- `run_patch` / `python -m app.risk.trust`: splits validation days half/half into calibration-fit and conformal days (fixed seed), fits only on train/validation, scores test years 2023-2025 only; missing data/dependencies are recorded as explicit `insufficient_data` entries. CLI default output is `trust_report.json` for all/multi-patch runs and `trust_{patch}.json` for one patch; `--out` overrides both. Reports include `build_prerequisites` listing raw patch inputs and exact missing FIRMS files.
- Tests: `python -m pytest tests/test_risk_trust.py -q` → **16 passed** on small synthetic fixtures without raw data (including both-method trusted/untrusted coverage, empty subsets and CLI default naming).

**Real measurement: five patches measured, Wood Buffalo insufficient (separate per-patch measurements, not cross-biome validation)**
- Data/build: downloaded 56 FIRMS VIIRS-SNPP country files for 2012-2025 (India, Indonesia, Australia, Canada) into `data/raw/firms_country/` (repo git-ignored `data/`); the four 2011 URLs return HTTP 404 and remain recorded in `build_prerequisites.firms.missing_files`. Built all six patches with `python -m app.data.dataset <patch>` under `data/processed_patches/` (14 yearly Parquet files each). Raw/processed data stay git-ignored and are not committed.
- `human-facing/research/results/trust_report.json` has `status: "partial"`, `real_data_measured: true`, with measured entries for nilgiris, kutai, simlipal, blue_mountains, kumaon and explicit `insufficient_data` for wood_buffalo (`validation calibration-fit split has no fire cell-days; cannot fit Platt scaling`). `trust_nilgiris.json` is the single-patch report (`status: "measured"`).

| Patch | Test fire cell-days | ECE prior-shift / Platt | Brier skill prior-shift / Platt | Set coverage 0.90 / 0.95 (shortfall) | Mean set size 0.90 / 0.95 | Interval width prior-shift 0.90 / 0.95 | Fire-class inclusion 0.90 / 0.95 | OOD / low-support / untrusted |
|---|---:|---:|---:|---|---:|---|---:|---|
| nilgiris | 1,391 | 0.000033 / 0.000115 | 0.0080 / 0.0076 | 0.8844 (0.0156) / 0.9454 (0.0046) | 0.884 / 0.946 | 0.000685 / 0.001136 | 0.0 / 0.0 | 1.03% / 0% / 1.03% |
| kutai | 1,383 | 0.000185 / 0.000167 | 0.0086 / -0.0123 | 0.8718 (0.0282) / 0.9362 (0.0138) | 0.872 / 0.936 | 0.001069 / 0.001807 | 0.0 / 0.0 | 0.63% / 0% / 0.63% |
| simlipal | 2,618 | 0.000216 / 0.000131 | 0.0126 / 0.0133 | 0.9575 (0.0, meets) / 0.9790 (0.0, meets) | 0.958 / 0.980 | 0.005243 / 0.008881 | 0.0 / 0.0 | 0.95% / 0% / 0.95% |
| blue_mountains | 215 | 0.000044 / 0.000145 | 0.0176 / -0.7222 | 0.7954 (0.1046) / 0.8958 (0.0542) | 0.795 / 0.896 | 0.000103 / 0.000185 | 0.0 / 0.0 | 0.14% / 100% / 100% |
| kumaon | 7,311 | 0.000186 / 0.001479 | 0.0134 / 0.0024 | 0.8995 (0.0005) / 0.9532 (0.0, meets) | 0.900 / 0.954 | 0.004349 / 0.007642 | 0.0 / 0.0 | 0.34% / 0% / 0.34% |
| wood_buffalo | — | — | — | — | — | — | — | **insufficient_data** (no validation fit positives) |

- Platt absolute-residual interval widths were narrower than prior-shift: nilgiris 0.000209/0.000466, kutai 0.000151/0.000350, simlipal 0.005916/0.010068, blue_mountains 0.0000135/0.0000429, kumaon 0.008747/0.015733 (0.90/0.95). `coverage_by_trust` coverage values were identical between `prior_shift` and `platt` on these patches (monotone score transform), with trusted/untrusted `n`, coverage and fire-class inclusion reported for both methods in the JSON.
- Honest shortfalls: target 0.90/0.95 was missed on nilgiris (0.884/0.945), kutai (0.872/0.936) and blue_mountains (0.795/0.896), and 0.90 was missed on kumaon (0.8995); simlipal met both (0.958/0.979). Fire-class inclusion was 0.0 at all targets because the rare-event base rate is below alpha. Blue Mountains had 23 fit positives (<30) so every row is low-support/untrusted and its trusted subset is empty (`n=0`, coverage `None`). Platt Brier skill was negative on kutai (-0.0123) and strongly negative on blue_mountains (-0.7222).
- These are separate one-patch measurements (model trained/evaluated on each patch's own tables), **not cross-biome validation**, and must not be mixed with PS1 CAL01 scores or the old four-region Mission 01 numbers. Pre-existing six-patch `risk_nilgiris.json` / `risk_transfer.json` numbers are unchanged.

**Labelled synthetic selftest (not real evidence)**
- The report includes `synthetic_fixture_selftest` with `evidence: "synthetic_fixture_not_real_data"` and an explicit warning. It uses a deterministic generated fixture (4,000 train / 4,000 validation-fit / 4,000 validation-conformal / 6,000 test rows; nominal train rate 0.02):
  - Platt ECE 0.00510, Brier skill 0.0525 vs prior-shift ECE 0.00596, Brier skill 0.0493.
  - Split-conformal binary sets (Platt): target 0.90 realised coverage 0.8957 (shortfall 0.0043, `meets_target: false`); target 0.95 realised coverage 0.9525 (`meets_target: true`). Fire-class inclusion was 0.0 at both targets because the synthetic base rate is below alpha — an honest demonstration that marginal conformal coverage can be satisfied by the majority class.
  - The far feature-support probe was flagged OOD (`distance 5.97 > threshold 1.45`) and `untrusted`.
- These synthetic numbers only verify the API mechanics and honesty reporting; they are not wildfire results and must not be quoted as such.
