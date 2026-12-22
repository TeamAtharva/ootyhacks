# Mission 01 "The Fireline": Submission Dossier

> **22 Dec 2026 update:** Newer six-patch results now exist in `human-facing/research/results/risk_nilgiris.json` and `risk_transfer.json` (from `app/data/dataset.py` → `app/risk/evaluate.py` and `app/risk/transfer.py`): Nilgiris 1,391 fire cell-days, top-5% 46.3%, PR-AUC 0.01579 same-day / 0.01745 lag-1; six-patch leave-one-biome-out transfer is mixed. The tables in sections 5.1 and 5.2 below are the earlier four-region pipeline run and are kept as history. See `human-facing/research/FINDINGS.md` "22 Dec 2026 update". PS1 "The Blackout" is a separate track: see `docs/ps1_blackout/README.md` and `SUMMARYOFWORK.TXT`.
>
> Note: paths such as `research/results/...` and `research/*.py` in older text refer to `human-facing/research/results/` and `human-facing/research/*.py` in this repository. Raw and processed source datasets remain outside Git under `FIRELINE_DATA` (`TODO: confirm` what the submission will include).

Team 0TY141. Written 20 Dec 2026. This is the reviewer-facing summary of the problem, the solution, the plan, the workflow and the data. Every number below comes from a file in this repository (`research/FINDINGS.md` and `research/results/`). Items we could not confirm are marked `TODO: confirm`. Where a stage is built, we say so. Where it is still planned, we say that too.

## 1. One-paragraph summary

Fire models are usually trained where fire records are plentiful and tested in the same place, so their reported scores say little about a forest they have never seen. The Nilgiris, where records are thin, is such a forest. We build a decision pipeline for a forest officer: where fire is likely to start, how it will spread, how far to trust each prediction, and where to place a fixed number of crews. We measure transfer honestly, with models trained on other Indian forests and scored on a held-out one. We publish the negative results too. Our crew optimiser and our learned spread correction both lost to simple baselines, and the tables show it.

## 2. Problem statement

> Given today's weather, terrain and fuel for a forest region, where is a fire most likely to start, where will it spread in the next 6 to 24 hours, and how should a fixed number of crews be placed to protect the most people and forest? How far can each prediction be trusted in a forest the model has never seen, can the system flag when it cannot be trusted, and how should crews be placed when the forecast is uncertain?

The official statement is classified until kickoff, so this is our working statement (`TODO: confirm` against the official text).

### 2.1 Why this is hard

- **Transfer.** Random train/test splits put neighbouring cells of the same fire on both sides, so scores measure memory of a place. One published study reports 0.997 under random cross-validation against 0.62 under spatial cross-validation (arXiv:2511.11680, abstract only, `TODO: confirm`).
- **Labels.** Satellite detections (NASA FIRMS) are the only fire record available for every region. They are sparse in time, miss small and cloudy fires, show no fire size or end date, and include crop burning.
- **Decisions.** A crew plan built on one forecast fails when the forecast is wrong. The plan should stay acceptable across many possible forecasts.
- **No ground truth for crews.** No real crew data exists, so travel speeds and weights are stated assumptions.

### 2.2 The three research questions

1. **Transfer.** How much accuracy is lost when a risk model moves to a forest it was not trained on?
2. **Trust.** Can the system say "do not trust this prediction", and is that statement reliable in an unseen forest?
3. **Decision.** Given the forecast and its uncertainty, how should crews be placed so the plan holds up when the forecast is wrong?

## 3. Solution

| Stage | Method | Status on 20 Dec |
|---|---|---|
| 1. Risk | LightGBM on weather, Fire Weather Index, terrain, land cover, roads, fire history | Built and scored (Nilgiris plus three other Indian regions) |
| 2. Trust | Calibration and conformal prediction, with an "untrusted" flag | Code built & fixture-tested (`app/risk/trust.py`, 16 tests); real per-patch measurement on 5 of 6 patches (`results/trust_report.json` `status: partial`: nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data`). Coverage missed targets on most patches and fire-class inclusion was 0.0 at 0.90/0.95; not cross-biome validation |
| 3. Spread | Cellular-automaton fire simulator plus a learned correction | Simulator built; learned correction built and did not help |
| 4. Dispatch | Greedy placement and a CVaR mixed-integer optimiser | Both built and scored; greedy won |
| 5. Agent and interface | Language-model agent over the stages, FastAPI, map | Planned, not built |

Code lives in `app/data`, `app/risk`, `app/spread` and `app/crew`. Design detail is in `hackathon/SOLUTION_APPROACH_CONCRETE_FINAL.md`.

## 4. Workflow

```mermaid
flowchart LR
  A[FIRMS fire detections<br/>weather, DEM, land cover, OSM] --> B[1 km grid per region<br/>cell-day table]
  B --> C[Risk model<br/>LightGBM]
  C --> D[Calibration and<br/>untrusted flag]
  C --> E[Spread simulator<br/>plus correction]
  D --> F[Crew placement<br/>greedy or CVaR]
  E --> F
  F --> G[Agent and map<br/>for the officer]
  H[MCD64A1 burned area<br/>Global Fire Atlas] -.cross-check labels,<br/>calibrate spread.-> B
  H -.-> E
```

Evaluation rules that run through every stage:

- Time split: train 2012 to 2020, calibrate 2021 to 2022, test 2023 to 2025.
- Transfer split: train on other regions only, score on the held-out region.
- Metric: ranking quality (share of fire cells caught in the top 5% each day) and PR-AUC with the base rate printed next to it, because fires are rare.
- Every model is compared with simple baselines. If a baseline wins, we say so and keep the table.

## 5. Results so far

All results are in `research/results/` and are reproducible from the repository.

### 5.1 Risk model, Nilgiris (test years 2023 to 2025)

There are 4,837,824 wildland cell-days, and 1,409 had a fire (0.03%).

| Model | ROC-AUC | Fire cells caught in top 5% each day |
|---|---|---|
| Fire Weather Index only | 0.690 | 6% |
| Fire history only | 0.774 | 28% |
| Weather + FWI | 0.794 | 15% |
| + terrain | 0.797 | 16% |
| + land cover | 0.837 | 27% |
| + roads and villages | 0.852 | 29% |
| + past seasons | 0.867 | 32% |
| + fires in the last 3 days | 0.892 | 46% |

### 5.2 Transfer to an unseen forest

Fire cells caught in the top 5% of cells each day. "Other regions only" never saw the scored region's fires in training.

| Scored on | Trained on own region | Trained on other regions only | Fire history only |
|---|---|---|---|
| Nilgiris | 46% | 36% | 28% |
| Uttarakhand | 25% | 20% | 10% |
| Central India | 24% | 25% | 14% |
| Mizoram | 21% | 20% | 18% |

A model trained only elsewhere beats local fire history in all four regions. The transferred model still uses the region's own fire-history features as inputs; only the training rows come from elsewhere.

### 5.3 Spread and crew placement (negative results)

- The cellular-automaton simulator scores IoU 0.155 against 0.172 for "today's burned area grown by 200 m" on 40 held-out events.
- A learned correction scored 0.113 and 0.106, below the same buffer.
- With 5 crews on 60 fire days, the CVaR optimiser reached 34 to 41% of real fires within 45 minutes against 47% for the greedy plan. Its early advantage over greedy on damage disappeared as the number of sampled fires grew from 60 to 300 (overfitting to its own samples). Random placement reached 10% and no crews 0%.

We report these because the honest finding is more useful than a flattering one: with one day of sparse satellite detections, simple guesses are hard to beat.

## 6. Key observations and unique insights

- The Fire Weather Index says which days are dangerous, not which places. "Which day" and "which place" are different problems.
- Land cover adds more than terrain (27% against 16% caught).
- Recent nearby fires are the strongest signal. Much of the final score is following fires already burning, not predicting new ones.
- Weather tracks monthly fire in all five profiled patches: Spearman -0.53 to -0.85 for soil moisture and -0.31 to -0.77 for minimum humidity. Each patch has only 52 to 70 months, so this is a rough screen.
- Spike years dominate some forests: 90% of Wood Buffalo detections fall in four years, 86% of Blue Mountains in two. A calendar split is fragile there.
- Weather months cover only 68% of Kutai fire cell-days, because fires occur all year and weather was fetched for June to November.
- Satellite detections are too sparse in time to validate a spread model alone. That is why we are adding burned-area and event data (section 7.2).

## 7. Datasets

| Dataset | Source | Licence | Use |
|---|---|---|---|
| FIRMS VIIRS S-NPP, India 2012 to 2025 | firms.modaps.eosdis.nasa.gov | NASA open data; `TODO: confirm` terms | Fire labels |
| Open-Meteo historical weather | archive-api.open-meteo.com | `TODO: confirm` (free for non-commercial use) | Weather inputs; we compute the Fire Weather Index |
| Copernicus DEM GLO-30 | AWS open data | Copernicus licence; `TODO: confirm` attribution | Elevation, slope, aspect |
| ESA WorldCover 2021 v200 | AWS open data | CC BY 4.0 | Fuel and land cover |
| OpenStreetMap, Geofabrik India | download.geofabrik.de | ODbL 1.0 | Roads and settlements |
| Next Day Wildfire Spread | huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread | CC BY 4.0 (dataset card) | Planned pretraining of the spread correction |
| MODIS MCD64A1 v6.1 burned area | Microsoft Planetary Computer | `TODO: confirm` | Cross-check of labels (section 7.2) |
| Global Fire Atlas v20260408 | Zenodo record 17669692 | CC BY 4.0 | Fire events, spread speed and direction |

Raw files stay outside Git under `data/`. Full source, processing and known gaps are in `research/DATA_CARDS.md`.

### 7.1 Regions

Six forest patches span different climates: Nilgiris (11.1 to 12.0 N, 76.0 to 77.2 E), Kumaon (Uttarakhand), Simlipal (Central India), Kutai, Blue Mountains and Wood Buffalo. The Nilgiris grid has 98 by 129 cells at 1 km, with 10,656 wildland cells. Its terrain spans 0 to 2,632 m. Land cover is 63% tree, 19% grass, 14% crop and 2% built-up. Local data is 67,753 mapped road ways and 1,032 named places.

### 7.2 Burned-area cross-check (preliminary historical research)

The earlier issue-number reference for this cross-check belonged to a pre-migration tracker; current TeamAtharva issue #2 is tactical simulation. The measurement below remains preliminary research evidence.

Fire detections are the weakest link in our labels. MCD64A1 and the Global Fire Atlas can be read for the Nilgiris with no login or key: MCD64A1 through the Planetary Computer, the Atlas by range reads from Zenodo. The fetch script is `research/fetch_burned_area.py`; MCD64A1 is complete for 2012 to 2016 (60 months) and the four Atlas raster layers are clipped for the same years. The Atlas ignition table did not download yet.

First measurement (`human-facing/research/make_dataset_report.py`): of 4,450 Nilgiris FIRMS detections in 2012 to 2016, 15.8% fall on or next to (one 463 m pixel) a MODIS burned pixel in the same month. The month-shuffle null gives 0.4%, but that null is weak. A stricter day-level test (burn date within 8 days) gives 16.1% against 5.9% when locations are shuffled, so agreement is 2.7 times better than chance, and most detections are small fires MODIS cannot see. This is one region, one tolerance and five shuffles, so we treat it as preliminary. The full write-up is in `human-facing/research/DATASET_INFO.md`.

## 8. Plan to finish

1. **Labels and data (now).** Finish the burned-area fetch. Build one grid format for all six patches and re-run the profile with six patches.
2. **Transfer (next).** Leave-one-biome-out folds across all six patches. Measure how many local labels (10%, 25%, 100%) recover the gap.
3. **Trust.** Prior-shift calibration (isotonic on validation years failed; see human-facing/research/FINDINGS.md) and split conformal prediction. Measure coverage on a held-out forest and report where it fails.
4. **Spread.** Use the Atlas speed and direction layers to calibrate the simulator. Test the neural correction on Next Day Wildfire Spread.
5. **Dispatch.** Re-run the optimiser over the whole risk map, not a sample, and log the solver gap.
6. **Agent and map.** Wrap the stages in FastAPI and an agent with a map. Every number it shows must trace to a table.

Cut rule: if time runs short, we ship stages 1, 3 and 4 with honest status for the rest.

## 9. Limitations we acknowledge

- Precision is very low: PR-AUC 0.016 against a base rate of 0.0003. Use the output to rank patrol areas, not to raise alarms.
- Weather is reanalysis, not forecast, so live scores would be lower. It is also coarse (0.25 degrees).
- FIRMS sees heat only at overpass time and includes crop burning, so labels are incomplete.
- Crew speeds, weights and travel model are assumptions (straight-line distance times 1.4).
- All four scored regions are in India, so we make no claim beyond India.
- Spread results are shown as scenarios, not forecasts.
- Land cover is a single snapshot (2021).

The full table with evidence, impact and next step is in `research/LIMITATIONS.md`.

## 10. Reproducibility and disclosure

- Every tool, dataset, model and library is listed in `hackathon/DISCLOSURE.md`.
- Raw data is fetched by `app/data/fetch.py`, `app/data/fetch_patches.py` and `research/fetch_burned_area.py`. No secrets are committed; keys, if any, live in `.env`.
- Tests: `pytest` (11 tests passing at last check).

## 11. How this maps to the judging criteria

| Criterion | Where we answer it |
|---|---|
| Problem-statement alignment | Sections 2 and 3 |
| Data clarity and research | Section 7, `research/DATA_CARDS.md`, `research/PRIOR_WORK.md` |
| Innovation and technical complexity | Measured cross-region transfer, a trust flag, crew placement under forecast uncertainty |
| Key observations and unique insights | Section 6 |
| Acknowledged weaknesses | Sections 5.3 and 9 |
| Secret mission | `TODO: confirm`; not yet released to us, no work claimed |
