# Solution Approach (Concrete, Final): Mission 01 "The Fireline"

> **22 Dec 2026 update:** Newer six-patch results now exist in `human-facing/research/results/risk_nilgiris.json` and `risk_transfer.json` (`app/data/dataset.py` → `app/risk/evaluate.py` / `transfer.py`): Nilgiris 1,391 fire cell-days, top-5% 46.3%, PR-AUC 0.01579 same-day / 0.01745 lag-1; six-patch leave-one-biome-out transfer is mixed. Statements below about six-patch transfer not being run are the earlier 20 Dec snapshot; see `human-facing/research/FINDINGS.md` "22 Dec 2026 update". Stage 2 trust code now exists in `app/risk/trust.py` (#21: validation-only prior-shift + Platt/logit calibration, split-conformal sets/intervals, OOD/low-support flags, trusted/untrusted breakdown for both calibrators; 16 synthetic-fixture tests pass). Real per-patch measurement ran on 5 of 6 patches: `human-facing/research/results/trust_report.json` is `status: partial`, `real_data_measured: true` (nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data` due to no validation calibration-fit positives); coverage missed targets on most patches and fire-class inclusion was 0.0 at the tested targets. These are separate per-patch measurements, not cross-biome validation.

Team 0TY141. Working title: **Fireline Copilot**. This document implements the attached [`problemStatement.pdf`](../../research/attachments/problemStatement.pdf). Every stage is marked **built**, **partly built**, or **planned**. Numbers come from `research/results/` and `research/FINDINGS.md`. Items marked `TODO: confirm` are not verified.

## 1. The claim

A gradient-boosted risk model built on open data ranks patrol cells far better than a weather-only index or a district's own fire history, and it keeps most of that advantage in districts it has never seen. Around that model we build the layers an officer needs to act: a trust layer, a clearly labelled spread scenario, a crew-staging planner tested on real fires, and an agent that explains the plan. We report every layer's failures next to its successes.

## 2. System flow

```
Open data (FIRMS, weather, terrain, land cover, roads)
        |
        v
Unified 1 km grid per region, static + daily features
        |
        v
Stage 1  Risk ranker (LightGBM + SHAP)          -> risk map, top patrol cells, drivers
        |
        v
Stage 2  Trust layer (calibration + conformal)  -> probabilities with stated coverage
        |
        v
Stage 3  Spread scenario (CA + optional U-Net)  -> labelled scenario, never a forecast
        |
        v
Stage 4  Crew planner (greedy / CVaR)           -> staging cells, response-time coverage
        |
        v
Stage 5  Agent + interface (FastAPI, Streamlit) -> explanation; officer decides
```

One FastAPI endpoint serves each stage. See `hackathon/ARCHITECTURE.md`.

## 3. Status at a glance

| Stage | What it does | Status | Evidence |
|---|---|---|---|
| Data and grid | Fetch, align, and store features for six patches | Built | `app/data/`; six patches in `data/raw/patches` (git-ignored) |
| 1. Risk ranker | Daily ranking of wildland cells | Built | Top-5% capture 46% against 6% (FWI) and 28% (history) |
| 2. Trust layer | Prior-shift/Platt calibration, split-conformal coverage, OOD/low-support flags | **Implemented & measured on 5 of 6 patches** | `results/trust_report.json` `status: partial`: nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data` (no validation fit positives). Coverage missed 0.90/0.95 targets on nilgiris/kutai/blue_mountains and 0.90 on kumaon (simlipal met both); fire-class inclusion 0.0 everywhere at these targets; per-patch, not cross-biome validation |
| 3. Spread scenario | Cellular automaton, learned correction | Built, negative result | IoU 0.155 against buffer 0.172 |
| 4. Crew planner | Reach-based staging, CVaR variant | Built, negative result for CVaR | Greedy reaches 47% of real fires, CVaR 34–41% |
| 5. Agent and interface | Natural-language explanation, map, demo | **Planned** | Not built |

The test suite (11 tests) passes.

## 4. Data

| Data | Source | Use | Licence or access |
|---|---|---|---|
| Fire detections | NASA FIRMS, VIIRS SNPP, India 2012–2025 and the other patches | Labels | Free download; terms `TODO: confirm` |
| Weather | Open-Meteo archive, default model | Daily temperature, humidity, wind, rain, soil moisture | Free, open API. The ERA5-Land option returned null wind, rain, and evapotranspiration, so we use the default model |
| Fire Weather Index | Computed by us in `app/data/fwi.py` | Baseline and feature | Our code |
| Terrain | Copernicus GLO-30 elevation | Elevation, slope, aspect | Free; terms `TODO: confirm` |
| Land cover | ESA WorldCover 2021 v200 | Fuel type proxy (one year only) | CC BY 4.0 |
| Roads and places | OpenStreetMap | Travel time, distance to villages | ODbL |
| Burned area | MODIS MCD64A1 via Microsoft Planetary Computer; Global Fire Atlas via Zenodo (record 17669692) | Cross-check of FIRMS labels | Anonymous access works; Atlas download incomplete |
| Spread benchmark | Next Day Wildfire Spread (NDWS) | Pretraining for spread correction | CC BY 4.0 |

**Six patches**, each about 100 km square. The Nilgiris bounding box is 11.10–12.00 N, 76.00–77.20 E, UTM EPSG:32643. The other five (Kumaon, Simlipal, Kutai, Blue Mountains, Wood Buffalo) and their detection counts are listed in the problem statement.

**Unified grid.** Each patch is projected to its UTM zone and resampled to 1 km cells (100 m kept for spread). Static layers (elevation, slope, land cover, road distance, village distance) are stored once. Daily layers (weather, FWI, recent detections) are stored per day. Large tables use Parquet: weather shrank from 9.8 MB to 1.4 MB and OpenStreetMap from 29.3 MB to 11.9 MB, and loading is faster.

## 5. Stage 1: Risk ranker (built)

**Model.** LightGBM classifier, one row per wildland cell-day, label is a FIRMS detection that day. **Explainability.** TreeSHAP gives, for each top cell, the features pushing its score up or down. **Features,** added in groups so that each group's contribution can be measured: weather and FWI, terrain, land cover, roads and villages, past-season fire counts, and detections in the last three days.

**Result on Nilgiris, test 2023–2025** (4,837,824 wildland cell-days, 1,409 fires):

| Features | Top-5% capture | ROC-AUC |
|---|---|---|
| FWI only | 6% | 0.690 |
| Fire history | 28% | 0.774 |
| Weather + FWI | 15% | 0.794 |
| + terrain | 16% | 0.797 |
| + land cover | 27% | 0.837 |
| + roads and villages | 29% | 0.852 |
| + past seasons | 32% | 0.867 |
| + last 3 days of fires | 46% | 0.892 |

The full model's PR-AUC is 0.0163, 54 times its base rate of 0.0003. The biggest single step is the recent-fires feature (32% to 46%); land cover is the biggest static step (16% to 27%).

**Transfer.** We trained on other regions only and tested on the held-out region. Top-5% capture against fire history alone: Nilgiris 36% against 28%; Uttarakhand 20% against 10%; Central India 25% against 14%; Mizoram 20% against 18%. In every case the model that never saw the region beat its fire history. The full table is in the problem statement.

**Limits we state openly.** Labels are detections, not ignitions. The recent-fires feature means the model partly learns "where fire was just seen". The transfer test covers four Indian regions. The other five patches have not been through it yet (`TODO: confirm`).

## 6. Stage 2: Trust layer (implemented; measured per-patch on 5 of 6 patches)

The risk ranker orders cells well, but its raw scores are not probabilities. The implemented code in `app/risk/trust.py` does two steps:

1. **Prior-shift / Platt calibration**: undo the 1:30 negative sampling so a score is a real daily fire probability (isotonic fitted on the 2021-22 validation years failed, because that period burned 3x less than training), and compare with smooth Platt/logit scaling fitted on validation rows only. We report a reliability curve before and after.
2. **Split-conformal sets and intervals** at target coverages 0.90 and 0.95, fitted on a validation conformal split, so the interface can say "the true rate for this cell lies in this range, with the stated coverage". We check the realised coverage on the test years and report it even if it falls short.

This stage answers research question RQ5. Real per-patch measurement was run on 5 of 6 patches after downloading FIRMS 2012-2025 country files (2011 HTTP 404) and building six-patch tables outside Git: `human-facing/research/results/trust_report.json` is `status: partial`, `real_data_measured: true` (nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data` because its validation calibration-fit split has no fire cell-days); `trust_nilgiris.json` is `measured`. On the measured patches, realised conformal coverage missed the 0.90/0.95 targets on nilgiris, kutai, blue_mountains and missed 0.90 on kumaon (simlipal met both); fire-class inclusion was 0.0 at these targets, and blue_mountains was 100% low-support/untrusted. These are separate one-patch measurements, not cross-biome validation, and we do not claim calibrated fire probabilities or coverage guarantees across patches.

## 7. Stage 3: Spread scenario (built, negative result)

**Method.** A cellular automaton with a Rothermel-style rate of spread (wind, slope, fuel) at 100 m. A learned correction (LightGBM on the CA output) was tested against it. A neural residual on the CA logit, pretrained on NDWS, is a planned extension that would use the GPU.

**Result on 40 held-out events** (IoU at 400 m): CA 0.155; persistence 0.167; 200 m buffer 0.172; LightGBM correction 0.113; correction plus simulation 0.106. The simulator did not beat a buffer, and our correction made it worse. The fitted spread rate hit its lower bound (5 m/h), so the physics is mis-specified for these events.

**Decision this drives.** The interface shows spread as a **scenario**: a shaded range with the label "illustrative, does not beat a simple buffer on our tests", never a single predicted perimeter. If the neural residual is not built and tested in time, the scenario stays as the labelled CA. We will not present it as a forecast.

## 8. Stage 4: Crew planner (built)

**Model.** For each candidate staging cell we compute travel time to every wildland cell over the OpenStreetMap road network, with road speed 25 km/h and foot speed 3 km/h, straight-line distances multiplied by 1.4, and a 45-minute response radius. These speeds are assumptions, not measurements. Two optimisers are compared: **greedy**, which places crews to cover the most risk-weighted cells, and **CVaR**, a two-stage mixed-integer programme (OR-Tools) that optimises against sampled fire scenarios and the worst 10% of outcomes.

**Result,** 5 crews, 60 fire days, 348 real fire cells:

| Strategy | Real fires reached | Mean damage | Worst-10% damage |
|---|---|---|---|
| Greedy on risk | 47% | 94.0 | 286.5 |
| CVaR, 60 scenarios | 41% | 107.2 | 287.4 |
| CVaR, 300 scenarios | 34% | 103.9 | 286.6 |
| Fixed hotspots | 39% | 113.2 | 299.4 |
| Random | 10% | 136.6 | 305.5 |
| No crews | 0% | 150.5 | 309.6 |

Greedy on the risk map is best. The CVaR gain appears only in sample (75.6 against greedy 96.3 at 60 scenarios) and disappears with more scenarios (94.5 against 95.4 at 300), so we ship greedy and report CVaR as a tested alternative that did not pay off. The optimiser has a 20-second limit and we did not log whether it finished within it (`TODO: confirm`).

## 9. Stage 5: Agent and interface (planned)

**Interface.** A Streamlit page with a pydeck map: choose the region, the date, and the number of crews. It shows the risk map, the top patrol cells, the SHAP drivers for each cell, the labelled spread scenario, and crew staging with response-time coverage.

**Adaption implementation proposal (requires confirmation).** The proposed command path is an offline-capable language-model fallback, not a replacement for the deterministic risk/spread/crew stages:

- Build a grounded JSONL seed from real tool outputs, validation numbers, and adversarial safety cases. Do not invent fire causes or coordinates.
- Use Adaptive Data only to rephrase and evaluate grounded examples, with a strict command policy, reasoning traces, deduplication, and before/after custom-rubric evaluation.
- Use SFT for a small hosted or exported model only if the live model minimum and credit estimate fit the run. DPO is not the default because it has a higher stated pair minimum.
- Use the hosted stack as optional live assistance with registered tool endpoints and officer approval; the officer confirms every proposed dispatch or re-staging action.
- Keep a fixed template and recorded outputs as the offline fallback. A custom checkpoint, if downloaded and tested, must not add credibility to spread forecasts or crew automation.
- Record model IDs, dataset IDs, stack slugs, credit estimates, benchmarks, and licence checks in `DISCLOSURE.md`.

**Agent.** A language-model agent calls the stage endpoints as tools (one FastAPI endpoint per stage) and writes the explanation. It is constrained in three ways. It may quote only numbers returned by a tool. It must show the validation figures (46% capture, spread did not beat a buffer) when asked about confidence. It never dispatches anything: the officer confirms every action. The model key lives in `.env` and is never logged or committed.

**Fallback.** If the language-model service is unreachable, the interface falls back to a fixed text template with the same numbers, and the demo works from recorded outputs. We test missing data, runtime, and this offline path before the demonstration.

## 10. What is new about this approach

1. **Transfer-first evaluation.** We judge the risk model on regions it has not seen and against the region's own history, not just on a random split.
2. **Fire-reach test for crews.** Crew plans are scored on whether they reach real past fires within a response radius, not only on simulated damage.
3. **Feature-by-feature ablation.** We show what each data source adds, so a district can decide which data is worth collecting.
4. **Published negative results.** We state plainly that the spread simulator and the CVaR optimiser did not beat simple baselines, and design the product around that (a labelled scenario; greedy placement).
5. **Human in command.** The agent explains, the officer decides.

## 11. Evaluation plan

| Question | Test | Pass condition |
|---|---|---|
| Does the risk ranker beat baselines? | Nilgiris 2023–2025, top-5% capture, PR-AUC | Beats FWI and fire history. **Met** |
| Does it transfer? | Leave-one-region-out against local history | Beats history in the held-out region. **Met** in four of four |
| Does it transfer to the other five patches? | Same test, six patches | `TODO: confirm` after the re-run |
| Are scores calibrated? | Reliability curve, conformal coverage | Real per-patch results in `results/trust_report.json` (5 of 6 patches): coverage shortfalls on 4 patches, simlipal met targets, fire-class inclusion 0.0 everywhere at 0.90/0.95; Wood Buffalo insufficient |
| Do FIRMS labels agree with burned-area maps? | MCD64A1 match with a shuffled-date null | Match rate above null. **Not run** |
| Does spread help? | IoU against persistence and buffer | Beats buffer. **Not met** |
| Do crew plans help? | Share of real fires reached | Beats fixed hotspots and random. **Met** |

## 12. Build order and time plan

Done: data and grid, risk ranker, transfer test, spread and crew experiments, the submission documents. Remaining, in order:

1. Trust layer (stage 2): prior-shift/Platt calibration and conformal coverage (code in `app/risk/trust.py`; measured per-patch on 5 of 6 patches, with coverage shortfalls and Wood Buffalo insufficient recorded in `results/trust_report.json`).
2. Agent and interface (stage 5) with the recorded-output fallback.
3. Burned-area cross-check and the six-patch transfer re-run, if time allows. These must not block the demonstration.
4. Package the repository, results, and disclosure.

## 13. Module map

Built: `app/config.py`; `app/data/` (features, fetch, fetch_patches, firms_check, fwi, grid, osm, patches); `app/risk/` (metrics, model, transfer); `app/spread/` (ca, correct, evaluate); `app/crew/` (evaluate, plan). Not yet created: `app/api/`, `app/agent/`, `app/eval/`, `ui/`. Results are written to `research/results/` as JSON and CSV.

## 14. Risks

| Risk | Handling |
|---|---|
| Agent and interface not finished | Ship the recorded-output demonstration and the documents; the research results stand alone |
| Language-model service unavailable | Fixed text template and recorded outputs |
| Over-trust in the spread scenario | Permanent label, shaded range, validation figure on screen |
| Label noise (crop burns, cloud gaps) | State in `research/LIMITATIONS.md`; cross-check with burned-area data when complete |
| Assumed crew speeds | Disclose as assumptions; show sensitivity if time allows |

## 15. Disclosure

Every tool, dataset, model, and library we used is listed in `hackathon/DISCLOSURE.md`. Findings are in `research/FINDINGS.md`, weaknesses in `research/LIMITATIONS.md`, and the dataset cards in `research/DATA_CARDS.md`. The pipeline diagram and storage notes are in [`PIPELINE_DIAGRAM.md`](../../DATA_AND_PIPELINE.md).
