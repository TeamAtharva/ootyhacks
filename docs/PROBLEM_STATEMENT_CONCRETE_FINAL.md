# Problem Statement (Concrete, Final): Mission 01 "The Fireline"

> **22 Dec 2026 update:** Newer six-patch results now exist in `human-facing/research/results/risk_nilgiris.json` and `risk_transfer.json` (`app/data/dataset.py` → `app/risk/evaluate.py` / `transfer.py`): Nilgiris 1,391 fire cell-days, top-5% 46.3%, PR-AUC 0.01579 same-day / 0.01745 lag-1; six-patch leave-one-biome-out transfer is mixed. Statements below about six-patch transfer not being run are the earlier 20 Dec snapshot; see `human-facing/research/FINDINGS.md` "22 Dec 2026 update".
>
> Note: paths such as `research/results/...` and `research/*.py` in older text refer to `human-facing/research/results/` and `human-facing/research/*.py` in this repository. Raw and processed source datasets remain outside Git under `FIRELINE_DATA` (`TODO: confirm` what the submission will include).

Team 0TY141. Status date: 20 December 2026. Every number below comes from a result file in `research/results/` or from `research/FINDINGS.md`. Anything we could not verify is marked `TODO: confirm`.

## 1. The problem in one paragraph

Forest-fire agencies have a fixed number of crews and a fixed number of hours. Each morning an officer must decide where to send patrols, which areas to watch, and where to stage crews so that a fire which starts anywhere in the district can be reached in time. Today that decision rests on a weather-only danger index (such as the Fire Weather Index, FWI), on local memory of where fires burned before, and on judgement. We ask three connected questions. First, can a model rank every 1 km cell of a district by the chance that a fire is detected there tomorrow, better than those two habits, including in districts that have little or no fire history of their own? Second, once a fire starts, can we show the officer how far it could spread, and be honest about how little we trust that picture? Third, given a risk map and a fire scenario, can we choose crew positions that reach the most fires, and can an AI agent explain the plan so that a human officer stays in charge?

## 2. Why this matters

**The operational need.** A crew that is 45 minutes from a fire front can contain it. A crew that is three hours away cannot. Staging decisions made the evening before decide which of those happens. Rankings that are only slightly better than "patrol where it burned last year" save real hours, because fires are rare and patrols are expensive. In our main test region, only 0.03% of wildland cell-days contain a fire (1,409 fire cell-days among 4,837,824). With a base rate that low, a model that moves the hit rate from 28% to 46% inside a 5% patrol budget changes what an officer does on the ground.

**The data problem.** Most districts have a short or noisy fire record. A model that needs ten years of local history cannot serve them. Whether a model trained elsewhere can rank risk in a new district is therefore the question that decides whether this work is useful beyond one place. A recent preprint (arXiv:2511.11680) reports strong cross-region transfer, but we have read only its abstract and have not reproduced the claim. We treat it as a lead, not a result.

**The trust problem.** A risk score without a calibration check invites misuse. An officer who sees "0.8" must know whether that means 80% of such cells burn, or merely that the cell ranks high. We therefore treat calibration and uncertainty as part of the product, not an extra.

## 3. What we are not claiming

We do not claim to predict ignition. Our labels are satellite fire detections (NASA FIRMS VIIRS), which include agricultural burns, are missed under cloud, and arrive only on satellite overpass. The product supports **patrol prioritisation**: where should limited attention go tomorrow. We do not claim to forecast the final perimeter of a particular fire. We do not claim that our spread simulation beats simple baselines, because on our held-out events it does not (section 8). A human officer makes every decision.

## 4. Study regions and our own data

We built a profile of six patches, each about 1° × 1° (roughly 100 km square), chosen to span climates, vegetation, and fire seasons. They are the evidence base for the transfer question.

| Patch | Country | Bounding box (lat, lon) | UTM zone | Main fire season |
|---|---|---|---|---|
| Nilgiris (main region) | India | 11.10–12.00 N, 76.00–77.20 E | EPSG:32643 | Dec–Apr |
| Kumaon | India | 29.15–30.05 N, 79.18–80.22 E | EPSG:32644 | Apr–May |
| Simlipal | India | 21.38–22.28 N, 85.85–86.82 E | EPSG:32645 | Feb–Apr |
| Kutai | Indonesia | −0.08–0.82 N, 116.82–117.72 E | EPSG:32650 | Sep–Nov |
| Blue Mountains | Australia | −34.07 to −33.17, 149.92–151.00 E | EPSG:32756 | Oct–Jan |
| Wood Buffalo | Canada | 58.93–59.83 N, 113.87–112.10 W | EPSG:32612 | Jun–Aug |

Fire detections per patch, 2012–2025 (cell-days with at least one detection): Nilgiris 6,680; Kutai 16,711; Simlipal 15,585; Blue Mountains 17,124; Wood Buffalo 20,190; Kumaon 39,535.

Findings from profiling this data that shape the problem:

- **Weather drivers are consistent in sign, not in size.** Soil moisture correlates negatively with fire-day frequency (Spearman −0.53 to −0.85 across patches), minimum relative humidity negatively (−0.31 to −0.77), and vapour pressure deficit positively (+0.49 to +0.77, with the Blue Mountains weakest at 0.16). Because the sign is stable, a model can carry across regions. Because the size varies, it cannot carry unchanged.
- **Fire years are episodic.** In Wood Buffalo, 90% of detections fall in four spike years. In the Blue Mountains, 86% fall in two. A naive random train/test split would leak a whole bad season into training. Our evaluation therefore splits by year.
- **Coverage is uneven.** Kutai weather covers only 68% of the cell-days. Wood Buffalo has 44 road segments and no named places in OpenStreetMap, so travel-time features there are weak.
- **The Nilgiris grid.** Elevation spans 0–2,632 m (mean 831 m). Land cover is 63% trees, 19% grass, 14% cropland, 2% built-up. The 1 km grid is 98 × 129 cells, of which 10,656 are wildland. Weather has 22,842 rows. OpenStreetMap supplies 67,753 ways and 1,032 places.

## 5. Formal definition

Let a region be a grid of cells *c* at 1 km resolution and let *t* be a day.

- **Task A, risk ranking.** For each wildland cell-day (*c*, *t*), output a score *s*(*c*, *t*) using only information available at the end of day *t*−1. The label is 1 if FIRMS records at least one detection in cell *c* on day *t*. Cells that are not wildland (water, built-up) are excluded.
- **Task B, spread scenario.** Given an ignition cell and the day's weather, output a set of cells likely to burn within the next day, with uncertainty.
- **Task C, crew placement.** Given *K* crews, a road network, travel speeds, and either a risk map or a set of fire scenarios, choose *K* staging cells. Minimise expected damage and, as a second objective, the average of the worst 10% of scenarios (CVaR).

**Primary metric for Task A:** the share of actual fire cell-days that fall inside the top 5% of ranked cells ("top-5% capture"), reported alongside PR-AUC and ROC-AUC. PR-AUC matters because the base rate is 0.03%.

**Baselines that must be beaten:** (1) FWI alone, (2) fire history of the cell, (3) weather plus FWI, with no static features.

**Splits:**
- *Time split:* train 2012–2020, validate 2021–2022, test 2023–2025.
- *Leave-one-region-out (LORO):* train on the other regions, test on the held-out one, compared against a model trained only on the held-out region.

## 6. Objectives

1. Build a unified 1 km grid for each patch with static terrain, land-cover, and road features, plus daily weather and FWI.
2. Train a gradient-boosted risk model and show, feature group by feature group, what each adds.
3. Measure cross-region transfer honestly, against a local-only model and a history-only model.
4. Build a spread simulator, test it against held-out fire events, and report whether it beats simple baselines.
5. Build a crew planner that uses travel time over the road network and test it on real fires, not only simulated ones.
6. Present the result through a decision-support agent that explains each recommendation and leaves the choice to the officer.

## 7. Research questions

- **RQ1.** Does a model trained on other regions rank risk in a new region better than that region's own fire history? *Answered: yes in all four regions tested (section 8).*
- **RQ2.** How much does each feature group add: weather, terrain, land cover, roads and villages, past seasons, recent detections? *Answered for Nilgiris (section 8).*
- **RQ3.** Can a physics-based cellular automaton, with or without a learned correction, beat a simple buffer for next-day spread? *Answered: not on our events.*
- **RQ4.** Does optimising crews against many sampled scenarios (CVaR) beat placing them greedily on today's risk map? *Answered: not once enough scenarios are used.*
- **RQ5.** Are the risk scores calibrated, and can we give a coverage guarantee? *Implemented in `app/risk/trust.py` (prior-shift/Platt calibration, split-conformal sets/intervals, OOD/low-support flags, both-method trusted/untrusted coverage; 16 synthetic tests pass). Real per-patch measurement on 5 of 6 patches (`results/trust_report.json` `status: partial`, `real_data_measured: true`; wood_buffalo `insufficient_data`): realised conformal coverage missed 0.90/0.95 on nilgiris/kutai/blue_mountains and 0.90 on kumaon (simlipal met); fire-class inclusion was 0.0 at these targets and blue_mountains was 100% low-support/untrusted. These are per-patch measurements, not cross-biome validation; no coverage guarantee is claimed.*

## 8. What we have measured so far

All results are on the Nilgiris test period 2023–2025 unless stated.

**Risk model, top-5% capture and ROC-AUC, adding one feature group at a time**

| Model | Top-5% capture | ROC-AUC |
|---|---|---|
| FWI only | 6% | 0.690 |
| Fire history of the cell | 28% | 0.774 |
| Weather + FWI | 15% | 0.794 |
| + terrain | 16% | 0.797 |
| + land cover | 27% | 0.837 |
| + roads and villages | 29% | 0.852 |
| + past seasons | 32% | 0.867 |
| + fires in the last 3 days | 46% | 0.892 |

The full model reaches PR-AUC 0.0163 against a base rate of 0.0003. FWI alone, a tool many agencies use today, captures 6% of fire cell-days within a 5% patrol budget. Without the last-three-day detections, the model captures 32%. Those recent detections therefore carry a large share of the skill, and an honest reading is that the model is strongest at saying where fire is likely to recur in the next days, not at saying where a first ignition will happen.

**Cross-region transfer (top-5% capture / PR-AUC)**

| Test region | Trained on the region itself | Trained on other regions only | History only |
|---|---|---|---|
| Nilgiris | 46% / 0.0163 | 36% / 0.0180 | 28% / 0.0015 |
| Uttarakhand | 25% / 0.0267 | 20% / 0.0128 | 10% / 0.0022 |
| Central India | 24% / 0.0159 | 25% / 0.0146 | 14% / 0.0018 |
| Mizoram | 21% / 0.0253 | 20% / 0.0145 | 18% / 0.0040 |

In all four regions, a model that never saw a day of the region's own data beats that region's fire history on top-5% capture. In central India it matches the locally trained model. This is the central finding of the work. These four tests come from the India-wide experiment. The six-patch profile in section 4 has not yet been run through the transfer experiment, so we make no transfer claim for Kutai, the Blue Mountains, or Wood Buffalo (`TODO: confirm` after the re-run).

**Spread, 40 held-out events, intersection-over-union at 400 m**

| Method | IoU |
|---|---|
| Cellular automaton (CA) | 0.155 |
| Persistence (yesterday's burned area) | 0.167 |
| Buffer of 200 m around the burned area | 0.172 |
| LightGBM correction on the CA | 0.113 |
| LightGBM correction plus simulation | 0.106 |

The physics simulator does not beat a simple buffer here, and a learned correction made it worse. The CA's fitted spread rate also hit its lower bound (5 m/h), which suggests the model is mis-specified for these events. We report this as a negative result. It tells us that **the spread layer must be presented as a scenario, not a forecast**.

**Crew placement, 5 crews, 60 fire days, 348 real fire cells, 45-minute response radius**

| Strategy | Real fires reached | Mean simulated damage | Worst-10% damage |
|---|---|---|---|
| Greedy on today's risk | 47% | 94.0 | 286.5 |
| CVaR, 60 scenarios per day | 41% | 107.2 | 287.4 |
| CVaR, 300 scenarios per day | 34% | 103.9 | 286.6 |
| Fixed hotspots | 39% | 113.2 | 299.4 |
| Random | 10% | 136.6 | 305.5 |
| No crews | 0% | 150.5 | 309.6 |

Any sensible placement beats random and beats no crews. Greedy on the risk map is the best method we have. The CVaR optimiser looked better in sample at 60 scenarios (damage 75.6 against greedy 96.3), then lost the advantage as scenarios grew (94.5 against 95.4 at 300), which is the signature of overfitting to a small scenario set. We therefore do not claim a CVaR benefit.

## 9. Constraints

- A small team with about three days of build time between the finalised plan and submission.
- One laptop GPU (RTX 5060, 8 GB), 24 GB RAM, and free Kaggle GPU quota. All models must train on this hardware.
- Free and open data only. The weather provider is Open-Meteo, using its default model, because the ERA5-Land option returned null wind, rain, and evapotranspiration for our requests.
- The crew travel speeds (road 25 km/h, foot 3 km/h) and the 45-minute response radius are assumptions, not measured values. Distances are straight-line multiplied by 1.4, not routed.
- Secrets live only in `.env` and are never logged or committed.

## 10. Risks and how we handle them

| Risk | Effect | Handling |
|---|---|---|
| FIRMS labels include crop burns and miss cloud-covered days | Precision looks worse than it is, recall looks better | State it in `research/LIMITATIONS.md`; cross-check against burned-area products (MCD64A1) |
| Reanalysis weather is coarse | Misses local wind and slope effects | Rely on terrain features for local detail; state the limit |
| Episodic fire years | A test period may contain one outlier year | Split by year; report per-year results |
| Spread layer unreliable | Officer over-trusts a scenario | Label as scenario; show uncertainty; never show a single perimeter |
| Time | Agent and interface not built | Freeze scope at the stages listed in the solution document |

## 11. Success criteria

We count the work as successful if all of the following hold when we submit:

1. The risk model's top-5% capture beats the FWI-only and fire-history baselines on the Nilgiris test period. **Met** (46% against 6% and 28%).
2. Cross-region transfer beats local history in the regions tested. **Met** in four of four.
3. Every negative result is reported with its numbers. **Met** (spread, CVaR).
4. An end-to-end demonstration runs from region and date selection to a map, patrol cells, drivers, scenario, and crew staging. **Not met yet.**
5. Calibration is shown, and uncertainty is reported with a stated coverage. **Not met yet.**

## 12. Out of scope

Predicting the exact ignition location or cause; real-time satellite ingest; automatic dispatch of crews; legal or insurance use; regions outside the six patches.

## 13. Open items

- Burned-area cross-check (MCD64A1 and the Global Fire Atlas). FIRMS vs MCD64A1 (Nilgiris, 2012–2016, 8-day window, 1-pixel tolerance) is measured: 717 of 4,450 detections (16.1%) fall in a burned pixel, against 5.9% for shuffled locations, a 2.7x lift (`human-facing/research/results/burned_area_check.json`). MCD64A1 misses small and cloud-covered burns, so this is not an accuracy of either product. The Atlas layers are only partly downloaded; no claim from them.
- Re-running the transfer experiment across all six patches.
- Calibration and conformal coverage (stage 2).
- The agent and interface (stage 5).

## 14. Terms

**FWI:** the Fire Weather Index, a weather-only danger rating. **FIRMS:** NASA's Fire Information for Resource Management System; we use the VIIRS SNPP detections. **Top-5% capture:** the fraction of real fire cell-days that fall in the highest-ranked 5% of cell-days. **PR-AUC:** area under the precision-recall curve, which is informative when positives are rare. **CVaR:** conditional value at risk, the mean of the worst fraction of outcomes. **IoU:** intersection over union of predicted and actual burned cells. **LORO:** leave-one-region-out.

Solution: [`SOLUTION_APPROACH_CONCRETE_FINAL.md`](SOLUTION_APPROACH_CONCRETE_FINAL.md). Pipeline, datasets, storage: [`PIPELINE_DIAGRAM.md`](PIPELINE_DIAGRAM.md).
