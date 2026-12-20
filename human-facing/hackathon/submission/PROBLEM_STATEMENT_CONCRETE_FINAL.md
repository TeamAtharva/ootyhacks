# Problem Statement (Concrete, Final): Mission 01 "The Fireline"

Team 0TY141. Written 20 Dec 2026, expanded the same day. This is our working statement. The official statement is classified until kickoff, so its wording is `TODO: confirm`.

## 1. Statement

> Fire models are trained where fire records are plentiful and then used in forests where they are not, such as the Nilgiris. Given today's weather, terrain and fuel for a forest region, where is a fire most likely to start, where will it spread in the next 6 to 24 hours, and how should a fixed number of crews be placed and routed to protect the most people and forest? How far can each prediction be trusted in a forest the model has never seen, can the system flag when it cannot be trusted, and how should crews be placed when the forecast is uncertain?

## 2. Why this problem

### 2.1 The operational need
A forest officer has to decide each morning where to watch, where to pre-position crews, and where to send them once a fire starts. Three predictions feed that decision: where fire may start, how it will grow, and how much to rely on both. A forecast without the third item is not usable, because the officer cannot tell a sound forecast from a guess.

### 2.2 The transfer problem
Most published fire models are trained and tested inside one region. A model trained on one forest usually scores far worse on another. One study reports random cross-validation 0.997 against spatial cross-validation 0.62 (arXiv:2511.11680; abstract only, `TODO: confirm`). The cause is that random splits put neighbouring cells of the same fire on both sides of the split, so the test measures memory of the place, not skill.

### 2.3 The label problem
Satellite detections (NASA FIRMS) are the only fire record available for every region we use. They are sparse in time, they do not show fire size or end date, and they include crop and land-clearing burns. India has few clean labelled fire records for the Nilgiris, so a model cannot simply be trained there.

### 2.4 The decision problem
Crew planning is normally done on one forecast. When that forecast is wrong the plan fails with it. A plan that stays acceptable across many possible forecasts costs a little in the average case and gains a lot in the bad case. That is the reason to plan on the tail of the loss (CVaR) and not on the mean.

## 3. What our own data already shows

These are measurements from `../../research/profile_data.py` and `../../research/results/`, not claims from papers. The early profile was month-level only; later risk and spread experiments use gridded FIRMS detections. See [FINDINGS.md](../../research/FINDINGS.md) for the measured results and current label caveats.

- **Six patches, six climates.** Simlipal, Kumaon, Kutai, Blue Mountains and Wood Buffalo are on disk with terrain, land cover, roads and weather. Nilgiris was fetched on 20 Dec (terrain, cover, roads, weather). Median slope runs from 0.7 degrees (Wood Buffalo) to 22 degrees (Kumaon). Tree cover is 57 to 78 percent in all patches except where water or grass takes a large share.
- **Fire seasons differ.** Fire cell-days peak in Feb to Apr at Simlipal, Apr to May at Kumaon, Sep to Nov at Kutai, Oct to Jan at Blue Mountains, Jun to Aug at Wood Buffalo, and Dec to Apr at Nilgiris. A model that learns "dry month" in one patch cannot copy that calendar to another.
- **Weather tracks fire.** Month by month, drier soil goes with more fire in all five profiled patches (Spearman -0.53 to -0.85), and lower humidity does too (-0.31 to -0.77). A higher vapour pressure deficit goes with more fire in four of five (+0.49 to +0.77; Blue Mountains is 0.16). Each patch has only about 50 to 70 months, so this is a rough screen, not proof.
- **Spike years dominate some patches.** Wood Buffalo holds 90 percent of its detections in four years, Blue Mountains 86 percent in two. A calendar split is fragile there.
- **Weather coverage is not complete.** Weather months cover only 68 percent of Kutai fire cell-days (fires in every month, weather June to November).
- **Roads are not equal.** Wood Buffalo has 44 mapped road segments and no places, so road features carry no information there.

These facts are why the problem is about transfer and trust, not only accuracy.

## 4. The three questions

1. **Transfer.** How much accuracy do risk and spread models lose when moved to a forest biome they were not trained on, and how many local labels recover it?
2. **Trust.** Can the system say, cell by cell, "do not trust this prediction", and is that statement itself reliable in an unseen forest?
3. **Decision.** Given that trust signal, how should a fixed number of crews be placed so the plan stays good when the forecast is wrong?

## 5. Formal definition

Let a region be a grid of cells `c` and let `t` be a day.

- **Inputs.** Static features `s_c` (elevation, slope, aspect, land cover, distance to road, settlement, water). Dynamic features `w_c(t)` (weather and fire danger indices). Current fire mask `F(t)`.
- **Risk.** `r(c,t) = P(ignition in c within the next day | s_c, w_c(t))`.
- **Spread.** `p(c, t+h | F(t), s, w)` for horizon `h` between 6 and 24 hours.
- **Trust.** A calibrated probability and a conformal set for each prediction, with a flag `u(c,t) = 1` when calibration or coverage cannot be relied on in that region.
- **Dispatch.** Choose crew positions `x` from a feasible set to minimise `CVaR_alpha[ L(x, w) ]`, where `L` is loss (area burned and people at risk) and `w` ranges over spread scenarios. When `u = 1`, the scenario set is widened.
- **Transfer gap.** `gap = metric(in-biome) - metric(held-out biome)`, plus the curve of `metric` against the share (10%, 25%, 100%) of local labels used.

### 5.1 Evaluation protocol
- **Risk.** Leave-one-biome-out. Train on five patches, test on the sixth. Time split inside each patch (train 2012 to 2020, validation 2021 to 2022, test 2023 to 2025). Metric: PR-AUC, because fires are rare, with the base rate printed beside it. Baselines: fire-history rate, weather index alone, and a persistence rule.
- **Trust.** Reliability curve and expected calibration error before and after calibration. Conformal coverage measured on the held-out biome and compared with the target. Coverage that fails is reported as a result.
- **Spread.** Intersection-over-union at a stated distance tolerance against a persistence baseline and a simple buffer baseline. Checked against NDWS and a satellite replay.
- **Dispatch.** Expected loss and CVaR against do-nothing and greedy, scored on a simulator that was not used to build the plan.
- **Honesty rule.** If a baseline wins, we say so and keep the table.

## 6. Objectives

1. Build the same grid format for six forest patches, one of them the Nilgiris.
2. Train an ignition risk model and measure the transfer gap with leave-one-biome-out testing.
3. Add calibration and a conformal "untrusted" flag. Report whether coverage holds in an unseen biome.
4. Build a spread model that combines physics (Rothermel-style cellular automaton) with a learned residual (U-Net), and check it against NDWS and a satellite replay.
5. Plan crew positions with a CVaR mixed-integer program and compare with do-nothing and greedy.
6. Wrap the stages in an agent and a map an officer can read.

## 7. Research questions

- **RQ1.** What is the transfer gap for each held-out biome?
- **RQ2.** How many local labels (10%, 25%, 100%) close the gap?
- **RQ3.** Does conformal coverage hold on an unseen biome, or does it fail?
- **RQ4.** Does CVaR dispatch beat greedy and do-nothing, especially when the trust flag is raised?
- **RQ5.** Which features drive risk in each region, and do they differ?

## 8. Constraints

- Two-person team. Build time about 48 hours or more. Submission planned for Tuesday 22 Dec night, exact time `TODO: confirm`.
- Free and open data only. Secrets only in `.env`.
- Hardware: RTX 5060 8 GB and 24 GB RAM, plus Kaggle GPU (30 h per week, 12 h per session).
- Fire detections are sparse and include crop and land-clearing burns.
- No real crew data exists. Crew numbers and speeds are assumed and stated as assumptions.
- LLM access is hosted inference only. No fine-tuning.

## 9. Assumptions we state openly

- A FIRMS detection inside a cell on a day counts as fire in that cell. This over-counts crop burns and under-counts small or cloudy fires.
- A cell is one fixed size across all patches. The size is `TODO: confirm` and is the first design decision after data inspection.
- Crew count, speed, and the reachable road network are assumed, because no real crew data exists.
- Weather comes from a reanalysis product on a coarse grid (9 points per patch), so local wind and humidity are smoothed.
- Land cover is a single year (2021), so burn or regrowth after that date is not seen.

## 10. Risks to the plan

| Risk | Effect | Handling |
|---|---|---|
| FIRMS labels are incomplete and may require source-specific access for fresh retrieval | Missed overpasses, clouds, and non-wildfire detections affect cell-level evaluation | Preserve the current gridded-FIRMS results as observational; document access and label limits in the data card |
| Spike years dominate a patch | Metrics driven by one season | Report with and without spike years |
| Conformal guarantee assumes exchangeable data | Breaks on a held-out biome | Measure coverage on the held-out biome; report failure |
| Dispatch score uses the same simulator as the plan | Over-optimistic gain | Score on a separate simulator |
| Time (about 48 hours) | Not all stages finish | Cut rule: drop to four patches at noon on Sunday |

## 11. Success criteria

- A transfer-gap table and a label-recovery curve across six patches.
- A coverage table showing where the trust flag holds and where it fails. A failure is reported, not hidden.
- Expected loss and CVaR of the crew plan against do-nothing and greedy, scored on a simulator that was not used to build the plan.
- Every number in the demo traceable to a table.

## 12. Out of scope

Multi-agent reinforcement learning. Fine-tuning a language model. Ignition-cause classifier. Sentinel-2 imagery. WildfireSpreadTS. Smoke and drone detection. ERA5 hourly and CHIRPS rainfall.

## 13. Terms

- **Biome.** A type of forest and climate (here: each patch).
- **Transfer gap.** Score inside the training region minus score in a region the model never saw.
- **Calibration.** Whether "30 percent" forecasts come true about 30 percent of the time.
- **Conformal set.** A prediction set built to contain the truth at a chosen rate, under stated assumptions.
- **CVaR.** The average loss in the worst share of scenarios.
- **FIRMS.** NASA satellite fire detections.
- **NDWS.** Next Day Wildfire Spread, a public benchmark for next-day spread.

## 14. Open items

- Official problem statement, rubric, and exact submission time: `TODO: confirm`.
- Read in full before citing: arXiv 2603.22331, 2609.34602, 2606.11676, 2605.04510. Survey in `../../research/PRIOR_WORK.md` is from abstracts only.
- Nilgiris bounding box and the minimum number of fire cell-days for the data gate (500 used): `TODO: confirm`.
- Current risk/spread results use gridded FIRMS detections. Confirm reproducible retrieval/access and any burned-area supplement before expanding the experiments; the application uses 1 km risk cells and a 100 m spread grid.

Solution: [`SOLUTION_APPROACH_CONCRETE_FINAL.md`](SOLUTION_APPROACH_CONCRETE_FINAL.md). Pipeline, datasets, and storage: [`../../DATA_AND_PIPELINE.md`](../../DATA_AND_PIPELINE.md).
