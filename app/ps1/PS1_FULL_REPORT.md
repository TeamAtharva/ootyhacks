# Team 0TY141, PS1 "The Blackout": full work report (as of 2026-12-21)

> **Historical copy (22 Dec 2026):** This file predates the saved-model replay (`app/ps1/replay.py`) and later experiments. Canonical current PS1 documentation: [`docs/ps1_blackout/README.md`](../../docs/ps1_blackout/README.md) and [`docs/ps1_blackout/reports/PS1_FULL_REPORT.md`](../../docs/ps1_blackout/reports/PS1_FULL_REPORT.md).

Everything done so far, in one file: what the task is, the pipeline we followed, every step, what failed, the results, and what is not done. Numbers come from `app/ps1/cal01_results.csv` and the scripts in this folder.

## 1. The task
Hidden wildfire state on a 64x64 grid (100 m cells, 10-minute steps). Packets from sensors conflict. At checkpoints 18, 30, 42, 54 and 66 we must estimate the current fire state and forecast new burning cells 3 and 6 steps ahead. Only packets with `available_step <= cutoff` may be used. The official scoring metric and output format are `TODO: confirm`.

Data given: one calibration scenario with truth (CAL01) and two blind scenarios (BLIND01, BLIND02). Sources: thermal packets (about 60,500 rows), weather packets (4,087), terrain (4,186), 6 resource units, and 12,120 historical ignition transitions.

## 2. Pivot history
1. Started as the Fireline forest-fire-risk project (LightGBM risk, spread, crew). A ruthless audit found no API, agent or UI, and weak or overstated results.
2. Considered plugging about 9 public SOTA models behind a router. Rejected: public weights are coarse (12 to 24 hours, 375 m to 5 km, fixed channels), our datasets have none, and the task is a different one. The Excel list was updated and pushed to TeamAtharva/ootyhacks (docs folder). Only ASUFM has a checkpoint, and it is not used.
3. Pivoted to PS1 and chose "trust-first data assimilation": clean the data, enforce the no-future-data guard, learn how much to trust each sensor, simulate spread, forecast.

## 3. Pipeline followed (code in `app/ps1/`)
1. **Clean** (`clean.py`). Thermal: percent values divided by 100, out-of-range values dropped, duplicates removed (60,533 to 54,167 rows). Weather: invalid directions and speeds dropped (4,087 to 3,187). Terrain: feet converted to metres, -999 fuel treated as missing, duplicates removed (4,186 to 4,096).
2. **Leakage guard** (`clean.py: visible`). Keeps only packets with `available_step <= cutoff`.
3. **Sensor features** (`stages.py: stage_a_features`). Per source and time window: strength, counts, recency, neighbourhood maxima. LightGBM learns how much to trust each source.
4. **Ignition model** (`stages.py: ignition_model`). LightGBM on historical transitions (fuel, slope, wind toward target, and so on) gives the chance a burning cell ignites a neighbour.
5. **Physics prior** (`prior.py`). Simulate fire from the known ignition cell C2015 up to the cutoff using the visible wind (noisy-OR over neighbours). Scale 0.5, persistence 0.9, chosen on CAL01.
6. **Stage A** (`pipeline.py`). LightGBM turns sensor features plus the prior into beliefs for `burning_now` and `affected_now`.
7. **Stage B** (`pipeline.py`). Simulate forward 3 and 6 steps from the beliefs, then a LightGBM correction gives `new_affected_3` and `new_affected_6` probabilities.
8. **Blind prediction** (`predict_blind.py`). Fit on all CAL01 cutoffs, predict BLIND01 and BLIND02 at all five cutoffs. Output: `blind_predictions.csv` (40,960 rows, no missing values).

## 4. Experiments and what they taught us
- Naive baseline (thermal value times quality, neighbourhood max) is the floor: PR-AUC for `new_affected_3` about 0.02 to 0.06 in the first test, ROC below 0.5 at late cutoffs.
- LightGBM on sensor features alone (`baseline.py`) did not reliably beat naive (cutoff 66 `new_affected_3`: 0.332 vs 0.393). Sensor features alone are not enough.
- Simulator fed the true state (oracle): PR 0.78 to 0.82 for `new_affected_3`. The physics is sound; the bottleneck is estimating the current state.
- Wind sign check: flipping the wind dropped oracle PR from 0.82 to 0.59, so our convention (wind blows toward from+180) is correct.
- Spread scale: 1 or higher over-spread (state PR fell from 0.90 to 0.64 or lower). 0.15 to 0.35 under-spread (burning PR about 0.15 vs 0.30). 0.5 was best.
- Bug fixed: `pair_probs` crashed on a scalar wind value; fixed with `np.full(N * N, toward)`.
- Run scripts without `python -I`; isolated mode breaks the local imports.

## 5. Results (CAL01, leave-one-cutoff-out, mean of 5 cutoffs, seed 0)
Added since the first version: gated thermal assimilation inside the simulator (`prior.py: prior_assim`), cross-fitted isotonic calibration, a seeded model (`random_state=0`), a greedy crew planner, and a corruption test.

| Target | Base rate | Naive PR | Physics prior PR | Our pipeline PR | Our ROC | Brier |
|---|---|---|---|---|---|---|
| burning_now | 0.074 | 0.177 | 0.321 | 0.417 | 0.896 | 0.056 |
| affected_now | 0.356 | 0.713 | 0.950 | 0.954 | 0.975 | 0.050 |
| new_affected_3 | 0.103 | 0.166 | 0.434 | 0.448 | 0.896 | 0.070 |
| new_affected_6 | 0.187 | 0.259 | 0.602 | 0.632 | 0.899 | 0.096 |

PR is precision-recall area under the curve; ROC is the ranking area under the curve; Brier is the probability error (lower is better).
Calibration: summed calibrated `new_affected_6` is 354 against 339 true cells per cutoff set (before, the raw sum overshot). On blind scenarios the sum is now 418 to 1,073 per cutoff (was about 1,400), after masking cells already believed affected.
`new_affected_6` per cutoff (pipeline / naive / base): 18: 0.686 / 0.091 / 0.046. 30: 0.709 / 0.200 / 0.083. 42: 0.499 / 0.230 / 0.155. 54: 0.505 / 0.302 / 0.231. 66: 0.760 / 0.472 / 0.422.

Reading: we beat naive on every target, about 2.5x on the forecasts. The physics prior alone is close for `affected_now` and `new_affected_3`, so packets add little there. Packets help `burning_now` (0.32 to 0.42). Run-to-run noise before seeding was about 0.03 PR (`new_affected_3` read 0.456 and 0.484 on two runs); treat the gains over the prior as small.

### Crew planner (`crew.py`, `crew_results.csv`)
Greedy: each of the 6 units picks the reachable target whose nearest `capacity_cells` cells hold the most predicted risk, cells disjoint. Unit action rules are assumed (`TODO: confirm`).
Over the 5 cutoffs, the 295 treated cells contained 157 true new-burning cells (53%) using our probabilities, against 42 (14%) for random placement. Treated cells are only 9% of the 1,693 true new cells, because 6 units have little capacity.

### Corruption test (`robust.py`, `robust_results.csv`)
Thermal packets degraded: 30% dropped, 15% duplicated, 10% replaced with random values. First-run PR clean to corrupted (before seeding): burning_now 0.422 to 0.370, new_affected_3 0.456 to 0.410, new_affected_6 0.637 to 0.603, affected_now 0.953 to 0.951. Brier barely moves. The naive baseline falls more (burning_now 0.177 to 0.125). The pipeline degrades gently and stays well above naive. Not re-run with the seed.

## 6. Caveats (not hidden)
1. Only one calibration scenario. All five cutoffs come from the same fire, so held-out scores are optimistic. Blind-scenario performance is unmeasured.
2. Scale 0.5, persistence 0.9, assimilation weight 0.6, threshold 0.5 and radius 2 were tuned on CAL01 itself.
3. The prior starts from the known ignition cell C2015. All three scenarios use it; a different start would break the prior.
4. Crew rules are assumed, and the crew score only compares placements; it does not simulate suppression.
5. Scoring metric and output format are not confirmed.

## 7. Not built
- GUI (you asked to skip it).
- Ensemble filter with uncertainty bands.
- Organizer message with the open questions.

## 8. Files
- Code: `clean.py`, `stages.py`, `prior.py`, `pipeline.py`, `predict_blind.py`, `baseline.py`, `run_cal.py`
- Outputs: `cal01_results.csv`, `blind_predictions.csv`, `results.md`, `results_explanation.md`
- PS1 data copy (git-ignored): `data/ps1/`
- Design doc: `C:\Users\Som Praneeth\wildfire_pipeline.md`
