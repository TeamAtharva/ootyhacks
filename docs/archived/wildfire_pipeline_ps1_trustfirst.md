# Fireline PS1 "The Blackout": Final Pipeline

Status: planning is finished with this file. Everything after it is build and test.
Replaces the earlier "router + 9 SOTA models + compression" design. Reasons are in section 9.

## 1. The task, in one paragraph

A wildfire burns on a 64x64 grid (100 m cells, 10-minute steps, ignition at cell C2015 in every scenario). We never see the true fire. We receive thermal packets from drones, a satellite and ground sensors, and wind packets from weather stations. The packets are late, duplicated, in mixed units, sometimes invalid, and the sources disagree. At each checkpoint (steps 18, 30, 42, 54, 66) we may use only packets whose `available_step` is at or before the checkpoint. For every cell we must output: probability it is burning now, whether it is affected now, and the probability it becomes newly affected within 30 minutes (3 steps) and 60 minutes (6 steps). Then we must plan the three existing firefighting units under uncertainty. CAL01 has labels. BLIND01 and BLIND02 do not. Core execution must run offline.

Scoring metric is not stated in the brief we have. TODO: confirm. We therefore report probability quality (Brier, log loss, calibration), ranking quality (average precision, top-K capture) and overlap quality (IoU of newly affected cells), so any reasonable metric is covered.

## 2. Idea in one line

Treat it as data assimilation: a learned fire-spread model supplies the prior, reliability-weighted sensor evidence corrects it, the corrected ensemble forecasts 30 and 60 minutes ahead, and the same ensemble is used to plan crews and to show uncertainty. One ensemble does fusion, forecast, uncertainty and planning, so all four outputs are consistent with each other.

## 3. Pipeline

```mermaid
flowchart TD
    A["Raw files: thermal, weather, terrain, history"] --> B["Step 1 CLEAN and GUARD<br/>units, duplicates, invalid values<br/>keep only available_step <= cutoff"]
    B --> C["Step 2 SPREAD MODEL<br/>LightGBM on historical_transitions<br/>P(cell ignites | burning neighbour, fuel, moisture, slope, wind)"]
    B --> D["Step 3 WIND FIELD<br/>robust interpolation of station packets<br/>per step, with wind-shift uncertainty"]
    B --> E["Step 4 SENSOR TRUST<br/>per-source emission model<br/>re-estimated at every checkpoint"]
    C --> F["Step 5 ENSEMBLE FILTER<br/>re-run from step 0 at each checkpoint<br/>N fire worlds weighted by sensor evidence"]
    D --> F
    E --> F
    F --> G["Step 6 FORECAST<br/>roll each world forward 3 and 6 steps<br/>P(burning), P(affected), P(newly affected)"]
    G --> H["Step 7 CALIBRATE<br/>monotone calibration, leave-one-checkpoint-out"]
    H --> I["Step 8 CREW PLAN<br/>choose cells for the 3 fixed units<br/>by expected burned cells avoided"]
    F --> J["Conflict and trust report"]
    H --> K["Step 9 OUTPUT and GUI<br/>CSV per checkpoint, map, time-travel slider, explanations"]
    I --> K
    J --> K
```

Fallback ladder, used automatically if a step fails or runs too slowly: ensemble filter, then simple per-cell fusion plus the spread model, then spread model alone, then "no change from last known state". The demo never shows an empty screen.

## 4. Steps in detail

### Step 1. Clean and guard (build first, test hardest)

Measured on the supplied data:

- Thermal packets: 60,533 rows, 1,354 duplicate `packet_id` (identical copies in the ones inspected), thermal units mixed fraction and percent. After converting percent to fraction, about 5,000 values are still invalid: -999 placeholders (2,102), negatives such as -0.35 and -35, and values 1.35 and 1.9 above the maximum of 1. Treat all of these as missing, not as zero.
- Weather packets: 194 wind directions outside 0 to 360 (up to 721), 63 speeds above 60 (up to 342, mix of km/h and m/s labels), 171 duplicates, units mixed m/s and km/h, 64 stations.
- Terrain: 4,186 rows for 4,096 cells (90 duplicated, identical in the ones inspected), 186 elevations in feet (convert with 0.3048), 71 fuel values of -999, 134 missing moisture values.

Rules:

- Drop duplicates on `packet_id` (if copies differ, keep the one with the later `available_step`).
- Convert every unit to one standard (fraction, m/s, metres) using the unit column. Never guess a unit from the value.
- Invalid becomes missing. Missing fuel or moisture is filled from the median of the same land cover among neighbouring cells. Rock cells are non-burnable (CAL01 shows 3,890 burnable cells of 4,096; rock has about 213 cells; verify the match).
- Leakage guard: one single function `visible(packets, cutoff)` returns rows with `available_step <= cutoff`. Every later step receives data only through it. A unit test must fail if any row with a later arrival step ever reaches the model. Truth files are never read in the inference path.

### Step 2. Spread model

- Train on `core_reference/historical_transitions.csv`: 12,120 rows, 120 scenarios, 19.7% ignite. Features: fuel density, moisture, slope, wind toward target, distance (100 m or 141 m, so 4- and 8-neighbour moves).
- Single-feature checks already measured (ROC-AUC): fuel 0.68, slope 0.67, wind toward target 0.68, moisture 0.36 (that is, drier burns more), distance 0.47. So fuel, slope and wind carry signal and moisture works in the inverse direction. Check the sign convention of slope against the data before using it.
- Split by `scenario_id` (grouped cross-validation), never by row. Compare LightGBM with plain logistic regression plus interactions; keep the simpler model unless LightGBM is clearly better. Use monotone constraints (more fuel, steeper uphill, more wind toward, drier: all raise ignition).
- Several burning neighbours combine as 1 minus the product of (1 minus each neighbour's probability).
- Fit two or three global scale parameters on CAL01: ignition-probability scale, mean burning duration (how long a cell burns before burning out), and wind-direction noise. Fit them to the observed counts of burning, affected and newly affected cells. Keep this to three parameters because CAL01 is a single labelled scenario.
- Cells track three states: unburned, burning, burned-out. Burned-out cells still read warm on sensors (about 0.27 to 0.31 against about 0.2 for unburned), so "burning" and "affected" must be separate states.

### Step 3. Wind field

- The dataset is named "Wind Shift", so the wind may change direction mid-event. Plot median wind direction over time for each scenario in the first hour of the build and confirm. TODO: confirm.
- Convert each valid packet to a wind vector (the direction in the data is where wind blows FROM, so it blows toward direction plus 180 degrees). Average the u and v components, never the angles.
- Interpolate across the 64 stations with inverse-distance weighting plus a median filter to reject outlier stations. Use the latest packets available at the cutoff. Recompute every step.
- For the forecast horizon, do not freeze the wind. Each ensemble world draws its own wind: persistence, continued trend, or an added shift. This is what lets the 30 and 60 minute forecasts carry honest uncertainty.

### Step 4. Sensor trust

- Model what each source reads in each state: unburned, burning, burned-out. Use Beta distributions per source and state, plus a small outlier component so a wild reading cannot dominate.
- Measured on CAL01, source quality changes between checkpoints (ROC-AUC of reading against truth): at step 30 DRONE_A 0.94, SAT_A 0.94, DRONE_B 0.83, GROUND_A 0.82; at step 54 DRONE_B 0.98, SAT_A 0.95, GROUND_A 0.88, DRONE_A 0.83. So fixed weights fail. Re-estimate each source at each checkpoint with expectation-maximisation (the Dawid-Skene idea) starting from CAL01 values and shrunk toward them. On BLIND scenarios no labels exist, so this runs on the ensemble's own soft beliefs.
- `quality_hint` is a weak prior only. Its relation to error flipped between checkpoints in our check. Use it as a feature inside the emission model, not as a weight.
- Each source sees only about 80 to 550 of 4,096 cells per step, so most cells are unobserved at any step. The spread model has to carry them.
- Conflict: where reliability-weighted sources disagree beyond a threshold, flag the cell. Flags go to the map and to the report.

### Step 5. Ensemble filter (the core)

- Keep N fire worlds (start with N = 300, tune for speed). Each world is a full 64x64 simulation from step 0 with its own random draws and its own wind.
- At every checkpoint, re-run from step 0 using all packets visible at that cutoff, each placed at its `event_step` (measurement time), not at its arrival time. This handles late and out-of-order packets correctly and needs no special code for lag. At each step, weight each world by how well it explains that step's readings, then resample when the weights collapse.
- The ignition cell C2015 and the ignition step are known (initial step 0 in the catalog), so the filter starts from a known state. That is a large advantage over a blind search.
- Particle weights over 4,096 cells can collapse. Mitigations: temper the likelihood (a fractional power), use local likelihoods per cell, add a small amount of random "jitter" when resampling, and compare against a simple baseline (below). If the filter does not beat the baseline on CAL01, ship the baseline. Do not ship the fancier one on faith.
- Baseline B (must exist anyway, it is also the fallback): per-cell fusion by reliability-weighted log-odds, combined with the spread model's prior from the previous checkpoint.

### Step 6. Forecast

- Continue every world 3 and 6 steps. Per cell, outputs are: P(burning now), P(affected now), P(burning at horizon), P(affected at horizon).
- Newly affected means unaffected at the checkpoint and affected within the horizon. So P(new) = P(not affected now) combined with P(ignites in horizon given not affected), computed inside the worlds, not by subtraction of marginals.
- Output both horizons for every checkpoint of CAL01, BLIND01 and BLIND02.

### Step 7. Calibrate

- Check reliability diagrams first. Fit a monotone calibrator only if needed (Platt or isotonic), with leave-one-checkpoint-out so the calibrator never sees the checkpoint it is scored on.
- Report calibration honestly. With one labelled scenario and five checkpoints, claims must be modest.

### Step 8. Crew plan

Given units (from `core_reference/resources.csv`): U1 starts at C0000, speed 90 m/min, capacity 8 cells, cooldown 30; U2 starts at C0063, 80 m/min, capacity 10, cooldown 40; U3 starts at C4032, 70 m/min, capacity 12, cooldown 45. The units are unchanged by the brief.

- A unit can reach a cell only if distance divided by speed fits before the fire does. Capacity limits how many cells one action covers. Cooldown limits how often a unit can act (about one or two actions inside 60 minutes).
- Action meaning (suppress a burning cell, build a break on unburned cells, effect radius) is not in the files I read. TODO: confirm from the brief. The planner takes the action as a plug-in rule: treated cells become non-ignitable from the unit's arrival time on.
- Method: with the ensemble as the set of possible futures, pick cells greedily by marginal expected reduction in burned cells, subject to reach, capacity and cooldown. Optionally weight bad outcomes (tail average of the worst 20% of worlds) and report both.
- Compare against: no action, nearest-to-front, random feasible. Report expected burned cells avoided with intervals.
- Honest evaluation: plan on one half of the worlds and score on the other half. An earlier project result showed a risk-averse plan that looked good in-sample and failed out-of-sample, so never score a plan on the worlds it was optimised on.

### Step 9. Output and GUI

- Deliverable files (format TODO: confirm from the brief): per scenario and checkpoint, one row per cell with P(burning now), P(affected now), P(new in 30 min), P(new in 60 min), plus a crew plan file and a conflict report.
- Map shows: belief heatmap, uncertainty (where the worlds disagree), conflict flags, packets as they arrive, crew arrows with arrival times and expected benefit against no action.
- Time-travel slider over the checkpoints that visibly refuses packets that have not yet arrived. This demonstrates the no-peeking rule to judges.
- Source trust panel: each sensor's current reliability, changing over time, with a "degraded" warning.
- "Why this cell?" panel with a template explanation (sources, ages, wind, fuel, model probability). An optional local language model may phrase it, but the core must run offline and the template is the fallback. TODO: confirm whether any network call is allowed for non-core parts; assume not.
- Demo must run from a clean clone with the network off, using precomputed outputs as a clearly labelled fallback if live compute is slow.

## 5. Validation (what makes the numbers believable)

- Only CAL01 has labels, and only at five checkpoints. Use leave-one-checkpoint-out for every learned or fitted part. Never tune on BLIND (no labels exist, and doing so would make the claim meaningless).
- Metrics per horizon and per checkpoint: Brier score, log loss, average precision, top-K capture, IoU of thresholded newly-affected cells (report the threshold sweep, not one cherry-picked threshold), calibration curve.
- Base rate matters: only 170 to 420 newly affected cells out of about 3,890 burnable at the 60-minute horizon. Always show the base rate beside each score.
- Baselines (all must be in the results table): persistence (nothing new spreads), distance-to-nearest-burning-cell, spread model without sensors, sensors without the spread model, naive fusion plus spread model, then the full ensemble. Each added component must show it helps, or it is removed.
- Spatial intervals: bootstrap over blocks of cells or over checkpoints, not over single cells (neighbouring cells are not independent).
- Stress tests: drop each source in turn (does the system degrade gracefully), inject extra invalid values, delay arrivals by 2 steps, flip units on one source.
- Input drift report for BLIND01 and BLIND02 before running: missing rate per source, unit mix, wind range. If BLIND differs strongly from CAL01, say so in the output.

## 6. Build order and cut lines

Times are estimates, not measured. Three tracks can run in parallel after step 1.

1. Data and cleaning, leakage test, EDA of wind and sources (about 3 h). Everyone waits for this.
2. Track A, model: spread model with grouped cross-validation, CA simulator, parameter fit on CAL01 (about 5 h).
3. Track B, fusion: sensor emission models, naive fusion baseline, per-checkpoint trust re-estimation, wind field (about 5 h).
4. Merge: ensemble filter, forecast, calibration, metrics table against baselines (about 5 h). Decide here which of filter or naive fusion ships.
5. Track C, crew plan and GUI: crew planner, map, time-travel slider, trust panel (about 6 h, can start on fake outputs from the start).
6. Last 4 hours: freeze, cold-start rehearsal from a clean clone offline, recorded backup video, README with an honest limits section.

Cut lines, in order, if time runs out: language-model explanation, tail-risk weighting in the crew plan, wind-shift ensembles, the filter itself (ship naive fusion plus spread model). Never cut: cleaning, the leakage guard, the baselines table, the offline run, the limits section.

## 7. What we reuse from the earlier Fireline repo

Reuse: the LightGBM training and grouped-evaluation scaffolding, the metrics and bootstrap helpers in `app/risk/metrics.py`, the greedy crew selection idea in `app/crew/plan.py`, the project docs and disclosure habit. Do not reuse as claims: the daily fire-risk model on FIRMS data (a different task), and the old spread simulator's fitted rates (it lost to a simple circle).

## 8. Honest limits to state in the submission

- One labelled scenario, five checkpoints: fitted parameters and calibration have wide uncertainty.
- The benchmark is synthetic: results show the method works on this generator, not on real fires.
- The crew plan is scored inside our own simulator, so it shows internal consistency, not real-world benefit.
- Action semantics, output format, scoring metric and rules on network use are unconfirmed (TODO: confirm each).
- Literature framing (sequential data assimilation with ensemble or particle filters in wildfire modelling) comes from my background knowledge; the web research run was stopped before it verified anything, so add citations only after checking them.

## 9. What was removed and why

- Router and 9-model pool: the input type is known in PS1 (thermal tables, weather tables, terrain tables), so type detection and model selection add risk and no score. Most of the nine datasets are inputs, not models, and paper scores are not comparable on this synthetic data.
- Model compression (quantisation, pruning, distillation): the models here are tiny (LightGBM plus a grid simulation) and run on a CPU. Compression solves a problem we do not have.
- Risk-then-spread ordering: PS1 asks to reconstruct the current hidden state first, then forecast. Daily next-day risk is not the task.
- Neural models: no data volume to justify them, and they would cost build time.

## 10. Definition of done

- `visible()` leakage test passes; truth files are never read at inference.
- Clean clone, network off: one command produces outputs for CAL01, BLIND01, BLIND02 in the agreed format, under a stated time budget.
- Results table with all baselines, base rates and intervals; each component shown to help or removed.
- Calibration plot, source-trust plot, conflict map, crew comparison with out-of-sample scoring.
- README and disclosure list every dataset, library and tool used, with the limits in section 8.
- Backup demo video recorded; fallback outputs labelled as precomputed.

## 11. Open confirmations (do not guess)

1. Scoring metric and weights.
2. Exact output file format for forecasts and crew plan.
3. What a unit action does (suppress burning cells, firebreak, radius) and whether units can act more than once.
4. Whether wind shifts mid-event in each scenario (check EDA).
5. Whether any network use (for example a language model) is allowed for non-core parts.
6. Real deadline for the bonus problem (the main hackathon deadline in earlier notes was Tuesday night, 22 Dec 2026).
