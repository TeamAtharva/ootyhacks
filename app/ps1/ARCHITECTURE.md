# `app/ps1` architecture: PS1 "The Blackout" runnable pipeline

This directory is the **runnable PS1 implementation**. The supported entry point is `app/ps1/replay.py`. Reports, experiment scripts, retained outputs and logs are under [`docs/ps1_blackout/`](../../docs/ps1_blackout/README.md).

## Scope and status

| Part | Status | Evidence |
|---|---|---|
| Input adaptation and cleaning (`adapt.py`, `clean.py`) | Implemented and fixture-tested | `tests/test_ps1_input.py`, `tests/test_ps1_replay.py` |
| Saved-weight training and loading (`models.py`, `train.py`, `weights/`) | Implemented and fixture-tested | `tests/test_ps1_forecast.py`; weights `tabular.joblib` (38.1 MB), `cnn.pt` (9.9 MB) |
| Snapshot prediction and output constraints (`features.py`, `forecast.py`) | Implemented and fixture-tested | `tests/test_ps1_forecast.py` |
| Crew planning with position carry-over, cooldown and CVaR policy (`tactical.py`) | Implemented and evaluated on CAL01 + held-out synthetic fires (synthetic only; CVaR negative vs Adaptive/Greedy) | `tests/test_ps1_tactical.py` (15 passed); `docs/ps1_blackout/outputs/crew_policies.json`; `crew_policies_synthetic.json` |
| Offline end-to-end command (`replay.py`) | Implemented and fixture-tested | `tests/test_ps1_replay.py` |
| Read-only API (`app/api/main.py`) | Implemented and tested | `tests/test_api/test_api.py`; [`app/api/ARCHITECTURE.md`](../api/ARCHITECTURE.md) |
| Offline HTML map (`app/ui/`) | Implemented and tested | `tests/test_ui/test_map.py`; [`app/ui/ARCHITECTURE.md`](../ui/ARCHITECTURE.md) |
| Multi-model detector/router/image reader (`mm/`) | Experimental; **not used by `replay.py`** | `mm/test_mm.py`; [`mm/ARCHITECTURE.md`](mm/ARCHITECTURE.md) |
| Per-source agreement score (`source_trust.py`) | Implemented but **not used** by the forecast model | `tests/test_ps1_input.py` |
| Local wind interpolation (`wind.py`) | Implemented but **not used** by the forecast model | `tests/test_ps1_forecast.py` |
| Synthetic fires and unseen-fire scoring (`synthetic.py`, `forecast_eval.py`) | Implemented and measured (synthetic only, not the shipped weights) | `docs/ps1_blackout/synthetic_scores.json`; `docs/ps1_blackout/README.md` |
| Earlier v1 LightGBM + isotonic experiment (`pipeline.py`, `predict_blind.py`, `robust.py`, etc.) | Implemented experiment; superseded as the main entry point by `replay.py` | `docs/ps1_blackout/reports/` |

**Not built:** a live multi-model router inside `replay.py`, an agent, image input wired into `replay.py`, a Mission 01 trust endpoint in the PS1 API (the Mission 01 trust layer exists separately in `app/risk/trust.py` but is not integrated here), and real blind-scenario accuracy evidence (no blind truth).

## Task and data contract

- 64x64 grid, 100 m cells, 10-minute steps; cell IDs `C0000`-`C4095` row-major in the organizer format.
- Scenarios: `CAL01` (has truth), `BLIND01`, `BLIND02` (no truth). Cutoffs 18/30/42/54/66; horizons 3 steps (30 min) and 6 steps (60 min).
- Only packets with `available_step <= cutoff` may be used. The filter runs before cleaning, so a late duplicate can never displace an earlier packet.
- Input tables are read from `data/ps1/` (git-ignored) or the `--data` folder: `scenario_catalog`, `checkpoints`, `thermal_packets`, `weather_packets`, `terrain`, `resources`, `historical_transitions`, `sensor_sources`, plus optional `calibration_truth` for scoring/training. Reference tables may sit in `core_reference/`.
- The organizer zip (`PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`) is gitignored and not tracked; keep extracted data and `datasets_all.zip` outside Git too.

## Implemented architecture

### Supported path: saved-model replay

```
organizer folder
   │
   ▼
train.load(app/ps1/weights)  ──(missing/fails)──► physics fallback
   │
   ▼
clean.read_tables ──► adapt.adapt (column aliases, units, new sources, smaller grids, missing tables)
   │
   ▼
for each (scenario, cutoff) in checkpoints.csv:
   clean.build_snapshot ──► features.build ──► forecast.predict_snapshot
                                                   ├─ Stage A: Blend → burning_now, affected_now
                                                   ├─ physics simulate → sim_new3, sim_new6
                                                   ├─ Stage B: Blend + isotonic → new_affected_3/6
                                                   ├─ CNN (30% weight) re-ranks forecast cells
                                                   └─ × (1 - affected_now) unless given_unaffected
   │
   ▼
forecast.apply_constraints (rock = 0; new6 ≥ new3; affected ≥ burning)
   │
   ▼
tactical.plan_checkpoint (state carried across checkpoints; cooldown respected)
   │
   ▼
forecasts.csv + crew_plan.csv + run_info.json (+ cells.csv if input cell IDs were remapped)
```

### Module map

| Module | Functions / classes | Role |
|---|---|---|
| `adapt.py` | `adapt(tables)` and `_columns`, `_defaults`, `_units`, `_sources`, `_grid`, `_ignition` | Fits renamed columns, aliases, unit spellings (pct/fraction, km/h/m/s + mph/kt, ft/m), missing optional tables, unknown sensor names (mapped to the 4 trained slots), smaller grid sizes (placed and padded with rock), and estimates a missing ignition cell from readings that had arrived by the first checkpoint. Every change is reported in warnings. |
| `clean.py` | `visible`, `clean_thermal`, `clean_weather`, `clean_terrain`, `read_tables`, `build_snapshot`, `load_snapshot` | Leakage guard and cleaning. Unknown units are reported and dropped, never guessed. `build_snapshot` returns the snapshot contract plus a `report`. |
| `features.py` | `build`, `add_evidence`, `add_simulation`, `fit_ignition`, `burnable` | Builds the feature frame from the cleaned snapshot (prior, assimilation, heat-history evidence features). `burnable` treats `rock` as non-burnable. |
| `models.py` | `Blend`, `MLPBag`, `make_unet`, `fit_cnn`, `predict_cnn`, `FULL`, `QUICK` | `Blend` = 0.5 LightGBM (5-seed bag, 300 trees, 7 leaves) + 0.3 MLP bag + 0.2 ExtraTrees. `MLPBag.predict` uses NumPy so inference is deterministic on CPU. CNN is a 3-level U-Net averaged over seeds. |
| `train.py` | `fit`, `save`, `load`, `check` | Fits Stage A, Stage B, isotonic calibrators, feature quantile scaler and CNN from CAL01 truth; saves `tabular.joblib` + `cnn.pt`; `load` works on CPU. `--check` runs leave-one-cutoff-out scoring. |
| `forecast.py` | `predict_snapshot`, `apply_constraints` | Runs the bundle on any snapshot. Applies the 30% CNN rank-weight to `new_affected_3/6` while keeping the calibrated probability scale. `apply_constraints` clips to [0,1], zeroes rock cells, enforces `new_affected_6 >= new_affected_3` and `affected_now >= burning_now`. Default `new_affected_*` is multiplied by `(1 - affected_now)` once; `given_unaffected=True` returns the conditional probability instead. |
| `tactical.py` | `UnitState`, `start_state`, `footprint`, `arrival_times`, `plan_checkpoint`, `compare_policies`, `evaluate_policies`, `evaluate_synthetic_fires`, `risk_score`, `POLICIES` | Stateful crew planner. A unit starts at its `start_cell`, keeps its position between checkpoints, and rests for `cooldown_min` after arrival. It can act only if it can arrive within 36 minutes of the checkpoint (`ARRIVE_WITHIN_MIN`), and treats the `capacity_cells` nearest target cells. Policies: No Action, Random, Nearest, Greedy (first forecast), Adaptive (replans each checkpoint), and CVaR (replans each checkpoint on 200 independent Bernoulli fire futures sampled from `new_affected_6`; objective = 0.5 × mean saved cells + 0.5 × lower-tail CVaR at alpha 0.9). All policies use the same units, travel/arrival rules, capacity, cooldown and no-double-treatment rule. `python app/ps1/tactical.py --data data/ps1 --out docs/ps1_blackout/outputs/crew_policies.json` re-scores every policy on both physics-only and saved-model forecasts on CAL01; `--synthetic 4` scores the same policies on the held-out synthetic test fires SYN006-009 (synthetic-only). |
| `replay.py` | `read_requests`, `physics_forecast`, `run` | Reads requests from `checkpoints.csv`, loads saved weights, predicts every requested scenario/cutoff, falls back to physics per checkpoint with an explicit reason, runs crew planning, and writes outputs. |
| `synthetic.py` | `fit_spread_rule`, `simulate_fire`, `degrade_sensors`, `add_fire` | Generates synthetic fires from `historical_transitions.csv`, with sensor noise/delay. Used only for synthetic evaluation. |
| `forecast_eval.py` | `score`, `reliability_table`, `evaluate_held_out_fires` | Scores predictions (PR-AUC, Brier, baseline) and reliability bins; trains on some synthetic fires and tests others. When training on several fires, `train.fit` holds out whole fires when building out-of-fold predictions. |
| `source_trust.py` | `source_scores` | Per-source agreement score at one checkpoint using only available readings. **Not passed into the forecast models.** |
| `wind.py` | `local_wind` | Inverse-squared-distance vector interpolation of station wind. **Not used by `predict_snapshot`.** |
| `pipeline.py`, `baseline.py`, `run_cal.py`, `try_assim.py`, `predict_blind.py`, `robust.py`, `crew.py` | Earlier v1 experiments | Preserved experiment scripts for the first LightGBM+isotonic pipeline. They use bare imports and must run from `app/ps1/`. |
| `predict_blind3.py` | Experiment producing `blind_predictions_v3.csv` | Blend v2 + 30% augmented CNN blind predictions. Superseded by the saved-model replay path for running, retained as an experiment record. |
| `predict.py` | **Experiment record only** | Wraps `mm` and `predict_blind3` with a CLI. It hardcodes `CUTOFFS = [18, 30, 42, 54, 66]`, runs only scenarios marked `blind`, and its `cached` mode looks up stored rows. Do not use as the supported command. |
| `mm/` | Detector, registry, router, M5 image reader, plugin shims | Experimental router; not wired into `replay.py`. See [`mm/ARCHITECTURE.md`](mm/ARCHITECTURE.md). |
| `weights/` | `tabular.joblib`, `cnn.pt` | Trained on CAL01 only. Load only trusted repository weight files (joblib can execute code). |

## Inputs and outputs

| Item | Location / format |
|---|---|
| Task input | `data/ps1/` (not tracked) |
| Supported run output | `<out>/forecasts.csv` with `scenario_id`, `cutoff_step`, `cell_id`, `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, `model`; `<out>/crew_plan.csv` with `scenario_id`, `cutoff_step`, `unit_id`, `from_cell`, `target_cell`, `depart_min`, `arrive_min`, `expected_cells`, `treated_cells`, `model`; `<out>/run_info.json` with per-checkpoint `model`, `fallback_reason`, `units_sent`, `warnings`; `<out>/cells.csv` when input cell IDs were remapped |
| Model labels | `model` is `trained_blend` or `physics_fallback`; every row says which ran |
| Saved weights | `app/ps1/weights/tabular.joblib`, `app/ps1/weights/cnn.pt` |
| Experiment outputs | `docs/ps1_blackout/outputs/` (v1, v2, CAL01, crew, robustness); `app/ps1/blind_predictions_v3.csv` (blend v2 + 30% augmented CNN) |
| Canonical reports | `docs/ps1_blackout/reports/{PS1_FULL_REPORT,results,results_explanation,EXPLAINER_MODELS_AND_DATASETS}.md` |

## Commands

```powershell
# Setup (Python 3.12, root requirements.txt)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Supported PS1 command (put organizer CSVs in data/ps1 first)
python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1
python -m uvicorn app.api.main:app

# Score the saved model on CAL01, one checkpoint left out at a time
python app/ps1/train.py --data data/ps1 --check
# Retrain and overwrite weights
python app/ps1/train.py --data data/ps1
# Synthetic unseen-fire evaluation
python app/ps1/forecast_eval.py --data data/ps1 --train 6 --test 4 --out scores.json

# Re-score crew policies on CAL01 (physics-only + saved model, seeds 0-9)
python app/ps1/tactical.py --data data/ps1 --out docs/ps1_blackout/outputs/crew_policies.json
# Crew policies on held-out synthetic test fires SYN006-009 (synthetic-only)
python app/ps1/tactical.py --data data/ps1 --synthetic 4 --out docs/ps1_blackout/outputs/crew_policies_synthetic.json

# Tests (fixtures need no organizer data; some need torch/lightgbm/rasterio/ortools/fastapi)
python -m pytest tests
```

Earlier experiment scripts are run from `app/ps1/` because they use bare imports (e.g. `python pipeline.py`); do not use `python -I`.

## Evidence

### CAL01 experiment records (leave-one-cutoff-out mean PR-AUC; burning / new3 / new6)

| Variant | PR-AUC | Source |
|---|---|---|
| Naive baseline | .177 / .166 / .259 | `docs/ps1_blackout/reports/results.md` |
| Physics prior | .321 / .434 / .602 | same |
| v1 LightGBM + isotonic (`pipeline.py`) | .417 / .448 / .632 | same |
| LightGBM + boost features | .443 / .496 / .648 | same |
| Blend v2 (LightGBM + MLP + ExtraTrees) | .450 / .522 / .666 | same |
| Blend v2 + 30% CNN (seed 0) | .446 / .547 / .698 | `m2_ml_blend/RESULTS.md` |
| Blend v2 + 30% augmented CNN (seed 0) | .448 / .554 / .696 | same; 3-seed mean about .546 / .691 |

Experiment numbers count `new_affected_3/6` only on cells that are truly not yet affected, which uses the truth to select the cells. They are not the default saved-model replay score.

### Saved model (`train.py --check`, CAL01 LOCO)

- `burning_now`: **0.454**; `affected_now`: **0.957**.
- `new_affected_*` depends on the counting mask:

| Counted on | Multiplied by `(1 - affected_now)`? | 30 min | 60 min |
|---|---|---|---|
| Cells truly not affected yet | no (`given_unaffected=True`) | 0.525 | 0.665 |
| Cells truly not affected yet | yes (default) | 0.365 | 0.521 |
| All burnable cells | no | 0.132 | 0.236 |
| All burnable cells | yes (default) | 0.257 | 0.411 |

The organizers have not confirmed the scoring metric or cell mask (`TODO: confirm`). Always quote the mask with the number.

### Crew policies (CAL01, 1,693 newly affected cells, same budget and seeds 0-9)

Source: `docs/ps1_blackout/outputs/crew_policies.json`, produced by:

```powershell
python app/ps1/tactical.py --data data/ps1 --out docs/ps1_blackout/outputs/crew_policies.json
```

Every policy uses the same 6 units, straight-line travel, capacity, cooldown, 36-min arrival window and no double credit. "Reached" = distinct treated cells that truly became newly affected within 60 minutes at the same checkpoint. Random and CVaR are stochastic: values are 10-seed mean (min-max); deterministic policies repeat the same value for every seed. Each table is CAL01 only, which was also used for tuning, so treat all crew numbers as optimistic, not held-out. Crew semantics are our assumptions (organizers allow own crew logic); plans are advice only.

**Physics-only forecasts** (`replay.physics_forecast`, same as replay's fallback):

| Policy | Trips | Cells reached (mean; range over seeds 0-9) |
|---|---|---|
| No action | 0 | 0 |
| Random | 28 | 44.4 (30-61) |
| Nearest first | 28 | 27 |
| Greedy on first forecast only | 20 | 21 |
| Adaptive, replans each checkpoint | 28 | 125 (about 7%) |
| CVaR (200 futures, alpha 0.9, risk weight 0.5) | 28 | 120.8 (108-129) |

**Saved-model forecasts** (`forecast.predict_snapshot`, Blend + 30% CNN from `app/ps1/weights/`):

| Policy | Trips | Cells reached (mean; range over seeds 0-9) |
|---|---|---|
| No action | 0 | 0 |
| Random | 30 | 34.7 (18-57) |
| Nearest first | 30 | 10 |
| Greedy on first forecast only | 30 | 25 |
| Adaptive, replans each checkpoint | 30 | 219 (about 13%) |
| CVaR (200 futures, alpha 0.9, risk weight 0.5) | 30 | 210.6 (199-221) |

Saved-model forecasts on CAL01 are **in-sample/optimistic** because the saved weights were trained and tuned on CAL01; they are useful to check the planner path, not as held-out evidence. The uncertainty-aware CVaR policy is a **negative result** versus Adaptive on both forecast sources (121 vs 125 physics; 211 vs 219 saved model), though it beats Random, Nearest and Greedy. This matches the Mission 01 crew finding that CVaR did not beat greedy. The older v1 greedy result (157 of 1,693 vs 42 random) used a different pipeline and is historical.

**Held-out synthetic fires** (SYN006-009, 1,273 truth cells, synthetic only; `docs/ps1_blackout/outputs/crew_policies_synthetic.json`): Greedy leads with 52 physics / 56 saved-model cells reached; Nearest 40/32, Random 22.6/34.3, Adaptive 30/16, CVaR 27.9 (23-33) / 16.1 (8-21). SYN006 has no new affected cells. This is our simulator on the same terrain, not real-fire evidence; CVaR still does not beat Greedy and nearly ties Adaptive on saved-model but loses on physics. Reach remains low (<5%).

## Tests and verification

- `tests/test_ps1_input.py`: leakage guard, missing vs zero, wrong grid, unknown units, unknown scenario/checkpoint, source scores, adapter invariance, unit aliases, minute rounding, ignition estimation, grid limit.
- `tests/test_ps1_forecast.py`: saved model reproduces predictions, output completeness/range, deleting thermal changes output, renamed scenario uses full model, impossible values removed, no edge wrap, synthetic train/test separation, held-out scoring, simulation consistency, score/reliability, local wind.
- `tests/test_ps1_replay.py`: requested checkpoints used, 4,096 cells, visible fallback, no thermal, no network (socket blocked), smaller grid with own cell names, renamed columns/units/sources, missing optional tables, unknown units reported.
- `tests/test_ps1_tactical.py`: cooldown respected, position carries between checkpoints, capacity, unreachable unit stays, units do not share cells, policies share limits, CVaR prefers a certain target over an equal-mean uncertain target, all modes obey travel/capacity/cooldown/disjoint rules, capacity-zero unit skipped, repeated checkpoints do not double-credit a cell, deterministic seeds, matched-seed evaluation report, unknown-mode validation with/without reachable targets, multi-fire seed aggregation.
- `tests/test_api/test_api.py` and `tests/test_ui/test_map.py` cover the API and map.
- On 22 Dec 2026, after all root requirements (`torch`/`lightgbm`/`rasterio`/`pyarrow`/`ortools`/`fastapi`) were installed, `python -m pytest tests -q -p no:cacheprovider` gave **99 passed** (76.42s, 4 warnings) and `python -m pytest tests/test_ps1_tactical.py -q` gave **15 passed**. Fresh-clone offline run is still reported by the team rather than independently re-run here.

## Known limitations and implementation notes

- **One calibration fire:** every trained score comes from CAL01, which was also used for tuning. The five cutoffs are correlated. Treat scores as optimistic, not held-out evidence.
- **Unseen fires:** measured 22 Dec on synthetic fires only; see `docs/ps1_blackout/README.md`. The fires come from our own simulator on the same terrain, so this is not evidence about real fires.
- **M5 image input is not wired in:** M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored.
- **Router/replay are separate paths:** `replay.py` does not call `mm/`. `mm/plugins.py::m2_blend_cnn` looks up stored rows in `blind_predictions_v3.csv`; it is not a live model. Do not describe the router as live.
- **Not integrated:** `source_trust.source_scores` and `wind.local_wind` are implemented and tested but are not consumed by `features.build`/`forecast.predict_snapshot`.
- **`predict.py` is old:** hardcoded `CUTOFFS`, blind scenarios only, `cached` mode returns stored rows. Use `replay.py`.
- **Blind totals:** blind predicted new-affected totals run 5-35% high versus CAL01 truth; blind truth is unavailable.
- **Input adaptation limits:** grids larger than 64x64 are rejected; new source names are mapped to one of the four trained source slots; unknown units are dropped and reported; missing terrain fields use filled defaults. These are documented behaviours, not silent guesses.
- **Crew assumptions:** straight-line travel, 36-minute arrival window (60% of the 60-minute horizon), capacity footprint, cooldown, and CVaR sampling of 200 independent Bernoulli futures (alpha 0.9, risk weight 0.5). The organizers allow the team's own crew logic (22 Dec answer), but it remains an assumption, and the planner is advice only. CVaR is slower and did not beat Adaptive on CAL01 or Greedy on synthetic fires; both saved-model and physics-only crew scores use the one fire CAL01, which was also used for tuning, so they are optimistic not held-out. Held-out synthetic crew results are synthetic-only and reach stays low.
- **Organizer confirmations:** on 22 Dec 2026 the organizers answered: deadline **24 December 2026**, no fixed input/output format, use provided datasets, own crew logic allowed, core simulation offline; judging areas listed. Still `TODO: confirm`: scoring metric and whether the known ignition cell may be used for blind scenarios. See [`docs/ps1_blackout/ORGANIZER_QUESTIONS.md`](../../docs/ps1_blackout/ORGANIZER_QUESTIONS.md).
- **Older in-folder reports:** `app/ps1/results.md`, `app/ps1/results_explanation.md`, `app/ps1/PS1_FULL_REPORT.md` and `app/ps1/EXPLAINER_MODELS_AND_DATASETS.md` are older pre-22-Dec copies of the v1 experiment record; prefer `docs/ps1_blackout/reports/`.

## History

PS1 task materials arrived in `001ebd2` (2026-12-21). The first implementation and reports arrived in `b1fae33` (2026-12-22), with M2 experiments in `60ed002` and `e397662`, backup in `f32a4ad`, and reorganisation into `docs/ps1_blackout/{reports,pipeline,m1_cellular_automaton,m2_ml_blend,outputs,logs}` in `dab7a7a`. The saved-weight replay, adapter, tactical planner, API, map and `mm` router arrived in `126985a` through `c68f4e5`, with tests; organizer answers and stricter burned-area result in `9085616`; team summary in `3f2b558`. See [`docs/ARCHITECTURE_HISTORY.md`](../../docs/ARCHITECTURE_HISTORY.md).
