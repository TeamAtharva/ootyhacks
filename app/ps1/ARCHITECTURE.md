# `app/ps1` architecture: PS1 "The Blackout" runnable pipeline

This directory is the **runnable PS1 implementation**. One launch command is `python run_demo.py --data data/ps1`; the core entry point is `app/ps1/replay.py`. Reports, experiment scripts, retained outputs and logs are under [`docs/ps1_blackout/`](../../docs/ps1_blackout/README.md).

## Scope and status

| Part | Status | Evidence |
|---|---|---|
| Input adaptation and cleaning (`adapt.py`, `clean.py`) | Implemented and fixture-tested | `tests/test_ps1_input.py`, `tests/test_ps1_replay.py` |
| Saved-weight training and loading (`models.py`, `train.py`, `weights/`) | Implemented and fixture-tested | `tests/test_ps1_forecast.py`; weights `tabular.joblib` (38.1 MB), `cnn.pt` (9.9 MB) |
| Snapshot prediction and output constraints (`features.py`, `forecast.py`) | Implemented and fixture-tested | `tests/test_ps1_forecast.py` |
| Crew planning with position carry-over, cooldown, CVaR policy and reactive-fire counterfactual (`tactical.py`, `synthetic.py`) | Implemented and evaluated on CAL01 + held-out synthetic fires (synthetic only; CVaR negative vs Adaptive/Greedy; controlled-fire one-pass best case) | `tests/test_ps1_tactical.py` (17 passed); `docs/ps1_blackout/outputs/crew_policies.json`; `crew_policies_synthetic.json` |
| Offline end-to-end command (`replay.py`, `top_risk.csv`) | Implemented and fixture-tested (`b2b91ea`) | `tests/test_ps1_replay.py` |
| Result API, ranked top-risk and bounded upload/run (`app/api/main.py`, `app/api/runs.py`) | Implemented and tested (`ac0a593`): read-only result endpoints plus `POST /v1/runs`, `GET /v1/runs/{run_id}`, `/results`, `/map`, `GET /` upload page; no dispatch endpoint | `tests/test_api/test_api.py`, `tests/test_api/test_uploads.py`; [`app/api/ARCHITECTURE.md`](../api/ARCHITECTURE.md) |
| Offline HTML map (`app/ui/`) | Implemented and tested: top-risk panel and served upload/run panel; no external assets | `tests/test_ui/test_map.py`; [`app/ui/ARCHITECTURE.md`](../ui/ARCHITECTURE.md) |
| One launch command (`run_demo.py`) | Implemented | `run_demo.py`; replay, map and API plus labelled earlier-map fallback |
| Multi-model detector/router/image reader (`mm/`) | Experimental; **not used by `replay.py`** | `mm/test_mm.py`; [`mm/ARCHITECTURE.md`](mm/ARCHITECTURE.md) |
| Per-source agreement score (`source_trust.py`) | Measured and **left out**; optional switch, off by default | `tests/test_ps1_input.py`; `docs/ps1_blackout/README.md` |
| Local wind interpolation (`wind.py`) | Measured and **left out**; optional switch, off by default | `tests/test_ps1_forecast.py`; `docs/ps1_blackout/README.md` |
| Synthetic fires and unseen-fire scoring (`synthetic.py`, `forecast_eval.py`) | Implemented and measured (synthetic only, not the shipped weights) | `docs/ps1_blackout/synthetic_scores.json`; `docs/ps1_blackout/README.md` |
| M7 (`neural_spread/`, #25) | Standalone residual U-Net. Three size-controlled synthetic runs cover 30 test fires, plus bounded follow-ups (best OneCycleLR + EMA 0.114469 / 0.207577 spread PR-AUC, still below the +0.020 gate). Registry status is `skip` with no plugin. No shared weights or replay call. | [Protocol](../../docs/ps1_blackout/neural_spread/ARCHITECTURE.md) and [scores](../../docs/ps1_blackout/neural_spread/RESULTS.md) |
| Earlier v1 LightGBM + isotonic experiment (`pipeline.py`, `predict_blind.py`, `robust.py`, etc.) | Implemented experiment; superseded as the main entry point by `replay.py` | `docs/ps1_blackout/reports/` |

**Not built:** a live multi-model router inside `replay.py`, an agent, image input wired into `replay.py`, a Mission 01 trust endpoint in the PS1 API (`/v1/stages` reports `trust` unavailable; `app/risk/trust.py` exists separately), satellite-image fusion in PS1 (isolated `app/vision/` external evidence only), and real blind-scenario accuracy evidence (no blind truth). The ranked top-risk list and bounded upload/run interface are built.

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
forecasts.csv + crew_plan.csv + top_risk.csv (20 per checkpoint) + run_info.json (+ cells.csv if input cell IDs were remapped)
```

### Module map

| Module | Functions / classes | Role |
|---|---|---|
| `ingest.py` | `collect(root, audit=None)`, `fill_required` | Unpacks zips and workbooks, extracts PDF/delimited/JSON/Parquet tables and heat images, recognises table roles by file name or column signatures, and optionally records a file audit for the UI. No learned classifier. |
| `analysis.py` | `build`, `routing` | Turns the ingest audit, adapted-table counts and fixed model weights into the plain-language `analysis.json` shown by the Fireline UI. It never computes scores or changes predictions. |
| `adapt.py` | `adapt(tables)` and `_columns`, `_defaults`, `_units`, `_sources`, `_grid`, `_ignition` | Fits renamed columns, aliases, unit spellings (pct/fraction, km/h/m/s + mph/kt, ft/m), missing optional tables, unknown sensor names (mapped to the 4 trained slots), smaller grid sizes (placed and padded with rock), and estimates a missing ignition cell from readings that had arrived by the first checkpoint. Every change is reported in warnings. |
| `clean.py` | `visible`, `clean_thermal`, `clean_weather`, `clean_terrain`, `read_tables`, `build_snapshot`, `load_snapshot` | Leakage guard and cleaning. Unknown units are reported and dropped, never guessed. `build_snapshot` returns the snapshot contract plus a `report`. |
| `features.py` | `build`, `add_evidence`, `add_simulation`, `fit_ignition`, `burnable` | Builds the feature frame from the cleaned snapshot (prior, assimilation, heat-history evidence features). `burnable` treats `rock` as non-burnable. |
| `models.py` | `Blend`, `MLPBag`, `make_unet`, `fit_cnn`, `predict_cnn`, `FULL`, `QUICK` | `Blend` = 0.5 LightGBM (5-seed bag, 300 trees, 7 leaves) + 0.3 MLP bag + 0.2 ExtraTrees. `MLPBag.predict` uses NumPy so inference is deterministic on CPU. CNN is a 3-level U-Net averaged over seeds. |
| `train.py` | `fit`, `save`, `load`, `check` | Fits Stage A, Stage B, isotonic calibrators, feature quantile scaler and CNN from CAL01 truth; saves `tabular.joblib` + `cnn.pt`; `load` works on CPU. `--check` runs leave-one-cutoff-out scoring. `save` also writes `MANIFEST.json` (package versions, git commit, SHA-256 of the training CSVs); `load` compares the installed versions with it, warns on any mismatch and stores the text in `bundle["warnings"]`. `replay.py` does not copy that text into `run_info.json` yet. |
| `forecast.py` | `predict_snapshot`, `apply_constraints` | Runs the bundle on any snapshot. Applies the 30% CNN rank-weight to `new_affected_3/6` while keeping the calibrated probability scale. `apply_constraints` clips to [0,1], zeroes rock cells, enforces `new_affected_6 >= new_affected_3` and `affected_now >= burning_now`. Default `new_affected_*` is multiplied by `(1 - affected_now)` once; `given_unaffected=True` returns the conditional probability instead. Calibration of `burning_now`/`affected_now` exists but is off by default (measured, not kept). |
| `tactical.py` | `UnitState`, `start_state`, `footprint`, `arrival_times`, `plan_checkpoint`, `compare_policies`, `evaluate_policies`, `evaluate_synthetic_fires`, `risk_score`, `POLICIES`, `EXPERIMENTAL_POLICIES` | Stateful crew planner. A unit starts at its `start_cell`, keeps its position between checkpoints, and rests for `cooldown_min` after arrival. It can act only if it can arrive within 36 minutes of the checkpoint (`ARRIVE_WITHIN_MIN`), and treats the `capacity_cells` nearest target cells. Policies: No Action, Random, Nearest, Greedy (first forecast), Adaptive (replans each checkpoint), and CVaR (replans each checkpoint on 200 independent Bernoulli fire futures sampled from `new_affected_6`; objective = 0.5 × mean saved cells + 0.5 × lower-tail CVaR at alpha 0.9). All policies use the same units, travel/arrival rules, capacity, cooldown and no-double-treatment rule. Metrics per policy/seed: `dispatches`, `treatment_dispatches`, `units_used`, `cells_treated` (distinct), `cell_treatments`, `cells_reached`, `travel_distance_m` (straight-line). Experimental variants `Adaptive+Stage` (reposition when no target reachable) and `Adaptive+Urgency` (discount by arrival wait) are reported separately under `policy_improvements`. `python app/ps1/tactical.py --data data/ps1 --out docs/ps1_blackout/outputs/crew_policies.json` re-scores every policy on both physics-only and saved-model forecasts on CAL01 (controlled burned cells/containment marked unavailable because CAL01 has only checkpoint snapshots); `--synthetic 4` scores the same policies on held-out synthetic test fires SYN006-009 (synthetic-only) and runs a one-pass controlled-fire counterfactual by feeding treatment times into `synthetic.simulate_fire`, reporting burned cells/area, saved cells, containment time, units used, reach and travel distance. |
| `replay.py` | `read_requests`, `physics_forecast`, `run` | Reads requests from `checkpoints.csv`, loads saved weights, predicts every requested scenario/cutoff, falls back to physics per checkpoint with an explicit reason, runs crew planning, and writes `forecasts.csv`, `crew_plan.csv`, `top_risk.csv` (top 20 by 60-minute new-fire probability with rank, position, probabilities, model and assigned unit), `run_info.json`, `trace.json` and `analysis.json` (file audit, dataset profile and fixed weighting explanation; never changes the forecast). |
| `explain.py` | `pack`, `checkpoint`, `feature_gain` | Packs ensemble member outputs for all four targets, calibrated/U-Net stages for future spread, guard counts and crew trace choices of one checkpoint into `trace.json`. |
| `../api/runs.py` | `RunManager` and upload/run helpers | Nucleus of the upload/run interface: validates uploaded file names/extensions/sizes and concurrency, starts `replay.py` in a background process, then builds `map.html`; status/results/map are served by `app/api/main.py` at `/v1/runs`, `/v1/runs/{run_id}`, `/results`, `/map` and the offline upload page at `/`. No dispatch endpoint. |
| `synthetic.py` | `fit_spread_rule`, `simulate_fire`, `degrade_sensors`, `add_fire` | Generates synthetic fires from `historical_transitions.csv`, with sensor noise/delay. Used only for synthetic evaluation. `simulate_fire(..., treated=None, return_trace=False)` accepts treated cells with treatment minutes (Option A: a treated cell cannot ignite in steps ending strictly after its treatment time; RNG draws unchanged when no cells are treated, so same-seed output is identical) and can return a trace with burned cells/area (1 ha per 100 m cell) and containment time (first step with zero burning cells; null if still burning at horizon). |
| `forecast_eval.py` | `score`, `reliability_table`, `evaluate_held_out_fires` | Scores predictions (PR-AUC, Brier, baseline) and reliability bins; trains on some synthetic fires and tests others. When training on several fires, `train.fit` holds out whole fires when building out-of-fold predictions. |
| `source_trust.py` | `source_scores` | Per-source agreement score at one checkpoint using only available readings. **Not used by the shipped model.** `features.build(..., use=("trust",))` adds it for experiments. |
| `wind.py` | `local_wind` | Inverse-squared-distance vector interpolation of station wind. **Not used by the shipped model.** `features.build(..., use=("wind",))` adds it for experiments. |
| `pipeline.py`, `baseline.py`, `run_cal.py`, `try_assim.py`, `predict_blind.py`, `robust.py`, `crew.py` | Earlier v1 experiments | Preserved experiment scripts for the first LightGBM+isotonic pipeline. They use bare imports and must run from `app/ps1/`. |
| `predict_blind3.py` | Experiment producing `blind_predictions_v3.csv` | Blend v2 + 30% augmented CNN blind predictions. Superseded by the saved-model replay path for running, retained as an experiment record. |
| `predict.py` | **Experiment record only** | Wraps `mm` and `predict_blind3` with a CLI. It hardcodes `CUTOFFS = [18, 30, 42, 54, 66]`, runs only scenarios marked `blind`, and its `cached` mode looks up stored rows. Do not use as the supported command. |
| `mm/` | Detector, registry, router, M5 image reader, plugin shims | Experimental router; not wired into `replay.py`. See [`mm/ARCHITECTURE.md`](mm/ARCHITECTURE.md). |
| `weights/` | `tabular.joblib`, `cnn.pt` | Trained on CAL01 only. Load only trusted repository weight files (joblib can execute code). |

## Inputs and outputs

| Item | Location / format |
|---|---|
| Task input | `data/ps1/` (not tracked) |
| Supported run output | `<out>/forecasts.csv` with `scenario_id`, `cutoff_step`, `cell_id`, `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, `model`; `<out>/crew_plan.csv` with `scenario_id`, `cutoff_step`, `unit_id`, `from_cell`, `target_cell`, `depart_min`, `arrive_min`, `expected_cells`, `treated_cells`, `model`; `<out>/top_risk.csv` with `scenario_id`, `cutoff_step`, `rank`, `cell_id`, `row`, `col`, four probabilities, `model`, `assigned_unit` (20 rows per checkpoint); `<out>/run_info.json` with per-checkpoint `model`, `fallback_reason`, `units_sent`, `warnings`; `<out>/analysis.json` with the file audit, dataset profile and fixed weighting; `<out>/cells.csv` when input cell IDs were remapped |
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

# One launch command (put organizer CSVs in data/ps1 first)
python run_demo.py --data data/ps1
# Core stages can also be run separately; replay writes top_risk.csv as well
python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1
python -m uvicorn app.api.main:app  # result API + upload/run page at /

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

Every policy uses the same 6 units, straight-line travel, capacity, cooldown, 36-min arrival window and no double credit. "Reached" = distinct treated cells that truly became newly affected within 60 minutes at the same checkpoint. Random and CVaR are stochastic: values are 10-seed mean (min-max); deterministic policies repeat the same value for every seed. Each table is CAL01 only, which was also used for tuning, so treat all crew numbers as optimistic, not held-out. Crew semantics are our assumptions (organizers allow own crew logic); plans are advice only. Outputs also report `cells_treated` (distinct cells treated), `units_used`, `treatment_dispatches`/`dispatches`, and `travel_distance_m` (sum of straight-line from->target distances; road routing is not in the organizer inputs). CAL01 has only five checkpoint truth snapshots and no counterfactual spread model, so policy-specific `burned_cells`/`burned_area_ha`/`containment_time_min` are **not defined on CAL01** and are marked unavailable in the JSON; `observed_truth` reports the observed 2,920 affected cells (2,920 ha) at cutoff 66 for context only.

**Physics-only forecasts** (`replay.physics_forecast`, same as replay's fallback):

| Policy | Trips | Units used | Cells treated (distinct) | Travel km | Cells reached (mean; range over seeds 0-9) |
|---|---|---|---|---|---|
| No action | 0 | 0 | 0 | 0.0 | 0 |
| Random | 28 | 6 | 252.8 | 54.0 | 44.4 (30-61) |
| Nearest first | 28 | 6 | 111 | 16.4 | 27 |
| Greedy on first forecast only | 20 | 4 | 62 | 16.5 | 21 |
| Adaptive, replans each checkpoint | 28 | 6 | 268 | 57.8 | 125 (about 7%) |
| CVaR (200 futures, alpha 0.9, risk weight 0.5) | 28 | 6 | 268.2 | 57.0 | 120.8 (108-129) |

**Saved-model forecasts** (`forecast.predict_snapshot`, Blend + 30% CNN from `app/ps1/weights/`):

| Policy | Trips | Units used | Cells treated (distinct) | Travel km | Cells reached (mean; range over seeds 0-9) |
|---|---|---|---|---|---|
| No action | 0 | 0 | 0 | 0.0 | 0 |
| Random | 30 | 6 | 275.6 | 56.3 | 34.7 (18-57) |
| Nearest first | 30 | 6 | 75 | 2.6 | 10 |
| Greedy on first forecast only | 30 | 6 | 109 | 29.2 | 25 |
| Adaptive, replans each checkpoint | 30 | 6 | 286 | 59.7 | 219 (about 13%) |
| CVaR (200 futures, alpha 0.9, risk weight 0.5) | 30 | 6 | 285.8 | 59.0 | 210.6 (199-221) |

Saved-model forecasts on CAL01 are **in-sample/optimistic** because the saved weights were trained and tuned on CAL01; they are useful to check the planner path, not as held-out evidence. The uncertainty-aware CVaR policy is a **negative result** versus Adaptive on both forecast sources (121 vs 125 physics; 211 vs 219 saved model), though it beats Random, Nearest and Greedy. This matches the Mission 01 crew finding that CVaR did not beat greedy. The older v1 greedy result (157 of 1,693 vs 42 random) used a different pipeline and is historical.

**Why reach is low (CAL01 physics):** Adaptive treats 268 distinct cells out of 1,693 truth cells (15.8% before any forecast error), so an oracle over the same budget could not exceed about 16% reach; 125 of those 268 treated cells were truly affected (~47% hit precision). The 28 trips are near the 30 unit-checkpoint maximum (6 units x 5 checkpoints); cooldown and the 36-min arrival window further limit trips. Low reach is therefore both a small action budget relative to the fire footprint and imperfect forecast ranking, not just policy choice.

**Reasoned improvements (kept separate in `policy_improvements`):** `Adaptive+Stage` lets an idle unit move up to the same 36-min window toward the highest-probability cell when no target is reachable (no treatment, no cooldown). On CAL01 it adds the two missing trips and raises physics reach 125 -> 132 (+7, 7.8%) and travel 57.8 -> 63.9 km, and ties Adaptive on the saved model (219, 59.7 km). `Adaptive+Urgency` discounts footprint probability by arrival wait; it is a **negative result** on both sources (physics 97 vs 125, saved model 165 vs 219, with travel 33.2/27.9 km). Neither beats the capacity upper bound; no tuning was done on CAL01 beyond these two pre-specified variants.

**Held-out synthetic fires** (SYN006-009, 1,273 truth cells, synthetic only; `docs/ps1_blackout/outputs/crew_policies_synthetic.json`): reach is unchanged from the 22 Dec run: Greedy leads with 52 physics / 56 saved-model cells reached; Nearest 40/32, Random 22.6 (8-44) / 34.3 (20-45), Adaptive 30/16, CVaR 27.9 (23-33) / 16.1 (8-21). SYN006 has no new affected cells. New metrics (10-seed mean): Adaptive treats 883 distinct cells across 4 fires with 24 unit-fire deployments (6 units per fire) and 183.5 km straight-line physics travel (saved model: 958 treated, 194.2 km); Greedy treats 179/237 cells with 13/14 deployments and 47.0/52.1 km. Experimental variants: `Adaptive+Stage` reach 34 physics / 19 saved (trips 120, the full 4 fires x 6 units x 5 max; travel 232.9/233.6 km); `Adaptive+Urgency` reach 23/25 (negative on physics, still far below Greedy saved).

**Controlled-fire counterfactual (synthetic only, Option A best case, one-pass plans from baseline forecasts, 720-min horizon):** baseline No Action burns 2,468 cells (2,468 ha at 1 ha/cell; SYN006 1, SYN007 1,331, SYN008 675, SYN009 461). Three of four fires are still burning at the horizon under every policy, so aggregate `containment_time_min` is **null** for every policy (only SYN006 is contained, at 10 min, for all policies); containment does not discriminate policies within this horizon. Cells burned (mean; range over seeds 0-9) and saved cells vs No Action:

| Policy | Physics-only burned (saved vs No Action) | Saved-model burned (saved vs No Action) |
|---|---|---|
| No Action | 2,468 (0) | 2,468 (0) |
| Random | 2,086.7 (1850-2234); 381.3 saved | 2,093.1 (1936-2212); 374.9 saved |
| Nearest | 2,258; 210 saved | 2,399; 69 saved |
| Greedy | 1,994; 474 saved | 1,996; 472 saved |
| Adaptive | 1,950; 518 saved | 1,989; 479 saved |
| CVaR | 1,937.9 (1845-2023); 530.1 saved | 1,940.7 (1838-2028); 527.3 saved |
| Adaptive+Stage | 1,824; 644 saved | 1,834; 634 saved |
| Adaptive+Urgency | 2,017; 451 saved | 1,918; 550 saved |

Deterministic policies have zero seed spread by construction; Random and CVaR vary via their policy RNG; per-fire burned means are in the JSON. Note CVaR has the lowest burned cells among the six standard policies on both forecast sources even though its reach is lower, while `Adaptive+Stage` gives the best burned and reach result here. All are synthetic best-case one-pass results, not real-fire evidence.

## Tests and verification

- `tests/test_ps1_input.py`: leakage guard, missing vs zero, wrong grid, unknown units, unknown scenario/checkpoint, source scores, adapter invariance, unit aliases, minute rounding, ignition estimation, grid limit.
- `tests/test_ps1_forecast.py`: saved model reproduces predictions, output completeness/range, deleting thermal changes output, renamed scenario uses full model, impossible values removed, no edge wrap, synthetic train/test separation, held-out scoring, simulation consistency, score/reliability, local wind.
- `tests/test_ps1_replay.py`: requested checkpoints used, 4,096 cells, visible fallback, no thermal, no network (socket blocked), smaller grid with own cell names, renamed columns/units/sources, missing optional tables, unknown units reported.
- `tests/test_ps1_tactical.py`: cooldown respected, position carries between checkpoints, capacity, unreachable unit stays, units do not share cells, policies share limits, CVaR prefers a certain target over an equal-mean uncertain target, all modes obey travel/capacity/cooldown/disjoint rules, capacity-zero unit skipped, repeated checkpoints do not double-credit a cell, deterministic seeds, matched-seed evaluation report with new metrics, unknown-mode validation with/without reachable targets, staging moves without treating when no target is reachable, `simulate_fire` treated-cell Option A and identical no-treatment output, multi-fire seed aggregation.
- `tests/test_api/test_api.py`, `tests/test_api/test_uploads.py` and `tests/test_ui/test_map.py` cover the API, bounded upload/run flow and map (including top-risk rows and no external assets).
- In the pinned `.venv` on 23 Dec 2026, `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)** and plain collection gave **232 tests collected in 4.08s** (`pytest.ini`); `tests/test_ps1_tactical.py` has **17 passed**. Earlier 101/129 counts are historical. Fresh-clone offline run: a fresh clone ran `run_demo.py` on 23 Dec with no GPU and outside connections blocked for the program, on the same computer: all 15 checkpoints `trained_blend`, API answering after 51 s, map drawn with no internet.

## Known limitations and implementation notes

- **One calibration fire:** every trained score comes from CAL01, which was also used for tuning. The five cutoffs are correlated. Treat scores as optimistic, not held-out evidence.
- **Unseen fires:** measured 22 Dec on synthetic fires only; see `docs/ps1_blackout/README.md`. The fires come from our own simulator on the same terrain, so this is not evidence about real fires.
- **M5 image input is not wired in:** M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored. No unfinished model is required before submission: M1, M2 and M6 run the full demo; M3/M4/FirePFN/M7 are `skip` and Wildfire-FM was rejected (see [`AUDIT.md`](../../docs/team/AUDIT.md#model-decisions-for-the-submission-team-status-tables-reconciled-with-this-checkout)).
- **#18 satellite images are future work for PS1:** an isolated `app/vision/` experiment evaluates external NDWS/MODIS data (28 tests) and is not used by the PS1 forecast or crew plan, never PS1/CAL01 evidence; see [`docs/COMPUTER_VISION_PLAN.md`](../../docs/COMPUTER_VISION_PLAN.md) and [`docs/vision/README.md`](../../docs/vision/README.md).
- **Router/replay are separate paths:** `replay.py` does not call `mm/`. `mm/plugins.py::m2_blend_cnn` looks up stored rows in `blind_predictions_v3.csv`; it is not a live model. Do not describe the router as live.
- **Measured and left out:** source trust, local wind and calibration did not meet the keep rules on 23 Dec 2026, so the shipped model does not use them. Numbers: `docs/ps1_blackout/README.md`.
- **`predict.py` is old:** hardcoded `CUTOFFS`, blind scenarios only, `cached` mode returns stored rows. Use `replay.py`.
- **Blind totals:** blind predicted new-affected totals run 5-35% high versus CAL01 truth; blind truth is unavailable.
- **Input adaptation limits:** grids larger than 64x64 are rejected; new source names are mapped to one of the four trained source slots; unknown units are dropped and reported; missing terrain fields use filled defaults. These are documented behaviours, not silent guesses.
- **Crew assumptions:** straight-line travel, 36-minute arrival window (60% of the 60-minute horizon), capacity footprint, cooldown, and CVaR sampling of 200 independent Bernoulli futures (alpha 0.9, risk weight 0.5). The organizers allow the team's own crew logic (22 Dec answer), but it remains an assumption, and the planner is advice only. CVaR is slower and did not beat Adaptive on CAL01 or Greedy on synthetic fires; both saved-model and physics-only crew scores use the one fire CAL01, which was also used for tuning, so they are optimistic not held-out. Held-out synthetic crew results are synthetic-only and reach stays low. Controlled-fire burned area and containment come from a **one-pass best-case counterfactual**: plans use baseline forecasts (not replanned on the mitigated fire), treated cells cannot ignite at all after treatment (no partial effectiveness), travel distance is straight-line only (no road data), and containment is natural burn-out to zero burning cells within the 720-min simulation horizon (null if still burning). CAL01 cannot be re-simulated from its five checkpoint snapshots, so burned/containment are unavailable there. No fuel, water, cost or injury data exist in the organizer inputs, so those resource quantities cannot be computed.
- **Organizer confirmations:** on 22 Dec 2026 the organizers answered: deadline **24 December 2026**, no fixed input/output format, use provided datasets, own crew logic allowed, core simulation offline; judging areas listed. Still `TODO: confirm`: scoring metric and whether the known ignition cell may be used for blind scenarios. See [`docs/ps1_blackout/ORGANIZER_QUESTIONS.md`](../../docs/ps1_blackout/ORGANIZER_QUESTIONS.md).
- **Older in-folder reports:** `app/ps1/results.md`, `app/ps1/results_explanation.md`, `app/ps1/PS1_FULL_REPORT.md` and `app/ps1/EXPLAINER_MODELS_AND_DATASETS.md` are older pre-22-Dec copies of the v1 experiment record; prefer `docs/ps1_blackout/reports/`.

## History

PS1 task materials arrived in `001ebd2` (2026-12-21). The first implementation and reports arrived in `b1fae33` (2026-12-22), with M2 experiments in `60ed002` and `e397662`, backup in `f32a4ad`, and reorganisation into `docs/ps1_blackout/{reports,pipeline,m1_cellular_automaton,m2_ml_blend,outputs,logs}` in `dab7a7a`. The saved-weight replay, adapter, tactical planner, API, map and `mm` router arrived in `126985a` through `c68f4e5`, with tests; organizer answers and stricter burned-area result in `9085616`; team summary in `3f2b558`. On 23 Dec, `b2b91ea` added `top_risk.csv`, `ac0a593` added the bounded upload/run interface and offline upload panel, and `50fd6f4` added `eval/grounded/` (#23). See [`docs/ARCHITECTURE_HISTORY.md`](../../docs/ARCHITECTURE_HISTORY.md).
