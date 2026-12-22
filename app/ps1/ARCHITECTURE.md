# `app/ps1` architecture: PS1 "The Blackout" trust-first pipeline

This is the runnable PS1 implementation. Reports and experiment copies are under `docs/ps1_blackout/`.

## Scope and status

Implemented and run on the PS1 grid: cleaning and leakage guard, sensor/evidence features, physics prior, gated thermal assimilation, LightGBM Stage A beliefs, CA spread and LightGBM Stage B forecast correction, cross-fitted isotonic calibration, greedy crew placement, blind prediction and corruption test.

The later M1 GPU ensemble and M2 blend/CNN experiments are **not** integrated into this pipeline entry point; they live under `docs/ps1_blackout/m1_cellular_automaton/` and `docs/ps1_blackout/m2_ml_blend/`. The proposed multi-model router/adapter (`docs/FINAL_ARCHITECTURE.md`) is not built.

## Task and data contract

- 64x64 grid, 100 m cells, 10-minute steps; cell IDs `C0000`-`C4095` row-major.
- Scenarios: `CAL01` with truth; `BLIND01`, `BLIND02` without truth. Cutoffs 18/30/42/54/66; targets at 3 and 6 steps.
- Only packets with `available_step <= cutoff` may be used (`clean.visible`).
- Input CSVs are read from `REPO/data/ps1/` (`load()` falls back to `core_reference/` for reference tables). That directory is git-ignored and is **not populated in this checkout**; data must come from the organizer release then be handled per organizer rules (never commit `datasets_all.zip`).
- Raw inputs include `thermal_packets.csv`, `weather_packets.csv`, `sensor_sources.csv`, `checkpoints.csv`, `scenario_catalog.csv`, `calibration_truth.csv`, `core_reference/{terrain,weather,resources,historical_transitions}.csv`.

## Module flow

| Module | Role | Outputs |
|---|---|---|
| `clean.py` | Convert pct/kmh/feet, drop invalid rows, dedupe, `visible()` guard | Cleaned DataFrames |
| `stages.py` | Sensor source/time-window features, wind convention, ignition model on historical transitions (`pair_probs`), deterministic noisy-OR `simulate` | Stage A features, pair probabilities, calibrated spread forecasts |
| `prior.py` | Physics prior from known ignition cell C2015 with visible wind; gated thermal assimilation (`prior_assim`, default w=0.6, threshold=0.5, radius=2) | Prior/assimilated belief grids |
| `pipeline.py` | Builds features/prior per cutoff; fits Stage A LightGBM (`fit`, 200 trees, lr .04, 15 leaves, seed 0); simulates forward; fits Stage B correction; leave-one-cutoff-out with inner OOF beliefs and isotonic calibration | `cal01_preds.csv`, `cal01_results.csv` in working directory |
| `baseline.py` | Visible sensor-feature-only LightGBM comparison | Stdout metrics |
| `run_cal.py` | Stage-A belief + simulator rate/stay sweep | Stdout metrics |
| `try_assim.py` | Assimilation hyperparameter sweep | Stdout metrics |
| `predict_blind.py` | Fits on all CAL01 cutoffs, predicts BLIND01/02 at every cutoff, masks already-affected cells; isotonic calibration | `blind_predictions.csv` |
| `crew.py` | Greedy placement of 6 units given risk grid and resource capacities; also scores CAL01 LOCO predictions | `crew_results.csv` |
| `robust.py` | Wraps `clean_thermal` with 30% packet loss, 15% duplicates, 10% garbage and reruns `pipeline.main()` | Stdout/corruption results |
| `predict_blind2.py` (backup only, `docs/ps1_blackout/pipeline/`) | Blend-v2 blind predictions with boost features | `docs/ps1_blackout/outputs/blind_predictions_v2.csv` |

## Inputs and outputs

| Item | Location |
|---|---|
| Task input | `data/ps1/` (not tracked; supplied via organizer zip) |
| Baseline outputs | `cal01_preds.csv`, `cal01_results.csv`, `blind_predictions.csv`, `crew_results.csv`, `robust_results.csv` |
| Canonical updated outputs | `docs/ps1_blackout/outputs/` (`blind_predictions.csv`, `blind_predictions_v2.csv`, `cal01_*.csv`, `crew_results.csv`, `robust_results.csv`) |
| Canonical reports | `docs/ps1_blackout/reports/{PS1_FULL_REPORT,results,results_explanation,EXPLAINER_MODELS_AND_DATASETS}.md` |

Output rows include one row per cell/cutoff/target for CAL01 predictions and 40,960 blind rows for two scenarios × five cutoffs × 4,096 cells.

## Commands

The modules use bare local imports (`from stages import ...`), so run them from `app/ps1/` (not via `python -m app.ps1.pipeline`). Do not use `python -I`.

```powershell
cd app\ps1
python clean.py                  # using global Python in this checkout; activate the project venv with dependencies
python pipeline.py               # CAL01 leave-one-cutoff-out
python baseline.py               # sensor-feature baseline
python predict_blind.py          # blind predictions v1
python crew.py                   # crew score
python robust.py                 # corruption test
```

Outputs written by these commands land in `app/ps1/` and can overwrite older retained copies; the canonical 22 Dec outputs and reports are archived under `docs/ps1_blackout/`.

The scripts currently require `lightgbm`, `scikit-learn`, `pandas`, `numpy`, `scipy`, and for experiments `torch`/`ortools` as applicable. Raw PS1 CSVs are not present in this checkout.

## Canonical evidence (CAL01, leave-one-cutoff-out PR-AUC)

Latest retained numbers (burning_now / new_affected_3 / new_affected_6), from `docs/ps1_blackout/README.md` and `reports/`:

| Variant | PR-AUC |
|---|---|
| Naive | .177 / .166 / .259 |
| Physics prior | .321 / .434 / .602 |
| v1 LightGBM + isotonic (`app/ps1/pipeline.py`) | .417 / .448 / .632 |
| + boost features | .443 / .496 / .648 |
| Blend v2 (LightGBM + MLP + ExtraTrees) | .450 / .522 / .666 |
| Blend v2 + 30% CNN | .446 / .547 / .698 |
| Blend v2 + 30% augmented CNN | .448 / .554 / .696 |
| Blend v2, light corruption | .393 / .464 / .632 |
| Blend v2, heavy corruption | .331 / .384 / .585 |

`affected_now` PR-AUC is about .954-.956 across these models. M1 GPU ensemble alone is .290 / .418 on new3/new6; see its `RESULTS.md`.

## Caveats and limitations

- One calibration fire (`CAL01`), parameters tuned on it, correlated leave-one-cutoff-out folds; no true held-out test set.
- Blind truth is unavailable; blind predicted new-affected totals run 5-35% high against CAL01 truth.
- Ignition cell is fixed at C2015 in `pipeline.py`/`predict_blind.py`; a different start breaks the prior.
- Crew action rules are assumed (`TODO: confirm`); the planner scores placement, not suppression.
- Official metric/output format/deadline are unconfirmed (`TODO: confirm`).
- CNN is not in `blind_predictions_v2.csv`; blend/CNN results are experimental scripts outside this package.
- No agent/UI/adapter/router exists.
- `results.md`, `PS1_FULL_REPORT.md`, `results_explanation.md`, `EXPLAINER_MODELS_AND_DATASETS.md` inside `app/ps1/` are older pre-22-Dec copies; prefer `docs/ps1_blackout/reports/`.

## Planned changes (not built)

`load_snapshot` -> `predict_snapshot` (saved weights) -> `apply_constraints` -> `plan_checkpoint` -> output files, all run by `replay.py`. New placeholder files: `train.py`, `forecast.py`, `forecast_eval.py`, `synthetic.py`, `wind.py`, `source_trust.py`, `tactical.py`, `replay.py`. Owners and contracts: [ONBOARDING.md section 4](../../ONBOARDING.md#4-ps1-implementation-plan-who-builds-what).

## History

PS1 task materials arrived in `001ebd2` (2026-12-21). The implementation and reports arrived in `b1fae33` (2026-12-22), with M2 experiments in `60ed002`, `e397662`, backup in `f32a4ad`, and reorganisation into `docs/ps1_blackout/{reports,pipeline,m1_cellular_automaton,m2_ml_blend,outputs,logs}` in `dab7a7a`. See `docs/ARCHITECTURE_HISTORY.md`.
