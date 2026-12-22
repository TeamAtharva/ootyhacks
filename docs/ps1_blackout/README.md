# PS1 "The Blackout" - Team 0TY141 working folder

Index of everything for problem statement 1. Written for the whole team. Files were moved with `git mv`, so history is kept.

**Canonical status:** `app/ps1/` contains the runnable PS1 entry points. This folder holds the latest reports, experiment scripts, outputs and logs. Files under `pipeline/`, `m1_cellular_automaton/` and `m2_ml_blend/` are retained experiment/backup copies; their original relative paths are documented in each architecture record and several docstrings still refer to the pre-reorganisation layout.

## Folders

| Folder | What is inside |
|---|---|
| (root) | Organizer files: `PS1_THE_BLACKOUT_Participant_Release.pdf`, `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`, `Fireline_Benchmark_Model_Downloads.xlsx`; `requirements.txt` |
| `reports/` | Read first: `PS1_FULL_REPORT.md` (full report), `results.md` + `results_explanation.md` (numbers in plain words), `EXPLAINER_MODELS_AND_DATASETS.md` |
| `pipeline/` | Backup of core code: `clean.py` (dirty-data cleaning), `stages.py` (features, thermal cleaning), `prior.py` (evidence + assimilation), `pipeline.py` (LightGBM + isotonic, leave-one-cutoff-out), `crew.py` (greedy crew plan), `robust.py`, `baseline.py`, `run_cal.py`, `try_assim.py`, `predict_blind.py`, `predict_blind2.py` (blend v2 blind predictions) |
| `m1_cellular_automaton/` | M1 fire-spread simulator tests, tuning, improvements and [`RESULTS.md`](m1_cellular_automaton/RESULTS.md); see [`ARCHITECTURE.md`](m1_cellular_automaton/ARCHITECTURE.md) |
| `m2_ml_blend/` | M2 experiments: LightGBM + MLP + ExtraTrees blend (`m2_blend.py`), boost features (`m2_boost.py`), U-Net CNN (`m2_cnn.py`, `m2_cnn_aug.py`), CNN+blend (`m2_cnn_blend.py`), corruption test (`m2_robust.py`), [`RESULTS.md`](m2_ml_blend/RESULTS.md); see [`ARCHITECTURE.md`](m2_ml_blend/ARCHITECTURE.md) |
| `outputs/` | Predictions and result tables: `blind_predictions.csv`, `blind_predictions_v2.csv`, `cal01_*.csv`, `crew_results.csv`, `robust_results.csv` |
| `logs/` | Raw run logs (cleaning, blind run, crew, corruption levels 1 and 2, CNN runs) |

Component architecture records: [`../../app/ps1/ARCHITECTURE.md`](../../app/ps1/ARCHITECTURE.md), [`../../app/crew/ARCHITECTURE.md`](../../app/crew/ARCHITECTURE.md), [`m1_cellular_automaton/ARCHITECTURE.md`](m1_cellular_automaton/ARCHITECTURE.md), [`m2_ml_blend/ARCHITECTURE.md`](m2_ml_blend/ARCHITECTURE.md). Commit history is in [`../ARCHITECTURE_HISTORY.md`](../ARCHITECTURE_HISTORY.md).

## Data

3 scenarios: `CAL01` (has truth), `BLIND01`, `BLIND02` (no truth). Ignition cell C2015, cutoffs 18/30/42/54/66, horizons 3 and 6 steps. Grid 64x64 at 100 m, 10-minute steps. Only packets with `available_step <= cutoff` may be used.

Data is dirty on purpose: duplicate packets, invalid values (-999, >1), mixed units, source reliability changes. The CSVs are not tracked here; `app/ps1/clean.py` reads them from `data/ps1/` at the repo root, populated from the organizer release (never commit `datasets_all.zip`).

## Headline numbers (CAL01, leave-one-cutoff-out mean PR-AUC; burning / new3 / new6)

| Model | PR |
|---|---|
| naive | .177 / .166 / .259 |
| physics prior | .321 / .434 / .602 |
| v1 LightGBM + isotonic (`app/ps1/pipeline.py`) | .417 / .448 / .632 |
| LightGBM + boost | .443 / .496 / .648 |
| blend v2 (LGBM + MLP + ExtraTrees) | .450 / .522 / .666 |
| blend v2 + 30% CNN | .446 / .547 / .698 |
| blend v2 + 30% CNN (aug) | .448 / .554 / .696 |
| blend v2, light corruption (30% lost / 15% dup / 10% garbage) | .393 / .464 / .632 |
| blend v2, heavy corruption (50% lost / 30% dup / 25% garbage) | .331 / .384 / .585 |
| M1 deterministic / GPU ensemble (new3 / new6 only) | .274/.405 vs .290/.418 |

`affected_now` PR-AUC is .950-.956 for the pipelines above. See `reports/results.md`, `m1_cellular_automaton/RESULTS.md` and `m2_ml_blend/RESULTS.md` for full tables.

## Saved model: scores depend on which cells are counted

The table above comes from experiment scripts that kept no weights. `app/ps1/train.py` now saves the same mix, and `python app/ps1/train.py --check` scores it with one CAL01 checkpoint left out at a time. Mean PR-AUC: burning now 0.454, burnt or burning now 0.957. The two new-fire targets depend on a definition we do not know (`TODO: confirm` with the organizers):

| New-fire score counted on | Forecast multiplied by the chance the cell is not yet affected | 30 min | 60 min |
|---|---|---|---|
| Cells truly not affected yet | no (`given_unaffected=True`) | 0.525 | 0.665 |
| Cells truly not affected yet | yes (default) | 0.365 | 0.521 |
| All burnable cells | no | 0.132 | 0.236 |
| All burnable cells | yes (default) | 0.257 | 0.411 |

The default is what the crew planner needs. CAL01 is one fire and was also used for tuning, so these scores are optimistic. The older mix also ranked only truly unaffected cells, which uses the truth.

## Unseen synthetic fires

Not measured yet. The first full run (`python app/ps1/forecast_eval.py --data data/ps1 --train 6 --test 4 --out scores.json`) had not finished when this was written. Do not claim the model works on unseen fires until these scores are here.

## Crew policies (CAL01, 1,693 newly affected cells)

Physics-only forecasts were used, because the saved weights were trained on CAL01. "Reached" means treated cells that truly became affected within 60 minutes. The organizers allow our own crew logic, so this meaning is our assumption.

| Policy | Trips | Cells reached |
|---|---|---|
| No action | 0 | 0 |
| Random (10 seeds) | 28 | 44 (30 to 61) |
| Nearest first | 28 | 27 |
| Greedy on the first forecast | 20 | 21 |
| Adaptive, replans at each checkpoint | 28 | 125 |

Adaptive reaches about 7% of the newly affected cells. This is one fire.

## Caveats (read before quoting)

- One fire, parameters tuned on it, no true test set: numbers are optimistic.
- LOCO folds come from the same fire and are correlated.
- Blind predicted new-affected totals run 5-35% high versus CAL01 truth; blind truth is unavailable.
- The CNN is not in `blind_predictions_v2.csv` (v2 is the blend without CNN).
- Scoring metric: `TODO: confirm`. Other organizer answers: [ORGANIZER_QUESTIONS.md](ORGANIZER_QUESTIONS.md).
- Crew action semantics are our own assumptions, which the organizers allow.
- Not comparable to published wildfire papers (different scale and task).
- The multi-model router and adapter in `../FINAL_ARCHITECTURE.md` have a first version in `app/ps1/mm`. The replay command does not use it yet.

## Rules

Push only to TeamAtharva repos. Never commit `datasets_all.zip`. No AI attribution lines in commits. Keep the repository private until internal/reference materials and redistribution terms are reviewed.
