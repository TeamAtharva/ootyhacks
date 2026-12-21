# PS1 "The Blackout" - Team 0TY141 working folder

Index of everything for problem statement 1. Written for the whole team. Files were moved with `git mv`, so history is kept.
Scripts here are a **backup copy**. In the main working repo they run from `app/ps1` (paths like `../../m2` assume that layout), not from this folder.

## Folders
| Folder | What is inside |
|---|---|
| (root) | Organizer files: `PS1_THE_BLACKOUT_Participant_Release.pdf`, `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`, `Fireline_Benchmark_Model_Downloads.xlsx`; `requirements.txt` |
| `reports/` | Read first: `PS1_FULL_REPORT.md` (full report), `results.md` + `results_explanation.md` (numbers in plain words), `EXPLAINER_MODELS_AND_DATASETS.md` |
| `pipeline/` | Core code: `clean.py` (dirty-data cleaning), `stages.py` (features, thermal cleaning), `prior.py` (evidence + assimilation), `pipeline.py` (LightGBM + isotonic, leave-one-cutoff-out), `crew.py` (greedy crew plan), `robust.py`, `baseline.py`, `run_cal.py`, `try_assim.py`, `predict_blind.py`, `predict_blind2.py` (blend v2 blind predictions) |
| `m1_cellular_automaton/` | M1 fire-spread simulator tests, tuning and `RESULTS.md` |
| `m2_ml_blend/` | M2 models: LightGBM + MLP + ExtraTrees blend (`m2_blend.py`), boost features (`m2_boost.py`), U-Net CNN (`m2_cnn.py`, `m2_cnn_aug.py`), CNN+blend test (`m2_cnn_blend.py`), corruption test (`m2_robust.py`), `RESULTS.md` |
| `outputs/` | Predictions and result tables: `blind_predictions.csv`, `blind_predictions_v2.csv`, `cal01_*.csv`, `crew_results.csv`, `robust_results.csv` |
| `logs/` | Raw run logs (cleaning, blind run, crew, corruption levels 1 and 2, CNN runs) |

## Data
3 scenarios: `CAL01` (has truth), `BLIND01`, `BLIND02` (no truth). Ignition cell C2015, cutoffs 18/30/42/54/66, horizons 3 and 6 steps.
Data is dirty on purpose: duplicate packets, invalid values (-999, >1), mixed units, source reliability changes.

## Headline numbers (CAL01, leave-one-cutoff-out mean PR-AUC; burning / new3 / new6)
| Model | PR |
|---|---|
| naive | .177 / .166 / .259 |
| LightGBM + boost | .443 / .496 / .648 |
| blend v2 | .450 / .522 / .666 |
| blend v2 + 30% CNN (aug) | .448 / .554 / .696 |
| blend v2, 30% lost / 15% dup / 10% garbage | .393 / .464 / .632 |
| blend v2, 50% lost / 30% dup / 25% garbage | .331 / .384 / .585 |

## Caveats (read before quoting)
- One fire, parameters tuned on it, no true test set: numbers are optimistic.
- Blind predicted new-affected totals run 5-35% high versus CAL01 truth.
- The CNN is not yet in `blind_predictions_v2.csv`.
- Scoring metric, output format and deadline (22 vs 24 Dec): TODO confirm with organizers.
- Not comparable to published wildfire papers (different scale and task).

## Rules
Push only to TeamAtharva repos. Never commit `datasets_all.zip`. No AI attribution lines in commits.
