# PS1 "The Blackout" - Team 0TY141 working folder

Index of everything for problem statement 1. Written for the whole team. Files were moved with `git mv`, so history is kept.

**Canonical status (22 Dec 2026; includes commits after `3f2b558`):** `app/ps1/replay.py` is the supported runnable PS1 command (`python app/ps1/replay.py --data data/ps1 --out out`). It uses saved weights in `app/ps1/weights/` and physics fallback. This folder holds the reports, experiment scripts, retained outputs and logs; `pipeline/`, `m1_cellular_automaton/` and `m2_ml_blend/` are retained experiment/backup copies. Some docstrings still refer to pre-reorganisation paths; see each `ARCHITECTURE.md`. Laptop-only older files are archived, untouched, at `../../human-facing/archive/praneeth_laptop_20261222/` (snapshot only; do not quote its numbers).

Read next: [`FINAL_WORKFLOW_PLAN.md`](FINAL_WORKFLOW_PLAN.md), [`ORGANIZER_QUESTIONS.md`](ORGANIZER_QUESTIONS.md), [`PS1_PIPELINE_MAP.txt`](PS1_PIPELINE_MAP.txt), and the team summary [`../../SUMMARYOFWORK.TXT`](../../SUMMARYOFWORK.TXT).

## Folders

| Folder | What is inside |
|---|---|
| (root) | Organizer files: `PS1_THE_BLACKOUT_Participant_Release.pdf`, `Fireline_Benchmark_Model_Downloads.xlsx`; `requirements.txt`; `synthetic_scores.json` (22 Dec synthetic-fire evaluation, synthetic only); `FINAL_WORKFLOW_PLAN.md`, `ORGANIZER_QUESTIONS.md`, `PS1_PIPELINE_MAP.txt`. Organizer data archives (including `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`) are gitignored and not tracked; keep them outside Git |
| `reports/` | Read first: `PS1_FULL_REPORT.md` (full report), `results.md` + `results_explanation.md` (numbers in plain words), `EXPLAINER_MODELS_AND_DATASETS.md`. Some early paragraphs are v1-era and are superseded by the final-model sections and by this README. |
| `pipeline/` | Backup of core v1 code: `clean.py`, `stages.py`, `prior.py`, `pipeline.py` (LightGBM + isotonic, leave-one-cutoff-out), `crew.py`, `robust.py`, `baseline.py`, `run_cal.py`, `try_assim.py`, `predict_blind.py`, `predict_blind2.py` (blend v2 blind predictions) |
| `m1_cellular_automaton/` | M1 fire-spread simulator tests, tuning, improvements and [`RESULTS.md`](m1_cellular_automaton/RESULTS.md); see [`ARCHITECTURE.md`](m1_cellular_automaton/ARCHITECTURE.md) |
| `m2_ml_blend/` | M2 experiments: LightGBM + MLP + ExtraTrees blend (`m2_blend.py`), boost features (`m2_boost.py`), U-Net CNN (`m2_cnn.py`, `m2_cnn_aug.py`), CNN+blend (`m2_cnn_blend.py`), corruption tests (`m2_robust.py`, `m2_robust_final.py`), seed spread and router weight sweeps, [`RESULTS.md`](m2_ml_blend/RESULTS.md); see [`ARCHITECTURE.md`](m2_ml_blend/ARCHITECTURE.md) |
| `outputs/` | Predictions and result tables: `blind_predictions.csv` (v1), `blind_predictions_v2.csv`, `cal01_*.csv`, `crew_results.csv`, `crew_policies.json` (CAL01 crew policies on physics-only and saved-model forecasts), `crew_policies_synthetic.json` (held-out synthetic fires SYN006-009, synthetic only), `robust_results.csv`. The v3 blind predictions (blend v2 + 30% augmented CNN) are at `app/ps1/blind_predictions_v3.csv`. |
| `logs/` | Raw run logs (cleaning, blind v1/v2/v3, crew, corruption v1/v2/final levels 1 and 2, CNN runs, seed spread) |

Component architecture records: [`../../app/ps1/ARCHITECTURE.md`](../../app/ps1/ARCHITECTURE.md), [`../../app/ps1/mm/ARCHITECTURE.md`](../../app/ps1/mm/ARCHITECTURE.md), [`../../app/api/ARCHITECTURE.md`](../../app/api/ARCHITECTURE.md), [`../../app/ui/ARCHITECTURE.md`](../../app/ui/ARCHITECTURE.md), [`../../app/crew/ARCHITECTURE.md`](../../app/crew/ARCHITECTURE.md), [`m1_cellular_automaton/ARCHITECTURE.md`](m1_cellular_automaton/ARCHITECTURE.md), [`m2_ml_blend/ARCHITECTURE.md`](m2_ml_blend/ARCHITECTURE.md). Commit history is in [`../ARCHITECTURE_HISTORY.md`](../ARCHITECTURE_HISTORY.md).

## Data

3 scenarios: `CAL01` (has truth), `BLIND01`, `BLIND02` (no truth). Ignition cell C2015, cutoffs 18/30/42/54/66, horizons 3 and 6 steps. Grid 64x64 at 100 m, 10-minute steps. Only packets with `available_step <= cutoff` may be used.

Data is dirty on purpose: duplicate packets, invalid values (-999, >1), mixed units, source reliability changes. The CSVs are not tracked here; `app/ps1/clean.py` reads them from `data/ps1/` at the repo root, populated from the organizer release (never commit `datasets_all.zip`).

## Headline numbers (CAL01, leave-one-cutoff-out mean PR-AUC; burning / new3 / new6)

These are **experiment script** records (hand-run), where `new_affected_3/6` is counted only on cells that are truly not yet affected. They are not the default output of the saved model in `replay.py`; for the saved model see the table below.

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

**Synthetic fires only. These are not real-fire results and do not replace the CAL01 numbers above.**

Command: `python app/ps1/forecast_eval.py --data data/ps1 --train 6 --test 4 --out scores.json`. Run time 879 s on the build laptop. Full output: `synthetic_scores.json` in this folder. The models are refitted on 6 synthetic fires (SYN000-005) and scored on 4 others (SYN006-009); the shipped weights are not what is scored.

| Mean over test fires | Burning now | Affected now | New in 30 min | New in 60 min |
|---|---|---|---|---|
| PR-AUC, trained blend | .339 | .695 | .093 | .189 |
| PR-AUC, physics fallback | .068 | .641 | .018 | .036 |
| PR-AUC, no skill (base rate) | .028 | .069 | .010 | .022 |
| Brier, trained blend | .0168 | .0202 | .0071 | .0147 |
| Brier, physics fallback | .0446 | .1742 | .0147 | .0426 |
| Brier, always predict base rate | .0207 | .0613 | .0074 | .0160 |

Tests after the code change: `python -m pytest tests -q -p no:cacheprovider` gave `99 passed, 4 warnings in 76.42s` after installing `ortools` and `fastapi` here (`tests/test_ps1_tactical.py` is 15 passed).

Brier score: mean squared error of the probability, lower is better. SYN006 barely caught fire (no burning or new-fire cells, 5 affected rows), so PR-AUC for burning and new fire averages only 3 fires.

Reliability (pooled, new fire in 60 min): the blend predicted .012-.239 on average in its three main bins and the observed rate was .011-.277. The physics fallback badly over-predicts (predicted .55, observed .02). Blend predictions almost never exceed .3 for new fire.

What this shows: the training recipe ranks cells on another fire from the same simulator better than the physics fallback. What it does not show: anything about a second real fire, another terrain, or a different spread process. New-fire probabilities are only slightly better than a constant by Brier score.

`source_trust.py` and `wind.py` were not tested in the forecast; this run is without them.

## Crew policies (CAL01, 1,693 newly affected cells)

The current evaluation is in `outputs/crew_policies.json`, produced by:

```powershell
python app/ps1/tactical.py --data data/ps1 --out docs/ps1_blackout/outputs/crew_policies.json
```

Every policy uses the same 6 units and the same straight-line travel, capacity, cooldown, 36-minute arrival window and no-double-treatment rules. "Reached" means distinct treated cells that truly became newly affected within 60 minutes at the same checkpoint. The organizers allow our own crew logic, so this meaning is our assumption; plans are advice only. Random and CVaR are stochastic, shown as 10-seed mean (min-max); deterministic policies are identical for every seed. **CAL01 is the only fire with truth and was also used for tuning; all crew numbers are optimistic, not held-out.**

Physics-only forecasts (same as the replay fallback):

| Policy | Trips | Cells reached (mean; range over seeds 0-9) |
|---|---|---|
| No action | 0 | 0 |
| Random | 28 | 44.4 (30-61) |
| Nearest first | 28 | 27 |
| Greedy on the first forecast | 20 | 21 |
| Adaptive, replans at each checkpoint | 28 | 125 (about 7%) |
| CVaR, 200 sampled futures (alpha 0.9, risk weight 0.5) | 28 | 120.8 (108-129) |

Saved-model forecasts (`forecast.predict_snapshot`, Blend + 30% CNN; **in-sample/optimistic on CAL01 because the saved weights were trained and tuned on CAL01**):

| Policy | Trips | Cells reached (mean; range over seeds 0-9) |
|---|---|---|
| No action | 0 | 0 |
| Random | 30 | 34.7 (18-57) |
| Nearest first | 30 | 10 |
| Greedy on the first forecast | 30 | 25 |
| Adaptive, replans at each checkpoint | 30 | 219 (about 13%) |
| CVaR, 200 sampled futures (alpha 0.9, risk weight 0.5) | 30 | 210.6 (199-221) |

The uncertainty-aware CVaR policy does **not** beat Adaptive on either forecast source (121 vs 125 physics; 211 vs 219 saved model), although it beats Random, Nearest and Greedy. Keep this as a negative result; it matches the Mission 01 CVaR crew result.

### Held-out synthetic-fire crew check (synthetic only)

Command: `python app/ps1/tactical.py --data data/ps1 --synthetic 4 --out docs/ps1_blackout/outputs/crew_policies_synthetic.json`. Weights are the saved CAL01 weights, not retrained. The four fires are SYN006-009, the same held-out synthetic test fires as `forecast_eval.py`; SYN006 had no new affected cells, so the 1,273 truth cells come from SYN007-009. This is a synthetic-only sanity check, not real-fire evidence; travel/capacity/cooldown/window rules are still assumptions and plans are advice only.

| Policy | Physics-only trips / cells reached (10-seed mean) | Saved-model trips / cells reached (10-seed mean) |
|---|---|---|
| No action | 0 / 0 | 0 / 0 |
| Random | 92 / 22.6 (8-44) | 100 / 34.3 (20-45) |
| Nearest first | 92 / 40 | 100 / 32 |
| Greedy on first forecast | 65 / 52 | 70 / 56 |
| Adaptive, replans each checkpoint | 92 / 30 | 100 / 16 |
| CVaR, 200 futures | 92 / 27.9 (23-33) | 100 / 16.1 (8-21) |

On unseen synthetic fires Greedy leads (52 physics / 56 saved model), while Adaptive and CVaR are much lower; CVaR does not beat Adaptive or Greedy. Crew reach stays low (<5% of synthetic new-affected cells), reinforcing that the planner is not yet shown to generalise to a second fire.

## Caveats (read before quoting)

- One fire, parameters tuned on it, no true test set: numbers are optimistic.
- LOCO folds come from the same fire and are correlated.
- Blind predicted new-affected totals run 5-35% high versus CAL01 truth; blind truth is unavailable.
- The CNN is not in `blind_predictions_v2.csv` (v2 is the blend without CNN). The CNN is included in `app/ps1/blind_predictions_v3.csv` and in the saved weights used by `replay.py`.
- Scoring metric: `TODO: confirm`. Other organizer answers (deadline 24 Dec, no fixed format, own crew logic allowed, offline core): [ORGANIZER_QUESTIONS.md](ORGANIZER_QUESTIONS.md).
- The organizers allow our own crew logic; the travel/arrival/capacity/cooldown/window rules in `app/ps1/tactical.py` remain our assumptions, and crew plans are advice only. The CVaR policy samples 200 independent Bernoulli futures per checkpoint (alpha 0.9, risk weight 0.5), also an assumption, and did not beat Adaptive on CAL01 or Greedy on held-out synthetic fires.
- Not comparable to published wildfire papers (different scale and task).
- The multi-model detector/router in `app/ps1/mm/` is an experiment. `replay.py` does not use it; `mm/plugins.py::m2_blend_cnn` looks up `app/ps1/blind_predictions_v3.csv`. M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored.
- Synthetic unseen-fire evaluation (22 Dec): measured on 6 training and 4 test fires generated by our simulator (`synthetic_scores.json`); SYN006 had almost no fire, so 3 test fires carry the PR-AUC. Synthetic crew policies use the same SYN006-009 fires (`crew_policies_synthetic.json`) and are synthetic only. Synthetic results are not real-fire evidence and do not replace the CAL01 numbers.
- Test verification: an earlier 22 Dec audit environment run gave 22 passed, 1 skipped with dependencies missing. After installing all root requirements here on 22 Dec, `python -m pytest tests -q -p no:cacheprovider` gave **99 passed** (76.42s, 4 warnings) and `tests/test_ps1_tactical.py` **15 passed**. The team reports a fresh-copy offline run with no GPU and no internet; not independently re-run in this audit.

## Rules

Push only to TeamAtharva repos. Never commit `datasets_all.zip`. No AI attribution lines in commits. Keep the repository private until internal/reference materials and redistribution terms are reviewed.
