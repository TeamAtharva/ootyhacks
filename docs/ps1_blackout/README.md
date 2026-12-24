# PS1 "The Blackout" - Team 0TY141 working folder

Index of everything for problem statement 1. Written for the whole team. Files were moved with `git mv`, so history is kept.

**Canonical status (23 Dec 2026; includes commits after `3f2b558`):** the one launch command is `python run_demo.py --data data/ps1`; the core command is `python app/ps1/replay.py --data data/ps1 --out out`. Replay uses saved weights in `app/ps1/weights/` and physics fallback, and writes `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, `run_info.json` (plus `cells.csv` if remapped). The local API also has bounded upload/run (`POST /v1/runs`) and the offline map has top-risk and upload/run panels. This folder holds the reports, experiment scripts, retained outputs and logs; `pipeline/`, `m1_cellular_automaton/` and `m2_ml_blend/` are retained experiment/backup copies. Some docstrings still refer to pre-reorganisation paths; see each `ARCHITECTURE.md`. Laptop-only older files are archived, untouched, at `../../human-facing/archive/praneeth_laptop_20261222/` (snapshot only; do not quote its numbers).

Read next: [`FINAL_WORKFLOW_PLAN.md`](FINAL_WORKFLOW_PLAN.md), [`ORGANIZER_QUESTIONS.md`](ORGANIZER_QUESTIONS.md), [`PS1_PIPELINE_MAP.txt`](PS1_PIPELINE_MAP.txt), and the team summary [`../../SUMMARYOFWORK.TXT`](../team/SUMMARYOFWORK.TXT).

## Folders

| Folder | What is inside |
|---|---|
| (root) | Organizer files: `PS1_THE_BLACKOUT_Participant_Release.pdf`, `Fireline_Benchmark_Model_Downloads.xlsx`; `requirements.txt`; `synthetic_scores.json` (22 Dec synthetic-fire evaluation, synthetic only); `FINAL_WORKFLOW_PLAN.md`, `ORGANIZER_QUESTIONS.md`, `PS1_PIPELINE_MAP.txt`. Organizer data archives (including `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`) are gitignored and not tracked; keep them outside Git |
| `reports/` | Read first: `PS1_FULL_REPORT.md` (full report), `results.md` + `results_explanation.md` (numbers in plain words), `EXPLAINER_MODELS_AND_DATASETS.md`. Some early paragraphs are v1-era and are superseded by the final-model sections and by this README. |
| `pipeline/` | Backup of core v1 code: `clean.py`, `stages.py`, `prior.py`, `pipeline.py` (LightGBM + isotonic, leave-one-cutoff-out), `crew.py`, `robust.py`, `baseline.py`, `run_cal.py`, `try_assim.py`, `predict_blind.py`, `predict_blind2.py` (blend v2 blind predictions) |
| `m1_cellular_automaton/` | M1 fire-spread simulator tests, tuning, improvements and [`RESULTS.md`](m1_cellular_automaton/RESULTS.md); see [`ARCHITECTURE.md`](m1_cellular_automaton/ARCHITECTURE.md) |
| `m2_ml_blend/` | M2 experiments: LightGBM + MLP + ExtraTrees blend (`m2_blend.py`), boost features (`m2_boost.py`), U-Net CNN (`m2_cnn.py`, `m2_cnn_aug.py`), CNN+blend (`m2_cnn_blend.py`), corruption tests (`m2_robust.py`, `m2_robust_final.py`), seed spread and router weight sweeps, [`RESULTS.md`](m2_ml_blend/RESULTS.md); see [`ARCHITECTURE.md`](m2_ml_blend/ARCHITECTURE.md) |
| `outputs/` | Predictions and result tables: `blind_predictions.csv` (v1), `blind_predictions_v2.csv`, `cal01_*.csv`, `crew_results.csv`, `crew_policies.json` (CAL01 crew policies on physics-only and saved-model forecasts, with treated/units/travel metrics and explicit unavailable burned/containment notes), `crew_policies_synthetic.json` (held-out synthetic fires SYN006-009, synthetic only; includes controlled-fire burned cells/area, containment time, saved cells, reach, units and travel, plus `policy_improvements`), `robust_results.csv`, `damaged_sensors.json` (CAL01 damaged-sensor scores), `cal01_left_out.json` (CAL01 forecasts by models that never saw that checkpoint, written by `export_left_out.py` for the demo page) and `neural_spread_expanded.json` (M7 expanded synthetic run, experimental), `neural_spread_followup.json`, `neural_spread_improvement.json`, `neural_spread_schedule_ema.json`, `neural_spread_loss_weighting.json` and `neural_spread_full_grid.json` (M7 synthetic-only follow-up runs; best 0.114469 / 0.207577 spread PR-AUC, gate not met). Replay run outputs (including `top_risk.csv`) are written to `--out`, not this folder. The v3 blind predictions (blend v2 + 30% augmented CNN) are at `app/ps1/blind_predictions_v3.csv`. |
| `neural_spread/` | M7/#25 protocol and results ([`CHAITYANYASOLVING.md`](neural_spread/CHAITYANYASOLVING.md), [`RESULTS.md`](neural_spread/RESULTS.md), [`ARCHITECTURE.md`](neural_spread/ARCHITECTURE.md), plus bounded follow-ups [`IMPROVEMENT.md`](neural_spread/IMPROVEMENT.md), [`SCHEDULE_EMA.md`](neural_spread/SCHEDULE_EMA.md), [`LOSS_WEIGHTING.md`](neural_spread/LOSS_WEIGHTING.md), [`FULL_GRID.md`](neural_spread/FULL_GRID.md)); isolated synthetic experiment, not in the demo |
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

Tests on 23 Dec 2026 in the pinned `.venv`: `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)**; plain collection gives **232 tests collected in 4.08s** (`pytest.ini`). `tests/test_ps1_tactical.py` has **17 passed**. Earlier 101/129 counts are historical.

Brier score: mean squared error of the probability, lower is better. SYN006 barely caught fire (no burning or new-fire cells, 5 affected rows), so PR-AUC for burning and new fire averages only 3 fires.

Reliability (pooled, new fire in 60 min): the blend predicted .012-.239 on average in its three main bins and the observed rate was .011-.277. The physics fallback badly over-predicts (predicted .55, observed .02). Blend predictions almost never exceed .3 for new fire.

What this shows: the training recipe ranks cells on another fire from the same simulator better than the physics fallback. What it does not show: anything about a second real fire, another terrain, or a different spread process. New-fire probabilities are only slightly better than a constant by Brier score.

This run is without `source_trust.py` and `wind.py`; both are measured in the next section.

## Damaged sensors and tested additions (23 Dec 2026)

**CAL01 is one fire and was also used for tuning.** Each checkpoint is scored by models refitted without it. Values are means over 5 checkpoints and all burnable cells. Damage is applied to the scored checkpoint only, seed 0. Light: 30% of readings lost, 15% repeated, 10% random. Heavy: 50%, 30%, 25%.

```powershell
python docs/ps1_blackout/score_damaged_sensors.py --data data/ps1 --out docs/ps1_blackout/outputs/damaged_sensors.json
```

| PR-AUC | Burning now | Affected now | New in 30 min | New in 60 min |
|---|---|---|---|---|
| No damage, trained | .454 | .957 | .257 | .411 |
| No damage, physics | .383 | .936 | .279 | .417 |
| Light, trained | .435 | .953 | .267 | .425 |
| Light, physics | .373 | .936 | .270 | .409 |
| Heavy, trained | .402 | .944 | .233 | .409 |
| Heavy, physics | .343 | .937 | .239 | .391 |

The trained model is better at what is burning or affected now. On new fires it does not beat physics at 30 minutes and is mixed at 60 minutes. The JSON also has the shipped weight files (`saved_files`), but those were trained on these checkpoints, so do not quote them as accuracy.

Additions tested one at a time. Rule for trust and wind: mean PR-AUC over the four targets must rise by at least .02 on CAL01 without falling on held-out synthetic fires.

| Mean PR-AUC of four targets | CAL01, no damage | Synthetic fires | Decision |
|---|---|---|---|
| Shipped recipe | .5195 | .3291 | |
| + source trust | .5215 | .3344 | Left out, gain too small |
| + local wind | .5285 | .3183 | Left out, gain too small and lower on synthetic fires |

Local wind did gain more than .02 when only truly unaffected cells are counted (CAL01 .525/.665 to .553/.691), but it lowered synthetic new-fire scores (.093/.189 to .076/.163).

Calibration of the two current-state outputs, fitted on out-of-fold predictions. Rule: Brier must fall for both.

| Brier, before and after | Burning now | Affected now |
|---|---|---|
| CAL01 | .0534, .0531 | .0483, .0479 |
| Synthetic fires | .01676, .01674 | .02015, .02018 |

Left out, because affected now did not improve on the synthetic fires and all changes are tiny. The shipped weights did not change.

```powershell
python docs/ps1_blackout/score_damaged_sensors.py --data data/ps1 --use trust --out docs/ps1_blackout/outputs/damaged_sensors_trust.json
python app/ps1/forecast_eval.py --data data/ps1 --train 6 --test 4 --use trust --out docs/ps1_blackout/outputs/synthetic_trust.json
python app/ps1/forecast_eval.py --data data/ps1 --train 6 --test 4 --calibrated --out docs/ps1_blackout/outputs/synthetic_calibrated.json
```

Use `wind` in place of `trust` for the wind runs.

**Wildfire-FM** (pretrained, run without retraining) was mixed into the older CAL01 blend, scored on truly unaffected cells. New in 30/60 min: .520/.650 without it (w0), .444/.608 at weight .1, .268/.414 at weight .5, .128/.216 alone (w1). Every weight made results worse, so it was rejected (`skip` in `registry.json`). Set `FIRELINE_SOTA_WEIGHTS` to the folder that holds `RAI-Lab__Wildfire-FM`, then run `python ../../docs/ps1_blackout/m2_ml_blend/m2_wfm_weights.py` from `app/ps1`.

## Crew policies (CAL01, 1,693 newly affected cells)

The current evaluation is in `outputs/crew_policies.json`, produced by:

```powershell
python app/ps1/tactical.py --data data/ps1 --out docs/ps1_blackout/outputs/crew_policies.json
```

Every policy uses the same 6 units and the same straight-line travel, capacity, cooldown, 36-minute arrival window and no-double-treatment rules. "Reached" means distinct treated cells that truly became newly affected within 60 minutes at the same checkpoint. The organizers allow our own crew logic, so this meaning is our assumption; plans are advice only. Random and CVaR are stochastic, shown as 10-seed mean (min-max); deterministic policies are identical for every seed. **CAL01 is the only fire with truth and was also used for tuning; all crew numbers are optimistic, not held-out.**

Outputs now also report `cells_treated` (distinct cells treated), `cell_treatments` (sum over dispatches), `units_used`, `dispatches`/`treatment_dispatches`, and `travel_distance_m` (straight-line from->target distance; the organizer inputs have no road network, so road travel cannot be computed). CAL01 has only five checkpoint truth snapshots and no counterfactual spread model, so policy-specific burned cells, burned area and containment time are **not defined on CAL01** and are marked `unavailable` in the JSON rather than invented. For context, the observed truth has 2,920 affected cells (2,920 ha at 100 m x 100 m = 1 ha/cell) at cutoff 66, including cells affected before the first checkpoint; this is not a policy outcome.

Physics-only forecasts (same as the replay fallback):

| Policy | Trips | Units used | Cells treated (distinct) | Travel km | Cells reached (mean; range over seeds 0-9) |
|---|---|---|---|---|---|
| No action | 0 | 0 | 0 | 0.0 | 0 |
| Random | 28 | 6 | 252.8 | 54.0 | 44.4 (30-61) |
| Nearest first | 28 | 6 | 111 | 16.4 | 27 |
| Greedy on the first forecast | 20 | 4 | 62 | 16.5 | 21 |
| Adaptive, replans at each checkpoint | 28 | 6 | 268 | 57.8 | 125 (about 7%) |
| CVaR, 200 sampled futures (alpha 0.9, risk weight 0.5) | 28 | 6 | 268.2 | 57.0 | 120.8 (108-129) |

Saved-model forecasts (`forecast.predict_snapshot`, Blend + 30% CNN; **in-sample/optimistic on CAL01 because the saved weights were trained and tuned on CAL01**):

| Policy | Trips | Units used | Cells treated (distinct) | Travel km | Cells reached (mean; range over seeds 0-9) |
|---|---|---|---|---|---|
| No action | 0 | 0 | 0 | 0.0 | 0 |
| Random | 30 | 6 | 275.6 | 56.3 | 34.7 (18-57) |
| Nearest first | 30 | 6 | 75 | 2.6 | 10 |
| Greedy on the first forecast | 30 | 6 | 109 | 29.2 | 25 |
| Adaptive, replans at each checkpoint | 30 | 6 | 286 | 59.7 | 219 (about 13%) |
| CVaR, 200 sampled futures (alpha 0.9, risk weight 0.5) | 30 | 6 | 285.8 | 59.0 | 210.6 (199-221) |

The uncertainty-aware CVaR policy does **not** beat Adaptive on either forecast source (121 vs 125 physics; 211 vs 219 saved model), although it beats Random, Nearest and Greedy. Keep this as a negative result; it matches the Mission 01 CVaR crew result.

**Why reach is low.** On CAL01 physics-only, Adaptive treats 268 distinct cells out of 1,693 truth cells, so even a perfect planner with the same capacity/speed/cooldown/window caps reach at 15.8%; 125 of its 268 treated cells were truly affected (~47% precision). It makes 28 trips against a 6-units x 5-checkpoints = 30 maximum. Low reach is thus mostly the small treatment budget relative to the fire, plus imperfect ranking, not just policy choice.

**Two reasoned policy improvements** (stored under `policy_improvements`, not part of the six standard policies): (1) `Adaptive+Stage` lets a unit with no reachable target move up to the 36-min window toward the highest-probability cell (no treatment, no cooldown; travel counted). On CAL01 physics it raises reach 125 -> 132 (+7, 7.8%) by using the two missing trips, travel 57.8 -> 63.9 km; on the saved model it ties Adaptive at 219 (59.7 km). (2) `Adaptive+Urgency` discounts footprint mass by arrival wait; it is a **negative result** on both sources (physics 97 vs 125, saved model 165 vs 219) and cuts travel to 33.2/27.9 km. Both are kept, including the negative one.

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

Resource metrics (10-seed mean; `units_used` summed across the four fires, max 24 = 6 units x 4 fires): physics Adaptive uses 24 units, treats 883 distinct cells and travels 183.5 km straight-line; Greedy uses 13 units, treats 179 cells and travels 47.0 km; saved-model Adaptive uses 24 units, treats 958 cells, travels 194.2 km; Greedy uses 14 units, treats 237 cells, travels 52.1 km. Reach is 1.78-4.40% of the 1,273 truth cells. Experimental variants: `Adaptive+Stage` reach 34 physics / 19 saved (120 trips, full maximum; travel 232.9/233.6 km); `Adaptive+Urgency` reach 23/25 (physics negative, saved still well below Greedy). On the six standard policies Greedy still leads reach (52 physics / 56 saved model), while Adaptive and CVaR are much lower; CVaR does not beat Adaptive or Greedy on reach. Crew reach stays low (<5% of synthetic new-affected cells), reinforcing that the planner is not yet shown to generalise to a second fire.

**Controlled-fire re-simulation (G11, synthetic only, Option A best case):** the same plans and seeds are fed to `synthetic.simulate_fire(treated=...)`; treated cells cannot ignite in steps ending after arrival. Plans are made from baseline forecasts (one-pass counterfactual), not re-planned on the mitigated fire. Baseline No Action burns 2,468 cells (2,468 ha at 1 ha/cell; SYN006 1, SYN007 1,331, SYN008 675, SYN009 461) over the 720-min horizon. Three of four fires are still burning at the horizon under every policy, so aggregate `containment_time_min` is **null** for all policies (only SYN006 is contained, at 10 min, for all policies); containment cannot distinguish policies within this horizon. Burned cells (10-seed mean; range over seeds) and saved cells vs No Action:

| Policy | Physics-only burned cells (saved vs No Action) | Saved-model burned cells (saved vs No Action) |
|---|---|---|
| No action | 2,468 (0) | 2,468 (0) |
| Random | 2,086.7 (1850-2234); 381.3 saved | 2,093.1 (1936-2212); 374.9 saved |
| Nearest first | 2,258; 210 saved | 2,399; 69 saved |
| Greedy | 1,994; 474 saved | 1,996; 472 saved |
| Adaptive | 1,950; 518 saved | 1,989; 479 saved |
| CVaR | 1,937.9 (1845-2023); 530.1 saved | 1,940.7 (1838-2028); 527.3 saved |
| Adaptive+Stage | 1,824; 644 saved | 1,834; 634 saved |
| Adaptive+Urgency | 2,017; 451 saved | 1,918; 550 saved |

Deterministic policies repeat the same burned count for every seed because both fire and plan are deterministic; only Random and CVaR vary with the seed (ranges above). Per-fire means are in the JSON. CVaR has the lowest burned count among the six standard policies on both sources despite lower reach; `Adaptive+Stage` has the best burned and reach result here. These are synthetic best-case one-pass results, not real-fire evidence.

## Caveats (read before quoting)

- One fire, parameters tuned on it, no true test set: numbers are optimistic.
- LOCO folds come from the same fire and are correlated.
- Blind predicted new-affected totals run 5-35% high versus CAL01 truth; blind truth is unavailable.
- The CNN is not in `blind_predictions_v2.csv` (v2 is the blend without CNN). The CNN is included in `app/ps1/blind_predictions_v3.csv` and in the saved weights used by `replay.py`.
- Scoring metric: `TODO: confirm`. Other organizer answers (deadline 24 Dec, no fixed format, own crew logic allowed, offline core): [ORGANIZER_QUESTIONS.md](ORGANIZER_QUESTIONS.md).
- The organizers allow our own crew logic; the travel/arrival/capacity/cooldown/window rules in `app/ps1/tactical.py` remain our assumptions, and crew plans are advice only. The CVaR policy samples 200 independent Bernoulli futures per checkpoint (alpha 0.9, risk weight 0.5), also an assumption, and did not beat Adaptive on CAL01 or Greedy on held-out synthetic fires.
- **Controlled-fire simulation (G11) is a synthetic-only one-pass best-case counterfactual:** treatment times from baseline forecasts are fed to `synthetic.simulate_fire(treated=...)` (Option A: treated cells cannot ignite in steps ending after their treatment time); plans are not re-forecast on the mitigated fire, partial effectiveness is not modeled, containment is natural burn-out to zero burning cells within the 720-min synthetic horizon (null if still burning), and travel distance is straight-line only because no road network/routing data are provided. CAL01 burned cells/area/containment are explicitly unavailable (five checkpoint snapshots only, no counterfactual spread model). Fuel, water, cost and injury quantities are not in the organizer inputs and are not reported.
- Not comparable to published wildfire papers (different scale and task).
- The multi-model detector/router in `app/ps1/mm/` is an experiment. `replay.py` does not use it; `mm/plugins.py::m2_blend_cnn` looks up `app/ps1/blind_predictions_v3.csv`. M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored. PS1 still does **not** use satellite images; isolated `app/vision/` external NDWS/MODIS evidence (28 tests) is not used by the PS1 forecast or crew plan (the demo map shows three saved tiles as separate evidence), and #18 fusion is future work (`../../docs/COMPUTER_VISION_PLAN.md`, `../../docs/vision/README.md`).
- **Model status for the submission:** no unfinished model is required. M1, M2 and M6 run the full demo; M5 (image reader), M7 (#25, expanded synthetic-only run; three-run follow-up plus bounded research follow-ups, best 0.114469 / 0.207577 spread PR-AUC, still below the +0.020 gate and experimental), M3, M4 and FirePFN are not connected (`skip`), and Wildfire-FM was tested and rejected. Full team model-status tables (inputs, demo membership and image-input status) are in [`AUDIT.md`](../team/AUDIT.md#model-decisions-for-the-submission-team-status-tables-reconciled-with-this-checkout).
- Synthetic unseen-fire evaluation (22 Dec): measured on 6 training and 4 test fires generated by our simulator (`synthetic_scores.json`); SYN006 had almost no fire, so 3 test fires carry the PR-AUC. Synthetic crew policies use the same SYN006-009 fires (`crew_policies_synthetic.json`) and are synthetic only. Synthetic results are not real-fire evidence and do not replace the CAL01 numbers.
- Test verification: on 23 Dec in the pinned `.venv`, `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)** and `.\.venv\Scripts\python.exe -m pytest --collect-only -q | Select-Object -Last 3` gave **232 tests collected in 4.08s**; `tests/test_ps1_tactical.py` has **17 passed**. Earlier 22/101/129 counts are historical. Fresh-clone offline run: a fresh clone ran `run_demo.py` on 23 Dec with no GPU and outside connections blocked for the program, on the same computer: all 15 checkpoints `trained_blend`, API answering after 51 s, map drawn with no internet.

## Rules

Push only to TeamAtharva repos. Never commit `datasets_all.zip`. No AI attribution lines in commits. Keep the repository private until internal/reference materials and redistribution terms are reviewed.
