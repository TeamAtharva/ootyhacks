# PS1 "The Blackout": results (CAL01, as of 2026-12-22)

Sources: `app/ps1/cal01_results.csv` (`python app/ps1/pipeline.py`), `m1/RESULTS.md`, `m2/RESULTS.md`, `m2/m2_blend.py`, `app/ps1/robust_results.csv`, `app/ps1/crew_results.csv`.
Blind predictions: `app/ps1/blind_predictions.csv` (v1, LightGBM) and `app/ps1/blind_predictions_v2.csv` (v2, boost features + LightGBM/MLP/ExtraTrees blend). BLIND01, BLIND02; 5 cutoffs; 4096 cells each; no NaN. Both are calibrated (isotonic).

## Protocol
- Leave-one-cutoff-out (LOCO) on CAL01 only: train on 4 cutoffs, test on the 5th.
- Eval cells: burnable and not yet affected for `new_affected_*`; burnable for `burning_now`, `affected_now`.
- Metric: PR-AUC (average precision) and ROC-AUC. The official scoring metric is `TODO: confirm`.
- Leakage guard: every packet filtered by `available_step <= cutoff`.

## Mean PR-AUC over 5 cutoffs
| Target | Base rate | Naive | Physics prior | Pipeline v1 (LightGBM) | + boost features | Blend v2 (LGBM+MLP+ET) |
|---|---|---|---|---|---|---|
| burning_now | 0.074 | 0.177 | 0.321 | 0.417 | 0.443 | 0.450 |
| affected_now | 0.356 | 0.713 | 0.950 | 0.954 | 0.952 | 0.956 |
| new_affected_3 | 0.103 | 0.166 | 0.434 | 0.448 | 0.496 | 0.522 |
| new_affected_6 | 0.187 | 0.259 | 0.602 | 0.632 | 0.648 | 0.666 |

Brier (calibrated): new_affected_3 0.069-0.070, new_affected_6 0.096-0.098. Pipeline v1 ROC: burning 0.895, affected 0.974, new3 0.890, new6 0.898.
Gains from v1 to v2 are +0.03 to +0.07 on `new_affected_3`; differences below 0.02 are within noise for 5 folds of one fire.

## M1 (cellular-automaton simulator alone, GPU ensemble of 300)
new_affected_3 PR 0.29, new_affected_6 PR 0.42 on CAL01. Tuning plateaued at about 0.32-0.33 average. The bottleneck is the estimated start state, not the spread rules. See `m1/RESULTS.md`.

## Robustness and crew
- Corruption test (`robust.py`, `robust_results.csv`): see `robust_log.txt` for the drop per fault. Not yet re-run on the v2 blend.
- Crew planner (`crew.py`, greedy over the 6 units in `resources.csv`): 157 of 1693 true new-burning cells treated (9%) vs 42 for random placement, summed over 5 cutoffs. Unit action semantics are assumed: `TODO: confirm` with organizers.

## Blind sanity check (no truth available)
Summed `p_new_affected_6` at cutoffs 18/30/42/54/66 for BLIND01 in v2: 200.6 / 315.7 / 485.6 / 522.8 / 425.6, against CAL01 truth 172 / 275 / 415 / 422 / 409. Plausibility check only, not accuracy. BLIND01 and BLIND02 are close to each other.

## Honest reading
- Beats the naive baseline on every target and cutoff, by roughly 2x to 3x PR-AUC.
- The physics prior is almost as good as the full model for `affected_now`. Packets help most for `burning_now` and `new_affected_*`.
- Weakest area: `burning_now` at cutoffs 54 and 66 (PR 0.27 and 0.28 in v1).

## Caveats (do not hide these)
1. One calibration scenario. All five cutoffs come from the same fire, so LOCO folds are correlated. Real generalisation to BLIND01/02 is unmeasured.
2. Spread scale (0.5), persistence (0.9), the assimilation gate and the blend weights (0.5/0.3/0.2) were tuned on CAL01 itself.
3. Calibrated mass is still 5-25% high on blind at some cutoffs; not rescaled.
4. No ensemble Kalman filter; beliefs come from LightGBM stage A plus a deterministic noisy-OR simulator.
5. Output file format and scoring metric are unconfirmed (`TODO: confirm`). GUI deliberately not built.

## Final shipped model: blend v2 + 30% augmented U-Net CNN (as of 2026-12-22)
CAL01 LOCO mean PR-AUC (burning / new3 / new6). Predictions: `app/ps1/blind_predictions_v3.csv`. Logs: `docs/ps1_blackout/logs/` (the router weight log is 15 MB and not in git). Scores count only cells that are truly not yet affected. These are experiment records; the supported command is `app/ps1/replay.py`, which runs the saved weights.

| Setting | Blend v2 only | + 30% CNN |
|---|---|---|
| Clean, seed set 0 | .450 / .522 / .666 | .448 / .554 / .696 |
| Clean, seed set 1 | .448 / .525 / .665 | .458 / .542 / .688 |
| Clean, seed set 2 | .447 / .523 / .665 | .451 / .541 / .689 |
| Corrupted level 1 (30% lost, 15% dup, 10% garbage) | .393 / .464 / .632 | .382 / .474 / .656 |
| Corrupted level 2 (50% lost, 30% dup, 25% garbage) | .331 / .384 / .585 | .324 / .394 / .591 |

- Seed noise about ±.01. Quote the 3-seed mean: new3 about .546, new6 about .691 (not the best seed .554/.696). CNN gain about +.02 on new3 and +.025 on new6; it costs about .01 on burning_now.
- Under heavy corruption new3/new6 stay well above naive (.166/.259). New3 drops .554 -> .394 (-29%).
- Router: M1 (physics) mixed into the blend gives at most +.013/+.014 (weight .1), below the +.02 bar; M1 weight is 0 and M1 is the fallback only. See `app/ps1/mm/registry.json`.
- M5 image reader (`app/ps1/mm/m5_image.py`) proves the any-format input path; it is not scored (no image data in PS1). Assumptions: brighter = hotter, whole image = whole grid.
- Caveats: one fire (CAL01), params tuned on it, no true test set, seed spread is not fire spread. Blind totals run 5-35% above the CAL01-implied level and were not rescaled. Scoring metric: `TODO: confirm`.
