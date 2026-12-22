# PS1 "The Blackout": results (CAL01, as of 2026-12-21)

> **Historical copy (22 Dec 2026):** This file predates the saved-model replay (`app/ps1/replay.py`) and later boost/blend/CNN experiments. Canonical current PS1 documentation: [`docs/ps1_blackout/README.md`](../../docs/ps1_blackout/README.md) and [`docs/ps1_blackout/reports/`](../../docs/ps1_blackout/reports/). Use `app/ps1/replay.py` as the supported command.

Source: `app/ps1/cal01_results.csv`, produced by `python app/ps1/pipeline.py`. Blind predictions: `app/ps1/blind_predictions.csv` (BLIND01, BLIND02; 5 cutoffs; 4096 cells each; no NaN).

## Protocol
- Leave-one-cutoff-out (LOCO) on CAL01 only: train on 4 cutoffs, test on the 5th.
- Eval cells: burnable and not yet affected for `new_affected_*`; burnable for `burning_now`, `affected_now`.
- Metric: PR-AUC (average precision) and ROC-AUC. The official scoring metric is `TODO: confirm`.
- Leakage guard: every packet filtered by `available_step <= cutoff`.

## Mean over 5 cutoffs
| Target | Base rate | Naive (thermal x quality, neighbourhood max) PR | Physics prior only PR | Our pipeline PR | Our ROC |
|---|---|---|---|---|---|
| burning_now | 0.074 | 0.177 | 0.321 | 0.400 | 0.895 |
| affected_now | 0.356 | 0.713 | 0.950 | 0.950 | 0.974 |
| new_affected_3 | 0.103 | 0.166 | 0.434 | 0.438 | 0.892 |
| new_affected_6 | 0.187 | 0.259 | 0.602 | 0.639 | 0.900 |

## Per cutoff, new_affected_6 PR-AUC (pipeline / naive / base)
18: 0.690 / 0.091 / 0.046. 30: 0.695 / 0.200 / 0.083. 42: 0.495 / 0.230 / 0.155. 54: 0.520 / 0.302 / 0.231. 66: 0.793 / 0.472 / 0.422.

## Honest reading
- Beats the naive baseline on every target and cutoff, by 2x to 7x PR-AUC.
- The physics prior (simulate from the known ignition cell using visible wind) is almost as good as the full pipeline for `affected_now` and `new_affected_3`. The packets add little there; the gain is for `burning_now` (0.32 to 0.40) and `new_affected_6`.
- Weakest area: `burning_now` at cutoffs 54 and 66 (PR 0.26 and 0.28).

## Caveats (do not hide these)
1. Only one calibration scenario. All five cutoffs come from the same fire, so LOCO folds are correlated. The training cutoffs of the same fire show the model what the held-out cutoff looks like. Real generalisation to BLIND01/02 is unmeasured.
2. Spread scale (0.5) and persistence (0.9) were tuned on CAL01 itself.
3. Blind predicted mass looks high: summed `p_new_affected_6` is about 1,400 at cutoff 66, against 409 true new cells in CAL01. Probabilities are not calibrated; ranking is fine, absolute counts are not. Calibration is not built.
4. Crew planner and GUI are not built. No ensemble filter; beliefs come from LightGBM stage A plus a deterministic noisy-OR simulator.
5. No robustness test (injected duplicates, flipped wind, failing sensor) has been run.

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
