# M2 results (LightGBM + isotonic, CAL01 leave-one-cutoff-out, mean PR-AUC over burnable cells)

Script: m2/m2_eval.py (run: cd app/ps1 && python ../../m2/m2_eval.py). Baseline reproduces app/ps1/pipeline.py exactly.

| Variant | burning | affected | new3 | new6 |
|---|---|---|---|---|
| baseline (seed 0) | .417 | .954 | .448 | .632 |
| bag5 seeds | .423 | .954 | .452 | .632 |
| extra spatial feats (uniform 5/9, max 9) | .416 | .948 | .458 | .644 |
| leaves 7, n300 | .423 | .953 | .464 | .637 |
| leaves 31, mcs 30 | .408 | .952 | .446 | .625 |
| n400 lr .02 | .417 | .953 | .452 | .632 |
| reg_lambda 5, mcs 40 | .415 | .952 | .451 | .634 |
| extra + leaves7 + bag5 | .413 | .947 | .458 | .647 |

Brier (calibrated) stays 0.070-0.071 (new3) and 0.094-0.098 (new6) in every variant.

Conclusion: M2 is at a plateau. Best gain is about +0.01-0.016 on new3/new6, within noise for 5 cutoffs of one scenario. Smaller trees (leaves 7) are the only consistent small win; bigger trees hurt (overfit). Not worth changing app/ps1/pipeline.py except optionally leaves 7 + 5-seed bag for stability.

Caveats: one scenario (CAL01), 5 folds, hyperparameters not re-tuned on blind data; differences < .02 are not significant.

## CNN baseline (m2/m2_cnn.py, 2026-12-22)
Small U-Net (3 levels, width 32) on the stacked per-cell feature maps (same features as the boost model), 5 seeds, LOCO on CAL01, mean PR over 5 cutoffs.

| Model | burning | new3 | new6 |
|---|---|---|---|
| CNN U-Net | .375 | .468 | .668 |
| LightGBM + boost | .443 | .496 | .648 |
| Blend v2 (LGBM+MLP+ET) | .450 | .522 | .666 |

Rule set beforehand: join the blend only if CNN beats it by more than .02. It does not (new3 -.054, new6 +.002, burning -.075). Conclusion: the standard grid-CNN approach does not beat our hybrid on this data; kept as an ablation. Same caveat: one fire, 5 correlated folds.

## Blend v2 + CNN rank-average ensemble (m2_cnn_blend.py, cnn_blend.log)
CAL01 leave-one-cutoff-out mean PR-AUC (burning / new3 / new6):

| CNN weight | burning | new3 | new6 |
|---|---|---|---|
| 0.0 (blend v2) | .450 | .522 | .666 |
| **0.3** | .446 | **.547** | **.698** |
| 0.5 | .432 | .536 | .696 |
| 0.7 | .411 | .515 | .689 |
| 1.0 (CNN alone) | .375 | .468 | .668 |

Rule set beforehand: join only if gain > +.02. At w=0.3: new3 +.025, new6 +.032 -> rule met, CNN joins at 0.3 (burning -.004). The earlier "CNN alone does not beat blend" still holds; the gain comes from ensembling. Caveats: one fire, params tuned on CAL01, no true test set.

## Augmented CNN blend (flip/rot90, 600 steps) - CAL01 LOCO mean PR (burning/new3/new6)
| CNN weight | PR |
|---|---|
| 0 (blend v2) | .450/.522/.666 |
| 0.3 | .448/.554/.696 |
| 0.5 | .441/.545/.693 |
| 0.7 | .427/.526/.683 |
| 1.0 | .392/.479/.658 |
Gain over non-augmented blend+CNN (.547/.698 at 0.3) is within noise. One fire, params tuned on it.

## Robustness, blend v2 (m2_robust.py level 1: 30% packets lost, 15% duplicated, 10% garbage readings)
Corrupted PR burning .393 (clean .450), affected .954 (.956), new3 .464 (.522), new6 .632 (.666). Brier new3 .069, new6 .094. One seed, one scenario.

## Robustness, blend v2, heavy (m2_robust.py level 2: 50% packets lost, 30% duplicated, 25% garbage readings)
Corrupted PR burning .331 (clean .450, 74%), affected .946 (.956), new3 .384 (.522, 74%), new6 .585 (.666, 88%). Brier new3 .073, new6 .102. New3 still well above naive .166. One seed, one scenario.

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
