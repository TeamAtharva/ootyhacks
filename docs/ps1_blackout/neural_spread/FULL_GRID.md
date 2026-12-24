# PS1 #25 · bounded full-grid training experiment

Declared **before fitting** on 24 Dec 2026, following ranked experiment 3 in the
research note. Synthetic simulator fires on one terrain only. CAL01 is never
read, fitted, selected or scored.

## Hypothesis

M7 trains on random 40x40 crops from 64x64 grids, clipping downwind/context
information especially at the 60-minute horizon (six 10-minute steps). Training
on the full 64x64 grid, with reflect-pad random shifts (±8 px) to retain spatial
augmentation, should match inference geometry and improve spread PR-AUC under
the same architecture, loss, optimizer, 600-step budget, seeds and validation
checkpoint protocol as the previous attempt.

## One bounded change

Keep M7 `ResNet18UNet` width 16, 67 features, batch 16, AdamW `lr=0.002`,
600 steps, unweighted masked BCE, flip/rot90 augmentation, five members per run
and FOLLOWUP splits exactly. Change only training geometry:

- Reflect-pad each 64x64 training grid by 8 px on each side (`mode="reflect"`,
  80x80) and take a random 64x64 training window per sample (offset 0–16 in
  both axes) instead of a random 40x40 crop.
- Keep validation/test inference on full 64x64 grids. Select one checkpoint
  per run from steps `{300, 450, 600}` by mean validation spread PR-AUC
  (`new_affected_3`, `new_affected_6`; SYN040–043, standard packets; ties go
  to the earlier step). Freeze selected weights and score untouched test fires
  SYN044–053 once.

No architecture, loss, optimizer, seed, calibration or output-pipeline change.
Comparator per-fire scores are reused from
`docs/ps1_blackout/outputs/neural_spread_followup.json`. No test or CAL01 label
tunes this experiment.

## Evaluation protocol and success rule

- Run seeds 0, 1, 2; SYN030–039 train, SYN040–043 validation, SYN044–053 test;
  fire RNG `1000 * run_seed + numeric suffix`; member seeds `0–4`, `5–9`,
  `10–14`.
- Fit on training fires only; select checkpoint on validation only; score
  untouched test fires once after selection.
- Pool whole fires with equal weights, omit only undefined PR-AUCs, keep all
  Brier scores, use 10,000 paired hierarchical bootstrap draws (seed 25)
  resampling runs then whole fires, report strict wins, ties, 95% paired
  intervals, leave-one-fire-out margins, Brier and 10-bin ECE.
- **Pass rule (same gate):** mean PR-AUC gain >= **+0.020** over the highest
  mean non-M7 comparator (from the existing follow-up comparison, excluding
  `m7` and `m7_platt`) at 30 or 60 minutes **and** strict wins on more than
  half of eligible fires in **each** of the three runs at that horizon.
  Passing warrants human review only; no automatic registry/replay change.
- Every number is **synthetic-only simulator evidence**, never real-fire or
  PS1/CAL01 evidence.

## Output

New result file:
`docs/ps1_blackout/outputs/neural_spread_full_grid.json`.
Existing result JSONs are not overwritten.

## Result · negative · synthetic only

Executed 24 Dec 2026 on `NVIDIA GeForce RTX 4060 Laptop GPU` (`cuda`,
torch 2.11.0+cu130, CUDA 13.0, Python 3.13.12). Total runtime **1,039.534 s**
(runs 352.929 / 356.821 / 329.551 s). All three runs selected step **300**
(validation spread PR-AUC 0.183164 / 0.142024 / 0.138897). No test or CAL01
label entered selection.

| Standard synthetic test fires | Improved M7 PR-AUC | Best comparator (trained_blend) | Gain [95% paired CI] | Wins by run | Brier new / comp | ECE new / comp |
|---|---:|---:|---|---|---:|---:|
| 30 min | 0.111399 | 0.104449 | +0.006950 [+0.000656, +0.012862] | 5/7, 6/8, 7/10 (18/25) | 0.007942 / 0.007953 | 0.008555 / 0.002188 |
| 60 min | 0.198887 | 0.200047 | −0.001160 [−0.013363, +0.009770] | 3/7, 3/8, 5/10 (11/25) | 0.015266 / 0.015440 | 0.012951 / 0.005564 |

Full-grid training did not beat the validation-selected 40x40 baseline or the
+0.020 gate, and hurt ECE. **Verdict: rejected; keep M7 `skip` and
experimental.** All numbers are synthetic-only simulator evidence, never
real-fire or PS1/CAL01 evidence.
