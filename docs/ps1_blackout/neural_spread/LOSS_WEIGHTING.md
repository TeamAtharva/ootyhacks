# PS1 #25 · bounded rare-event loss experiment

Declared **before fitting** on 24 Dec 2026, following ranked experiment 2 in the
research note. Synthetic simulator fires on one terrain only. CAL01 is never
read, fitted, selected or scored.

## Hypothesis

M7's unweighted four-head BCE lets dense `affected_now` pixels and easy
background negatives dominate updates while rare `new_affected_3/6` positives
(about 3-7% of burnable cells) are drowned out. Replacing only the loss with
a masked per-head prevalence-weighted BCE + masked soft-Dice term and
upweighting the two spread heads (`[0.5, 0.5, 1.5, 1.5]`) should improve spread
ranking directly, using the same validation-selected 300/450/600 checkpoint
protocol as the previous attempt.

## One bounded change

Keep M7 `ResNet18UNet` width 16, 67 features, 40x40 crops, batch 16, AdamW
`lr=0.002`, 600 steps, flip/rotate augmentation, five members per run and the
FOLLOWUP splits exactly. Change only the training loss:

- Compute per-target positive prevalence `r_t` from **training fires only**
  (burnable cells, all five checkpoints). Set
  `pos_weight_t = clamp((1 - r_t) / r_t, 1, 20) ** 0.5` (matching `app/ps1/models.py`'s
  square-root prevalence weighting).
- Weighted BCE: `F.binary_cross_entropy_with_logits(..., pos_weight=pos_weight)` masked
  to burnable cells, averaged per head.
- Masked soft Dice per head (`smooth=1`), also masked to burnable cells.
- Combine `loss = (1 - lambda) * BCE + lambda * Dice` with head weights
  `[0.5, 0.5, 1.5, 1.5]`, normalized by the head-weight sum.
- Validation-only selection over `lambda in {0.25, 0.5}` and checkpoint step
  `in {300, 450, 600}` **per run** on validation fires SYN040-043: maximize
  the mean of the two spread targets' unweighted fire-mean PR-AUC, standard
  packets; ties choose lower `lambda` (0.25), then earlier step. The chosen
  ensemble is frozen and scored once on untouched test fires SYN044-053.

No architecture, schedule, data, crop, seed, calibration or output-pipeline
change is made. Comparator per-fire scores are reused from
`docs/ps1_blackout/outputs/neural_spread_followup.json` (same run/fire seeds,
labels and standard packets). No test or CAL01 label tunes this experiment.

## Evaluation protocol and success rule

- Run seeds 0, 1, 2; SYN030–039 train, SYN040–043 validation, SYN044–053 test;
  fire RNG `1000 * run_seed + numeric suffix`; member seeds `0–4`, `5–9`,
  `10–14`.
- Fit on training fires only; select loss weight and checkpoint on validation
  only; score untouched test fires once after selection.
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
`docs/ps1_blackout/outputs/neural_spread_loss_weighting.json`.
Existing result JSONs are not overwritten.

## Result · negative · synthetic only

Executed 24 Dec 2026 on `NVIDIA GeForce RTX 4060 Laptop GPU` (`cuda`,
torch 2.11.0+cu130, CUDA 13.0, Python 3.13.12). Total runtime **1,212.178 s**
(runs 375.582 / 382.542 / 453.815 s). Selected `(lambda, step)`: run 0 →
(0.25, 300), run 1 → (0.5, 300), run 2 → (0.5, 300). Training prevalence
`pos_weight` saturated at `sqrt(20)=4.4721` for burning and both spread heads
in every run (affected `3.37–3.62`).

| Standard synthetic test fires | Improved M7 PR-AUC | Best comparator (trained_blend) | Gain [95% paired CI] | Wins by run | Brier new / comp | ECE new / comp |
|---|---:|---:|---|---|---:|---:|
| 30 min | 0.107825 | 0.104449 | +0.003376 [−0.006816, +0.012019] | 5/7, 2/8, 7/10 (14/25) | 0.015013 / 0.007953 | 0.027960 / 0.002188 |
| 60 min | 0.193875 | 0.200047 | −0.006172 [−0.020318, +0.005802] | 3/7, 3/8, 4/10 (10/25) | 0.026325 / 0.015440 | 0.039312 / 0.005564 |

Loss reweighting hurt calibration badly (Brier and ECE much worse) and did not
meet the gain or majority gate. **Verdict: rejected; keep M7 `skip` and
experimental.** All numbers are synthetic-only simulator evidence, never
real-fire or PS1/CAL01 evidence.
