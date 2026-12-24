# PS1 #25 · bounded schedule/EMA experiment

Declared **before fitting** on 24 Dec 2026, following the ranked research note.
Synthetic simulator fires on one terrain only. CAL01 is never read, fitted,
selected or scored.

## Hypothesis

The previous validation-selected milestone attempt improved M7 from
`.094894/.178208` to `.112153/.199201` (30/60 min) but still failed the
`+0.020` gate. Constant `lr=0.002` for 600 steps causes late-step oscillation
on ten training fires. A single bounded training-schedule change — OneCycleLR
with a 10% warmup and cosine decay plus EMA weight averaging over 1,000 steps —
should reduce that variance and build on the validation-selected checkpoint
gain, without changing M7 architecture, inputs, 67 channels, crops, loss,
augmentation, seeds or ensemble size.

## One bounded change

Keep the existing M7 `ResNet18UNet` width 16, 67 features, 40x40 random crops,
batch 16, unweighted masked BCE, flip/rotate augmentation, five members and
the existing three-run split exactly as in `FOLLOWUP.md`. Change only the
training schedule/weight averaging:

- **Optimizer/schedule:** AdamW with `OneCycleLR(max_lr=0.002,
  total_steps=1000, pct_start=0.10, anneal_strategy="cos", div_factor=4.0,
  final_div_factor=50.0)` (start LR 0.0005, peak 0.002, final 1e-5) instead of
  constant `lr=0.002` for 600 steps.
- **EMA:** initialize an EMA copy at step 100 from that step's weights, then
  update every step with `decay=0.99` (`ema = .99 * ema + .01 * current`).
- **Validation-only selection:** save the EMA ensemble at steps
  `100, 200, ..., 1000` and select **one step per run** maximizing the mean of
  the two spread targets' (`new_affected_3`, `new_affected_6`) unweighted
  fire-mean PR-AUC on validation fires SYN040–043 with standard packets. Ties
  choose the earlier step. Selected EMA weights are frozen and scored once on
  untouched test fires SYN044–053.

No architecture, loss, data, crop, seed or calibration change is made.
Comparator per-fire scores are reused from
`docs/ps1_blackout/outputs/neural_spread_followup.json` (same run/fire seeds,
labels and standard packets); no test or CAL01 label tunes this experiment.

## Evaluation protocol and success rule

- Run seeds 0, 1, 2; SYN030–039 train, SYN040–043 validation, SYN044–053 test;
  fire RNG `1000 * run_seed + numeric suffix`; five member seeds per run
  `0–4`, `5–9`, `10–14`.
- Fit on training fires only; select step on validation only; score untouched
  test fires once after selection.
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
`docs/ps1_blackout/outputs/neural_spread_schedule_ema.json`.
Existing result JSONs are not overwritten.

## Result · negative gate · synthetic only

Executed 24 Dec 2026 on `NVIDIA GeForce RTX 4060 Laptop GPU` (`cuda`,
torch 2.11.0+cu130, CUDA 13.0, Python 3.13.12). Total runtime **1,338.220 s**
(runs 516.845 / 447.526 / 373.531 s). Selected EMA steps: run 0 → **1000**
(validation spread PR-AUC 0.184947), run 1 → **600** (0.143350), run 2 → **700**
(0.151823). No test or CAL01 label entered selection.

| Standard synthetic test fires | Improved M7 PR-AUC | Best comparator (trained_blend) | Gain [95% paired CI] | Wins by run | Brier new / comp | ECE new / comp |
|---|---:|---:|---|---|---:|---:|
| 30 min | 0.114469 | 0.104449 | +0.010020 [+0.004477, +0.015345] | 5/7, 8/8, 7/10 (20/25) | 0.007807 / 0.007953 | 0.003199 / 0.002188 |
| 60 min | 0.207577 | 0.200047 | +0.007529 [−0.004312, +0.018568] | 6/7, 3/8, 6/10 (15/25) | 0.014870 / 0.015440 | 0.002952 / 0.005564 |

This improved both horizons and cut 60-minute ECE below the blend, but the
30-minute gain (+0.007704 → +0.010020) is still below the +0.020 bar, and
60 minutes lacks a strict majority in run 1. **Verdict: failed the predeclared
gate; keep M7 `skip` and experimental.** All numbers are synthetic-only
simulator evidence, never real-fire or PS1/CAL01 evidence.
