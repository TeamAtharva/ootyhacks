# PS1 #25 · final bounded M7 improvement attempt

Declared **before fitting** on 24 Dec 2026. This is a synthetic-only simulator
experiment on one terrain. CAL01 is not used for fitting, selection or scoring.
No real-fire evidence is claimed.

## Hypothesis

M7's fixed 600-step final weights are noisy under the constant-learning-rate
training schedule: all five ensemble members stop at the same arbitrary step
regardless of how their spread ranking behaves on the validation fires. A
validation-selected checkpoint among predeclared training milestones will give
better spread ranking than the fixed final step, without changing the model
architecture, inputs, loss, data, seeds or training budget.

## One bounded change

Keep the existing M7 `ResNet18UNet` width 16, 67 features, 40x40 crops, batch 16,
AdamW lr 0.002, unweighted BCE, augmentation, five ensemble members and 600-step
budget exactly as in `FOLLOWUP.md`. During each member's existing 600-step
training run, save weights at steps **300, 450 and 600**. For each run, form the
five-member ensemble at each milestone and select **one milestone per run** by
the validation fires only:

- selection metric: mean over the two spread targets (`new_affected_3`,
  `new_affected_6`) of the unweighted fire-mean PR-AUC on the four validation
  fires SYN040–043, standard packets;
- tie-break: earlier milestone (300, then 450, then 600);
- selected ensemble weights are then frozen and scored once on the untouched
  test fires SYN044–053.

No other architecture, loss, schedule, data or calibration change is made.
Comparator per-fire scores are reused from
`docs/ps1_blackout/outputs/neural_spread_followup.json`, which used the same
run seeds, fire seeds, simulation labels and standard test packets; no
comparator is refitted or tuned.

## Evaluation protocol

- Run seeds 0, 1, 2; partitions SYN030–039 train, SYN040–043 validation,
  SYN044–053 test; fire RNG `1000 * run_seed + numeric suffix`; five member
  seeds per run as in `FOLLOWUP.md`.
- Fit only on training fires. Select milestone only on validation fires. Score
  the untouched test fires once after selection. Never tune on test or CAL01.
- Pool whole fires with equal weights, omit only undefined PR-AUCs, keep every
  Brier score, use the same 10,000 paired hierarchical bootstrap draws (seed 25)
  resampling runs then whole fires, and report strict wins, ties, paired 95%
  percentile intervals, leave-one-fire-out margins, Brier and 10-bin ECE.
- Every number is **synthetic-only simulator evidence**, never real-fire or
  PS1/CAL01 field evidence.

## Success rule (same gate as `FOLLOWUP.md`)

M7 passes this attempt only if, on standard test packets, the raw improved M7
ensemble achieves a mean PR-AUC gain of at least **+0.020** over the highest
mean non-M7 comparator (from the existing follow-up comparison, excluding
`m7` and `m7_platt`) at **30 or 60 minutes**, **and** wins strictly on more
than half of the eligible fires in **each** of the three runs at that horizon.
Passing would warrant human review only; it would not by itself change replay,
shared weights or registry. Failing keeps M7 `skip` and experimental.

## Output

New result file: `docs/ps1_blackout/outputs/neural_spread_improvement.json`.
Existing result JSONs are not overwritten.

## Result · negative · synthetic only

Executed 24 Dec 2026 on `NVIDIA GeForce RTX 4060 Laptop GPU` (`cuda`,
`torch 2.11.0+cu130`, CUDA 13.0, Python 3.13.12, numpy 2.5.3, pandas 3.0.6,
lightgbm 4.7.0, scikit-learn 1.9.1, scipy 1.18.1). Total runtime
**1,010.792 s** (runs 337.659 / 335.842 / 337.085 s). The temporary CUDA venv
needed `pyarrow==26.0.1` installed for the PS1 parquet reader; no repository
dependency files were changed.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe -m app.ps1.neural_spread.improve --data data/ps1 --seed 0 --steps 600 --members 5 --out docs/ps1_blackout/outputs/neural_spread_improvement.json
```

Validation-selected milestones: run 0 → **300** (validation spread PR-AUC
0.174144), run 1 → **300** (0.136684), run 2 → **450** (0.157546). No test
labels entered selection; CAL01 was not read.

| Standard synthetic test fires | Improved M7 PR-AUC | Best non-M7 comparator | Gain [95% paired CI] | Wins by run | LOO margin range | Brier new / comp | ECE new / comp |
|---|---:|---:|---|---|---|---:|---:|
| 30 min | 0.112153 | 0.104449 (trained_blend) | +0.007704 [−0.002250, +0.016082] | 5/7, 6/8, 8/10 (19/25) | +0.006006..+0.009450 | 0.007873 / 0.007953 | 0.005154 / 0.002188 |
| 60 min | 0.199201 | 0.200047 (trained_blend) | −0.000846 [−0.015856, +0.012870] | 3/7, 3/8, 6/10 (12/25) | −0.003681..+0.001465 | 0.015064 / 0.015440 | 0.007006 / 0.005564 |

Previous fixed-600-step M7 was 0.094894 / 0.178208 at 30 / 60 min. The
validation-selected milestone improved 30-minute PR-AUC and won a strict
majority in every run there, but its gain **+0.007704 is below the +0.020
bar**; at 60 minutes the gain was negative and it did not win a strict
majority in any run. **Verdict: failed the predeclared gate. Keep M7 `skip`
and experimental; keep replay unchanged; no wiring proposed.** All numbers are
synthetic simulator evidence only, never real-fire or PS1/CAL01 evidence.
