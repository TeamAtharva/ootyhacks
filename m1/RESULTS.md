# M1 results (CA fire-spread simulator, GPU ensemble)

New file; documents m1\m1_gpu.py, eval_m1.py, tune_loco.py, test_m1.py. User said "go M1".

Data: CAL01 only, cutoffs 18/30/42/54/66, burnable cells, PR-AUC (precision-recall area).
Start state: `prior_assim` (physics prior + gated thermal assimilation). Device: RTX 5060 (CUDA).

| Target | Deterministic | GPU ensemble (n=300) |
|---|---|---|
| new_affected_3 | .274 | .290 |
| new_affected_6 | .405 | .418 |

- Ensemble runtime: about 0.05 s per forecast after a 3.5 s warm-up.
- Leave-one-cutoff-out tuning of scale/stay (grid 5x3, n=100): held-out mean .328 vs fixed (0.5, 0.9) .340. The grid winner on all cutoffs is also (0.5, 0.9). Tuning gives no honest gain; keep 0.5 / 0.9.
- Tests: 4 passed (shape/range, zero probability = no spread, spread stays local, wind direction).

Improvement sweep (m1\improve.py, deterministic, mean of 5 cutoffs, avg of new3/new6 PR): baseline .323. Assimilation grid w x thr x rad (48 combos) best .331 (w=.95, thr=.3, rad=1), a +.008 gain inside noise; rad>=3 hurts badly (down to .106, false alarms spread). Per-source weighting (drop sat/ground/drone) did not help (.298-.307, all below baseline). Spread exponent on P: 1.0 best (.323); 0.7/1.2/1.5 collapse to .09-.19. Conclusion: M1 is at a plateau about .32-.33; no cheap lever left.

Caveats: one scenario; M1 alone is below the M2 LightGBM+isotonic model (new3 .448, new6 .632), so M1's role is a physics prior and ensemble spread, not the best scorer; metric and output format are TODO confirm.
