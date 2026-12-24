# PS1 #25 · three-run synthetic protocol

Declared before fitting on main at 50fd6f4. These are simulator tests on one terrain. CAL01 was used for tuning elsewhere and stays outside the experiment.

```powershell
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5 --out docs/ps1_blackout/outputs/neural_spread_followup.json
```

* Run seeds 0, 1, 2 each generate 24 new fires. Use SYN030–039 to fit, SYN040–043 to calibrate and SYN044–053 to test. Fire RNG is 1000 × run seed + numeric suffix. Never replace a weak fire. Keys include the run seed. All 72 fire seeds are distinct and avoid the earlier 0–21.
* Refit the full blend and all networks per run. Use initialization blocks 0–4, 5–9, 10–14. Compare raw M7 to width 32 and width 44 four-head U-Nets, native CNN with blend affected, full blend, physics, persistence and distance. Include the validation-calibrated blend among competitors even if calibration fails. Report calibrated M7 separately. Use the same test labels and sensor realizations for every predictor at each damage level.
* Pool whole fires with equal weights. Omit only zero-positive PR-AUCs, keep every Brier score. Use 10,000 paired hierarchical bootstrap draws (seed 25), resampling runs then whole fires within each sampled run. Report percentile 95% intervals for means and paired gains, strict wins, ties and leave-one-fire-out gain ranges. Three runs give limited information about between-run uncertainty. These intervals describe fixed comparisons and do not adjust for choosing the best comparator.
* The primary comparison uses standard packets. Require a raw M7 mean PR-AUC gain of at least 0.020 against the highest mean non-M7 predictor at 30 or 60 minutes and strict wins on more than half the eligible fires in **each** run at that horizon. Passing would warrant review only. Damage tests are secondary.
* Fit monotone Platt maps on each run’s four standard validation fires only. Keep a four-head calibration candidate for further study only if **every** target improves mean Brier and mean run ECE (10 bins) on standard test packets and PR-AUC drops by at most 0.005. No model selection or refitting on test labels.
* Bounded follow-up attempts on this protocol (validation-selected checkpoints, OneCycleLR + EMA, weighted loss, full-grid) all missed the +0.020 gate; results are in [RESULTS.md](RESULTS.md) and [ARCHITECTURE.md](ARCHITECTURE.md). M7 remains experimental/skip; all scores synthetic-only.
