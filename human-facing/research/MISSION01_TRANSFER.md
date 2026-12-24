# Mission 01 six-patch leave-one-patch-out transfer (#20)

Scope: Mission 01 regional risk model only; separate from PS1/CAL01 and from the historical
four-region prototype. Code: `app/risk/biome_eval.py` (fold manifest), `app/risk/tables.py`,
`app/risk/evaluate.py`, `app/risk/transfer.py`. Fold manifest output:
`human-facing/research/results/biome_fold_manifest.json`.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m app.risk.biome_eval      # fixed fold manifest
.\.venv\Scripts\python.exe -m app.risk.evaluate nilgiris
.\.venv\Scripts\python.exe -m app.risk.transfer
.\.venv\Scripts\python.exe -m pytest tests/test_biome_eval.py tests/test_risk_trust.py -q
```

Fixed splits: train 2012-2020, validation 2021-2022, test 2023-2025; 1:30 negative sampling
(`NEG_PER_POS=30`), seed 7; weather lag 1; held-out patch excluded from all training and
validation rows for its fold. Transfer features exclude `recent_near` (active-fire continuation),
`place_km` (Nilgiris-only village distance) and `doy` (season peaks differ by hemisphere);
`hist_rate` is added only in the "+ own history" rows.

## Verified headline results (test years 2023-2025)

| Held-out patch | Test fire cell-days | Own patch only | Other five, 0% own days | Other five + own history | Own fire history only |
|---|---:|---:|---:|---:|---:|
| nilgiris | 1,391 | 23.5% | 3.9% | 5.9% | 28.4% |
| kutai | 1,383 | 33.7% | 4.7% | 13.6% | 35.8% |
| simlipal | 2,618 | 9.1% | 8.9% | 11.1% | 12.2% |
| blue_mountains | 215 | 10.2% | 9.8% | 14.4% | 0.0% |
| wood_buffalo | 12,564 | 3.5% | 5.1% | 2.7% | 2.9% |
| kumaon | 7,311 | 9.8% | 5.8% | 6.7% | 8.7% |

Nilgiris same-patch same-day: 4,837,824 test rows, 1,391 fire cell-days, 454 test days,
top-5% 46.3%, PR-AUC 0.01579, ROC-AUC 0.8923; lag-1 4,805,856 rows, 1,391 fires, 451 days,
top-5% 46.2%, PR-AUC 0.01745. Full values: `results/risk_nilgiris.json`,
`results/risk_transfer.json`.

## Limitations

- **Mixed transfer result, not uniform generalization:** zero-shot + own history does not beat
  own fire history on nilgiris (5.9% vs 28.4%), kutai (13.6% vs 35.8%) or kumaon (6.7% vs 8.7%);
  simlipal and blue_mountains favor the transfer rows; wood_buffalo is near-baseline. Do not
  claim cross-biome transfer wins everywhere.
- **Low-power patches:** blue_mountains has only 215 test fire cell-days; wood_buffalo is
  episodic (zero validation-calibration positives in 2020-21, 12,564 test fires concentrated in
  extreme years). CIs are wide and per-patch results must not be pooled as independent biomes.
- **Leakage boundary:** target-day labels and target-day weather/fire history are not used as
  training inputs; `hist_rate` is earlier-season wildfire history only, never current-day fire.
  Features excluded above cannot transfer across biomes; the model still needs the held-out
  patch's own history for the "+ own history" rows.
- **Robustness caveat from re-run (fixed in code for future runs):** the committed
  `risk_transfer.json` was generated before per-fold seeding, so CIs and 10%/25% few-shot rows
  for non-nilgiris patches differed from a fresh end-to-end run (e.g. kutai 25% top-5% 8.24%
  committed vs 15.84% fresh; simlipal 25% trees 1130 vs 354). `app/risk/transfer.py` now gives
  each patch its own deterministic RNG (`fold_rng(patch, offset)`), so fresh and resumed runs
  are reproducible per fold; the headline table is RNG-independent. The committed
  `risk_transfer.json` was not regenerated (headline values remain exact; non-headline values
  stay from the earlier run until a full transfer re-run).
- **Trust layer limits:** per-patch trust reports (`results/trust_report.json`) measured 5 of 6
  patches; wood_buffalo is `insufficient_data`; fire-class inclusion is 0 at 0.90/0.95; these
  are per-patch held-out-year checks, not cross-biome guarantees.
- **No PS1/CAL01 mixing:** Mission 01 transfer numbers are separate from PS1's single tuned
  CAL01 scenario and from synthetic-fire results.
- **Data scope:** these six design patches are not guaranteed independent biomes; all test
  regions are six fixed ~100 km boxes with documented weather/label gaps in
  `MISSION01_DATA_FOUNDATION.md` and `dataset_manifest.json`.
