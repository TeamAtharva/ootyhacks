# PS1 results explained

> **Historical copy (22 Dec 2026):** This file predates the saved-model replay (`app/ps1/replay.py`). Canonical current PS1 documentation: [`docs/ps1_blackout/README.md`](../../docs/ps1_blackout/README.md) and [`docs/ps1_blackout/reports/`](../../docs/ps1_blackout/reports/).

## What the pipeline does
1. **Clean** (`clean.py`): thermal percent values divided by 100; out-of-range and duplicate packets dropped (60,533 to 54,167); wind in km/h converted to m/s, impossible directions dropped (4,087 to 3,187); terrain feet converted to metres, -999 fuel set to missing, duplicates dropped (4,186 to 4,096 cells).
2. **Guard** (`visible()`): a packet counts only if `available_step <= cutoff`. This stops late packets leaking the future.
3. **Stage A, belief**: per sensor (DRONE_A, DRONE_B, SAT_A, GROUND_A) we build recent and all-time heat features per cell. LightGBM learns which sensors to trust and outputs P(burning now) and P(already affected).
4. **Physics prior** (`prior.py`): fire starts at the known ignition cell and spreads with a LightGBM ignition model trained on `historical_transitions.csv`, using visible wind, slope and fuel.
5. **Stage B, forecast**: simulate spread 3 and 6 steps from the belief, then a second LightGBM combines simulation, belief and features into P(new affected in 3 or 6 steps).

## How to read the numbers
- **PR-AUC** asks: when we rank cells by risk, how many of the top ones are truly new fire? A random ranking scores the base rate (for example 0.10). Ours scores 0.44, so about 4x better than chance and 2.6x better than the naive thermal baseline.
- **ROC-AUC** about 0.89 means a true new-fire cell is ranked above a non-fire cell 89% of the time.
- Late cutoffs have a high base rate (0.42 at cutoff 66 for 6 steps) because much of the map is already burning, so PR-AUC rises there without the task getting easier.

## Why not trust it yet
- One training fire, five correlated cutoffs. The score is likely optimistic for BLIND01 and BLIND02.
- Tuned constants (scale 0.5, stay 0.9) were chosen on the same data.
- Probabilities are overconfident in total mass, so a threshold for crew decisions would misfire without calibration.

## What to do next
1. Confirm with organizers: scoring metric, and whether a model may use the known ignition cell for blind scenarios (we do).
2. Done: corruption test re-run on the final model (blend v2 + 30% CNN); new_affected_3 PR .554 -> .394 at heavy corruption, still well above naive .166. See `results.md`, final-model section.
3. Done: detector, registry JSON, router and image reader (`app/ps1/mm/`). Not scored: no image data in PS1.
4. Open: Wildfire-FM / FirePFN plugins (scale mismatch, expected gain below the +.02 bar), blind-total rescale, any second fire to test on.
