# PS1 results explained (as of 2026-12-22)

## What the pipeline does
1. **Clean** (`clean.py`): thermal percent values divided by 100; out-of-range and duplicate packets dropped (60,533 to 54,167); wind in km/h converted to m/s, impossible directions dropped (4,087 to 3,187); terrain feet converted to metres, -999 fuel set to missing, duplicates dropped (4,186 to 4,096 cells).
2. **Guard** (`visible()`): a packet counts only if `available_step <= cutoff`. This stops late packets leaking the future.
3. **Stage A, belief**: per sensor (DRONE_A, DRONE_B, SAT_A, GROUND_A) we build recent and all-time heat features per cell, plus evidence time-profile features (`m2/m2_boost.py`). Models learn which sensors to trust and output P(burning now) and P(already affected).
4. **Physics prior** (`prior.py`): fire starts at the known ignition cell and spreads with a LightGBM ignition model trained on `historical_transitions.csv`, using visible wind, slope and fuel. Gated thermal assimilation pulls the simulated state toward strong evidence.
5. **Stage B, forecast**: simulate spread 3 and 6 steps from the belief, then a blend of LightGBM (5 seeds), a GPU MLP bag and ExtraTrees (weights 0.5/0.3/0.2, `m2_ml_blend/m2_blend.py` in the experiment scripts; `app/ps1/models.py` in the saved model) combines simulation, belief and features into P(new affected in 3 or 6 steps). The saved model also uses a 30% rank-weight CNN. See `app/ps1/ARCHITECTURE.md` and `../README.md` for the current `replay.py` scores.
6. **Calibration**: cross-fitted isotonic regression on the forecast probabilities.
7. **Crew** (`crew.py`): greedy assignment of the 6 units in `resources.csv` to the highest forecast mass.

## How to read the numbers
- **PR-AUC** asks: when we rank cells by risk, how many of the top ones are truly new fire? A random ranking scores the base rate (0.10 for new_affected_3). Blend v2 scores 0.52, about 5x chance and 3x the naive thermal baseline.
- **ROC-AUC** about 0.89 (v1) means a true new-fire cell is ranked above a non-fire cell 89% of the time.
- Late cutoffs have a high base rate (0.42 at cutoff 66 for 6 steps) because much of the map is already burning, so PR-AUC rises there without the task getting easier.
- Mean PR over 5 cutoffs, burning / affected / new3 / new6: naive .177/.713/.166/.259, v1 .417/.954/.448/.632, blend v2 .450/.956/.522/.666. Full table in `results.md`.

## Why not trust it blindly
- One training fire, five correlated cutoffs. The score is likely optimistic for BLIND01 and BLIND02, and no blind truth exists.
- Scale 0.5, stay 0.9, the assimilation gate and blend weights were chosen on the same data.
- Calibrated mass on blind is still 5-25% high at some cutoffs.
- Crew logic is our own assumption; organizers allow it (22 Dec). Scoring metric is still `TODO: confirm`.
- The current saved model (`replay.py`) has different scores from the experiment table: burning `.454`, affected `.957`; new-fire depends on the counting mask (`.525/.665` on truly unaffected cells with `given_unaffected=True`, `.365/.521` default on truly unaffected cells, `.257/.411` default on all burnable cells). See `../README.md`.

## What to do next
1. Confirm with organizers: scoring metric, and whether a model may use the known ignition cell for blind scenarios (we do).
2. Done: corruption test re-run on the final model (blend v2 + 30% CNN); new_affected_3 PR .554 -> .394 at heavy corruption, still well above naive .166. See `results.md`, final-model section.
3. Done: detector, registry JSON, router and image reader (`app/ps1/mm/`). Not scored: no image data in PS1. Note: M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored; the router is not used by `replay.py`.
4. Open: unseen synthetic-fire run, router integration or removal, crew re-score/improvement, blind-total rescale, any second fire to test on. See `../../ROADMAP.md`.
