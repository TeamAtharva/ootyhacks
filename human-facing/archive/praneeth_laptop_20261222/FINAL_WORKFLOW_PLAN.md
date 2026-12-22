# PS1 "The Blackout" - FINAL WORKFLOW PLAN (Team 0TY141)

Written 2026-12-22. Supersedes PS1_PIPELINE_MAP.txt (short version). Linked from: nowhere yet; add to TeamAtharva README at the final push.
User verbatim: "final workflow plan".

## 0. Rules
- ONE final push, TeamAtharva/ootyhacks only. Never Saireddy21072007/ooty_hacks. Never datasets_all.zip. No AI attribution.
- TODO confirm with organizers: deadline (22 vs 24 Dec), metric, output format, crew semantics.
- A model joins the final blend only if it beats the bar: +0.02 PR on new3 or new6 over the current blend, CAL01 leave-one-cutoff-out (LOCO). Otherwise it is a documented ablation. We report the number either way.

## 1a. Source of this plan
This is the multi-model plan from `C:\Users\Som Praneeth\Downloads\wildfire_pipeline_multimodel.md` (also pushed as TeamAtharva docs/FINAL_ARCHITECTURE.md). Same stages A-F and same IDs: M1 CA simulator, M2 LightGBM + isotonic, M3 ASUFM, M4 eitanlebras U-Net, M5 image-to-grid reader, M6 greedy crew. Extra IDs added here: M2c (CNN, joins blend at 30%), M7 (WildfireSpreadTS ResNet18-UNet, proposed). Router rule from that doc: run all candidates, keep the best on held-out cutoffs; fallback M1 alone + banner.

## 1. Principle
Open-source model WITH working weights -> goes into the pipeline as a candidate, through the adapter (stage A).
Open-source model WITHOUT weights -> we rebuild its architecture at our scale (64x64, 10 min, 100 m) and train it.
Our own models (M1, M2, CNN) stay as the base.

Sources on disk: `C:\Users\Som Praneeth\Documents\sota_models\` (fire-asufm, fire-spread-forecast, WildfireSpreadTS, mesogeos, mesogeos_becker, weights\Wildfire-FM, weights\FirePFN).
Excel with the model choices: `C:\Users\Som Praneeth\Desktop\Wildfire_Model_Choices_v3.xlsx`, `C:\Users\Som Praneeth\Desktop\FINAL_MODELS_AND_DOWNLOADS.xlsx`, datasets `C:\Users\Som Praneeth\Desktop\Wildfire_Datasets_Master.xlsx`.

## 2. Pipeline
Input -> A Adapter/detector -> B Clean -> C Router (registry JSON) -> D Model pool -> E Ensemble + calibration -> F Crew planner -> Output.
Fallback: router or model fails -> M1 alone + banner.

## 3. What runs, why, and where it feeds

| # | Run | Stage | Why | Bar / output | Status |
|---|-----|-------|-----|--------------|--------|
| 1 | Finish blind run: `predict_blind3.py` (blend 70% + aug CNN 30%) | E | CAL01 LOCO new3 .547 / new6 .698 vs blend .522 / .666 | `blind_predictions_v3.csv` sane, no NaN | RUNNING, log `m2/predict_blind3.log`, untested script |
| 2 | Adapter + detector + `registry.json` | A, C | Organizer rule "any format"; needed to plug in ANY outside model | reads CSV/JSON/GeoTIFF/Parquet; routes by data type | not built |
| 3 | Wildfire-FM and FirePFN weights through adapter | D | They have weights, so use them (user's point) | join if +.02 else ablation. Risk: fixed 16 channels, 12 h scale | weights downloaded |
| 4 | Rebuild eitanlebras U-Net (1.94M params) at our scale | D | Dead weights; small and cheap | +.02 | not built |
| 5 | Rebuild WildfireSpreadTS ResNet18-UNet, pretrain on a reduced WSTS slice (~25 GB), fine-tune CAL01 | D | Only way to get a multi-fire pretrain | +.02 | not built |
| 6 | Rebuild ASUFM (needs `timm`) | D | Dead weights; heaviest; last | +.02 | not built, only if time |
| 7 | DEM + ESA WorldCover + OSM features | D, F | Slope/fuel for spread; roads for crew travel | +.02; crew travel time | not built |
| 8 | ERA5 weather | B, D | Gap filling and wind under data loss | heavy-corruption new3 > .384 | not built |
| 9 | Image-to-grid reader M5 (FIgLib/D-Fire/Sen2Fire sample) | A | Shows image input works | runs end to end on 1 image | not built |
| 10 | Per-cutoff rescale of blind totals | E | Blind p_new totals 5-35% above CAL01 truth | totals near CAL01 | not built |
| 11 | Rerun robustness on final blend | B | Judges test dirty data | numbers in README | not rerun on final |
| 12 | Update results docs and Excel `5_RESULTS_CAL01`, mark M3 status | docs | Stale | consistent numbers | pending |
| 13 | ONE push to TeamAtharva + README index | - | Team needs one clean state | - | pending |

Order: 1, 2, 3, 7, 8, 4, 5, 10, 11, 9, 6, 12, 13. Runs 4-6 are cut first if time runs out.

## 4. Done so far (CAL01 LOCO mean PR; naive baseline new3 .166 / new6 .259)
| Model | burning | new3 | new6 |
|-------|---------|------|------|
| M1 CA ensemble | - | .29 | .42 |
| LightGBM + isotonic | .417 | .448 | .632 |
| + boost features | .443 | .496 | .648 |
| blend v2 (LGBM+MLP+ET) | .450 | .522 | .666 |
| U-Net CNN alone | .375 | .468 | .668 |
| blend + 30% CNN | .446 | .547 | .698 |
Heavy corruption (50% lost / 30% dup / 25% garbage), blend v2: burning .331, new3 .384, new6 .585.
Crew greedy: 157 of 1693 true new-burning cells treated vs 42 random.

## 5. Honest limits
- One labelled fire, 5 correlated cutoffs, parameters tuned on it. No true test set. Blind has no truth.
- Published numbers (ASUFM ~.39 PR-AUC, WSTS ~.468 AP) are a different task (next-day, 375 m, many fires). Do not claim "beat the literature".
- Pretrained or rebuilt models may not help at our scale. If below the bar, they are dropped and stated.
- Metric and format unconfirmed.

## 6. Housekeeping
- Rotate Kaggle token (printed once).
- `pip install timm ortools shap` as needed.
- Regenerate `C:\Users\Som Praneeth\Desktop\sendingtoniru.zip` at the end (stale).

## 7. Status as of 2026-12-22 (supersedes status in sections 3-4)
| Run | State | Result (CAL01 LOCO PR new3 / new6) |
|---|---|---|
| 1 blind v3 | DONE | blend v2 + 30% aug CNN; 40,960 rows |
| 2 detector, registry, router | DONE | `app/ps1/mm/`, tests pass |
| 3 M5 image reader | DONE, unscored | no image data in PS1 |
| 4 router weights | DONE | M1 mix best +.013/+.014 < +.02 bar, M1 weight 0 |
| 5 robustness on final | DONE | heavy corruption .394 / .591 (clean .554 / .696) |
| 6 seed spread | DONE | 3-seed mean ~.546 / ~.691, noise +-.01 |
| 7, 8 WSTS | BLOCKED | no data, scale mismatch |
| M3 ASUFM, M4 eitanlebras | SKIP | weights unavailable; rebuild only on user go |
| Wildfire-FM, FirePFN plugins | NOT DONE | weights downloaded, adapter not written |
| predict.py + requirements.txt | DONE | `cd app/ps1 && python predict.py` |
| Organizer questions | DRAFTED, not sent | `ORGANIZER_QUESTIONS.md` |
| Final push | WAITING | TeamAtharva only, after deadline confirmed (22 vs 24 Dec) |
All scores are from one fire (CAL01) that we also tuned on. No blind truth.

## 8. Audit
See [WHAT_ALL_YOU_NEED_TO_IMPROVE.md](WHAT_ALL_YOU_NEED_TO_IMPROVE.md) (22 Dec 2026): test results on unfamiliar input, faults found, and the fix order.
