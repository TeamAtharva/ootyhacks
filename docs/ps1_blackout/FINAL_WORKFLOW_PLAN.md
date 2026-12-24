# PS1 "The Blackout" - FINAL WORKFLOW PLAN (Team 0TY141)

Planning record, written 2026-12-22; status reconciled 2026-12-23 with the current checkout (HEAD `8991418`). Longer version of [PS1_PIPELINE_MAP.txt](PS1_PIPELINE_MAP.txt). Section 7 supersedes the statuses in sections 3 and 4.
The one launch command is `python run_demo.py --data data/ps1`; the core command is `python app/ps1/replay.py --data data/ps1 --out out` (saved weights, `top_risk.csv`, physics fallback); current scores are in [README.md](README.md).

## 0. Rules
- Organizers answered on 22 December: deadline 24 December, no fixed input or output format, own crew logic allowed. See [ORGANIZER_QUESTIONS.md](ORGANIZER_QUESTIONS.md). Scoring metric: `TODO: confirm`.
- A model joins the final blend only if it beats the bar: +0.02 PR on new3 or new6 over the current blend, CAL01 leave-one-cutoff-out (LOCO). Otherwise it is a documented ablation. We report the number either way.

## 1a. Source of this plan
This is the multi-model plan from [FINAL_ARCHITECTURE.md](../FINAL_ARCHITECTURE.md). Same stages A-F and same IDs: M1 CA simulator, M2 LightGBM + isotonic, M3 ASUFM, M4 eitanlebras U-Net, M5 image-to-grid reader, M6 greedy crew. Extra IDs added here: M2c (CNN, joins blend at 30%), M7 (WildfireSpreadTS ResNet18-UNet, proposed). Router rule from that doc: run all candidates, keep the best on held-out cutoffs; fallback M1 alone + banner.

## 1. Principle
Open-source model WITH working weights -> goes into the pipeline as a candidate, through the adapter (stage A).
Open-source model WITHOUT weights -> we rebuild its architecture at our scale (64x64, 10 min, 100 m) and train it.
Our own models (M1, M2, CNN) stay as the base.


## 2. Pipeline
Input -> A Adapter/detector -> B Clean -> C Router (registry JSON) -> D Model pool -> E Ensemble + calibration -> F Crew planner -> Output.
Fallback: router or model fails -> M1 alone + banner.

## 3. What runs, why, and where it feeds

> **Historical plan table — see [section 7](#7-status-as-of-2026-12-23-supersedes-status-in-sections-3-4) and the current README/AUDIT for actual state.** The statuses below were written on 22 December before the saved-weight replay, top-risk output, upload/run UI and one-command demo; words such as "not built" or "RUNNING" in this table are the original planning record and are superseded by section 7.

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
| 9 | Image-to-grid reader M5 (FIgLib/D-Fire/Sen2Fire sample) | A | Shows image input works | runs end to end on 1 image | passes cleaning; not wired into replay |
| 10 | Per-cutoff rescale of blind totals | E | Blind p_new totals 5-35% above CAL01 truth | totals near CAL01 | not built |
| 11 | Rerun robustness on final blend | B | Judges test dirty data | numbers in README | not rerun on final |
| 12 | Update results docs and Excel `5_RESULTS_CAL01`, mark M3 status | docs | Stale | consistent numbers | pending |

Order: 1, 2, 3, 7, 8, 4, 5, 10, 11, 9, 6, 12. Runs 4-6 are cut first if time runs out.

## 4. Done so far (CAL01 LOCO mean PR; naive baseline new3 .166 / new6 .259)

> Historical snapshot only; section 7 supersedes these statuses. CAL01 is one fire that was also used for tuning, so all scores here are optimistic; new3/new6 count only cells truly not yet affected.
| Model | burning | new3 | new6 |
|-------|---------|------|------|
| M1 CA ensemble | - | .29 | .42 |
| LightGBM + isotonic | .417 | .448 | .632 |
| + boost features | .443 | .496 | .648 |
| blend v2 (LGBM+MLP+ET) | .450 | .522 | .666 |
| U-Net CNN alone | .375 | .468 | .668 |
| blend + 30% CNN | .446 | .547 | .698 |

new3 and new6 here count only cells that are truly not yet affected, which is easier than counting all burnable cells.

Heavy corruption (50% lost / 30% dup / 25% garbage), blend v2: burning .331, new3 .384, new6 .585.
Crew greedy (older pipeline): 157 of 1693 true new-burning cells treated vs 42 random. The current planner is scored differently: see [README.md](README.md).

## 5. Honest limits
- One labelled fire, 5 correlated cutoffs, parameters tuned on it. No true test set. Blind has no truth.
- Published numbers (ASUFM ~.39 PR-AUC, WSTS ~.468 AP) are a different task (next-day, 375 m, many fires). Do not claim "beat the literature".
- Pretrained or rebuilt models may not help at our scale. If below the bar, they are dropped and stated.
- Scoring metric unconfirmed.

## 7. Status as of 2026-12-23 (supersedes status in sections 3-4)
| Run | State | Result (scope labelled per row) |
|---|---|---|
| 1 blind v3 | DONE | blend v2 + 30% aug CNN; 40,960 rows |
| 2 detector, registry, router | DONE | `app/ps1/mm/`, tests pass; experiment only, not used by `replay.py` |
| 3 M5 image reader | PARTIAL, unscored: M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored; not connected to the demo, no real-image test | no image data in PS1 |
| 4 router weights | DONE | M1 mix best +.013/+.014 < +.02 bar, M1 weight 0 |
| 5 robustness on final | DONE | heavy corruption .394 / .591 (clean .554 / .696); damaged-sensor scoring also in `outputs/damaged_sensors.json` |
| 6 seed spread | DONE | 3-seed mean ~.546 / ~.691, noise +-.01 |
| 7, 8 WSTS | SKIP | no data, scale mismatch; M7 synthetic follow-up is experimental, not registered or in replay; three-run follow-up plus bounded research follow-ups (best OneCycleLR + EMA 0.114469 / 0.207577 spread PR-AUC, gate not met) remain experimental/synthetic-only |
| M3 ASUFM, M4 eitanlebras, FirePFN | SKIP | weights unavailable or 12-hour fixed-step mismatch; not in demo |
| Wildfire-FM plugin | FINISHED, REJECTED (`skip`) | scored on older CAL01 blend: w0 .520/.650, w.1 .444/.608, w.5 .268/.414, w1 .128/.216 (new3/new6); every weight lowered scores |
| Ranked top-risk list | DONE (`b2b91ea`, `ac0a593`) | `top_risk.csv` (20 cells per checkpoint), `GET /v1/top-risk/...`, top-risk map panel |
| Upload/run interface and one launch command | DONE (`ac0a593`) | `POST /v1/runs`, status/results/map endpoints, offline upload page, `python run_demo.py --data data/ps1`; CI in `.github/workflows/tests.yml` |
| Offline command | DONE | `app/ps1/replay.py`; `predict.py` is the older experiment |
| Tests | VERIFIED | pinned `.venv`: **232 passed, 8 warnings in 769.64s (12:49)**; plain collection **232 tests collected in 4.08s** (`pytest.ini`) |
| Organizer questions | ANSWERED, except metric and ignition cell | [ORGANIZER_QUESTIONS.md](ORGANIZER_QUESTIONS.md) |
| Final push | WAITING | TeamAtharva only. Organizers answered 22 Dec: deadline 24 December 2026 |
CAL01 scores are from one fire (CAL01) that we also tuned on. No blind truth. M7 rows are synthetic-only. Full team model decisions: [`AUDIT.md`](../team/AUDIT.md#model-decisions-for-the-submission-team-status-tables-reconciled-with-this-checkout).

## 8. Audit
See [WHAT_ALL_YOU_NEED_TO_IMPROVE.md](../team/WHAT_ALL_YOU_NEED_TO_IMPROVE.md) (22 Dec 2026): test results on unfamiliar input, faults found, and the fix order.
