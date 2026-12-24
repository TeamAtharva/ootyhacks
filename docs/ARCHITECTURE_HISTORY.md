# Architecture history and variant reconciliation

This file records how the repository's architecture documents and code variants evolved, with Git commit IDs and dates. It is a map of what exists and what was only proposed; it is not a new design document.

All dates are commit dates from the local Git history (2026). "Implemented" means code is present and has a retained output or test in this checkout. "Proposed" means no matching runnable path was found.

## 1. Commit timeline

| Commit | Date | What changed | Architecture significance |
|---|---|---|---|
| `e14f305` | 2026-12-20 | Initial `README.md` | Empty repository seed |
| `b00d060` | 2026-12-20 | Initial commit (same tree) | Repository setup |
| `8f39e11` | 2026-12-20 | Populated Fireline team databank | First research record: DATA_CARDS, FINDINGS, LIMITATIONS, PRIOR_WORK, profile outputs, attachments |
| `dc63a1e` | 2026-12-20 | Populated runnable app | Four-region risk/spread/crew code under `app/` |
| `91d63af` | 2026-12-20 | Dataset report and generated figures | `DATASET_INFO.md`, report scripts and `research/results/figures/` |
| `9ea4c8f` | 2026-12-20 | Submission docs under `docs/` | `PROBLEM_STATEMENT`, `SOLUTION_APPROACH`, `PIPELINE_DIAGRAM`, `DATASET_INFO`, `SUBMISSION_DOSSIER`, `docs/figures/` |
| `a35c32c` | 2026-12-20 | Merge team databank with app | Established the current two-layer layout: `docs/` + `human-facing/` beside `app/` |
| `85b5e47` | 2026-12-21 | Dataset and model-combination documentation | Added `MODEL_COMBINATION.md`, `KAGGLE_DATASETS.txt`, updated dataset report and figures |
| `1f88beb` | 2026-12-21 | Documentation refactor | Tightened problem, solution, dossier and dataset wording |
| `001ebd2` | 2026-12-21 | PS1 brief, dataset zip, benchmark sheet | Added PS1 organizer materials under `docs/ps1_blackout/` |
| `807e2da` | 2026-12-21 | Duplicate benchmark sheet at `docs/` root | Later deleted by `b1fae33`; canonical sheet lives under `docs/ps1_blackout/` |
| `bd7aa62` | 2026-12-21 | Initial issue workflow and architecture suggestions | Added the first `ISSUE_WORKFLOW.md` (11 TeamAtharva issues) and `ARCHITECTURE_OVERHAUL.md` proposal; both issue scopes and extension map have since been reconciled with the PS1 pivot |
| `63e98e7` | 2026-12-21 | "Final multi-model architecture for PS1" | Added `docs/FINAL_ARCHITECTURE.md`; proposed router/model pool |
| `b1fae33` | 2026-12-22 | PS1 implementation, attachments, received archive | Added `app/ps1/` pipeline/results and `human-facing/archive/received_20261222/`, spreadsheets, pipeline notes |
| `60ed002` | 2026-12-22 | M2 blend + CNN results | Added `docs/ps1_blackout/m2/` experiments and results |
| `f32a4ad` | 2026-12-22 | PS1 backup | Backed up pipeline, M1 simulator, requirements into `docs/ps1_blackout/code/` |
| `e397662` | 2026-12-22 | Augmented CNN and v2 robustness | Extended M2 results and added `m2_cnn_aug.py`, `m2_robust.py` |
| `dab7a7a` | 2026-12-22 | Reorganized PS1 folder | Renamed `code/` and `m2/` into `reports/`, `pipeline/`, `m1_cellular_automaton/`, `m2_ml_blend/`, `outputs/`, `logs/`; added `README.md` and heavy-corruption result |
| `9ea8776` | 2026-12-22 | Audit and reorganize architecture docs | Added 7 component `ARCHITECTURE.md` files, `docs/ARCHITECTURE_HISTORY.md`, `docs/README.md` and canonical catalogs (this audit) |
| `82aa2be` | 2026-12-22 | Refactor code structure / issue docs | Rewrote issue docs for the closed→replaced issue set, added `docs/figures/biome-data-scope.png`, updated research notes and dossier scope |
| `d41460f` | 2026-12-22 | Consolidated issue docs into ONBOARDING | `ISSUE_STATUS.md`, `ISSUE_WORKFLOW.md`, `ROADMAP.md` reduced to stubs pointing at `ONBOARDING.md` |
| `fc17754` | 2026-12-22 | Fix issue workflow Mermaid diagram | Corrected extension graph node placement |
| `126985a` | 2026-12-22 | Add PS1 team plan, task ownership and placeholder modules | Added plan tables to ONBOARDING, placeholder `forecast.py`, `forecast_eval.py`, `replay.py`, `source_trust.py`, `synthetic.py`, `tactical.py`, `train.py`, `wind.py`, and new tests |
| `cf5d597` | 2026-12-22 | added Claude's plan | Added `WHAT_ALL_YOU_NEED_TO_IMPROVE.md` audit (pre-fix snapshot) |
| `a55d19f` | 2026-12-22 | Merge branch 'main' | Merged remote main |
| `648cc5b` | 2026-12-22 | Add PS1 snapshot input, saved-weight training, crew planner and replay command | Implemented `adapt`/`clean` snapshot contract, `features.py`, `models.py`, `train.py`, `tactical.py`, `replay.py`, edge-wrap fix in `stages.py`/`prior.py`; new tests fixtures |
| `a35f8f0` | 2026-12-22 | Add trained PS1 weights, unseen-fire scoring, stage API and offline map | Added `app/ps1/weights/{tabular.joblib,cnn.pt}`, `app/api/main.py`, `app/ui/{build_map.py,map.html}`, synthetic scoring, updated docs and requirements |
| `fd4c682` | 2026-12-22 | Fix overflow in the neural net output | Clamped neural-net logits in `models.py` |
| `6f39790` | 2026-12-22 | Mark unseen-fire scores as pending | Documented that the synthetic unseen-fire run had not finished |
| `c68f4e5` | 2026-12-22 | Accept renamed columns, other units, new sensors, missing files and smaller grids | Added `app/ps1/adapt.py`, hardened `clean.py`, `replay.py`, API and map mapping for renamed cells; extended tests |
| `7381a17` | 2026-12-22 | Add newer Fireline risk evaluation, transfer results and burned-area check | Added `app/data/dataset.py`, `app/risk/evaluate.py`, `tables.py`; rewrote `transfer.py` for six-patch LOBO; updated `metrics.py`; regenerated `risk_nilgiris.json`/`risk_transfer.json`; added `burned_area_check.py` and results |
| `c96c46e` | 2026-12-22 | Add Blackout multi-model, robustness and router experiments as labelled records | Added `app/ps1/mm/` detector/router/registry/M5 reader, `predict.py`, `predict_blind3.py`, `blind_predictions_v3.csv`, seed/robustness/router-weight logs and scripts; fixed m2 script paths |
| `9085616` | 2026-12-22 | Update docs with organizer answers, stricter burned-area result and planning records | Added `ORGANIZER_QUESTIONS.md`, `FINAL_WORKFLOW_PLAN.md`, `PS1_PIPELINE_MAP.txt`, `MISSION.md`; updated status docs, PS1 results, FINDINGS/LIMITATIONS/DATASET_INFO and disclosure |
| `3f2b558` | 2026-12-22 | Add summary of work for the team | Added `SUMMARYOFWORK.TXT` (team-facing summary and known problems) |
| `d203156` | 2026-12-22 | Add Mission 01 risk trust layer with synthetic-fixture tests | Added `app/risk/trust.py` (prior-shift + Platt calibration, conformal sets/intervals, OOD/low-support flags, report CLI) and `tests/test_risk_trust.py` (12 tests at this commit; 13 after the later audit fix); tests pass on synthetic fixtures, real-data report is blocked |
| `532adfa` | 2026-12-22 | Document Mission 01 trust layer and blocked real-data measurement | Added `human-facing/research/results/trust_nilgiris.json` (`not_run_insufficient_data`, synthetic selftest labelled non-evidence) and updated findings, limitations, status and onboarding docs |
| `a49655d` | 2026-12-22 20:04:29 +0530 | Measure unseen synthetic-fire scores, hold out whole fires when training on several, update docs | Held-out scoring on synthetic fires (6 train / 4 test) written to `docs/ps1_blackout/synthetic_scores.json`; `train._out_of_fold` groups by whole fire when training on several fires; docs updated |
| `4ae1a33` | 2026-12-22 20:07:56 +0530 | Re-score PS1 crew policies and add uncertainty-aware CVaR policy | Added CVaR policy (200 sampled futures, alpha 0.9, risk weight 0.5), `evaluate_policies`, CLI, 14 tactical tests and `docs/ps1_blackout/outputs/crew_policies.json`; CVaR lost to Adaptive on both physics-only and saved-model forecasts |
| `27419f2` | 2026-12-22 20:39:50 +0530 | Archive laptop-only working files (snapshot, not maintained) | Added `human-facing/archive/praneeth_laptop_20261222/` (49 files, ~3.8 MB, including `wildfire_pipeline_multimodel.md`); older copies, not maintained |
| `89aa099` | 2026-12-22 21:20:13 +0530 | Finish trust coverage breakdown, report naming and missing-input report | `TrustLayer.evaluate` reports trusted/untrusted coverage for both `prior_shift` and `platt` (legacy Platt aliases kept); CLI defaults to `trust_report.json` for multi/all patches and `trust_{patch}.json` for one patch; reports include `build_prerequisites` with exact missing FIRMS files; `tests/test_risk_trust.py` 16 passed; real measurement still blocked (`trust_report.json` + single-patch `trust_nilgiris.json` remain `not_run_insufficient_data`) after installing `lightgbm`/`rasterio`/`pyarrow` |
| `ff2c195` | 2026-12-22 21:20:18 +0530 | Document finalized trust reporting and exact data blockers | Synced docs to the final trust report names, 16 tests, installed dependencies, and exact missing FIRMS file count (60/60 under `FIRELINE_DATA/raw/firms_country`) |
| later 22 Dec data run | 2026-12-22 | Build real six-patch trust report | Downloaded 56 FIRMS VIIRS-SNPP country files for 2012-2025 (2011 HTTP 404) into git-ignored `data/raw/firms_country`; built all six patch tables under `data/processed_patches`; ran `python -m app.risk.trust` and `nilgiris`: nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data` (no validation fit positives); `trust_report.json` status `partial`, `trust_nilgiris.json` `measured`; coverage shortfalls and 0.0 fire-class inclusion reported |
| `50fd6f4` | 2026-12-23 10:20:30 +0530 | Build grounded briefing evaluation for Fireline (#23) | Added `eval/grounded/` with 100 held-out cases (20 each in five categories), reference self-check and `tests/test_grounded_eval.py`; no candidate explainer scored |
| `ac0a593` | 2026-12-23 11:06:28 +0530 | Add bounded upload and background replay run interface with offline status UI | Added `app/api/runs.py`, `POST /v1/runs`, status/results/map endpoints, offline upload/run panel in `app/ui/map.html`, and API/UI upload tests (TODO step 4.1) |
| `b2b91ea` | 2026-12-23 11:08:36 +0530 | Write ranked top-risk cells in replay output for issue #17 | `replay.py` now writes `top_risk.csv` (20 cells per checkpoint); `/v1/top-risk` and map top-risk panel added in `ac0a593` (TODO step 3.7) |
| `b44427b`, `1dbf20f` | 2026-12-23 | Merge remote main; add vision download helper | Current checkout includes pinned vision deps (`zarr`, `numcodecs`, `safetensors`), isolated `app/vision/` external evidence, and `download_vision_data.py`; PS1 replay/API/UI still do not use satellite images |
| `5e194e7` | 2026-12-23 11:34:08 +0530 | Show satellite model output on the demo map as separate evidence (#18) | Added `app/vision/demo_tiles.py` and `docs/vision/demo_tiles.json`; the offline map gained a separate saved satellite-tile section. This is external dataset evidence, not a satellite layer over the PS1 grid and not PS1/CAL01 results |
| `4cff2a2` | 2026-12-23 11:59:38 +0530 | Reconcile docs with PS1 demo, model decisions and 206-test suite | Documentation-only commit that recorded the then-current suite (**206 passed**) and the team model-status tables. That 206 count predates the two UI commits below, which added 15 tests. |
| `188ebc8` | 2026-12-23 12:28:48 +0530 | Make the PS1 demo page judge-ready: home screen, progress, result tabs, map detail (#26) | UI polish for the served demo page (home screen, progress display, result tabs, cell detail); added 15 tests in `tests/test_api/test_uploads.py` and `tests/test_ui/test_map.py` |
| `8991418` | 2026-12-23 12:48:03 +0530 | Merge remote-tracking branch 'origin/main' | Included the UI tests above; pinned `.venv` suite was 221 passed at that point |
| `171b256` | 2026-12-23 | Correct satellite wording | Demo map shows saved NDWS tiles as separate evidence, never a PS1 layer |
| `3be7bc0` | 2026-12-23 | Repeat M7 on fresh synthetic splits and bootstrap paired fire scores (#25) | Added `docs/ps1_blackout/neural_spread/FOLLOWUP.md` and follow-up tests; M7 stays experimental |
| `a8c8c18` | 2026-12-23 | Report three-run synthetic evidence and keep M7 experimental (#25) | Added `FOLLOWUP_SCORES.md` and committed `neural_spread_followup.json`; docs updated. M7 trailed the blend and remains registry `skip` |
| `5a73ec0` | 2026-12-24 | Test three bounded M7 research follow-ups | Added validation-checkpoint, OneCycleLR + EMA, weighted-loss and full-grid synthetic-only follow-ups; best M7 0.114469 / 0.207577 still missed the +0.020 gate; registry `skip` unchanged |
| `dc053f0` | 2026-12-23 | Use the R5 U-Net for the satellite evidence section | Added `app/vision/r5_unet.py`, `r5_eval.py`, `docs/vision/r5_eval.json`, R5 weights and `demo_tiles.json`; evidence remains external-only |
| `e65cc03` | 2026-12-23 | Train compact NDWS U-Net on CUDA GPU and record seed 0/1 results (#18) | Current HEAD: `ndws_train_eval.json` / `ndws_train_eval_seed1.json` (12-epoch GPU runs) and seed-1 tests. Pinned `.venv` suite now **232 passed, 8 warnings** (docs sync run 140.17s; CV-agent run 769.64s; 224 passed before R5/GPU commits) |

## 2. Architecture variants

### 2.1 Four-region risk / spread / crew prototype

- **Where:** `app/config.py`, `app/data/`, `app/risk/`, `app/spread/`, `app/crew/`, `tests/`.
- **Scope:** four Indian regions (`nilgiris`, `uttarakhand`, `central`, `mizoram`); 1 km risk grid, 100 m spread grid.
- **Status:** implemented and scored; retained results under `human-facing/research/results/`.
- **Evidence status:** negative results are part of the record: the CA simulator does not beat a 200 m buffer, the learned correction does not beat the buffer, and the CVaR crew optimiser loses to greedy.
- **Not built in this variant:** trust layer, conformal intervals, API, agent, UI.

### 2.2 Six-patch cross-biome extension

- **Where:** `app/data/patches.py`, `fetch_patches.py`, `firms_check.py`; profile outputs in `human-facing/research/results/`.
- **Scope:** Nilgiris plus Kutai, Simlipal, Blue Mountains, Wood Buffalo and Kumaon.
- **Status:** patch definitions, FIRMS counts, raw downloads and a month-level profile exist. `app/data/dataset.py` was added on 22 Dec (`7381a17`) and builds per-patch daily tables; leave-one-biome-out evaluation is implemented in `app/risk/transfer.py` and evaluated on six patches. The originally planned `app/eval/lobo.py` and a unified xarray Dataset were never created.
- **Relationship to four-region variant:** the six patches are a **different inventory**. Do not describe the four-region transfer table as leave-one-biome-out over six patches, or vice versa. Both share only Nilgiris and the general pipeline.
- **Proposal record:** `DECISIONS.md` (20 Dec entries) and `TASKS.md` record the six-patch plan; `ARCHITECTURE_OVERHAUL.md` argues for stronger data/calibration gates.

### 2.3 PS1 "The Blackout" trust-first pipeline

- **Where (runnable):** `app/ps1/`; **canonical reports:** `docs/ps1_blackout/reports/`; **latest backups:** `docs/ps1_blackout/{pipeline,m1_cellular_automaton,m2_ml_blend,outputs,logs}/`.
- **Task shape:** 64x64 grid, 100 m cells, 10-minute steps, cutoffs 18/30/42/54/66, horizons 3 and 6 steps, `available_step <= cutoff` leakage guard. CAL01 has truth; BLIND01/BLIND02 do not.
- **Implemented chain:** cleaning and leakage guard → sensor/evidence features → physics prior from known ignition cell C2015 → gated thermal assimilation → LightGBM state belief → CA spread simulation → LightGBM correction → greedy crew placement → robustness corruption runs.
- **Status:** implemented and scored on CAL01 with leave-one-cutoff-out. Blind predictions exist (v1, v2, v3). The task is one fire; parameters were tuned on it, so numbers are optimistic and not a held-out test score. The current supported path is the saved-model replay described in 2.8.
- **Canonical numbers:** use `docs/ps1_blackout/reports/results.md`, `PS1_FULL_REPORT.md`, `m1_cellular_automaton/RESULTS.md`, `m2_ml_blend/RESULTS.md`, `docs/ps1_blackout/README.md` and `SUMMARYOFWORK.TXT`. Older `app/ps1/results*.md` and `app/ps1/PS1_FULL_REPORT.md` predate the later boost/blend/CNN experiments.

### 2.4 Proposed PS1 multi-model router (`docs/FINAL_ARCHITECTURE.md`)

- **Proposed at:** `63e98e7` (2026-12-21), before the PS1 implementation commits.
- **Design:** data-type detector/column mapper → routing layer with model registry → model pool M1–M6 → per-target pick/ensemble → isotonic calibration → tasks 1–3 (state/risk, spread forecast, crew allocation).
- **Reality check:**
  - M1 (cellular-automaton physics prior/simulator): built in `app/ps1/prior.py`, later GPU ensemble in `docs/ps1_blackout/m1_cellular_automaton/`.
  - M2 (LightGBM + isotonic; later blend/MLP/ExtraTrees and CNN experiments): built in `app/ps1/pipeline.py` and `docs/ps1_blackout/m2_ml_blend/`; the saved-model version is now `app/ps1/{models,train,forecast}.py`.
  - M6 (greedy crew planner): built in `app/ps1/crew.py`; the current stateful planner is `app/ps1/tactical.py`.
  - M3 (ASUFM), M4 (`eitanlebras` U-Net): **not run**; no weights present. M5 (image-to-grid reader): implemented in `app/ps1/mm/m5_image.py` and M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored.
  - The detector, registry and router were later built as an **experiment** in `app/ps1/mm/` (`c96c46e`), but `replay.py` does **not** use them; `mm/plugins.py::m2_blend_cnn` is a stored-CSV lookup, not a live model.
  - **Current reality:** supported PS1 execution (`app/ps1/replay.py`) calls the saved-weight pipeline directly, not the router.
- **References to old paths:** the document mentions `ooty_hacks/data/ps1` and `../../m2` layouts from before the `dab7a7a` reorganization. Those are historical paths, not current run commands.

### 2.5 M1 GPU stochastic ensemble

- **Where:** `docs/ps1_blackout/m1_cellular_automaton/` (`m1_gpu.py`, `eval_m1.py`, `tune_loco.py`, `improve.py`, `test_m1.py`).
- **Status:** implemented experiment; tests retained; results reported in its `RESULTS.md`.
- **Relationship:** improves the spread simulation component used inside the PS1 prior, not the M1 prior itself. It is not called by `app/ps1/pipeline.py` or blind prediction.

### 2.6 M2 blend and CNN experiments

- **Where:** `docs/ps1_blackout/m2_ml_blend/`.
- **Status:** implemented experiments with retained results (blend v2 = bagged LightGBM + GPU MLP + ExtraTrees on boost features; CNN U-Net baseline; rank-average CNN+blend; augmented CNN; corruption test).
- **Integration:** `app/ps1/pipeline.py` still contains the v1 LightGBM+isotonic pipeline. Blend v2 blind predictions exist at `docs/ps1_blackout/outputs/blind_predictions_v2.csv`; the CNN is not in that blind file. Blind predictions for blend v2 + 30% augmented CNN are at `app/ps1/blind_predictions_v3.csv` (`predict_blind3.py`). The saved-model replay (`train.py`/`forecast.py`/`replay.py`) is the supported path; the m2 scripts remain hand-run experiment records.

### 2.7 Plotting and documentation variants

- `human-facing/research/DATASET_INFO.md`, `DATA_AND_PIPELINE.md`, `PROJECT_OVERVIEW.md` are earlier or parallel versions of material now refined under `docs/` and `human-facing/`; some links and month descriptions differ (for example, Open-Meteo fetch season vs `SEASON_MONTHS`).
- `human-facing/archive/received_20261222/` and `human-facing/research/received_20261222/` are snapshots from the 22 Dec import, not live architecture statements.
- `docs/ps1_blackout/pipeline/`, `m1_cellular_automaton/` and `m2_ml_blend/` are working **backup copies** of code. The runnable PS1 package is `app/ps1/`; the backups preserve experiments and outputs and retain historical relative-path assumptions.

### 2.8 Saved-model PS1 replay (current supported PS1 path)

- **Where:** `app/ps1/{adapt,clean,features,models,train,forecast,replay,tactical}.py`, weights `app/ps1/weights/{tabular.joblib,cnn.pt}`.
- **Implemented in:** `648cc5b`, `a35f8f0`, `fd4c682`, `c68f4e5` (2026-12-22).
- **What it does:** `read_tables` → `adapt.adapt` → `build_snapshot` → `features.build` → `forecast.predict_snapshot` (Blend + CNN + isotonic; fallback to physics if weights fail) → `apply_constraints` → `tactical.plan_checkpoint` → `forecasts.csv`, `crew_plan.csv`, `top_risk.csv` (20 per checkpoint, `b2b91ea`), `run_info.json` (plus `cells.csv` if remapped).
- **Supported commands:** `python run_demo.py --data data/ps1` (one launch command); `python app/ps1/replay.py --data data/ps1 --out out` (core command).
- **Standing:** current supported path. `predict.py` and `mm` are experiment records; `source_trust.py` and `wind.py` are not used by the saved model; synthetic unseen-fire scores were measured on 22 Dec (`a49655d`, synthetic only, not the shipped weights).
- **Architecture record:** [`app/ps1/ARCHITECTURE.md`](../app/ps1/ARCHITECTURE.md), [`app/ps1/mm/ARCHITECTURE.md`](../app/ps1/mm/ARCHITECTURE.md).

### 2.9 Six-patch patch-aware Mission 01 risk evaluation

- **Where:** `app/data/dataset.py`, `app/risk/{evaluate,tables,metrics,transfer}.py`.
- **Implemented in:** `7381a17` (2026-12-22).
- **What it does:** builds per-patch 1 km daily tables for six patches under `FIRELINE_DATA/processed_patches`; evaluates baselines, ablation ladder, calibration, ignition split and day-bootstrap CIs; runs six-patch leave-one-biome-out transfer with few-shot shares.
- **Outputs:** overwrote `human-facing/research/results/risk_nilgiris.json` and `risk_transfer.json` with the newer pipeline's results (earlier four-region numbers are no longer in those JSONs).
- **Standing:** implemented and evaluated. Mixed transfer results; not a uniform improvement over fire-history baselines.
- **Architecture record:** [`app/risk/ARCHITECTURE.md`](../app/risk/ARCHITECTURE.md), [`app/data/ARCHITECTURE.md`](../app/data/ARCHITECTURE.md).

### 2.10 Result API, upload/run and offline map

- **Where:** `app/api/{main,runs}.py`, `app/ui/{build_map.py,map.html}`, `run_demo.py`.
- **Implemented in:** `a35f8f0`, adjusted in `c68f4e5`; top-risk panel (`b2b91ea`), bounded upload/run and offline upload panel (`ac0a593`); tests in `tests/test_api/{test_api,test_uploads}.py`, `tests/test_ui/test_map.py`.
- **Standing:** implemented and tested. Result endpoints are read-only, including `/v1/top-risk/...`; `POST /v1/runs` starts a bounded background replay with status/results/map endpoints and no dispatch action. `run_demo.py` is the one launch command; `map.html` is a single offline file with top-risk and upload/run panels.
- **Architecture records:** [`app/api/ARCHITECTURE.md`](../app/api/ARCHITECTURE.md), [`app/ui/ARCHITECTURE.md`](../app/ui/ARCHITECTURE.md).

### 2.11 Team planning, audit and summary records (22 Dec)

- `docs/ps1_blackout/{FINAL_WORKFLOW_PLAN.md,PS1_PIPELINE_MAP.txt,ORGANIZER_QUESTIONS.md}`, `human-facing/hackathon/submission/MISSION.md`, `WHAT_ALL_YOU_NEED_TO_IMPROVE.md` (pre-fix audit snapshot), `SUMMARYOFWORK.TXT` (team summary, commit `3f2b558`).
- These record planning/status, not runnable behaviour. `docs/FINAL_WORKFLOW_PLAN.md` section 7 supersedes earlier statuses in that file.

### 2.12 Synthetic-fire evaluation and crew policy re-score (22 Dec 2026)

- **Synthetic evaluation (`a49655d`):** `app/ps1/forecast_eval.py` + `synthetic.py`; full output `docs/ps1_blackout/synthetic_scores.json`. Trained on 6 synthetic fires and tested on 4 (one test fire, SYN006, had almost no fire). Mean PR-AUC trained blend: burning .339, affected .695, new 30 min .093, new 60 min .189; physics fallback .068/.641/.018/.036; no-skill base rate .028/.069/.010/.022. Synthetic only: same simulator/terrain, and the shipped weights are not what is scored.
- **Crew policy re-score (`4ae1a33`):** `app/ps1/tactical.py` adds CVaR policy (200 sampled Bernoulli futures, alpha 0.9, risk weight 0.5) and `evaluate_policies` (10 seeds). `docs/ps1_blackout/outputs/crew_policies.json` is the current table. Physics-only: Adaptive 125/1,693 (~7%) vs CVaR 120.8 (108–129). Saved-model (in-sample, weights trained/tuned on CAL01): Adaptive 219 (~13%) vs CVaR 210.6 (199–221). CVaR is a negative result vs Adaptive.
- **Laptop archive (`27419f2`):** `human-facing/archive/praneeth_laptop_20261222/` is a 49-file snapshot (~3.8 MB) of laptop-only files (including `wildfire_pipeline_multimodel.md` and a gzipped `router_weights.log.gz`). It is older, unmaintained and not a source of current numbers.
- **Trust-layer follow-ups (`89aa099`, `ff2c195` + real-data run):** `app/risk/trust.py` CLI default is `trust_report.json` for multi/all patches and `trust_{patch}.json` for one patch; reports include `build_prerequisites`; trusted/untrusted coverage is reported for both `prior_shift` and `platt`; 16 synthetic-fixture tests pass. After downloading FIRMS 2012-2025 country files and building six-patch tables outside Git, `python -m app.risk.trust` measured five patches (nilgiris, kutai, simlipal, blue_mountains, kumaon; `status: partial`) and left Wood Buffalo explicit `insufficient_data` (no validation calibration-fit positives). Results are per-patch, not cross-biome validation; coverage shortfalls and 0.0 fire-class inclusion are reported honestly.

### M7 neural spread experiment (#25)

On 23 December 2026, `47cc73e` added the four-head residual U-Net and the first six-train/four-test evaluation. `0f62c70` documented that run. The [follow-up](ps1_blackout/neural_spread/RESULTS.md) uses ten training fires, four independent calibration fires and eight new test fires. It adds a width-44 capacity control, persistence, distance, packet damage and a separate CAL01 check. The original evaluation remains available. Neither run registers M7 or changes replay.

The [three-run protocol](ps1_blackout/neural_spread/FOLLOWUP.md) then separated ensemble initialization from independent simulation and training runs. It reserved 30 fresh synthetic test fires and added paired bootstrap intervals, per-run majority checks and a reliability requirement for calibration. The registry decision from #14 remains `skip` with no plugin. On 24 December 2026, four bounded follow-ups on the same protocol — validation-selected checkpoints, OneCycleLR + EMA over 1,000 steps, prevalence-weighted BCE + soft-Dice loss, and full 64×64 windows — all missed the +0.020 gate; the best was OneCycleLR + EMA at 0.114469 / 0.207577 spread PR-AUC versus blend 0.104449 / 0.200047. All remain synthetic-only and outside replay (`5a73ec0`).

## 3. Current architecture in one line

For the runnable repository:

1. **Mission 01 prototype:** `app/data` builds regional grids/features → `app/risk` trains and transfers risk models → `app/spread` simulates/learns spread → `app/crew` plans and scores crews → results in `human-facing/research/results/`.
2. **Mission 01 six-patch extension:** `app/data/dataset.py` builds patch-aware tables → `app/risk/evaluate.py` and `app/risk/transfer.py` produce six-patch risk and LOBO results.
3. **PS1 Blackout:** `python run_demo.py --data data/ps1` runs `app/ps1/replay.py` (`clean/adapt → features/prior → saved Blend+CNN forecast → constraints → tactical crew planner → top 20 risk cells`) and writes `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, `run_info.json`; `app/api` serves read-only results plus bounded upload/run; `app/ui` builds an offline map with top-risk and upload/run panels. Experimental M1/M2 variants and retained outputs are under `docs/ps1_blackout/`.

The live router, image input wired into the replay, PS1 satellite-image fusion, and Mission 01 agent/UI are not complete. `eval/grounded/` (#23) provides 100 held-out briefing cases with a reference self-check only; isolated `app/vision/` is external evidence only. Synthetic unseen-fire evaluation for the trained recipe is measured (synthetic only); Mission 01 Stage 2 trust code is in `app/risk/trust.py` (fixture-tested; real per-patch measurement on 5 of 6 patches with Wood Buffalo insufficient), separate from PS1 calibration.
