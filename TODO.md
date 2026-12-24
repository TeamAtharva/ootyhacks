# TODO: PS1 "The Blackout"

Written 22 December 2026 at commit `24c41a2`, checked against `1a6f67e`. Deadline: 24 December 2026. The evidence behind each step is in [`AUDIT.md`](AUDIT.md); gap numbers (G1 to G18) point to its section 6.

Steps 1.3 and 2.1 to 2.7 were updated on 23 December 2026 after the #14 work (commit `f81752f`). Steps 3.7, 4.1 and 4.4 were reconciled on 23 December with the current checkout (HEAD `8991418`, after `b44427b`/`1dbf20f`, `5e194e7`, `4cff2a2` and `188ebc8`).

Steps are in dependency order. Commands run from the repository root unless a step says otherwise.

**Current `.venv` verification (23 Dec):** `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)**; `.\.venv\Scripts\python.exe -m pytest --collect-only -q | Select-Object -Last 3` gave **232 tests collected in 4.08s**. Earlier 125/128/124 counts in the step notes are historical clean-install/CI observations.

**If time runs short, do these first:** 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.1, 3.7, 4.2, 4.5, 4.6, 4.7. The rest improves the project, but the offline demo works without it.

## Phase 1: Fixes & Missing Glue

- [x] **Step 1.1: Make plain `python -m pytest` work (G1)**

**Status, 23 Dec (#15): done.** Option A. Collection works and `test_crew.py` skips without `ortools`. One neural test hung on Windows; `app/ps1/neural_spread/fit.py` now uses the default memory layout instead of `channels_last`. In a clean install, plain `python -m pytest` gave 125 passed (128 after later tests were added). The original and expanded M7 scores predate this layout change. The three-run follow-up below uses the default layout.

**File(s):** `pytest.ini` (new), `tests/test_crew.py`
**Mini-steps:**
1. Add `pytest.ini` with `testpaths = tests`, so archived files under `human-facing/archive/` are not collected.
2. At the top of `tests/test_crew.py`, skip the file when `ortools` is missing: `pytest.importorskip("ortools")`, placed before the import of `app.crew.plan`.
3. Run the full suite with no arguments.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Set `testpaths`. One small file; the archive stays untouched.
*Option B:* Delete the archived test. Also works, but loses history and the next archive can break it again.
**Recommended:** **Option A** — it fixes the cause without deleting a teammate's snapshot.
**Done Criteria:** `python -m pytest -q` exits 0 with no collection errors, and `test_crew.py` is reported as skipped when `ortools` is absent.

- [x] **Step 1.2: Match library versions to the saved weights and test a clean install (G2)**

**Done, 23 Dec (#15).** Option A. In a new environment on the same computer, all 15 checkpoints used `trained_blend`. The network was not deliberately switched off for this run.

**File(s):** `requirements.txt`, `docs/ps1_blackout/requirements.txt`, `app/ps1/weights/`
**Mini-steps:**
1. Create a new virtual environment outside the repository.
2. Install from `requirements.txt` after choosing an option below.
3. Run the replay with the network off and read `run_info.json`.
4. Make both requirements files agree.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Pin scikit-learn 1.9.1, numpy 2.5.3 and pandas 3.0.6, the versions that made the weights. Fast; scores stay valid. Other pins may conflict and need a check.
*Option B:* Keep the current pins (1.10.0, 2.5.5, 3.1.2) and retrain. Newer libraries, but every quoted score must be measured again.
**Recommended:** **Option A** — the current weights and measured scores stay valid this close to the deadline.
**Done Criteria:** In the new environment, `python app/ps1/replay.py --data data/ps1 --out out_clean` exits 0, all 15 checkpoints say `trained_blend`, and no scikit-learn version warning is printed.

- [x] **Step 1.3: Check versions when weights load, and record where they came from (G3)**

**Done, 23 Dec (#14, #15).** `train.save` writes `app/ps1/weights/MANIFEST.json`, `train.load` warns on a version mismatch, and the test passes. The manifest for the current weights was written after training and says so. `replay.py` prints `bundle["warnings"]` and copies them into `run_info.json`.

**File(s):** `app/ps1/train.py`, `app/ps1/replay.py`, `tests/test_ps1_forecast.py`
**Mini-steps:**
1. In `save`, add a SHA-256 hash of the training tables and the git commit to `bundle["meta"]`.
2. In `load`, compare `meta["versions"]` with the installed versions.
3. Copy any mismatch into the warnings in `run_info.json`.
4. Add a test that loads a bundle with a changed version string.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Warn and continue. The demo keeps running, and the mismatch is visible.
*Option B:* Refuse to load and use the physics fallback. Safer, but a small version change would drop the trained model during a demo.
**Recommended:** **Option A** — a visible warning is enough, and it cannot silently downgrade the demo.
**Done Criteria:** The new test passes, and a bundle with an altered version produces a named warning in `run_info.json`. Weights saved before this step load with a "no data hash" note instead of an error.

- [x] **Step 1.4: Stop stored predictions from looking like a live run (G6)**

**Done, 23 Dec (#15).** Option B. `--mode` is required, and `cached` prints the label.

**File(s):** `app/ps1/predict.py`, `docs/ps1_blackout/README.md`
**Mini-steps:**
1. Change the default mode from `cached` to `live`, or retire the file.
2. Print "stored predictions, not a model run" whenever `cached` is used.
3. Point readers to `app/ps1/replay.py` as the only supported command.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Move `predict.py` to the experiment folder `docs/ps1_blackout/m2_ml_blend/`. Leaves one entry point, but its imports must be fixed.
*Option B:* Keep it in place, require an explicit `--mode`, and label the output. Smaller change.
**Recommended:** **Option B** — few lines, no broken imports.
**Done Criteria:** Running `python app/ps1/predict.py` without a mode does not write stored rows, and `cached` output prints the label.

- [ ] **Step 1.5: Remove contradictions from documents and the workbook (G17)**
**File(s):** `ISSUE_STATUS.md`, `app/ps1/EXPLAINER_MODELS_AND_DATASETS.md`, `app/ps1/PS1_FULL_REPORT.md`, `docs/SUBMISSION_DOSSIER.md`, `docs/FINAL_ARCHITECTURE.md`, `docs/ps1_blackout/FINAL_WORKFLOW_PLAN.md`, `human-facing/research/attachments/wildfire_pipeline_multimodel.md`, `FINAL_MODELS_AND_DOWNLOADS.xlsx` (team workbook, not in the repository)
**Mini-steps:**
1. Replace the deadline doubt with 24 December.
2. Replace "crew 53%" and similar old figures with the numbers in `AUDIT.md` section 5.
3. Mark M3 and M4 as skipped, with the reason "weights unavailable".
4. Remove "classified until kickoff" and settled output-format questions.
5. Update the test counts in `ISSUE_STATUS.md`.
6. Copy the updated plan over its two copies in the repository, or replace them with a link.
7. In the workbook, fix sheet `5_RESULTS_CAL01` and mark M3 as SKIP.

**Done Criteria:** `git grep -nE "53 ?%|22 vs 24|classified until kickoff"` returns only this file, `AUDIT.md`, archives, and dated log entries; the workbook matches `AUDIT.md` section 5.

- [ ] **Step 1.6: Settle the scoring questions (G15)**
**File(s):** `docs/ps1_blackout/README.md`, `app/ps1/ARCHITECTURE.md`, `app/ps1/forecast.py`
**Mini-steps:**
1. Ask the organizers three things: which metric, which cells count (all burnable, or only cells not affected yet), and whether the known ignition cell may be used on blind scenarios.
2. Record the answer with its date.
3. If only unaffected cells count, measure whether the `(1 - affected_now)` factor in `forecast.py` should stay.
4. If no answer arrives, report both ways of counting and keep `TODO: confirm`.

**Done Criteria:** Every scoring `TODO: confirm` in the PS1 documents is replaced by a dated answer, or the document says that the organizers did not reply and shows both results.

## Phase 2: Model Training & Verification

- [x] **Step 2.1: Score the saved-model pipeline with damaged sensors (G10)**

**Done, 23 Dec (#14).** Option A, with `docs/ps1_blackout/score_damaged_sensors.py`. Heavy damage lowers burning-now PR-AUC from .454 to .402. On new fires the trained model does not beat physics overall. [Results](docs/ps1_blackout/README.md#damaged-sensors-and-tested-additions-23-dec-2026).

**File(s):** `app/ps1/robust.py`, `app/ps1/synthetic.py` (`degrade_sensors`), `app/ps1/train.py` (`check`), `docs/ps1_blackout/README.md`
**Mini-steps:**
1. Damage the CAL01 packets at two levels, light and heavy, with a fixed seed.
2. For each left-out checkpoint, train on the others and score the damaged one.
3. Score the physics fallback on the same damaged input.
4. Save the numbers as JSON in `docs/ps1_blackout/outputs/` and add a table to the README.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Leave-one-checkpoint-out on CAL01, damaging only the scored checkpoint. About as slow as `--check`; real data; one fire.
*Option B:* Held-out synthetic fires at each level. More fires, but the last run took 879 s and shares our simulator's assumptions.
**Recommended:** **Option A** — real organizer data is stronger evidence. Run B in the background if there is time.
**Done Criteria:** A JSON file holds clean, light and heavy scores for the trained pipeline and the physics fallback. The README table matches it and says "one fire, also used for tuning".

- [x] **Step 2.2: Measure sensor trust and local wind, then keep or drop them (G9)**

**Done, 23 Dec (#14): both left out.** Mean PR-AUC on CAL01 went from .5195 to .5215 (trust) and .5285 (wind), below the +.02 bar. Wind also scored lower on synthetic fires. Both stay as switches, off by default. [Results](docs/ps1_blackout/README.md#damaged-sensors-and-tested-additions-23-dec-2026).

**File(s):** `app/ps1/source_trust.py`, `app/ps1/wind.py`, `app/ps1/features.py`, `app/ps1/forecast_eval.py`
**Mini-steps:**
1. Add each one as a switchable feature, off by default.
2. Run `train.py --check` and `forecast_eval.py` with each switched on, one at a time.
3. Keep a feature only if the mean score rises by at least .02 without lowering the held-out synthetic score.
4. If kept, retrain and save the weights. If dropped, say so in the README.

**Done Criteria:** The README has one row per feature with scores on and off, and a decision. No unused module is described as part of the live model.

- [x] **Step 2.3: Calibrate the burning and affected outputs (G8)**

**Done, 23 Dec (#14): left uncalibrated.** Option B was tested. Both Brier scores fell slightly on CAL01, but affected-now rose on synthetic fires (.02015 to .02018). [Results](docs/ps1_blackout/README.md#damaged-sensors-and-tested-additions-23-dec-2026).

**File(s):** `app/ps1/train.py`, `app/ps1/forecast.py`, `app/ps1/forecast_eval.py`
**Mini-steps:**
1. Use `reliability_table` to measure how far the four outputs are from observed rates.
2. Fit calibration on out-of-fold predictions only, never on the rows used for training.
3. Compare the Brier score (mean squared error of probabilities) before and after.
4. Run `apply_constraints` after calibration.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Isotonic regression, already used for the new-fire outputs. Flexible, but can overfit on one fire and creates ties.
*Option B:* Platt scaling (a two-number curve). Harder to overfit, but cannot fix odd shapes.
**Recommended:** **Option B** — only one labelled fire is available, so the simpler curve is safer.
**Done Criteria:** The left-out Brier score falls for burning and affected, and their PR-AUC does not fall by more than .005. Otherwise leave them uncalibrated and record the result.

- [x] **Step 2.4: Finish or retire the Wildfire-FM adapter (G14)**

**Done, 23 Dec (#14): `skip`.** The hardcoded path is gone; the variable is named `FIRELINE_SOTA_WEIGHTS`. Every mixing weight lowered the new-fire scores on the older CAL01 blend. The measured numbers are in `registry.json`.

**File(s):** `app/ps1/mm/wfm_adapter.py`, `docs/ps1_blackout/m2_ml_blend/m2_wfm_weights.py`, `app/ps1/mm/registry.json`
**Mini-steps:**
1. Replace the hardcoded path with an environment variable, `WILDFIRE_FM_DIR`.
2. Run the script once on CAL01 and save its output.
3. Compare the mix with the current blend.
4. Add a registry entry with status `skip` or `active`, and the measured reason.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Score it as it is. Cheap, but its 5 km cells and 12-hour steps do not match our 100 m cells and 10-minute steps, so a weak score is likely.
*Option B:* Fine-tune on CAL01. Fits our scale better, but one fire is too little data and the leakage risk is high.
**Recommended:** **Option A** — one run gives a measured reason to keep or drop it.
**Done Criteria:** No absolute user path remains in the file. A saved result file backs the registry entry. It is `active` only if new3 or new6 improves by at least .02.

- [x] **Step 2.5: Decide on FirePFN**

**Done, 23 Dec (#14): Option A, `skip`.** The reason and its source are in `registry.json`. It was never scored.

**File(s):** `app/ps1/mm/registry.json`, `app/ps1/mm/firepfn_adapter.py` (new, only for Option B)
**Mini-steps:**
1. Read the model card for its input format, time step and licence.
2. Add the registry entry with the reason for the decision.
3. For Option B only, write the adapter and score it as in Step 2.4.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Register it as `skip`. No risk, no gain.
*Option B:* Write an adapter. May add variety, but the input format is unchecked and the work may exceed the time left.
**Recommended:** **Option A** — no evidence yet that it fits our scale, and the deadline is close.
**Done Criteria:** `registry.json` has a FirePFN entry with a status and a sourced reason, and no document calls it part of the system unless it has a score.

- [x] **Step 2.6: Decide on M3 ASUFM, M4 U-Net and M7 ResNet18-UNet**

**Done, 23 Dec (#14): all three are `skip` in `registry.json`, each with a reason.** M3 and M4 have no usable weights. M7 is experimental and outside the replay.


**M7 update (#25).** Option B now has [three independent synthetic runs](docs/ps1_blackout/neural_spread/FOLLOWUP.md) with 10 training, 4 validation and 10 test fires each. The [report](docs/ps1_blackout/neural_spread/RESULTS.md) compares the width-44 control, persistence, distance and full blend, including per-run wins, paired intervals, calibration and packet damage. The previous single tuned CAL01 check stays separate.

**File(s):** `app/ps1/mm/registry.json`, `docs/FINAL_ARCHITECTURE.md`, `docs/ps1_blackout/m2_ml_blend/` (new training script, only for Option B)
**Mini-steps:**
1. Register M7 as `skip` until there is independent evidence, and check the M3 and M4 reasons in the registry.
2. For Option B, train a small U-Net on 64x64 synthetic fires from `synthetic.py`.
3. For Option B, score it on held-out synthetic fires, then on CAL01, against the current CNN.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Keep all three as `skip` and describe them as related work.
*Option B (M7 tested):* The residual U-Net and two U-Net controls ran on an 8 GB RTX 5060 Laptop GPU at the PS1 scale.
*Option C:* Download the WildfireSpreadTS data (about 25 GB) to pretrain M7. Real fires, but daily steps at a different scale, plus a long download and training run.
**M7 recommendation:** Keep Option B experimental. On 25 synthetic fires with spread positives, M7 missed the +0.020 PR-AUC threshold at both horizons and did not win a majority in every run. Bounded follow-ups (validation-selected checkpoints, OneCycleLR + EMA over 1,000 steps, prevalence-weighted BCE + soft-Dice, full 64×64 windows) also missed the gate; best was OneCycleLR + EMA at 0.114469 / 0.207577 spread PR-AUC vs blend 0.104449 / 0.200047. Registry remains `skip`, replay unchanged; all synthetic-only.
**Done Criteria:** M3 and M4 have registry entries with a reason. For M7 record the [experiment decision](docs/ps1_blackout/neural_spread/RESULTS.md) separately and keep it outside the supported replay.

- [x] **Step 2.7: Final training run**

**Not needed so far, 23 Dec (#14).** Steps 2.2 to 2.6 did not change the model. `train.py --check` still gives the documented scores. Reopen this step if Step 1.2 (Option B) or 1.6 changes the model.

**File(s):** `app/ps1/weights/tabular.joblib`, `app/ps1/weights/cnn.pt`, `docs/ps1_blackout/README.md`
**Mini-steps:**
1. Do this only if Step 1.2 (Option B), 1.6, 2.2, 2.3, 2.4 or 2.6 changed the model.
2. Run `python app/ps1/train.py --check --data data/ps1`, and record the scores.
3. Run `python app/ps1/train.py --data data/ps1` to save the weights.
4. Run the held-out synthetic scoring again and update every quoted number.

**Done Criteria:** Each weight file is under GitHub's 100 MB limit, the replay reports `trained_blend` for all checkpoints, and the README scores match the new logs. If nothing changed, mark this step "not needed".

## Phase 3: End-to-End Integration

- [ ] **Step 3.1: Make the router's M2 entry run the saved model (G4)**
**File(s):** `app/ps1/mm/plugins.py`, `app/ps1/mm/test_mm.py`
**Mini-steps:**
1. Load the bundle once with `train.load()` and keep it in memory.
2. In `m2_blend_cnn`, build the snapshot with `clean.build_snapshot` and call `forecast.predict_snapshot`.
3. Remove the read of `blind_predictions_v3.csv`.
4. If the weights fail to load, let the router fall back and say so.
5. Test with a renamed scenario and a checkpoint that is not in the old CSV.

**Done Criteria:** The router returns 4,096 rows for a renamed scenario at a new cutoff, `plugins.py` does not mention `blind_predictions_v3.csv`, and the output equals `replay.py` for the same input to within 1e-6.

- [ ] **Step 3.2: Connect the detector to the replay command (G5)**
**File(s):** `app/ps1/replay.py`, `app/ps1/mm/detector.py`, `app/ps1/adapt.py`, `requirements.txt`, `tests/test_ps1_replay.py`
**Mini-steps:**
1. Write the missing glue: turn `detector.load_inputs(files)` output into the table dictionary that `clean.build_snapshot` expects.
2. Use it when the standard CSV names are missing, or when files are JSON or Parquet.
3. Add readers for Excel (`openpyxl`, pinned) and NumPy `.npy` or `.npz`.
4. Extend detection to checkpoints, scenario catalog, resources, sources and historical transitions.
5. Show the detected type and column mapping in the `run_info.json` warnings.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Detector first, then `adapt.py` for aliases and units. Reuses tested code; two alias lists must stay consistent.
*Option B:* Merge detection into `adapt.py`. One list, but rewrites a tested path.
**Recommended:** **Option A** — the tested path stays unchanged when the standard files are present.
**Done Criteria:** New tests replay the same scenario from CSV, JSON and Excel with arbitrary file names, and all three forecasts match. Existing replay tests still pass.

- [ ] **Step 3.3: Use the registry, router and contract in the main path (G5)**
**File(s):** `app/ps1/replay.py`, `app/ps1/mm/router.py`, `app/ps1/mm/registry.json`, `app/ps1/mm/contract.py`, `app/ps1/mm/test_mm.py`
**Mini-steps:**
1. Finish Step 3.1 first.
2. Add stage 2: score how many of a model's required columns are present, and drop models under a set limit.
3. Store measured scores in `registry.json`, with the command that produced them.
4. Call the router from `replay.run`, and check its result with `contract.validate`.
5. Write the chosen models, weights and reasons to `run_info.json`.
6. Keep the physics fallback for the case where every model is rejected.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Choose weights from stored held-out scores. Works on blind scenarios and is repeatable.
*Option B:* Score models during the replay on earlier cutoffs. Adapts to each fire, but blind data has no truth labels, so it would use noisy sensor readings as truth.
**Recommended:** **Option A** — blind scenarios have no truth to score against.
**Done Criteria:** `run_info.json` lists chosen and rejected models with reasons for every checkpoint. Standard-data forecasts are unchanged to within 1e-6. A test removes a required table and sees the model rejected.

- [ ] **Step 3.4: Let thermal images enter a scenario (G7)**
**File(s):** `app/ps1/mm/m5_image.py`, `app/ps1/replay.py`, `app/ps1/adapt.py`, `tests/test_ps1_replay.py`
**Mini-steps:**
1. Take `scenario_id`, `event_step` and `available_step` for each image from a small `images.csv` file.
2. Fill them into the rows that M5 creates.
3. Check that image rows, which already use the unit "fraction", pass cleaning.
4. Reject an image without a time instead of using step 0.
5. State the "brighter means hotter" assumption in the warnings.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* An `images.csv` sidecar file. Clear and easy to check.
*Option B:* Read the time from the file name. No extra file, but fragile.
**Recommended:** **Option A** — a wrong time would leak future data, so it must be explicit.
**Done Criteria:** A test adds a synthetic image to a scenario; the forecast changes only at or after its `available_step`; and an image without a time gives a clear error.

- [ ] **Step 3.5: Handle grids larger than 64x64 (G16)**
**File(s):** `app/ps1/adapt.py`, `app/ps1/replay.py`, `app/ps1/tactical.py`, `app/ui/map.html`, `tests/test_ps1_input.py`
**Mini-steps:**
1. Split the grid into 64x64 tiles with an overlap.
2. Forecast each tile, and keep only the centre values where tiles overlap.
3. Join the tiles, restore the original cell names, then plan crews on the full grid.
4. Remove the fixed size 64 from the crew planner and the map.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Overlapping tiles. Keeps full detail; more code and time.
*Option B:* Shrink the grid to 64x64. Short, but loses small fires and changes the cell size the model learned.
*Option C:* Keep rejecting larger grids with a clear message.
**Recommended:** **Option C** until every step on the short list is done, then **Option A** — all organizer data is 64x64.
**Done Criteria:** For Option C, a test checks the error text and the README states the limit. For Option A, a 96x96 test grid returns 9,216 rows with original names.

- [ ] **Step 3.6: Make the fire react to crew work (G11)**
**File(s):** `app/ps1/synthetic.py` (`simulate_fire`), `app/ps1/tactical.py` (`compare_policies`), `tests/test_ps1_tactical.py`, `docs/ps1_blackout/README.md`
**Mini-steps:**
1. Give `simulate_fire` an optional list of treated cells with the time each was treated.
2. Stop ignition, or lower its chance, in treated cells after that time.
3. Run every crew policy on the same seeds.
4. Report cells burned per policy, with the spread across seeds.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* A treated cell cannot ignite. Simple and easy to explain; optimistic.
*Option B:* A treated cell ignites less often, by a set factor. More realistic, but we have no data for the factor.
**Recommended:** **Option A** — it needs no invented number. Label the result "best case, synthetic".
**Done Criteria:** With no treated cells the simulator output is identical to before for the same seed. A saved table shows cells burned for No Action, Random, Nearest and Adaptive over at least 10 seeds.

- [x] **Step 3.7: Write a ranked list of the highest-risk cells (G18)**

**Done, 23 Dec (`b2b91ea`, `ac0a593`).** `replay.py` writes `top_risk.csv` (top 20 by 60-minute new-fire probability per checkpoint, with rank, cell, row/col, four probabilities, model and assigned unit). `GET /v1/top-risk/{scenario}/{cutoff}`, `/v1/stages` (`top-risk`) and the offline map's top-risk panel show the same rows. Older runs without the file return an explicit 503 or "not available" note; nothing is invented. `tests/test_ps1_replay.py` covers sorted rows, assigned units and fallback/remapped labels.

**File(s):** `app/ps1/replay.py`, `app/api/main.py`, `app/ui/build_map.py`, `tests/test_ps1_replay.py`
**Mini-steps:**
1. For each checkpoint, sort cells by 60-minute new-fire probability and keep the top 20.
2. Save `top_risk.csv` with rank, cell, position, both probabilities, model used and assigned crew.
3. Add a read-only API endpoint and a map panel for it.

**Done Criteria:** `python app/ps1/replay.py --data data/ps1 --out out` writes `top_risk.csv` with 20 rows per checkpoint in falling order. The API and map show the same rows.

## Phase 4: GUI / Polish / Docs

- [x] **Step 4.1: Build an interactive interface (G12)**

**Done, 23 Dec (`ac0a593`).** Option A. `POST /v1/runs` accepts bounded file uploads (`.csv`, `.json`, `.jsonl`, `.parquet`; max 20 files, 10 MB each, 50 MB total, concurrency cap), starts a background replay, and returns a `run_id`; `GET /v1/runs/{run_id}`, `/results` and `/map` expose status, warnings, results and the generated map. `GET /` serves the offline `app/ui/map.html` upload/status/results page with no external assets. `tests/test_api/test_api.py`, `tests/test_api/test_uploads.py` and `tests/test_ui/test_map.py` cover good/bad uploads, path traversal, size/type/concurrency limits and the offline page. Live browser visual rendering is not verified here (TestClient covers the HTTP flow).

**File(s):** `app/api/main.py`, `app/api/runs.py`, `app/ui/map.html`, `app/ui/build_map.py`, `tests/test_api/`, `tests/test_ui/`
**Mini-steps:**
1. Add an upload endpoint with limits on file size, type and name. Store uploads in a new temporary folder.
2. Start a replay in the background and give it a run id. A full replay takes about 80 s.
3. Add a status endpoint, and show progress and warnings on the page.
4. Show the map, ranked list, crew plan and model used when it finishes.
5. Keep the "scenario, not operational" label.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* Extend the existing FastAPI service and map page. No new library; works offline; more page code.
*Option B:* Streamlit. Quicker forms, but a new dependency and a second interface to maintain.
**Recommended:** **Option A** — the API and offline map already exist and are tested.
**Done Criteria:** With the network off, a user can upload the CSV files in a browser and see a finished map. A test covers a good upload, a bad file type and an oversized file. The prebuilt map still opens alone.

- [x] **Step 4.2: Add one launch command (G12)**

**Status, 23 Dec (#15): done.** A fresh clone ran `run_demo.py` on 23 Dec with no GPU and outside connections blocked for the program, on the same computer: all 15 checkpoints `trained_blend`, API answering after 51 s, map drawn with no internet. The map now shows the measured synthetic-fire scores. The printed API address is `/v1/checkpoints`, because `/docs` is blank without internet. The network was blocked in software, not switched off; that part is step 4.6.

**File(s):** `run_demo.py` (new), `README.md`
**Mini-steps:**
1. Run the replay, build the map, start the API, then open the map.
2. If the replay fails, open the last good map with a visible "earlier run" label.
3. Document this one command at the top of the README.

**Done Criteria:** `python run_demo.py --data data/ps1` goes from a clean checkout to an open map with the network off, and prints which model ran.

- [x] **Step 4.3: Run checks on every push and package the environment (G13)**

**Status, 23 Dec (#15): done.** Option A, `.github/workflows/tests.yml`. It passed on `main` (run 51240421092: 124 passed, 1 skipped) with the pinned versions in its log. The optional container was not built.

**File(s):** `.github/workflows/tests.yml` (new), `Dockerfile` (new, optional)
**Mini-steps:**
1. Finish Steps 1.1 and 1.2 first.
2. Install pinned requirements on Python 3.12 and run `python -m pytest -q`.
3. Do not add organizer data to the workflow; the tests use fixtures.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* GitHub Actions only. Also proves the clean install works; does not package the app.
*Option B:* Add a Docker image. Repeatable everywhere, but PyTorch makes it large and slow to build.
**Recommended:** **Option A** — it gives the clean-install proof with one small file.
**Done Criteria:** The workflow passes on `main`, and its log shows the same pins as `requirements.txt`.

- [ ] **Step 4.4: Connect the trust report and briefing checks**

**Status, 23 Dec (#23, `50fd6f4`): partial.** `eval/grounded/` now provides 100 held-out briefing cases (20 each in five categories) with a reference self-check only; no candidate explainer has been scored. `app/risk/trust.py` (#21) is implemented and measured on five of six Mission 01 patches but is still **not wired into the PS1 API** (`/v1/stages` reports `trust` unavailable). Keeping this step open covers that connection and candidate scoring.

**File(s):** `app/risk/trust.py`, `app/api/main.py`, `eval/grounded/`, `ISSUE_STATUS.md`
**Mini-steps:**
1. Decide whether issues #21 (trust across regions) and #23 (briefing checks) are in scope before the deadline.
2. If #21 is in scope, serve the report from the API and label it Mission 01 evidence.
3. If #23 is in scope, write a small set of questions whose answers must match `run_info.json` or `forecasts.csv`.
4. Otherwise list both, with #18, #19 and #20, as future work.

**Implementation Options** *(include whenever there is more than one valid way)*
*Option A:* List them as future work.
*Option B:* Build them now. More features to show, but it mixes Mission 01 evidence into PS1.
**Recommended:** **Option A** — neither is needed for the PS1 demo.
**Done Criteria:** `ISSUE_STATUS.md` gives a status and reason for issues #17 to #23, matching GitHub.

- [ ] **Step 4.5: Finish the submission documents**
**File(s):** `README.md`, `ONBOARDING.md`, `ISSUE_STATUS.md`, `docs/ps1_blackout/README.md`, `docs/SUBMISSION_DOSSIER.md`, `human-facing/hackathon/submission/DISCLOSURE.md`, `AUDIT.md`
**Mini-steps:**
1. Put the PS1 problem, the one command, the result table and the limits at the top of `README.md`.
2. Say "one fire, also used for tuning" beside every CAL01 score, and "synthetic" beside every synthetic score.
3. List every library, dataset, model and AI tool in `DISCLOSURE.md`.
4. Update the statuses and diagram in `AUDIT.md` for the steps you finished.
5. Remove any claim listed in `AUDIT.md` section 7.

**Done Criteria:** A teammate who has not run the project follows only `README.md` and gets a finished map. Every score in the documents matches a saved output file.

- [ ] **Step 4.6: Rehearse the demo with the network off**

**Status, 23 Dec (#15): partly done, on the development computer with connections blocked in software.** The normal run worked. So did a renamed scenario with moved checkpoints and no weather file (`trained_blend`, missing-file warning shown). With the weights folder renamed, all 15 checkpoints used the physics fallback, and both the console and the map said so. Sai reports a strict CPU run on the presentation laptop with Wi-Fi off on 23 Dec: all 15 checkpoints `trained_blend`, map opened locally. **Left:** three runs in a row, the backup video and the prepared answers.

**File(s):** `run_demo.py`, `docs/SUBMISSION_DOSSIER.md`
**Mini-steps:**
1. Turn off the network, and run the demo on the presentation laptop.
2. Repeat with a renamed scenario, moved checkpoints and a missing weather file.
3. Rename the weights folder, and check that the physics fallback is shown on screen. Restore it afterwards.
4. Record a short video as a backup, labelled as a recording.
5. Prepare short answers on the single tuning fire, the crew numbers and the unused models.

**Done Criteria:** Three runs in a row finish without an error, the fallback label is visible, and the backup video plays offline.

- [ ] **Step 4.7: Secrets check, final push and submission**
**File(s):** whole repository
**Mini-steps:**
1. Replace the exposed Kaggle token in the Kaggle account settings.
2. Check that `data/`, `datasets_all.zip`, `.env` and run outputs are not tracked.
3. Pull, run the full test suite, then push to `TeamAtharva/ootyhacks` only. Add no AI attribution lines.
4. Clone the repository into a new folder and run the launch command from it. Copy the organizer data in separately.
5. Submit before the deadline. Exact hour and time zone: `TODO: confirm`.

**Done Criteria:** The fresh clone runs the demo, `git ls-files` shows no raw data or secrets, `git status` is clean, and the submission receipt is saved.
