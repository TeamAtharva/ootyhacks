# Onboarding: `ootyhacks` Repository

Single reference for humans and agents working in this repository. Cross-checked against the repository code and the issue set in `TeamAtharva/ootyhacks` on **23 December 2026** (current HEAD `8991418`; reconciled after #15/#17/#22/#23/#26 and the #14/#21 updates). GitHub issue state on 23 Dec: closed as completed **#2, #12, #14, #15, #22**; already closed **#1, #3–#11, #13, #16, #23, #24**; open **#17, #18, #19, #20, #21, #25, #26**. Where a claim has not been independently verified, it says so.

For a plain-language team summary, read [`SUMMARYOFWORK.TXT`](SUMMARYOFWORK.TXT). For current submission-facing docs, see [`docs/README.md`](docs/README.md).

---

## 1. Repository Purpose & Two Tracks

This repository combines **two distinct tracks**. Do not mix their numbers.

| Track | Scope | Key Directories | Evidence Status |
|-------|-------|-----------------|-----------------|
| **Mission 01 Prototype** | Four Indian regions (Nilgiris, Uttarakhand, Central, Mizoram), 1 km daily risk, 100 m spread, crew evaluation; plus a newer six-patch patch-aware evaluation (Nilgiris, Kutai, Simlipal, Blue Mountains, Wood Buffalo, Kumaon), and Stage 2 trust code (`app/risk/trust.py`) | `app/data/`, `app/risk/`, `app/spread/`, `app/crew/`, `human-facing/research/results/` | **Implemented & evaluated** — negative results included (spread loses to buffer, CVaR loses to greedy). Current `risk_nilgiris.json`/`risk_transfer.json` are from the six-patch pipeline. Stage 2 trust code is fixture-tested and measured on 5 of 6 patches (`trust_report.json` `status: partial`: nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data`; per-patch, not cross-biome validation). |
| **PS1 "The Blackout"** | 64×64 grid (max), 100 m cells, 10-min steps, cutoff-safe packet ingestion, state reconstruction, 30/60-min forecasts, crew planning, ranked top-risk cells, one-command demo, bounded upload/run API and offline map | `app/ps1/`, `app/api/`, `app/ui/`, `docs/ps1_blackout/` | **Implemented & evaluated on CAL01 only** (one fire, LOCO, correlated folds; blind truth unavailable). One launch command: `python run_demo.py --data data/ps1`; core command: `python app/ps1/replay.py --data data/ps1 --out out`. |

**Current PS1 state at a glance (23 Dec 2026):**
- The supported offline path uses saved weights in `app/ps1/weights/` (Blend + 30% CNN) with physics fallback, input adaptation, output constraints, stateful crew planning, `top_risk.csv` (20 cells per checkpoint), a local API with read-only result endpoints plus bounded upload/run (`POST /v1/runs`), and one self-contained offline map with top-risk and upload/run panels.
- Fresh-clone offline run: a fresh clone ran `run_demo.py` on 23 Dec with no GPU and outside connections blocked for the program, on the same computer: all 15 checkpoints `trained_blend`, API answering after 51 s, map drawn with no internet. A clean install on another computer is not tested. Sai reports a strict CPU run on the presentation laptop with Wi-Fi off on 23 Dec: all 15 checkpoints `trained_blend`, map opened locally. In the pinned `.venv` on 23 Dec, `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)** and plain collection gave **232 tests collected in 4.08s** (`pytest.ini`). Earlier 101/129/194 counts remain history.
- Crew policies were re-scored on CAL01 (`docs/ps1_blackout/outputs/crew_policies.json`): physics-only Adaptive reaches 125 of 1,693 newly affected cells (~7%); saved-model (in-sample, weights trained/tuned on CAL01) Adaptive reaches 219 (~13%). A new uncertainty-aware CVaR policy (200 sampled Bernoulli futures) reached 120.8 and 210.6 respectively and **did not beat Adaptive** (negative result kept). Outputs now report treated cells, units used, straight-line travel distance and reach; CAL01 burned cells/area/containment are explicitly unavailable (only five checkpoint snapshots, no counterfactual model). Held-out synthetic fires SYN006-009 (`outputs/crew_policies_synthetic.json`, synthetic only, 1,273 truth cells) show Greedy ahead (52 physics / 56 saved model), Adaptive 30/16, CVaR 27.9/16.1, Random 22.6/34.3, Nearest 40/32; controlled-fire synthetic runs feed crew treatment times into `synthetic.simulate_fire` (Option A: treated cells cannot ignite after treatment) to report burned cells/area, saved cells, containment time, units used, reach and travel distance (one-pass best case, synthetic only): baseline No Action 2,468 cells/2,468 ha, CVaR burns 1,937.9 physics / 1,940.7 saved vs Adaptive 1,950/1,989, Adaptive+Stage 1,824/1,834; 3 of 4 fires still burning at 720-min horizon so aggregate containment time is null (only SYN006 contained at 10 min); no second real fire yet.
- `app/ps1/mm/` router is an experiment, **not used by `replay.py`**. Its M2 plugin looks up stored rows in `app/ps1/blind_predictions_v3.csv`, and M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored.
- `source_trust.py` and `wind.py` were measured on 23 Dec and are **left out** of the saved forecast model; see `docs/ps1_blackout/README.md`.
- **No unfinished model is required before submission.** M1, M2 and M6 run the full demo. M5 (thermal image reader) writes `fraction` but is not connected or tested on real fire images; M7 (#25) stays experimental, registry `skip`, outside replay (three synthetic runs on 30 held-out fires plus bounded follow-ups; best OneCycleLR + EMA 0.114469 / 0.207577 spread PR-AUC still missed the +0.020 gate); Wildfire-FM was tested and rejected; M3, M4 and FirePFN were never run. See [`AUDIT.md`](AUDIT.md#model-decisions-for-the-submission-team-status-tables-reconciled-with-this-checkout).
- **#18:** PS1 still does not use satellite images; CSV sensor readings include one satellite heat source. An isolated `app/vision/` experiment (external NDWS US 1 km next-day and MODIS 250 m 16-day vegetation context, 28 tests; committed GPU U-Net seed 0/1 and R5 results in `docs/vision/`) is **not used by the PS1 forecast or crew plan** (the demo map shows three saved tiles as separate evidence) and is never PS1/CAL01 evidence. PS1 integration is future work; see [`docs/COMPUTER_VISION_PLAN.md`](docs/COMPUTER_VISION_PLAN.md) and [`docs/vision/README.md`](docs/vision/README.md).
- Unseen synthetic-fire scores: measured 22 Dec on synthetic fires only; see `docs/ps1_blackout/README.md`.
- Organizer answers received 22 Dec: deadline **24 December 2026**, no fixed input/output format, use provided datasets, own crew logic allowed, core simulation offline. Still `TODO: confirm`: scoring metric and whether the known ignition cell may be used for blind scenarios. See [`docs/ps1_blackout/ORGANIZER_QUESTIONS.md`](docs/ps1_blackout/ORGANIZER_QUESTIONS.md).

---

## 2. Directory Map

```
ootyhacks/                          # git repo root
├── ONBOARDING.md                  ← this file (single reference)
├── SUMMARYOFWORK.TXT              # team-facing summary (commit 3f2b558)
├── ISSUE_STATUS.md                # concise live status per issue + PS1 status
├── ISSUE_WORKFLOW.md              # dependency diagrams and team workflow
├── ROADMAP.md                      # remaining priorities and evidence gates
├── README.md                       # entry point; leads with PS1 replay
├── WHAT_ALL_YOU_NEED_TO_IMPROVE.md # pre-fix audit snapshot (see status header)
├── app/                             # RUNNABLE CODE
│   ├── data/           → fetch, grid, FWI, features, patches, dataset.py (six-patch builder)
│   ├── risk/           → model.py (four-region), evaluate.py/tables.py/transfer.py (six-patch), trust.py (#21), metrics.py
│   ├── spread/         → CA simulator, eval vs persistence/buffer, correction (loses)
│   ├── crew/           → CVaR + greedy planner (greedy wins)
│   ├── ps1/            → supported replay + saved model + earlier pipeline + mm/ router
│   │   ├── weights/    → tabular.joblib (38.1 MB), cnn.pt (9.9 MB)
│   │   └── mm/         → experimental detector/router/M5 image reader (not used by replay)
│   ├── api/            → FastAPI result endpoints + app/api/runs.py upload-and-run page
│   ├── ui/             → offline HTML map generator (top-risk and upload/run panels)
│   └── vision/         → isolated external NDWS/MODIS evidence (not wired into PS1)
├── docs/                           # SUBMISSION-FACING DOCS
│   ├── README.md, ARCHITECTURE_HISTORY.md, COMPUTER_VISION_PLAN.md, vision/README.md
│   ├── DATASET_INFO.md, PROBLEM_STATEMENT_CONCRETE_FINAL.md,
│   │   SOLUTION_APPROACH_CONCRETE_FINAL.md, PIPELINE_DIAGRAM.md, SUBMISSION_DOSSIER.md
│   ├── FINAL_ARCHITECTURE.md      # earlier proposed router; historical
│   ├── figures/                   # canonical submission figures
│   ├── archived/                  # abandoned/superseded PS1 designs
│   └── ps1_blackout/              # PS1 reports, M1/M2 experiments, outputs, logs,
│                                    # organizer questions, workflow plan, pipeline map
├── human-facing/                  # INTERNAL DOCS
│   ├── hackathon/       → rules (RULES, DECISIONS), planning (TASKS, TIMELINE, TEAM),
│   │                         submission (DISCLOSURE, MISSION, checklist), reference, inputs, study
│   ├── research/        → FINDINGS.md, LIMITATIONS.md, catalogs/, DATA_CARDS.md,
│   │                         PRIOR_WORK.md, MODEL_COMBINATION.md, attachments/, results/
│   └── archive/         → received_20261222/ (unique auditor items only);
│                            praneeth_laptop_20261222/ (older laptop snapshot, not maintained)
├── tests/                          # pytest suite (Mission 01 + PS1 fixtures + API/UI tests)
└── ../incoming/                    # STAGING (outside git; at repo parent)
```

---

## 3. Issue Registry (current, cross-checked)

**Source of truth:** GitHub `TeamAtharva/ootyhacks` issues. **Snapshot:** 23 December 2026.
`ISSUE_STATUS.md` has the compact status table; this section explains ownership and current state.

### 3.1 Core PS1 Delivery (minimum offline deliverable)

| Issue | Title | Owned / actual files | Current status (23 Dec) |
|-------|-------|------------------------|--------------------------|
| [#12](https://github.com/TeamAtharva/ootyhacks/issues/12) | Core & extension roadmap | — | Closed as completed 23 Dec; parent context, no code |
| [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) | CPU-only packet snapshots | `app/ps1/clean.py`, `app/ps1/adapt.py`, `tests/test_ps1_input.py` | Closed; **Implemented & fixture-tested**: `load_snapshot`/`build_snapshot`; `available_step <= cutoff`; renamed columns/units/sensors/missing tables/smaller grids handled with warnings; unknown units dropped and reported. No GPU needed. |
| [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) | State reconstruction & CAL01 forecasts | `app/ps1/{features,models,train,forecast,synthetic,forecast_eval,wind,source_trust}.py`, `weights/` | Closed as completed 23 Dec; **Implemented**: saved weights, `predict_snapshot`, constraints, `train.py --check`; CAL01 and synthetic unseen-fire scores measured separately; `source_trust`/`wind` measured and left out. |
| [#2](https://github.com/TeamAtharva/ootyhacks/issues/2) | Tactical simulation & crew policies | `app/ps1/tactical.py`, `app/ps1/crew.py`, `app/ps1/synthetic.py`, `tests/test_ps1_tactical.py` | Closed as completed 23 Dec; **Implemented & evaluated on CAL01 and held-out synthetic fires (synthetic only)**: position carry-over, cooldown, capacity, 36-min arrival window, policies No Action/Random/Nearest/Greedy/Adaptive plus uncertainty-aware CVaR (200 sampled Bernoulli futures, alpha 0.9, risk 0.5); `evaluate_policies` matched-seed summary, `evaluate_synthetic_fires` + `--synthetic 4`; metrics now include `cells_treated`, `cell_treatments`, `units_used`, `travel_distance_m` (straight-line), reach, and controlled-fire burned cells/area + containment time from `simulate_fire(treated=...)` Option A (G11). CAL01 physics-only Adaptive 125/1,693 (~7%, 268 treated, 57.8 km), CVaR 120.8 (108-129); saved-model (in-sample caveat) Adaptive 219 (~13%), CVaR 210.6 (199-221). CAL01 burned/containment marked unavailable (five snapshots only). Synthetic SYN006-009 (1,273 truth cells): Greedy leads reach 52/56, Adaptive 30/16, CVaR 27.9/16.1; controlled-fire counterfactual baseline No Action burns 2,468 cells (2,468 ha), CVaR lowest burned among standard policies (1,937.9 physics / 1,940.7 saved vs Adaptive 1,950/1,989), 3/4 fires still burning at 720 min so aggregate containment time null (only SYN006 contained at 10 min). Improvements: `Adaptive+Stage` CAL01 physics 132 (+7) / saved 219, synthetic reach 34/19 and burned 1,824/1,834; `Adaptive+Urgency` CAL01 97/165 negative, synthetic reach 23/25. CVaR loses on reach, controlled result mixed; negative results kept. Organizers allow own crew logic; advice only |
| [#15](https://github.com/TeamAtharva/ootyhacks/issues/15) | Offline replay & packaging | `app/ps1/replay.py`, `tests/test_ps1_replay.py`, `requirements.txt`, `run_demo.py`, `.github/workflows/tests.yml`, `.venv` | Closed as completed 23 Dec; **Implemented & fixture-tested**: reads scenarios/cutoffs from input, writes `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, `run_info.json` (plus `cells.csv` if remapped), visible physics fallback. Pinned `.venv`: 232 passed, 8 warnings; plain collection 232 (`pytest.ini`). Clean install in a new environment on the same computer: all 15 checkpoints `trained_blend`. Another computer: not verified. One command: `python run_demo.py --data data/ps1`. |

**Dependency order:** `#13 → #14 → #2`; `#15` integrates all three. The plan in section 4 records the original task split.

### 3.2 Beyond-PS1 Value-Add Work (optional, not release gates)

| Issue | Title | Implemented files (if any) | Current status |
|-------|-------|------------------------------|------------------|
| [#19](https://github.com/TeamAtharva/ootyhacks/issues/19) | Multi-biome data foundation | `app/data/dataset.py` (planned name in issue was `app/data/unified.py`) | **Partially implemented**: patch-aware six-patch builder; tests in `tests/test_dataset.py` (need `rasterio`) |
| [#20](https://github.com/TeamAtharva/ootyhacks/issues/20) | Cross-biome transfer evaluation | `app/risk/evaluate.py`, `app/risk/transfer.py`, `app/risk/tables.py` (planned name was `app/risk/biome_eval.py`) | **Implemented & evaluated** on six patches; mixed results; see `FINDINGS.md` |
| [#21](https://github.com/TeamAtharva/ootyhacks/issues/21) | Calibrated trust & uncertainty | `app/risk/trust.py`, `tests/test_risk_trust.py`, `human-facing/research/results/trust_report.json` (all patches), `trust_nilgiris.json` (single patch) | **Implemented; measured on 5 of 6 patches, real-data partial**: validation-only prior-shift + Platt calibration, reliability/ECE/Brier vs no-skill, split-conformal sets/intervals at 0.90/0.95, feature-distance OOD and low-support/`untrusted` flags, trusted/untrusted coverage for both calibrators; **16 synthetic tests pass**. FIRMS 2012-2025 files downloaded (2011 HTTP 404) and six-patch tables built under git-ignored `data/`. Real `trust_report.json`: nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data` (no validation calibration-fit positives). Coverage missed targets on nilgiris/kutai/blue_mountains/kumaon (simlipal met), fire-class inclusion 0.0 at all targets, blue_mountains 100% low-support/untrusted. Per-patch measurements, not cross-biome validation |
| [#22](https://github.com/TeamAtharva/ootyhacks/issues/22) | Typed offline stage APIs | `app/api/{main,runs}.py` | Closed as completed 23 Dec; **Implemented & tested**: read-only result endpoints including `/v1/top-risk/...`, `/v1/stages`, `/v1/checkpoints`, plus `POST /v1/runs`, `GET /v1/runs/{run_id}`, `/results`, `/map` and `GET /` upload page; provenance on every answer; no dispatch endpoint; trust stage unavailable |
| [#23](https://github.com/TeamAtharva/ootyhacks/issues/23) | Grounded explanation evaluation | `eval/grounded/` (`50fd6f4`) | Closed; **partial implementation**: 100 held-out cases, 20 in each of five categories; reference self-check only; no candidate explainer scored |
| [#18](https://github.com/TeamAtharva/ootyhacks/issues/18) | Satellite/CV evidence fusion | `app/ps1/mm/m5_image.py` (partial), isolated `app/vision/` | **PS1 integration is future work**: M5 writes `fraction`, so image readings pass cleaning, but `replay.py` takes no image files. Isolated `app/vision/` evaluates external NDWS/MODIS (28 tests), not used by the PS1 forecast or crew plan and not PS1/CAL01 evidence; the demo map shows three saved tiles separately. See `docs/COMPUTER_VISION_PLAN.md` and `docs/vision/README.md` |
| [#17](https://github.com/TeamAtharva/ootyhacks/issues/17) | Transparent 2D map UI | `app/ui/{build_map.py,map.html}` | Open (UI polish in #26); **Implemented & tested**: one offline HTML page with a top-risk panel and, in served mode, an upload/run panel; no external assets; no imagery layer |
| [#26](https://github.com/TeamAtharva/ootyhacks/issues/26) | Judge-ready demo page | `app/ui/map.html`, `app/api/runs.py` (`188ebc8`) | Open, active: home screen, progress, result tabs and map detail; 15 new UI/API tests; no PS1 replay change |
| [#25](https://github.com/TeamAtharva/ootyhacks/issues/25) | M7 follow-up (Chaitanya) | `app/ps1/neural_spread/`, `docs/ps1_blackout/neural_spread/` | Three-run synthetic comparison (`3be7bc0`, `a8c8c18`) plus bounded follow-ups (validation checkpoints, OneCycleLR + EMA, weighted loss, full-grid). Best M7 0.114469 / 0.207577 spread PR-AUC still missed the +0.020 rule; registry `skip`, not in replay; synthetic-only evidence |

### 3.3 Closed Issues & Replacements (traceability)

| Closed | Replaced By | Reason |
|--------|-------------|--------|
| #5 | #19 | Six-patch dataset → multi-biome foundation |
| #4 | #20 | Leave-one-biome-out → cross-biome transfer eval |
| #6 | #21 | Conformal trust → calibrated trust/uncertainty |
| #11 | #22 | Stage APIs → typed offline APIs |
| #8 | #23 | AdaptionAI dataset → provider-neutral grounded eval |
| #9 | #17 | UI → transparent 2D map |
| #7 | #18 | NDWS → better-fitted imagery fusion |
| #3 | #2 | Crew → consolidated into tactical simulation |
| #1, #10, #16 | — | Closed: platform-specific, unimplemented router, no held-out evidence |

---

## 4. PS1 Implementation Plan: Who Builds What

**Goal:** one command turns a folder in the organizer CSV format into forecasts and a crew plan, on a CPU, with no internet:

```text
python app/ps1/replay.py --data <folder> --out <folder>
```

### 4.1 Where we are (23 December 2026)

- Commits `126985a` to `c68f4e5` implemented the plan tasks: snapshot adapter/clean (`S1`/`S2`), saved weights (`P2`), snapshot prediction (`P3`), output constraints (`P4`), edge-wrap fix (`P5`), stateful crews (`S4`/`S5`), replay (`N2`/`N3`), and tests (`N4`). Router/detector and M5 reader came in `c96c46e`. Top-risk output (`b2b91ea`), one launch command and upload/run UI (`ac0a593`), and grounded briefing cases (#23, `50fd6f4`) are implemented.
- Test suite: in the pinned `.venv` on 23 Dec, `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)**; plain collection gives **232 tests collected in 4.08s** (`pytest.ini` sets `testpaths = tests`, `norecursedirs = archive human-facing docs`). The team reports a fresh-copy offline run with a renamed scenario, moved cutoffs, no GPU and no internet; that run is reported. Separately, a fresh clone ran `run_demo.py` on 23 Dec with no GPU and outside connections blocked for the program, on the same computer: all 15 checkpoints `trained_blend`, API answering after 51 s, map drawn with no internet.
- Current per-issue state and missing items are in [ISSUE_STATUS.md](ISSUE_STATUS.md). Remaining work is listed in 4.9.
- Every real-fire score comes from one fire (CAL01) that was also used for tuning. Treat scores as optimistic.

### 4.2 Data contracts

| Step | Function | Returns |
|---|---|---|
| 1 | `clean.load_snapshot(scenario_id, cutoff_step, data_dir=None)` | dict: `scenario_id`, `cutoff_step`, `ignition_cell`, `thermal`, `weather`, `terrain`, `resources`, `history`, `sources`, `report`. Only packets with `available_step <= cutoff_step` |
| 2 | `train.load(weights_dir)` | trained bundle loadable on CPU |
| 3 | `forecast.predict_snapshot(snapshot, bundle)` | one row per cell: `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6` |
| 4 | `forecast.apply_constraints(pred, terrain)` | same columns, rock=0, 30 min ≤ 60 min, burning ≤ affected, clipped to [0,1] |
| 5 | `tactical.plan_checkpoint(forecast, resources, state, now_min)` | crew dispatches and updated unit state |
| 6 | `replay.run(data_dir, out_dir, weights_dir=None)` | `forecasts.csv`, `crew_plan.csv`, `top_risk.csv` (20 per checkpoint), `run_info.json` (plus `cells.csv` if cell IDs were remapped) |

Scenarios, cutoffs and ignition cells come from `scenario_catalog.csv` and `checkpoints.csv`, not constants (in `replay.py`). `predict.py` is an older experiment wrapper and still hardcodes the cutoffs.

### 4.3 Original plan: model work, issue #14

| Task | File | Outcome |
|---|---|---|
| P1 | `app/ps1/` | Local-only code is in repo; prediction lookup is not part of `replay.py` |
| P2 | `app/ps1/train.py`, `weights/` | Done: `fit`, `save`, `load`; CPU inference |
| P3 | `app/ps1/forecast.py` | Done: predicts unseen scenario names/cutoffs |
| P4 | `app/ps1/forecast.py` | Done: `apply_constraints` |
| P5 | `app/ps1/stages.py`, `prior.py` | Done: `neighbour()` replaces `np.roll`; no edge wrap |

### 4.4 Original plan: evidence on unseen fires, issue #14

| Task | File | Outcome |
|---|---|---|
| C1–C3 | `app/ps1/synthetic.py` | Done: spread rule from `historical_transitions.csv`, synthetic fires, degraded sensors |
| C4–C5 | `app/ps1/forecast_eval.py` | Done: PR-AUC/Brier/reliability, train/test fire separation; full synthetic run measured |
| C6 | `app/ps1/wind.py` | Implemented; measured and left out (lower new-fire scores on synthetic fires) |

### 4.5 Original plan: input and crew planning, issues #13 and #2

| Task | File | Outcome |
|---|---|---|
| S1–S2 | `app/ps1/clean.py`, `adapt.py` | Done: `load_snapshot`, unit reporting, input adaptation |
| S3 | `app/ps1/source_trust.py` | Implemented; measured and **left out** of forecasts (gain below the bar) |
| S4–S5 | `app/ps1/tactical.py` | Done: cooldown, position carry-over, policy comparison; later 22 Dec added uncertainty-aware CVaR policy, matched-seed evaluation CLI, CAL01 `crew_policies.json` (CVaR below Adaptive), and held-out synthetic-fire evaluation `crew_policies_synthetic.json` (`--synthetic 4`; Greedy leads there). 23 Dec added `simulate_fire(treated=...)` Option A controlled fire, treated/units/travel/containment/burned metrics, and experimental `Adaptive+Stage` (CAL01 physics 132 vs 125) / `Adaptive+Urgency` (97, negative) |

### 4.6 Original plan: replay and integration, issue #15

| Task | File | Outcome |
|---|---|---|
| N1 | `requirements.txt` | Updated (adds joblib, torch, fastapi, uvicorn); Pillow was missing and is added in this audit fix |
| N2–N3 | `app/ps1/replay.py` | Done: `--data`/`--out`, reads requests from checkpoints |
| N4 | `tests/test_ps1_replay.py` | Done: offline, renamed scenario, moved checkpoints, missing thermal/optional tables, smaller grid |

### 4.7 Steps to a working prototype (status recorded)

| Step | What happens | Status |
|---|---|---|
| 1 | Send organizer questions, deadline first | Done 22 Dec: answered except scoring metric and ignition-cell rule |
| 2 | Put organizer CSVs in `data/ps1/` (ignored by git) | Required locally; not tracked |
| 3 | Start S1, P1, C1, N1 | Done |
| 4 | Save trained weights (P2) and predict any snapshot (P3) | Done |
| 5 | Remove impossible values (P4) | Done |
| 6 | Crew plan with cooldown (S4) | Done |
| 7 | Join everything in `replay.py` (N2/N3) | Done |
| 8 | Pass replay tests offline (N4) | Implemented and fixture-tested; full offline run reported by team, not independently re-run here |
| 9 | Improve: synthetic fires, trust scores, calibration, local wind | Synthetic evaluation, damaged sensors, trust, wind and calibration measured; none of the three additions kept |
| 10 | README, disclosure, submission checklist, demo recording | In progress |

### 4.8 Do not

- Return stored predictions as if a model had just run (`predict.py --mode cached` and `mm/plugins.m2_blend_cnn` do this; `replay.py` does not).
- Describe the router as live: `app/ps1/replay.py` does not use `app/ps1/mm/`.
- Claim image input is part of the replay or scored: M5 readings only pass cleaning.
- Quote saved-model `.525/.665` without saying "counted only on cells truly not affected yet", and do not mix it with experiment `.448/.554/.696`.
- Quote CAL01 scores without saying they come from one fire that was also used for tuning.
- Start new model families or large dataset downloads before the remaining core gaps are closed.
- Edit another member's file without telling them.

### 4.9 Remaining work to continue implementation

Order recorded in `SUMMARYOFWORK.TXT` (22 Dec 2026):
1. **Trust and wind in the forecast** — done 23 Dec: both measured on CAL01 and held-out synthetic fires, neither kept. Numbers in `docs/ps1_blackout/README.md`.
2. **M5 image unit bug** — fixed; detector → cleaning is tested in `tests/test_ps1_input.py`.
3. **Connect the router to replay or stop presenting it** — currently `mm/` is a separate path; `m2_blend_cnn` is a CSV lookup.
4. **Crew re-score and improvement** - re-scored on CAL01 (`docs/ps1_blackout/outputs/crew_policies.json`) and on held-out synthetic fires SYN006-009 (`outputs/crew_policies_synthetic.json`, synthetic only, 1,273 truth cells). CAL01 Adaptive reaches 125/1,693 (~7%) physics-only and 219 (~13%) saved-model in-sample; CVaR reaches 120.8/210.6 and loses to Adaptive. On synthetic fires Greedy leads (52 physics / 56 saved model), Adaptive 30/16, CVaR 27.9/16.1; keep these negative results. Outputs include treated cells, units used, straight-line travel distance, and controlled-fire burned cells/area + containment time (Option A, synthetic one-pass best case). Why reach is low: Adaptive treats 268 distinct cells = 15.8% of CAL01 truth with ~47% hit precision, so budget caps reach near 16% before forecast error. `Adaptive+Stage` lifts CAL01 physics to 132 (+7) and ties saved at 219, and synthetic reach/burned to 34/19 and 1,824/1,834; `Adaptive+Urgency` loses on CAL01 (97/165) and is mixed synthetic (reach 23/25; burned 2,017/1,918), both kept. Controlled synthetic baseline burns 2,468 cells; CVaR burns 1,937.9/1,940.7 vs Adaptive 1,950/1,989; containment is null in aggregate because 3/4 fires still burn at 720 min (SYN006 contained at 10 min). CAL01 burned/containment are unavailable without a counterfactual model. Remaining: truth from a second real fire.
5. **Clean-install test and demo rehearsal**; the clean install works on the same computer; the demo was rehearsed from a fresh clone with connections blocked for the program. Sai reports a strict CPU run on the presentation laptop with Wi-Fi off on 23 Dec: all 15 checkpoints `trained_blend`, map opened locally. A clean install on another computer, three runs in a row and the backup video are still to do.
6. **Get the bonus mission text** (team summary says it is not held) and confirm scoring metric + ignition-cell rule.
7. **Mission 01 extensions**: #21 trust/conformal code is implemented and fixture-tested in `app/risk/trust.py`; real per-patch measurement ran on 5 of 6 patches (nilgiris, kutai, simlipal, blue_mountains, kumaon; Wood Buffalo `insufficient_data` due to no validation fit positives), but it is not wired into the PS1 API. FIRMS 2012-2025 files are downloaded under `data/raw/firms_country` (2011 URLs 404) and processed tables built under `data/processed_patches` (both git-ignored; `app/config.py` uses repo `data/` when present, `FIRELINE_DATA` overrides); re-run `python -m app.risk.trust` if data changes. #23 `eval/grounded/` exists (100 cases, reference self-check only). #18 PS1 satellite-image integration remains future work; isolated `app/vision/` external evidence is not wired into PS1.
8. **Follow `WHAT_ALL_YOU_NEED_TO_IMPROVE.md`** but read its 22 Dec status header first: many items were fixed by `126985a`–`c68f4e5`, others remain.

---

## 5. Run Commands

```powershell
# Setup (Python 3.12, deps in requirements.txt)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Set FIRMS_MAP_KEY, FIRELINE_DATA as needed

# PS1 Blackout (requires organizer CSVs in data/ps1/)
python run_demo.py --data data/ps1                                        # one launch command: replay + map + API
python app/ps1/replay.py --data data/ps1 --out out                        # core command: forecasts + crew plan + top risk + run info
python app/ui/build_map.py --run out --html out/map.html --data data/ps1  # offline HTML map
python -m uvicorn app.api.main:app                                        # result API + upload/run page
python app/ps1/train.py --data data/ps1                                   # retrain saved weights (~13 min with GPU)
python app/ps1/train.py --data data/ps1 --check                           # CAL01 LOCO saved-model scores
python app/ps1/forecast_eval.py --data data/ps1 --train 6 --test 4 --out scores.json  # synthetic fires
python app/ps1/tactical.py --data data/ps1 --out docs/ps1_blackout/outputs/crew_policies.json  # crew policies (CAL01)
python app/ps1/tactical.py --data data/ps1 --synthetic 4 --out docs/ps1_blackout/outputs/crew_policies_synthetic.json  # held-out synthetic crew check

# Earlier PS1 experiment scripts (bare imports; run from app/ps1)
cd app\ps1
python clean.py
python pipeline.py           # v1 CAL01 LOCO
python predict_blind.py      # blind_predictions.csv
python crew.py               # crew_results.csv
python robust.py             # corruption test
cd ..\..

# Mission 01 Prototype (requires FIRELINE_DATA with processed data)
python -m app.data.fetch
python -m app.data
python -m app.risk.model
python -m app.spread.evaluate
python -m app.spread.correct
python -m app.risk.transfer
python -m app.crew.evaluate 300

# Mission 01 six-patch pipeline (requires processed_patches built by dataset.py)
python -m app.data.dataset nilgiris
python -m app.risk.evaluate nilgiris
python -m app.risk.transfer
# Mission 01 trust/calibration/conformal report (#21)
python -m app.risk.trust                 # all six patches -> human-facing/research/results/trust_report.json
python -m app.risk.trust nilgiris        # single patch -> human-facing/research/results/trust_nilgiris.json
```

**Tests:** plain `python -m pytest` is fixed by `pytest.ini` (`testpaths = tests`, `norecursedirs = archive human-facing docs`); fixtures need no organizer data. In the pinned `.venv` on 23 Dec, `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)** and `.\.venv\Scripts\python.exe -m pytest --collect-only -q | Select-Object -Last 3` gave **232 tests collected in 4.08s**. Earlier 101/129/194 counts are historical. See each component's `ARCHITECTURE.md`.

---

## 6. Evidence & Guardrails (Non-Negotiable)

### Evidence separation
- **M7 (#25)** remains an [isolated experiment](docs/ps1_blackout/neural_spread/RESULTS.md) with registry status `skip`. With local inputs run `python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5 --out docs/ps1_blackout/outputs/neural_spread_followup.json` for three independent synthetic 10/4/10 splits. Use `--expanded` for the previous 10/4/8 split and `--legacy` for the original 6/4. Bounded follow-up protocols/results are in `docs/ps1_blackout/neural_spread/{IMPROVEMENT,SCHEDULE_EMA,LOSS_WEIGHTING,FULL_GRID}.md`; all missed the +0.020 gate and remain synthetic-only. Always specify a fresh output path for trial runs. The single tuned CAL01 check is separate.
- **PS1 CAL01 evidence** (`docs/ps1_blackout/reports/`, `outputs/`, `app/ps1/weights/`) ≠ **Mission 01 regional results** (`human-facing/research/results/`).
- **Mission 01 four-region results** (earlier `app/config.py` pipeline) ≠ **six-patch LOBO results** (current `risk_nilgiris.json`, `risk_transfer.json` from `app/data/dataset.py` + `app/risk/evaluate.py`/`transfer.py`).
- **PS1 experiment records** (blend + 30% augmented CNN: `.448/.554/.696` on cells truly unaffected yet) ≠ **saved-model replay** (`train.py --check`: burning `.454`, affected `.957`; new-fire `.525/.665` with `given_unaffected=True` on truly unaffected cells, `.365/.521` default, `.257/.411` on all burnable cells with default factor, `.132/.236` without factor).
- **PS1: one fire, LOCO on correlated cutoffs, blind truth unknown → optimistic, not a held-out test.**
- **Mission 01 negative results:** spread IoU 0.155 < buffer 0.172; CVaR mean damage 103.9 > greedy 94.0 → keep and report them.
- **PS1 crew negative result:** uncertainty-aware CVaR (200 sampled Bernoulli futures) did not beat Adaptive on CAL01 (120.8 vs 125 cells reached physics-only; 210.6 vs 219 saved-model, which is in-sample because weights were trained/tuned on CAL01). Keep the negative result; crew rules are our assumptions and plans are advice only.
- **New six-patch transfer is mixed** (e.g., zero-shot + own history did not beat own fire history on Nilgiris, Kutai or Kumaon); do not describe it as a uniform cross-biome win.
- **Mission 01 trust report (#21)** now has real measurements for five patches in `trust_report.json` (`status: partial`, `real_data_measured: true`; wood_buffalo `insufficient_data`) and a single-patch `trust_nilgiris.json` (`measured`). These are separate per-patch measurements, not cross-biome validation; conformal coverage missed targets on most patches and fire-class inclusion was 0.0 at the tested targets. Do not mix with `risk_nilgiris.json`/`risk_transfer.json`, PS1 CAL01 scores or old four-region numbers. The report's `synthetic_fixture_selftest` block is labelled `synthetic_fixture_not_real_data`; never quote those synthetic numbers as wildfire evidence.

### Guardrails
- Keep PS1 blind replay and regional research claims **separate**.
- Preserve the **CPU path**; #13 explicitly requires no local GPU.
- Keep raw data and organizer archives **outside Git**; record licences, provenance, coverage and missingness.
- All outputs are **decision support / scenarios**, not operational dispatch or guaranteed forecasts.
- `TODO: confirm` items are unverified: currently mainly the scoring metric, ignition-cell rule for blind scenarios, and many dataset licences. Deadline is **24 December 2026** (organizer answer, 22 Dec).
- Do not claim tests pass unless they were actually run; report missing optional dependencies.
- Submission model stance (see `AUDIT.md`): M1, M2 and M6 run the full demo. M5, M7 (#25), M3, M4 and FirePFN are not connected; Wildfire-FM was tested and rejected. Do not claim real-fire validation for M7 or satellite-image fusion inside PS1.

---

## 7. Key Documents to Read First

| File | Purpose |
|------|---------|
| `SUMMARYOFWORK.TXT` | Team-facing plain-language summary, known problems and remaining work (3f2b558) |
| `docs/README.md` | Submission-facing index with scope notes |
| `docs/ARCHITECTURE_HISTORY.md` | Commit-linked history of all architecture variants |
| `docs/ps1_blackout/README.md` | PS1 canonical status, caveats, cross-links |
| `docs/ps1_blackout/ORGANIZER_QUESTIONS.md` | Organizer answers (22 Dec) and outstanding metric questions |
| `docs/ps1_blackout/FINAL_WORKFLOW_PLAN.md` | PS1 planning record and run statuses |
| `human-facing/research/FINDINGS.md` | Measured results + architecture audit observations |
| `human-facing/research/LIMITATIONS.md` | Acknowledged weaknesses (including architecture gaps) |
| `human-facing/hackathon/submission/DISCLOSURE.md` | Every tool, dataset, model, library used |
| `human-facing/hackathon/planning/TASKS.md` | Current work status |
| `human-facing/research/catalogs/DATASETS.md` | Dataset catalog |
| `human-facing/research/catalogs/RESEARCH_REFERENCES.md` | Papers/models/repos with verification status |
| `app/ps1/ARCHITECTURE.md` | PS1 runnable modules, commands, evidence, limitations |
| `app/api/ARCHITECTURE.md`, `app/ui/ARCHITECTURE.md`, `app/ps1/mm/ARCHITECTURE.md` | New component architecture records |

---

## 8. Quick Cross-Verification Checklist

When starting work on any issue, verify:

- [ ] Issue number matches `TeamAtharva/ootyhacks` (not the old `Saireddy21072007/ooty_hacks`).
- [ ] Owned files listed in Section 3 match the current repo structure.
- [ ] Handoff contract is feasible with current code interfaces.
- [ ] Evidence separation (PS1 vs Mission 01; four-region vs six-patch; saved vs experiment) is respected.
- [ ] `TODO: confirm` items are not presented as facts; organizer answers (24 Dec deadline etc.) are quoted from `ORGANIZER_QUESTIONS.md`.
- [ ] Negative results are preserved, not hidden.
- [ ] Raw data paths use `FIRELINE_DATA` env var, not hardcoded paths.
- [ ] Supported PS1 one-command demo is `python run_demo.py --data data/ps1`; core replay is `app/ps1/replay.py`; `predict.py`/`mm` are labelled experiment records.
- [ ] Test claims match what was actually run; missing dependencies are reported.

---

## 9. Staging Area

`../incoming/` (outside git) is the drop zone for new files from the team or organizers.
**Workflow:** drop → review for duplicates → move to the canonical location under this repo → delete from `incoming/`.
It does not need a `.gitignore` entry because it is outside the repository.

---

*Last updated: 23 December 2026 (reconciled with HEAD `8991418`, #15/#17/#22/#23/#26 issue state, 232-test `.venv`, model-status tables and isolated #18 evidence).*
