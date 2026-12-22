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
- **Status:** patch definitions, FIRMS counts, partial raw-data downloads and a month-level profile exist. `app/data/dataset.py`, the unified xarray Dataset, and `app/eval/lobo.py` leave-one-biome-out training were never created.
- **Relationship to four-region variant:** the six patches are a **different inventory**. Do not describe the four-region transfer table as leave-one-biome-out over six patches, or vice versa. Both share only Nilgiris and the general pipeline.
- **Proposal record:** `DECISIONS.md` (20 Dec entries) and `TASKS.md` record the six-patch plan; `ARCHITECTURE_OVERHAUL.md` argues for stronger data/calibration gates.

### 2.3 PS1 "The Blackout" trust-first pipeline

- **Where (runnable):** `app/ps1/`; **canonical reports:** `docs/ps1_blackout/reports/`; **latest backups:** `docs/ps1_blackout/{pipeline,m1_cellular_automaton,m2_ml_blend,outputs,logs}/`.
- **Task shape:** 64x64 grid, 100 m cells, 10-minute steps, cutoffs 18/30/42/54/66, horizons 3 and 6 steps, `available_step <= cutoff` leakage guard. CAL01 has truth; BLIND01/BLIND02 do not.
- **Implemented chain:** cleaning and leakage guard → sensor/evidence features → physics prior from known ignition cell C2015 → gated thermal assimilation → LightGBM state belief → CA spread simulation → LightGBM correction → greedy crew placement → robustness corruption runs.
- **Status:** implemented and scored on CAL01 with leave-one-cutoff-out. Blind predictions exist (v1 and v2). The task is one fire; parameters were tuned on it, so numbers are optimistic and not a held-out test score.
- **Canonical numbers:** use `docs/ps1_blackout/reports/results.md`, `PS1_FULL_REPORT.md`, `m1_cellular_automaton/RESULTS.md`, `m2_ml_blend/RESULTS.md` and `docs/ps1_blackout/README.md`. Older `app/ps1/results*.md` and `app/ps1/PS1_FULL_REPORT.md` predate the later boost/blend/CNN experiments.

### 2.4 Proposed PS1 multi-model router (`docs/FINAL_ARCHITECTURE.md`)

- **Proposed at:** `63e98e7` (2026-12-21), before the PS1 implementation commits.
- **Design:** data-type detector/column mapper → routing layer with model registry → model pool M1–M6 → per-target pick/ensemble → isotonic calibration → tasks 1–3 (state/risk, spread forecast, crew allocation).
- **Reality check:**
  - M1 (cellular-automaton physics prior/simulator): built in `app/ps1/prior.py`, later GPU ensemble in `docs/ps1_blackout/m1_cellular_automaton/`.
  - M2 (LightGBM + isotonic; later blend/MLP/ExtraTrees and CNN experiments): built in `app/ps1/pipeline.py` and `docs/ps1_blackout/m2_ml_blend/`.
  - M6 (greedy crew planner): built in `app/ps1/crew.py`.
  - M3 (ASUFM), M4 (`eitanlebras` U-Net), M5 (image-to-grid reader): **not run/not built**; no adapter or detector code; no registry JSON exists.
  - The router selects nothing at runtime. Actual PS1 execution calls the fixed pipeline directly; experiments compare variants manually.
- **References to old paths:** the document mentions `ooty_hacks/data/ps1` and `../../m2` layouts from before the `dab7a7a` reorganization. Those are historical paths, not current run commands.

### 2.5 M1 GPU stochastic ensemble

- **Where:** `docs/ps1_blackout/m1_cellular_automaton/` (`m1_gpu.py`, `eval_m1.py`, `tune_loco.py`, `improve.py`, `test_m1.py`).
- **Status:** implemented experiment; tests retained; results reported in its `RESULTS.md`.
- **Relationship:** improves the spread simulation component used inside the PS1 prior, not the M1 prior itself. It is not called by `app/ps1/pipeline.py` or blind prediction.

### 2.6 M2 blend and CNN experiments

- **Where:** `docs/ps1_blackout/m2_ml_blend/`.
- **Status:** implemented experiments with retained results (blend v2 = bagged LightGBM + GPU MLP + ExtraTrees on boost features; CNN U-Net baseline; rank-average CNN+blend; augmented CNN; corruption test).
- **Integration:** `app/ps1/pipeline.py` still contains the v1 LightGBM+isotonic pipeline. Blend v2 blind predictions exist at `docs/ps1_blackout/outputs/blind_predictions_v2.csv`; the CNN is not in that blind file. The scripts are hand-run experiments and are not wired into `app/ps1` as a single production entry point.

### 2.7 Plotting and documentation variants

- `human-facing/research/DATASET_INFO.md`, `DATA_AND_PIPELINE.md`, `PROJECT_OVERVIEW.md` are earlier or parallel versions of material now refined under `docs/` and `human-facing/`; some links and month descriptions differ (for example, Open-Meteo fetch season vs `SEASON_MONTHS`).
- `human-facing/archive/received_20261222/` and `human-facing/research/received_20261222/` are snapshots from the 22 Dec import, not live architecture statements.
- `docs/ps1_blackout/pipeline/`, `m1_cellular_automaton/` and `m2_ml_blend/` are working **backup copies** of code. The runnable PS1 package is `app/ps1/`; the backups preserve experiments and outputs and retain historical relative-path assumptions.

## 3. Current architecture in one line

For the runnable repository:

1. **Mission 01 prototype:** `app/data` builds regional grids/features → `app/risk` trains and transfers risk models → `app/spread` simulates/learns spread → `app/crew` plans and scores crews → results in `human-facing/research/results/`.
2. **PS1 Blackout:** `app/ps1` runs clean → prior/assimilation → learned belief/correction → spread simulation → greedy crew assignment; experimental M1/M2 variants and retained outputs are under `docs/ps1_blackout/`.

Neither chain includes the proposed router, image adapters, agent, API or UI.
