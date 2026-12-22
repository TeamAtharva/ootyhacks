# Onboarding: `ootyhacks` Repository

Single reference for humans and agents. Everything here is cross-verified against the live GitHub issues (TeamAtharva/ootyhacks #1–#23) and the current codebase as of **22 December 2026**.

---

## 1. Repository Purpose & Two-Track Architecture

This repo combines **two distinct tracks**. Do not conflate them.

| Track | Scope | Key Directories | Evidence Status |
|-------|-------|-----------------|-----------------|
| **Mission 01 Prototype** | 4 Indian regions (Nilgiris, Uttarakhand, Central, Mizoram), 1 km daily risk, 100 m spread, crew evaluation | `app/data/`, `app/risk/`, `app/spread/`, `app/crew/`, `human-facing/research/results/` | **Implemented & evaluated** — negative results included (spread loses to buffer, CVaR loses to greedy) |
| **PS1 "The Blackout"** | 64×64 grid, 100 m cells, 10-min steps, cutoff-safe packet ingestion, state reconstruction, 30/60-min forecasts, 6-unit crew plan | `app/ps1/`, `docs/ps1_blackout/` | **Implemented & evaluated on CAL01** (one fire, LOCO, correlated folds; blind truth unavailable) |

**Key distinction**: Mission 01 uses FIRMS/ERA5/DEM/WorldCover/OSM across 4 regions with time-split validation. PS1 uses organizer-supplied dirty packets on one synthetic fire with leave-one-cutoff-out on CAL01 only.

---

## 2. Directory Map (Canonical Locations)

```
ootyhacks/                          # git repo root
├── app/                            # RUNNABLE CODE
│   ├── data/           → fetch, grid, FWI, features, patches
│   ├── risk/           → LightGBM ablation, isotonic, 4-region transfer
│   ├── spread/         → CA simulator, eval vs persistence/buffer, correction (loses)
│   ├── crew/           → CVaR + greedy planner (greedy wins)
│   └── ps1/            → PS1 pipeline: clean → prior/assim → Stage A/B → LOCO isotonic → blind preds
├── docs/                           # SUBMISSION-FACING DOCS
│   ├── DATASET_INFO.md, SOLUTION_APPROACH_CONCRETE_FINAL.md, SUBMISSION_DOSSIER.md
│   ├── PIPELINE_DIAGRAM.md, FINAL_ARCHITECTURE.md, PROBLEM_STATEMENT_CONCRETE_FINAL.md
│   ├── ARCHITECTURE_HISTORY.md, README.md
│   ├── figures/         → canonical submission figures
│   ├── archived/        → old router/PS1 designs (historical)
│   └── ps1_blackout/    → PS1 reports, M1/M2 experiments, outputs, logs
├── human-facing/                   # INTERNAL DOCS
│   ├── hackathon/       → rules (RULES, DECISIONS), planning (TASKS, TIMELINE), submission (DISCLOSURE, checklist)
│   ├── research/        → FINDINGS.md, LIMITATIONS.md, catalogs/, DATA_CARDS.md, attachments/
│   └── archive/         → received_20261222/ (unique auditor items only)
├── tests/                          # pytest suite (5 files)
├── incoming/                       # STAGING (outside git, at repo parent)
└── ONBOARDING.md           ← YOU ARE HERE
```

---

## 3. Live Issue Registry (Cross-Verified)

**Source of truth**: GitHub `TeamAtharva/ootyhacks` issues #1–#23.  
**Snapshot date**: 22 December 2026.  
**Closed issues with successors** are listed for traceability; do not reopen them.

### 3.1 Core PS1 Delivery (minimum offline deliverable)

| Issue | Title | Owned Files | Handoff Contract |
|-------|-------|-------------|------------------|
| [#12](https://github.com/TeamAtharva/ootyhacks/issues/12) | Core & extension roadmap | — | Parent context; work split |
| [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) | CPU-only packet snapshots | `app/ps1/clean.py`, `tests/test_ps1_input.py` | `load_snapshot(scenario_id, cutoff)` → normalized tables; `available_step <= cutoff`. **No GPU, no model weights**. |
| [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) | State reconstruction & CAL01 forecasts | PS1 state/forecast modules, focused tests | Consumes #13 snapshots → emits per-cell `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6` probs. |
| [#2](https://github.com/TeamAtharva/ootyhacks/issues/2) | Tactical simulation & crew policies | `app/ps1/crew.py`, tactical module, tests | Consumes #14 forecasts + resource data. Owns movement/capacity/cooldown logic. (#3 consolidated here.) |
| [#15](https://github.com/TeamAtharva/ootyhacks/issues/15) | Offline replay & packaging | Replay CLI, setup docs, integration tests | Fixture-based; integrates #13/#14/#2. Validates 10 blind checkpoints; no blind-score claims. |

**Dependency order**: `#13 → #14 → #2` is the main chain; `#15` starts in parallel with fixtures. All four tracks can begin immediately with synthetic fixtures.

### 3.2 Beyond-PS1 Value-Add Work (optional, not release gates)

| Issue | Title | Owned Files | Dependency |
|-------|-------|-------------|------------|
| [#19](https://github.com/TeamAtharva/ootyhacks/issues/19) | Multi-biome data foundation | `app/data/unified.py`, dataset tests/docs | — |
| [#20](https://github.com/TeamAtharva/ootyhacks/issues/20) | Cross-biome transfer evaluation | `app/risk/biome_eval.py`, tests/report | #19 data contract |
| [#21](https://github.com/TeamAtharva/ootyhacks/issues/21) | Calibrated trust & uncertainty | `app/risk/trust.py`, tests/report | #19/#20 holdouts |
| [#22](https://github.com/TeamAtharva/ootyhacks/issues/22) | Typed offline stage APIs | `app/api/`, contract tests | #14/#2 outputs; optionally #21 |
| [#23](https://github.com/TeamAtharva/ootyhacks/issues/23) | Grounded explanation evaluation | `eval/grounded/`, validator/tests | #14/#20/#21/#22 outputs |
| [#18](https://github.com/TeamAtharva/ootyhacks/issues/18) | Satellite/CV evidence fusion | `app/vision/`, tests | #19 patch/grid contract |
| [#17](https://github.com/TeamAtharva/ootyhacks/issues/17) | Transparent 2D map UI | `app/ui/`, tests | #22 APIs; #18 imagery when validated |

**Parallelization**: Use fixture contracts (defined in each issue) to start tracks in parallel. The Mermaid diagram in `ISSUE_WORKFLOW.md` shows useful handoffs, not blocking requirements.

### 3.3 Closed Issues & Replacements (for traceability)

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

## 4. Run Commands (Verified Against Code)

```powershell
# Setup (Python 3.12, deps in requirements.txt)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Set FIRMS_MAP_KEY, FIRELINE_DATA as needed

# Mission 01 Prototype (requires FIRELINE_DATA with processed data)
python -m app.data.fetch
python -m app.data
python -m app.risk.model
python -m app.spread.evaluate
python -m app.spread.correct
python -m app.risk.transfer
python -m app.crew.evaluate 300

# PS1 Blackout (requires organizer CSVs in data/ps1/)
cd app\ps1
python clean.py
python pipeline.py           # CAL01 LOCO
python predict_blind.py      # blind_predictions.csv
python crew.py               # crew_results.csv
python robust.py             # corruption test
```

**Tests**: `python -m pytest tests` (5 files: `test_crew`, `test_features`, `test_fwi`, `test_patches`, `test_spread`). Not executed in audit env (missing deps/data).

---

## 5. Evidence & Guardrails (Non-Negotiable)

### Evidence Separation
- **PS1 CAL01 evidence** (`docs/ps1_blackout/reports/`, `outputs/`) ≠ **Mission 01 regional results** (`human-facing/research/results/`)
- **Four-region transfer** (Nilgiris/Uttarakhand/Central/Mizoram) ≠ **Six-patch biome inventory** (Nilgiris/Kumaon/Simlipal/Kutai/Blue Mountains/Wood Buffalo)
- PS1: one fire, LOCO on correlated cutoffs, blind truth unknown → **optimistic, not a held-out test**
- Mission 01: spread IoU 0.155 < buffer 0.172; CVaR mean damage 103.9 > greedy 94.0 → **negative results are features**

### Guardrails
- Keep PS1 blind replay and regional research claims **separate**.
- Preserve **CPU path**; #13 explicitly requires no local GPU.
- Keep raw data & organizer archives **outside Git**; record licenses, provenance, coverage, missingness.
- All outputs = **decision support / scenarios**, not operational dispatch or guaranteed forecasts.
- Every `TODO: confirm` in docs = unverified (metric, output format, licences, crew rules, deadline).

---

## 6. Key Documents to Read First

| File | Purpose |
|------|---------|
| `docs/README.md` | Submission-facing index with scope notes |
| `docs/ARCHITECTURE_HISTORY.md` | Commit-linked history of all architecture variants |
| `docs/ps1_blackout/README.md` | PS1 canonical status, caveats, cross-links |
| `human-facing/research/FINDINGS.md` | Measured results + architecture audit observations |
| `human-facing/research/LIMITATIONS.md` | Acknowledged weaknesses (including architecture gaps) |
| `human-facing/hackathon/submission/DISCLOSURE.md` | Every tool, dataset, model, library used |
| `human-facing/hackathon/planning/TASKS.md` | Current work status |
| `human-facing/research/catalogs/DATASETS.md` | 29 core + reference datasets |
| `human-facing/research/catalogs/RESEARCH_REFERENCES.md` | 35+ papers/models/repos with verification status |

---

## 7. Quick Cross-Verification Checklist

When starting work on any issue, verify:

- [ ] Issue number matches `TeamAtharva/ootyhacks` (not the old `Saireddy21072007/ooty_hacks`)
- [ ] Owned files listed in Section 3 match current repo structure
- [ ] Handoff contract is feasible with current code interfaces
- [ ] Evidence separation (PS1 vs Mission 01) is respected
- [ ] `TODO: confirm` items are not presented as facts
- [ ] Negative results are preserved, not hidden
- [ ] Raw data paths use `FIRELINE_DATA` env var, not hardcoded

---

## 8. Staging Area

`../incoming/` (outside git) = drop zone for new files from team/organizers.  
**Workflow**: drop → review for duplicates → move to canonical location → delete from incoming.  
Do not commit `incoming/`; it is gitignored by virtue of being outside the repo.

---

*Last updated: 22 December 2026. Cross-verified against live GitHub issues and current codebase.*