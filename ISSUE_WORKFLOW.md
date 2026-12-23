# Issue Workflow

**Current status:** see [ISSUE_STATUS.md](ISSUE_STATUS.md). **Full reference:** [ONBOARDING.md](ONBOARDING.md). **Remaining priorities:** [ROADMAP.md](ROADMAP.md).

PS1 remains the minimum offline deliverable. The core workstreams below have distinct file ownership and can start with fixtures in parallel. The team's stance is that going beyond PS1's requirements gives the project an edge and is not wasted effort; the extensions target measurable generalization, calibrated trust, computer-vision evidence, and a transparent interface. None blocks the PS1 replay.

## Issue dependency map

```mermaid
flowchart LR
    subgraph core["Core PS1 delivery"]
        I13["#13 Packet snapshots<br/>CPU-only; no GPU"]
        I14["#14 State reconstruction<br/>and CAL01 forecasts"]
        I2["#2 Tactical simulation<br/>and crew policies"]
        I15["#15 Offline replay<br/>and packaging"]
        I13 --> I14
        I14 --> I2
        I13 --> I15
        I14 --> I15
        I2 --> I15
    end

    subgraph extensions["Beyond PS1: value-add work"]
        I19["#19 Multi-biome data foundation"]
        I20["#20 Cross-biome transfer evaluation"]
        I21["#21 Calibrated trust and uncertainty"]
        I22["#22 Typed offline stage APIs"]
        I23["#23 Grounded explanation evaluation"]
        I18["#18 Satellite/CV evidence fusion"]
        I17["#17 Transparent 2D map UI"]
        I19 --> I20
        I20 --> I21
        I19 --> I18
        I14 --> I22
        I2 --> I22
        I21 -. optional trust stage .-> I22
        I14 -. measured outputs .-> I23
        I20 -. held-out results .-> I23
        I21 -. trust evidence .-> I23
        I22 -. response fixtures .-> I23
        I23 -. optional scorecard .-> I17
        I22 --> I17
        I18 -. imagery layer when validated .-> I17
    end
```

> The order communicates useful handoffs, not a requirement to wait for an upstream issue to close. Use fixture contracts to parallelize setup and tests.

## Core PS1 delivery — actual implementation state (23 Dec 2026)

Issue state on 23 Dec: closed as completed **#2, #12, #14, #15, #22**; already closed **#1, #3–#11, #13, #16, #23, #24**. Open: **#17** (UI, #26 active), **#18** (satellite/CV, partial), **#19, #20, #21** (beyond-PS1), **#25** (M7 follow-up, Chaitanya), **#26** (active UI polish). The rows below describe implementation, not GitHub open/closed state.

| Issue | Files | State |
|---|---|---|
| [#12](https://github.com/TeamAtharva/ootyhacks/issues/12) | — | Closed as completed; parent issue, no code |
| [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) | `app/ps1/{clean,adapt}.py`, `tests/test_ps1_input.py` | Implemented: `load_snapshot` / `build_snapshot`; `available_step <= cutoff`; renamed columns, unit aliases, new sensor names, missing optional tables and smaller grids accepted with warnings; unknown units reported and dropped |
| [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) | `app/ps1/{features,models,train,forecast,synthetic,forecast_eval,wind,source_trust}.py`, `app/ps1/weights/` | Implemented: saved weights, `predict_snapshot`, constraints; CAL01 and synthetic unseen-fire scores measured separately; `source_trust`/`wind` not used |
| [#2](https://github.com/TeamAtharva/ootyhacks/issues/2) | `app/ps1/tactical.py`, `app/ps1/crew.py`, `tests/test_ps1_tactical.py` | Implemented & evaluated on CAL01 and held-out synthetic fires: position carry-over, cooldown, capacity, 36-min arrival window; policies No Action/Random/Nearest/Greedy/Adaptive plus CVaR; CAL01 physics Adaptive 125/1,693, CVaR 120.8 (108-129); saved-model in-sample Adaptive 219, CVaR 210.6 (199-221); synthetic SYN006-009 (1,273 truth cells) Greedy leads (52/56), Adaptive 30/16, CVaR 27.9/16.1; `crew_policies.json` + `crew_policies_synthetic.json`; advice only |
| [#15](https://github.com/TeamAtharva/ootyhacks/issues/15) | `app/ps1/replay.py`, `tests/test_ps1_replay.py`, `requirements.txt`, `run_demo.py`, `.github/workflows/tests.yml` | Implemented: `python run_demo.py --data data/ps1` is the one launch command; `python app/ps1/replay.py --data data/ps1 --out out` writes `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, `run_info.json` (plus `cells.csv` if remapped); visible physics fallback. Pinned `.venv`: 221 passed, 8 warnings; CI runs on push. Clean install on another machine not verified |

## Beyond-PS1 extensions — actual implementation state

| Issue | Files | State |
|---|---|---|
| [#19](https://github.com/TeamAtharva/ootyhacks/issues/19) | `app/data/dataset.py`, `tests/test_dataset.py` | Partially implemented: six-patch patch-aware 1 km tables under `FIRELINE_DATA/processed_patches`; issue's originally named `app/data/unified.py` does not exist |
| [#20](https://github.com/TeamAtharva/ootyhacks/issues/20) | `app/risk/{evaluate,tables,transfer,metrics}.py` | Implemented and evaluated: `risk_nilgiris.json` and six-patch `risk_transfer.json`; results are mixed. Issue's originally named `app/risk/biome_eval.py` does not exist |
| [#21](https://github.com/TeamAtharva/ootyhacks/issues/21) | `app/risk/trust.py`, `tests/test_risk_trust.py`, `human-facing/research/results/trust_report.json`, `human-facing/research/results/trust_nilgiris.json` | **Implemented & measured on 5 of 6 patches; real-data partial** (16 synthetic tests pass; real `trust_report.json` `status: partial`, `real_data_measured: true`: nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data` due to no validation calibration-fit positives; coverage shortfalls and 0.0 fire-class inclusion reported; per-patch measurements, not cross-biome validation). Not wired into the PS1 API. |
| [#22](https://github.com/TeamAtharva/ootyhacks/issues/22) | `app/api/{main,runs}.py`, `tests/test_api/test_api.py`, `tests/test_api/test_uploads.py` | Implemented: read-only result endpoints including `/v1/top-risk/...`, bounded upload/run (`POST /v1/runs`, status/results/map), provenance on every response, no dispatch endpoint, trust stage unavailable |
| [#23](https://github.com/TeamAtharva/ootyhacks/issues/23) | `eval/grounded/` (`50fd6f4`), `tests/test_grounded_eval.py` | Closed; partial implementation: 100 held-out cases (20 per category), reference self-check only; no candidate explainer scored |
| [#18](https://github.com/TeamAtharva/ootyhacks/issues/18) | `app/ps1/mm/m5_image.py` (partial), isolated `app/vision/` | PS1 integration future work: M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files. Isolated `app/vision/` external NDWS/MODIS evidence (28 tests) is not used by the PS1 forecast or crew plan and is not PS1/CAL01 evidence; the demo map shows three saved tiles separately. See `docs/COMPUTER_VISION_PLAN.md` and `docs/vision/README.md` |
| [#17](https://github.com/TeamAtharva/ootyhacks/issues/17) | `app/ui/build_map.py`, `app/ui/map.html`, `tests/test_ui/test_map.py` | Implemented: one offline HTML page from a replay run with top-risk panel and served upload/run panel; no external assets or imagery layer |

## PS1 build order (the 22 Dec plan; status now recorded)

```mermaid
flowchart LR
  S1[S1 load_snapshot - Sai] --> P3[P3 predict_snapshot - Praneeth]
  P1[P1 port code] --> P2[P2 save weights] --> P3 --> P4[P4 remove impossible values]
  P4 --> S4[S4 crew plan - Sai]
  N1[N1 requirements - Niranjan] --> N2[N2 read requests] --> N3[N3 replay]
  P4 --> N3
  S4 --> N3 --> N4[N4 offline tests: PROTOTYPE]
  C1[C1 spread rule - Chaitanya] --> C2[C2 fires] --> C3[C3 dirty sensors] --> C5[C5 unseen-fire test]
  C4[C4 scores] --> C5
  P3 --> C5
  C5 --> C6[C6 local wind]
```

**Outcome of the plan:**
- S1-S5, P1-P5, N1-N4 are implemented (commits `126985a`-`c68f4e5`); `tests/test_ps1_tactical.py` now has **17 passed**, and the pinned `.venv` suite `.\.venv\Scripts\python.exe -m pytest tests -q` gave **221 passed, 8 warnings in 134.00s (0:02:13)** with **221 tests collected in 2.70s** (`pytest.ini`). Earlier 15/99/129 counts are historical. Top-risk (`b2b91ea`) and upload/run UI (`ac0a593`) are done. Crew policies have a held-out synthetic-fire check (`--synthetic 4`); Greedy leads there and CVaR is not a win.
- C1-C5 are implemented in `synthetic.py` and `forecast_eval.py`; the synthetic unseen-fire run was measured on 22 Dec (`docs/ps1_blackout/synthetic_scores.json`, synthetic-only evidence). Truth from a second real fire is still missing.
- C6 (`wind.py`) is implemented but not used in the saved model.
- M5 image reader was added in `c96c46e`; its unit bug is fixed. M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored.
- Organizer questions were answered on 22 Dec (deadline 24 Dec, no fixed format, own crew logic allowed, offline core). Scoring metric and ignition-cell use remain `TODO: confirm`.

## How each member's agent continues

1. Pull `main`. Read [ONBOARDING.md](ONBOARDING.md), [ISSUE_STATUS.md](ISSUE_STATUS.md), and the relevant component `ARCHITECTURE.md`.
2. Pick an open item from [ROADMAP.md](ROADMAP.md) or a `TODO: confirm` gap.
3. Create a branch named for the task, for example `ps1/s1-load-snapshot`.
4. Implement one task; keep changes focused and update the corresponding `ARCHITECTURE.md` if behavior/commands change.
5. Run `python -m pytest tests` (or the smallest relevant subset if optional dependencies are missing) and report exactly what ran and what could not run.
6. Open a pull request naming the issue. Another member reviews it.
7. Update [ISSUE_STATUS.md](ISSUE_STATUS.md) only when evidence exists; put measured observations in `human-facing/research/FINDINGS.md` and weaknesses in `LIMITATIONS.md`.

## Dataset-scope context

The team discussion asks whether the data should focus only on South India and suggests representative patches across biomes and locations. Use it as context for #19; verify each patch's ecoregion and data coverage rather than assuming labels.

![Team discussion on dataset geography and biome diversity](docs/figures/biome-data-scope.png)
