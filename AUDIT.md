# Audit: PS1 "The Blackout" repository against the multi-model plan

Team 0TY141. Written 22 December 2026 at commit `24c41a2`, then updated for `1a6f67e` (new crew test on synthetic fires) and reconciled on 23 December 2026 with the current checkout at `e65cc03` (includes `3be7bc0`, `a8c8c18`, `dc053f0`, R5/GPU vision work). Deadline: 24 December 2026.
Compared against the team plan `wildfire_pipeline_multimodel.md` (an older copy is in `human-facing/research/attachments/`). The diagram with issue links is in [`docs/ARCHITECTURE_PROGRESS.md`](docs/ARCHITECTURE_PROGRESS.md). The work left to do is in [`TODO.md`](TODO.md).
The older `WHAT_ALL_YOU_NEED_TO_IMPROVE.md` is a snapshot from before the fixes; this file is the current state.

**How it was checked.** Code and saved outputs were read, and these commands were run from the repository root in the pinned `.venv`:

| Check | Result |
|---|---|
| `.\.venv\Scripts\python.exe -m pytest tests -q` | **232 passed, 8 warnings in 140.17s (0:02:20)** (docs sync run at `e65cc03`); CV-agent run of the same suite: **232 passed, 8 warnings in 769.64s**. Earlier verified count before the R5/GPU commits was 224 passed |
| `.\.venv\Scripts\python.exe -m pytest --collect-only -q \| Select-Object -Last 2` | **232 tests collected in 4.08s**; `pytest.ini` confines collection to `tests` |
| `git log --oneline -8` | `e65cc03` at HEAD; `ba7f198`, `e453767`, `dc053f0`, `de9515a`, `a8c8c18`, `3be7bc0`, `171b256` below |
| `git status --short` | Clean before this documentation update |

The original 22 December audit commands (`95 passed` with `--ignore=tests/test_crew.py`, the archived `mm/test_mm.py` collection error, the first replay timing, and the one-laptop GPU run) are historical observations, not the current verification.

## 1. Summary

- The core offline path works end to end: raw CSV tables, cleaning, trained model, crew plan, output files.
- The registry, router and detector exist in `app/ps1/mm/`, but the replay command never calls them. **The running system uses one fixed blend. It does not route between models.**
- The router's M2 entry reads stored rows from `blind_predictions_v3.csv`. It is a lookup, not a model run. Do not present it as live inference.
- M3 and M4 have no usable weights. Wildfire-FM was scored and made the blend worse, so it is not used. FirePFN weights are on disk but it was never scored.
- Images, Excel and JSON do not reach the replay command.
- The demo now has one launch command (`python run_demo.py --data data/ps1`), a ranked `top_risk.csv` (20 cells per checkpoint), a top-risk map panel, and a bounded local upload-and-run interface (`POST /v1/runs`, `GET /v1/runs/{run_id}`, `/results`, `/map`, `GET /`). Results endpoints remain read-only and there is no dispatch endpoint.
- The Adaptive crew policy wins on CAL01 but loses to Greedy on held-out synthetic fires (section 5).
- The main delivery risk found by this audit was a version mismatch between saved weights and `requirements.txt`. Fixed on 23 Dec (#15); the pinned `.venv` suite now passes 232 tests (CV-agent run at `e65cc03`; 224 passed before the R5/GPU commits). A clean install on another computer is not tested.

## 2. Component audit

Statuses: **Implemented & Verified**, **Partially Implemented**, **Needs Wiring** (code exists, main path does not use it), **Pending (Planned, Not Started)**, **Missing (Needed but not in the doc)**.

### Ingestion and preprocessing

| Component | File | Status | Evidence |
|---|---|---|---|
| Read organizer CSV tables | `app/ps1/clean.py` | Implemented & Verified | Replay runs on all three scenarios |
| Column aliases, units, missing tables, new source names, small grids | `app/ps1/adapt.py` | Implemented & Verified | Exact alias list, not fuzzy matching. Grids over 64x64 are rejected |
| Cutoff filter (`available_step <= cutoff`) | `app/ps1/clean.py` | Implemented & Verified | Runs before cleaning, so late packets cannot leak in |
| Duplicate, invalid and conflicting readings | `app/ps1/clean.py` | Implemented & Verified | Input tests pass |
| File type detector and column mapper | `app/ps1/mm/detector.py` | Needs Wiring | CSV, JSON, JSONL and Parquet; three table types |
| Excel and NumPy input | none | Pending (Planned, Not Started) | In the plan's input box; no reader exists |
| GeoTIFF input | `app/ps1/mm/detector.py` | Partially Implemented | Read as a plain picture; map coordinates ignored |
| Thermal image reader (M5) | `app/ps1/mm/m5_image.py` | Needs Wiring | Tested on synthetic images only; writes step 0 and no `scenario_id` |
| Sensor trust weights | `app/ps1/source_trust.py` | Implemented & Verified, left out | Measured on 23 December: gain below the +.02 bar (section 5). Optional switch, off by default |
| Local wind per cell | `app/ps1/wind.py` | Implemented & Verified, left out | Measured on 23 December: gain below the +.02 bar, and lower on synthetic fires (section 5). Optional switch, off by default |

### Metadata and routing

| Component | File | Status | Evidence |
|---|---|---|---|
| Model registry | `app/ps1/mm/registry.json` | Needs Wiring | Wildfire-FM, FirePFN, M3, M4 and M7 are listed as `skip`, each with a reason |
| Stage 1: filter by data type | `app/ps1/mm/router.py` | Needs Wiring | Checks required tables |
| Stage 2: feature overlap | none | Pending (Planned, Not Started) | Router has no overlap score |
| Stage 3: pick the best on held-out cutoffs | `app/ps1/mm/router.py` | Partially Implemented | Uses fixed weights (M1 0.0, M2 1.0); measures nothing at run time |
| Output contract check | `app/ps1/mm/contract.py` | Needs Wiring | Replay does not call it |

### Models and ensembles

| Component | File | Status | Evidence |
|---|---|---|---|
| Fire state and transition features | `app/ps1/stages.py`, `prior.py`, `features.py` | Implemented & Verified | Used by the trained path |
| Tabular blend: 0.5 LightGBM, 0.3 MLP, 0.2 ExtraTrees | `app/ps1/models.py` | Implemented & Verified | Weights saved and loaded |
| CNN, mixed in at 30% by rank | `app/ps1/models.py`, `forecast.py` | Implemented & Verified | `weights/cnn.pt` |
| Isotonic calibration | `app/ps1/train.py`, `forecast.py` | Implemented & Verified | New-fire outputs only. Calibrating burning and affected was tested and left out (section 5) |
| Version check when weights load | `app/ps1/train.py`, `weights/MANIFEST.json` | Partially Implemented | `train.load` warns on a mismatch; replay does not copy the warning into `run_info.json` |
| Physical limits on probabilities | `app/ps1/forecast.py` | Implemented & Verified | Tests check the orderings |
| Physics fallback with visible label | `app/ps1/replay.py` | Implemented & Verified | `model` column and `run_info.json` name it |
| M3 ASUFM, M4 U-Net | none | Pending (Planned, Not Started) | No usable weights; no code in `app/ps1` |
| M7 ResNet18-style U-Net (#25) | `app/ps1/neural_spread/` | Isolated experiment | [Three synthetic runs](docs/ps1_blackout/neural_spread/RESULTS.md) with 30 test fires, paired intervals, size control, validation calibration and packet damage, plus bounded follow-ups (best OneCycleLR + EMA 0.114469 / 0.207577 spread PR-AUC, still below the +0.020 gate). Registry status is `skip`. Replay excludes M7. |
| Wildfire-FM | `app/ps1/mm/wfm_adapter.py` | Implemented & Verified, left out | Path now comes from `FIRELINE_SOTA_WEIGHTS`. Every mixing weight lowered new-fire scores |
| FirePFN | none | Not used | Registered as `skip`: fixed 16 channels and 12-hour steps. Never scored |

### Risk ranking, simulation and crews

| Component | File | Status | Evidence |
|---|---|---|---|
| Current state, 3-step and 6-step forecast per cell | `app/ps1/forecast.py` | Implemented & Verified | 61,440 rows, no empty values |
| Ranked list of highest-risk cells | `app/ps1/replay.py`, `top_risk.csv`, `app/api/main.py`, `app/ui/build_map.py` | Implemented & Verified | 20 cells per checkpoint, sorted by 60-minute new-fire probability; shown in the API and map; implemented in `b2b91ea` |
| Crew plan with travel, capacity, cooldown, carried position | `app/ps1/tactical.py` | Implemented & Verified | Greedy per checkpoint; replans at each one |
| Crew policy comparison | `app/ps1/tactical.py` | Implemented & Verified | Tests pass. Also scored on held-out synthetic fires |
| Effect of crew work on fire spread | none | Missing (Needed but not in the doc) | Counts cells reached in time; the fire does not react |
| Synthetic fire simulator | `app/ps1/synthetic.py` | Implemented & Verified | Used by held-out scoring |

### Evaluation

| Component | File | Status | Evidence |
|---|---|---|---|
| Leave-one-checkpoint-out check | `app/ps1/train.py --check` | Implemented & Verified | Section 5 |
| Held-out synthetic fires | `app/ps1/forecast_eval.py` | Implemented & Verified | 879 s run; synthetic only |
| Damaged-sensor tests | `docs/ps1_blackout/score_damaged_sensors.py` | Implemented & Verified | Trained pipeline and physics side by side; CAL01 only, one damage seed (section 5) |
| Official scoring metric | none | Missing (Needed but not in the doc) | Not stated by the organizers: `TODO: confirm` |

### Interface, API and delivery

| Component | File | Status | Evidence |
|---|---|---|---|
| Offline map page | `app/ui/build_map.py`, `app/ui/map.html` | Implemented & Verified | One self-contained HTML file with a top-risk panel and, in served mode, an upload/run panel; no external assets |
| Result API and bounded upload/run | `app/api/main.py`, `app/api/runs.py` | Implemented & Verified | Read-only result endpoints plus `POST /v1/runs`, `GET /v1/runs/{run_id}`, `/results`, `/map`; `GET /` serves the offline upload page; no dispatch endpoint |
| Interactive interface with upload and run | `app/api/runs.py`, `app/ui/map.html`, `app/api/main.py` | Implemented & Verified | Bounded upload (type/size/name/concurrency checks), background replay, status/progress/warnings, results and map; implemented in `ac0a593` |
| Region trust report | `app/risk/trust.py` | Needs Wiring | Mission 01 code; the API reports `trust` unavailable and does not serve it |
| One launch command | `run_demo.py` | Implemented & Verified | `python run_demo.py --data data/ps1` runs replay, map and API; earlier-map fallback is labelled; `--require-trained` and `--no-api` supported |
| Automated checks on push | `.github/workflows/tests.yml` | Implemented & Verified | Pinned-requirements pytest workflow; optional container not built |
| Container or locked environment | `requirements.txt`, `.venv` | Partial | Pinned requirements and local `.venv`; no Docker image |

## 3. Pipeline, coloured by status

Green: works and is used. Yellow: code exists but is incomplete, not connected, or tested and left out. Gray: planned, not started. Red: needed, and not in the original plan.

<!-- PIPELINE:START -->
```mermaid
flowchart TD
    subgraph IN["1. Ingestion and preprocessing"]
        A["Organizer CSV tables<br/>data/ps1/*.csv"]:::done
        A2["Excel and NumPy files<br/>no reader"]:::pending
        A3["Thermal image (M5)<br/>mm/m5_image.py, fraction; not wired"]:::partial
        DET["Detector and mapper<br/>mm/detector.py"]:::partial
        GLUE1["Glue: detector output to replay tables<br/>not written"]:::missing
        AD["Aliases, units, missing files, small grids<br/>adapt.py"]:::done
        CL["Cutoff filter, clean, dedupe<br/>clean.py"]:::done
        TR["Sensor trust scores<br/>source_trust.py, tested, off"]:::partial
        WI["Local wind<br/>wind.py, tested, off"]:::partial
    end

    subgraph RT["2. Metadata routing"]
        REG["Registry<br/>mm/registry.json"]:::partial
        R1["Stage 1: data type filter<br/>mm/router.py"]:::partial
        R2["Stage 2: feature overlap<br/>not written"]:::pending
        R3["Stage 3: best on held-out cutoffs<br/>mm/router.py, fixed weights"]:::partial
        GLUE2["Glue: M2 plugin calls saved weights<br/>mm/plugins.py is a CSV lookup"]:::missing
    end

    subgraph MD["3. Models and ensemble"]
        FE["Features<br/>stages.py, prior.py, features.py"]:::done
        M2["M2 tabular blend<br/>models.py, weights/tabular.joblib"]:::done
        CNN["M2c CNN, 30 percent<br/>models.py, weights/cnn.pt"]:::done
        FB["Physics fallback, labelled<br/>replay.py"]:::done
        M1["M1 cellular automaton<br/>docs/ps1_blackout/m1_cellular_automaton"]:::partial
        WFM["Wildfire-FM<br/>mm/wfm_adapter.py, scored, rejected<br/>registry says skip"]:::partial
        MX["M3 ASUFM, M4 U-Net, FirePFN<br/>not in demo; weights unavailable or scale mismatch<br/>SKIP"]:::pending
        M7["M7 ResNet18-style U-Net<br/>3 runs + bounded follow-ups, best .1145/.2076<br/>gate not met; registry skip, outside replay"]:::partial
        VER["Version and data check when weights load<br/>train.py warns, replay does not show it"]:::partial
        FC["Mix, calibrate, apply limits<br/>forecast.py"]:::done
        CAL["Calibrate burning and affected<br/>tested, left out"]:::partial
    end

    subgraph RK["4. Risk ranking"]
        T1["State and 30/60 min risk per cell<br/>forecasts.csv"]:::done
        TOP["Ranked top-risk list<br/>top_risk.csv, 20 per checkpoint<br/>b2b91ea"]:::done
    end

    subgraph SM["5. Simulation and mitigation"]
        CR["Crew plan<br/>tactical.py"]:::done
        SY["Synthetic fires<br/>synthetic.py"]:::done
        MIT["Fire reacts to crew work<br/>not written"]:::missing
    end

    subgraph EV["6. Evaluation"]
        LOO["Leave one checkpoint out<br/>train.py --check"]:::done
        HO["Held-out synthetic fires<br/>forecast_eval.py"]:::done
        MET["Official metric<br/>TODO: confirm"]:::missing
    end

    subgraph UI["7. Interface and delivery"]
        RUN["One launch command and replay outputs<br/>run_demo.py, replay.py"]:::done
        MAP["Offline map, top-risk panel<br/>ui/build_map.py, ui/map.html"]:::done
        API["Result API and upload/run<br/>api/main.py, api/runs.py"]:::done
        GUI["Upload and run interface<br/>POST /v1/runs, offline page<br/>ac0a593"]:::done
        CI["Automated checks, one launch command<br/>.github/workflows/tests.yml, run_demo.py"]:::done
    end

    A --> AD --> CL --> FE
    A2 -.-> DET
    A3 -.-> DET
    DET -.-> GLUE1 -.-> AD
    CL -.-> TR -.-> FE
    CL -.-> WI -.-> FE

    REG -.-> R1 -.-> R2 -.-> R3 -.-> GLUE2 -.-> M2
    M1 -.-> R3
    WFM -.-> R3
    MX -.-> R3

    FE --> M2 --> FC
    FE --> CNN --> FC
    VER -.-> M2
    FE --> FB --> T1
    FC --> T1
    CAL -.-> FC

    T1 --> CR --> RUN
    T1 --> RUN
    T1 --> TOP --> GUI
    CR -.-> MIT
    SY --> HO
    M2 --> HO
    M2 --> LOO
    MET -.-> LOO

    RUN --> MAP
    RUN --> API
    API --> GUI
    CI --> RUN

    subgraph LG["Legend"]
        L1["Implemented"]:::done
        L2["Partial or needs wiring"]:::partial
        L3["Pending, planned"]:::pending
        L4["Missing, not in original plan"]:::missing
    end

    classDef done fill:#2e7d32,stroke:#1b5e20,color:#ffffff
    classDef partial fill:#f9a825,stroke:#c17900,color:#000000
    classDef pending fill:#9e9e9e,stroke:#616161,color:#000000
    classDef missing fill:#c62828,stroke:#8e0000,color:#ffffff
```
<!-- PIPELINE:END -->

Solid lines run today. Dotted lines are not connected. Paths are relative to `app/ps1/`, except `ui/` and `api/`, which are under `app/`, and paths that start with `docs/` or `data/`.

## 4. Model inventory

Test laptop: RTX 5060 Laptop GPU with 8 GB of video memory (VRAM), Python 3.12.10. Video memory use was not measured for any model. Commands run from the repository root unless stated.

<!-- MODELS:START -->
| Model | Purpose, input type and stage | Input to output | Status | Train or run command |
|---|---|---|---|---|
| Transition prior and physics fallback | Tables. Fire state and spread when no weights load | Snapshot and `historical_transitions` to four probabilities per cell | Works, no saved weights; fitted at run time | Used automatically when `app/ps1/weights` cannot be loaded. CPU |
| M1 cellular automaton | Tables. Rule-based spread | 64x64 fire state, wind, terrain to spread probability | Works, no weights file. CAL01 new-fire scores .291/.423 (3/6 steps); router weight 0 | From `app/ps1` with `PYTHONPATH=.`: `python ../../docs/ps1_blackout/m1_cellular_automaton/eval_m1.py`. Used the GPU, under 100 s |
| M2 tabular blend (LightGBM, MLP, ExtraTrees) | Tables. State and 3/6-step forecast | Cell features to four probabilities | Trained; `weights/tabular.joblib`, 38 MB | Train: `python app/ps1/train.py --data data/ps1`. Run: `python app/ps1/replay.py --data data/ps1 --out out`. LightGBM uses the CPU |
| M2c CNN | Gridded tables. Spatial forecast | Channels on 64x64 to per-cell scores | Trained; `weights/cnn.pt`, 9.9 MB | Same commands as M2. GPU optional; replay also ran with the GPU hidden |
| M3 ASUFM | TFRecord/rasters. Next-day spread | Image channels to fire mask | Skip: no usable weights; predicts one day ahead, not 30/60 minutes. Not in demo. Source: `github.com/bronteee/fire-asufm` | None |
| M4 U-Net (eitanlebras) | GeoTIFF/rasters. Next-day spread | Image channels to fire mask | Skip: weight repository not found; one-day horizon, not in demo | None |
| M5 image reader | Image (PNG, JPG, TIF) to table. Input stage | Picture to 64x64 `thermal_packets` rows (`fraction`) | Written, a rule rather than a trained model; synthetic images only; **not connected to replay/demo and no real-image score**. Its assumptions are unconfirmed (`TODO: confirm`): brighter = hotter, whole image = whole 64x64 grid, `event_step = 0` | From `app/ps1`: `python -m mm.test_mm`. CPU |
| M6 crew planner | Forecast to actions. Mitigation | Forecast, units, state to dispatches | Works; no training needed; in demo | Runs inside replay. Compare: `python app/ps1/tactical.py --data data/ps1 --out crew_policies.json`. CPU |
| M7 (#25) | CSV turned into 64x64 grids, trained from scratch without WildfireSpreadTS | 67 channels to four 64×64 probability grids | **Experimental, not in demo**: three synthetic runs on 30 held-out fires plus bounded follow-ups. Best M7 is OneCycleLR + EMA at 0.114469 / 0.207577 spread PR-AUC at 30 / 60 minutes (blend 0.104449 / 0.200047); still below the +0.020 gate. Registry status stays `skip` | [Results and limitations](docs/ps1_blackout/neural_spread/RESULTS.md) |
| Wildfire-FM | Rasters. 12-hour occupancy, 5 km cells, California | 16 channels to 64x64 occupancy | **Finished and rejected**: tested zero-shot on the older CAL01 blend; every weight lowered new3/new6 (w0 .520/.650, w.1 .444/.608, w.5 .268/.414, w1 .128/.216). Registry says `skip` | From `app/ps1`: `python ../../docs/ps1_blackout/m2_ml_blend/m2_wfm_weights.py`. Needs external weights and `FIRELINE_SOTA_WEIGHTS` |
| FirePFN | Rasters. 12-hour steps | 16 fixed channels; output not checked | Skip: weights exist but no adapter, never scored; 12-hour steps do not match 10-minute PS1 steps | None |
<!-- MODELS:END -->

### Model decisions for the submission (team status tables, reconciled with this checkout)

**Table A — unfinished models**

| Model | What's left | Do it before the 24 December deadline? |
|---|---|---|
| M5: Image reader | Fix how it reads brightness, connect it to the demo and test it | Optional. Only a limited version for thermal images is realistic, and we have no real fire images to prove it works. |
| M7: ResNet18 U-Net | Chaitanya’s three-run synthetic comparison plus bounded follow-ups (#25) | Keep disconnected. Best follow-up (OneCycleLR + EMA) reached 0.114469 / 0.207577 spread PR-AUC vs blend 0.104449 / 0.200047, still below +0.020 and not a strict majority in every run at 60 min. |
| M3: ASUFM | Get the trained files or train it ourselves, then adapt it to our data | No. It predicts one day ahead; we need 30 and 60 minutes. |
| M4: eitanlebras U-Net | Same as M3 | No, for the same reason. |
| FirePFN | We have the files, but it has never been run | No. It works in 12-hour steps; our data is every 10 minutes. |
| Satellite image model (#18) | Shown on the demo map as three saved examples, separate from the forecast. Using it in the PS1 forecast would need labelled images at our scale | No. Keep it as separate evidence. |

> "No model has to be finished before we submit. M1, M2 and M6 already run the full demo. These are the unfinished ones."
> "Wildfire-FM is finished: we tested it, it made our results worse, and we rejected it."
> "My advice: stop adding models. Use the time left for the submission documents, three clean demo runs and the backup video."

**Table B — inputs and demo membership**

| Model | File type it takes | In our demo? |
|---|---|---|
| M1: Fire spread simulation | CSV | Yes |
| M2: Main trained model | CSV | Yes |
| M3: ASUFM | TFRecord (Google's training data format) | No |
| M4: eitanlebras U-Net | GeoTIFF (satellite map images, .tif) | No |
| M5: Image reader | Image: PNG, JPG, TIF | Not connected |
| M6: Crew planner | CSV for the crew list; gets the predictions straight from M2 | Yes |
| M7: ResNet18 U-Net | CSV, which our code turns into map grids | Not connected |

**Table C — image input status**

| Input | Where it stands |
|---|---|
| Images (PNG, JPG, TIF) | Started, not finished. The basic reader (M5) exists, but it isn't connected to the demo or tested on real fire images. |
| Satellite map images (GeoTIFF) | Not read by the demo. M4 reads this format, but we never got its trained files. The #18 satellite work uses its own external files. |

> "We do already use satellite data, just as numbers. The organizers' CSV has heat readings from one satellite, and M2 uses them."
> "For the judges: 'Our system takes drone, satellite and ground sensor readings as CSV. Reading images directly is future work.'"

**Reconciliation with repository reality (do not silently change meaning):**
- **#18:** The PS1 forecast and crew plan do not use satellite images; the demo map shows three saved NDWS test tiles in a separate "Satellite evidence" section. An isolated `app/vision/` experiment evaluates external NDWS (US-only, 1 km, next-day) and MODIS (250 m, 16-day vegetation context) with 28 fixture tests. Committed external results include two 12-epoch GPU compact U-Net runs (`docs/vision/ndws_train_eval.json`, `ndws_train_eval_seed1.json`; test PR-AUC all/spread 0.3601/0.2660 and 0.3505/0.2665) and the R5 U-Net average (`docs/vision/r5_eval.json`, 0.3736/0.2834; `dc053f0`). It is **not wired into replay, API or UI** and must never be presented as PS1 or CAL01 evidence. See [`docs/COMPUTER_VISION_PLAN.md`](docs/COMPUTER_VISION_PLAN.md) and [`docs/vision/README.md`](docs/vision/README.md). PS1 integration remains future work.
- **M7:** three-run synthetic results and bounded follow-ups are in [`docs/ps1_blackout/neural_spread/RESULTS.md`](docs/ps1_blackout/neural_spread/RESULTS.md). Raw M7 lost to the refitted blend by 0.009555 / 0.021839 PR-AUC at 30 / 60 minutes (wins 12/25 and 7/25). Follow-ups also failed the gate: validation-selected checkpoints 0.112153 / 0.199201, weighted loss 0.107825 / 0.193875, full-grid 0.111399 / 0.198887, and best OneCycleLR + EMA 0.114469 / 0.207577 vs blend 0.104449 / 0.200047 (gains +0.010020 / +0.007529; wins 20/25 and 15/25). Registry status is `skip` and replay does not use M7. All scores are synthetic-only, never real-fire or CAL01 evidence.
- **M5:** writes `fraction`, so readings pass cleaning; no replay connection or real-image score. Unconfirmed assumptions: brighter = hotter, whole image = whole 64x64 grid, `event_step = 0`.
- **Wildfire-FM:** rejected with the registry numbers above (w0 .520/.650, w.1 .444/.608, w.5 .268/.414, w1 .128/.216 on the older CAL01 blend); registry status `skip`.
- **Registry `active` is not demo membership:** `app/ps1/mm/registry.json` marks M5 and M6 `active`, but `replay.py` does not import `app/ps1/mm/` at all, and `app/ps1/mm/plugins.py` implements only `m1_ca` and `m2_blend_cnn` (no M5/M6 plugin). M5 is a reader that is not called by replay; M6 runs directly through `app/ps1/tactical.py` inside replay. The demo models are M1, M2 and M6; M3, M4, M5, M7, Wildfire-FM and FirePFN are not in the demo.

## 5. Measured results

CAL01 is one organizer fire. **It was also used for tuning, so these are not independent test scores.** The score is PR-AUC (area under the precision-recall curve): 1.0 is perfect, and random guessing scores the share of positive cells.

| Method on CAL01 | Burning | Affected | New in 3 steps | New in 6 steps |
|---|---|---|---|---|
| Naive baseline | .177 | .713 | .166 | .259 |
| Saved model, checkpoint left out | .454 | .957 | .365 | .521 |
| Same, but new fire is not multiplied by "not affected yet" | n/a | n/a | .525 | .665 |

All new-fire scores count only cells that are truly not affected yet. That uses the true fire state to choose the cells, so it is the easier test. The last row also drops a factor the shipped output applies, so it is not the score of the shipped output.

| Method on held-out synthetic fires | Burning | Affected | New in 3 steps | New in 6 steps |
|---|---|---|---|---|
| Random guessing level | .028 | .069 | .010 | .022 |
| Physics fallback | .068 | .641 | .018 | .036 |
| Trained blend | .339 | .695 | .093 | .189 |

These fires come from our own simulator. They do not show how the model does on real fires.

**Damaged sensors and tested additions (#14, 23 December).** All burnable cells are counted here, so new-fire scores are lower than in the first table. One fire, also used for tuning; one damage seed.

| CAL01, checkpoint left out | Burning | Affected | New in 3 steps | New in 6 steps |
|---|---|---|---|---|
| No damage, trained | .454 | .957 | .257 | .411 |
| No damage, physics | .383 | .936 | .279 | .417 |
| Light damage, trained | .435 | .953 | .267 | .425 |
| Light damage, physics | .373 | .936 | .270 | .409 |
| Heavy damage, trained | .402 | .944 | .233 | .409 |
| Heavy damage, physics | .343 | .937 | .239 | .391 |

The trained model is better at the current state. On new fires it is behind physics at 3 steps and mixed at 6.

| Mean PR-AUC of the four outputs | CAL01 | Synthetic fires | Decision |
|---|---|---|---|
| Shipped model recipe | .5195 | .3291 | |
| With source trust | .5215 | .3344 | Left out: gain below +.02 |
| With local wind | .5285 | .3183 | Left out: gain below +.02, lower on synthetic fires |

Calibrating burning and affected was left out: the affected Brier error rose on synthetic fires (.02015 to .02018), and all changes were tiny. The shipped model did not change. Full tables and commands: [`docs/ps1_blackout/README.md`](docs/ps1_blackout/README.md#damaged-sensors-and-tested-additions-23-dec-2026).

| Crew policy, of 1,693 newly affected cells | Cells reached in time |
|---|---|
| Adaptive, physics forecast | 125 (about 7%) |
| Random, physics forecast, mean | 44.4 |
| Nearest | 27 |
| Greedy on the first forecast only | 21 |
| Adaptive, saved model (trained on this same fire) | 219 (about 13%) |
| Random, same setting | 34.7 |

Niranjan's test on held-out synthetic fires, from `docs/ps1_blackout/outputs/crew_policies_synthetic.json` (1,273 newly affected cells; four fires, one of which has none):

| Crew policy | Physics forecast | Saved model |
|---|---|---|
| Greedy | 52 | 56 |
| Nearest | 40 | 32 |
| Random, mean | 22.6 | 34.3 |
| Adaptive | 30 | 16 |
| CVaR (plans for the worst cases) | 27.9 | 16.1 |
| No Action | 0 | 0 |

Adaptive is best on CAL01 but not here. With the saved model it is worse than Random.

## 6. Gap analysis

| # | Gap | Effect | In the plan? | Fix |
|---|---|---|---|---|
| G1 | **Closed (#15).** Collection is fixed by `pytest.ini`. `test_cpu_training_repeats_with_seed` hung on Windows in CPU training with the `channels_last` memory layout; `app/ps1/neural_spread/fit.py` now uses the default layout. Before the fix: plain `python -m pytest` failed on an archived `mm/test_mm.py`: `ImportError: attempted relative import with no known parent package` | A judge's first test command fails | No | Step 1.1 |
| G2 | **Closed (#15).** Pins now match the weights. Before the fix: weights were saved with scikit-learn 1.9.1, numpy 2.5.3 and pandas 3.0.6. `requirements.txt` pinned 1.10.0, 2.5.5 and 3.1.2 | Every checkpoint fell back to physics after a clean install | No | Step 1.2 |
| G3 | **Closed (#14, #15).** `train.load` warns on a version mismatch, and `MANIFEST.json` holds data hashes. `replay.py` prints the warning and copies it into `run_info.json` | None | No | Step 1.3, done |
| G4 | `mm/plugins.py` M2 entry is a CSV lookup | Router cannot forecast a new fire | No | Step 3.1 |
| G5 | Replay does not call the detector, registry, router or contract | The plan's routing claim is not true of the running system | Partly | Steps 3.1 to 3.3 |
| G6 | **Closed (#15).** `predict.py` needs an explicit `--mode`, and `cached` prints "stored predictions, not a model run" | None | No | Step 1.4 |
| G7 | M5 rows have step 0 and no `scenario_id` | Image input cannot enter a scenario | No | Step 3.4 |
| G8 | **Tested, left out (#14).** Burning and affected outputs are not calibrated; calibration did not pass the rule. Blind totals of the older stored predictions ran 5 to 35% above CAL01 | Probabilities may mislead crews | Partly | Step 2.3 |
| G9 | **Closed (#14).** Sensor trust and local wind were measured; neither passed the bar | Both stay off | Partly | Step 2.2, done |
| G10 | **Closed (#14).** The trained pipeline is scored under light and heavy damage | One fire and one damage seed only | No | Step 2.1, done |
| G11 | Fire does not react to crew work | "Mitigation" is a count of cells reached | No | Step 3.6 |
| G12 | **Closed (#15, `ac0a593`).** `run_demo.py` is the single launch command and `POST /v1/runs` + the offline page provide bounded upload-and-run with status/results/map | None for the core demo | Partly | Steps 4.1, 4.2, done |
| G13 | **Closed (#15).** `.github/workflows/tests.yml` runs pinned pytest on every push (232 tests pass in `.venv`); Docker container was optional and not built | No CI gap; no container | No | Step 4.3, done |
| G14 | **Closed (#14).** `wfm_adapter.py` reads its folder from `FIRELINE_SOTA_WEIGHTS`; Wildfire-FM was scored and rejected | None | No | Step 2.4, done |
| G15 | Scoring metric, cell mask and use of the known ignition cell are unconfirmed | We may be tuning the wrong number | Partly | Step 1.6 |
| G16 | Grids above 64x64 are rejected | Fails on a larger area | No | Step 3.5 |
| G17 | Several older documents and the team workbook still contain historical wording; canonical docs reconciled on 23 Dec | Contradictions a judge can find | No | Step 1.5, partly done |
| G18 | **Closed (`b2b91ea`, `ac0a593`).** `top_risk.csv` lists 20 cells per checkpoint; `/v1/top-risk/...` and the map top-risk panel show the same rows | None | No | Step 3.7, done |

**Statements in the original plan document that are out of date**

- Crew result "53% vs 14%". Current measured figures are in section 5.
- Registry, adapter, detector and M5 listed as not built. They exist, unconnected.
- M4 weights called "public". The repository was not found.
- Deadline doubt between 22 and 24 December. The organizers confirmed 24.
- Folders `m1\` and `m2\`. They are now `docs/ps1_blackout/m1_cellular_automaton` and `docs/ps1_blackout/m2_ml_blend`.

## 7. Claims to avoid

- "Our router picks the best of nine models." It does not run in the main path.
- "We use foundation models." Wildfire-FM was scored and left out; FirePFN was never scored.
- "The trained model beats physics on new fires" on CAL01, all burnable cells. It does not at 3 steps, and is mixed at 6.
- "We beat published models." No like-for-like comparison exists.
- Any CAL01 score without saying it is one fire that was also used for tuning.
- Any synthetic score without the word "synthetic".
- "M7 is in the demo", "M7 beats M2 on every target", or any claim that the synthetic comparison establishes real-fire accuracy. It is experimental, `skip`, and synthetic-only; even the best follow-up (0.114469 / 0.207577) missed the +0.020 gate, and the blend ranked active burning better.
- "We fuse satellite images in PS1." `app/vision/` is isolated external evidence; PS1 uses numeric satellite heat readings in CSV, not images.
- "Adaptive is the best crew policy." It wins on CAL01 only.
