# Fireline PS1 "The Blackout": Multi-Model Pipeline (team decision)

Supersedes nothing. Does not overwrite `wildfire_pipeline.md` (single-model version) or the router draft in `zapfast\...\3EB0D9FC5247204E134BB2-wildfire_pipeline.md`. Linked from nowhere yet.
Basis: organizer rules (handle all data, no specific format, adaptable prototype, own operational logic, core simulation offline, deadline 24 Dec). Model details: `Wildfire_Model_Choices_v3.xlsx`.

**Status on 22 December 2026, repository commit `24c41a2`.** Green: works and is used. Yellow: code exists but is incomplete or not connected. Gray: planned, not started. Red: needed, and not in the original plan. Solid lines run today; dotted lines are not connected. File paths are relative to `app/ps1/`, except `ui/` and `api/`, which are under `app/`, and paths that start with `docs/` or `data/`.

```mermaid
flowchart TD
    subgraph IN["1. Ingestion and preprocessing"]
        A["Organizer CSV tables<br/>data/ps1/*.csv"]:::done
        A2["Excel and NumPy files<br/>no reader"]:::pending
        A3["Thermal image<br/>mm/m5_image.py"]:::partial
        DET["Detector and mapper<br/>mm/detector.py"]:::partial
        GLUE1["Glue: detector output to replay tables<br/>not written"]:::missing
        AD["Aliases, units, missing files, small grids<br/>adapt.py"]:::done
        CL["Cutoff filter, clean, dedupe<br/>clean.py"]:::done
        TR["Sensor trust scores<br/>source_trust.py"]:::partial
        WI["Local wind<br/>wind.py"]:::partial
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
        WFM["Wildfire-FM<br/>mm/wfm_adapter.py, unscored"]:::partial
        MX["M3 ASUFM, M4 U-Net, M7 ResNet18-UNet, FirePFN<br/>no working code"]:::pending
        VER["Version and data check when weights load<br/>train.py does not compare"]:::missing
        FC["Mix, calibrate, apply limits<br/>forecast.py"]:::done
        CAL["Calibrate burning and affected<br/>not written"]:::pending
    end

    subgraph RK["4. Risk ranking"]
        T1["State and 30/60 min risk per cell<br/>forecasts.csv"]:::done
        TOP["Ranked top-risk list<br/>not written"]:::missing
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
        RUN["Replay command and run_info.json<br/>replay.py"]:::done
        MAP["Offline map<br/>ui/build_map.py"]:::done
        API["Read-only API<br/>api/main.py"]:::done
        GUI["Upload and run interface<br/>not written"]:::pending
        CI["Automated checks, one launch command<br/>not written"]:::missing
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
    T1 -.-> TOP -.-> GUI
    CR -.-> MIT
    SY --> HO
    M2 --> HO
    M2 --> LOO
    MET -.-> LOO

    RUN --> MAP
    RUN --> API
    API -.-> GUI
    CI -.-> RUN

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

## PS1 hackathon input (what we actually ran on)

Files in `ooty_hacks/data/ps1/`: `thermal_packets.csv` (60,533 rows, ~5,012 invalid, duplicates), `weather_packets.csv` (invalid directions and speeds), `sensor_sources.csv` (reliability drifts between checkpoints), `checkpoints.csv` (cutoffs 18, 30, 42, 54, 66; horizons 3 and 6), `scenario_catalog.csv` (CAL01 calibration, BLIND01 and BLIND02 blind, ignition C2015), `calibration_truth.csv`, `core_reference/` (`terrain.csv` with duplicates, feet and -999, `weather.csv`, `resources.csv` U1-U6, `historical_transitions.csv` 12,120 rows). Grid 64x64, 100 m, 10-minute steps. Only `available_step <= cutoff` may be used.

## How the working path is built (`app/ps1/`)

Command: `python app/ps1/replay.py --data data/ps1 --out out`

1. `adapt.py`: column aliases, units, missing tables, small grids.
2. `clean.py`: cutoff filter, invalid rows, duplicates, one snapshot per checkpoint.
3. `stages.py`, `prior.py`, `features.py`: wind, fire state and transition features.
4. `models.py`, `train.py`: 0.5 LightGBM + 0.3 MLP + 0.2 ExtraTrees, then a CNN at 30%. Weights are in `weights/`.
5. `forecast.py`: mixing, calibration of new-fire outputs, physical limits.
6. `tactical.py`: greedy crew plan with travel, capacity, cooldown and carried position.
7. `replay.py`: forecasts, dispatches and `run_info.json`. It uses a labelled physics fallback if the weights do not load.

The detector, registry, router and image reader in `mm/` are not called by this command.

## Component audit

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
| Sensor trust weights | `app/ps1/source_trust.py` | Needs Wiring | Measures agreement, not accuracy. Not used by the model |
| Local wind per cell | `app/ps1/wind.py` | Needs Wiring | Tested, but its effect on scores was never measured |

### Metadata and routing

| Component | File | Status | Evidence |
|---|---|---|---|
| Model registry | `app/ps1/mm/registry.json` | Needs Wiring | No entries for Wildfire-FM, FirePFN or M7 |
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
| Isotonic calibration | `app/ps1/train.py`, `forecast.py` | Partially Implemented | New-fire outputs only, not burning or affected |
| Physical limits on probabilities | `app/ps1/forecast.py` | Implemented & Verified | Tests check the orderings |
| Physics fallback with visible label | `app/ps1/replay.py` | Implemented & Verified | `model` column and `run_info.json` name it |
| M3 ASUFM, M4 U-Net, M7 ResNet18-UNet | none | Pending (Planned, Not Started) | No usable weights; no code in `app/ps1` |
| Wildfire-FM | `app/ps1/mm/wfm_adapter.py` | Partially Implemented | Hardcoded path, no scored result |
| FirePFN | none | Pending (Planned, Not Started) | Weights only |

### Risk ranking, simulation and crews

| Component | File | Status | Evidence |
|---|---|---|---|
| Current state, 3-step and 6-step forecast per cell | `app/ps1/forecast.py` | Implemented & Verified | 61,440 rows, no empty values |
| Ranked list of highest-risk cells | none | Missing (Needed but not in the doc) | Output is a full table; the reader must sort it |
| Crew plan with travel, capacity, cooldown, carried position | `app/ps1/tactical.py` | Implemented & Verified | Greedy per checkpoint; replans at each one |
| Crew policy comparison | `app/ps1/tactical.py` | Implemented & Verified | Tests pass |
| Effect of crew work on fire spread | none | Missing (Needed but not in the doc) | Counts cells reached in time; the fire does not react |
| Synthetic fire simulator | `app/ps1/synthetic.py` | Implemented & Verified | Used by held-out scoring |

### Evaluation

| Component | File | Status | Evidence |
|---|---|---|---|
| Leave-one-checkpoint-out check | `app/ps1/train.py --check` | Implemented & Verified | Section 5 |
| Held-out synthetic fires | `app/ps1/forecast_eval.py` | Implemented & Verified | 879 s run; synthetic only |
| Damaged-sensor tests | `app/ps1/robust.py`, `docs/ps1_blackout/m2_ml_blend/m2_robust_final.py` | Partially Implemented | Covers the experiment, not the saved weights |
| Official scoring metric | none | Missing (Needed but not in the doc) | Not stated by the organizers: `TODO: confirm` |

### Interface, API and delivery

| Component | File | Status | Evidence |
|---|---|---|---|
| Offline map page | `app/ui/build_map.py`, `app/ui/map.html` | Implemented & Verified | One prebuilt HTML file |
| Read-only API | `app/api/main.py` | Implemented & Verified | Serves a finished replay folder; no upload |
| Interactive interface with upload and run | none | Pending (Planned, Not Started) | "GUI later" in the plan |
| Region trust report | `app/risk/trust.py` | Needs Wiring | Mission 01 code; the API does not serve it |
| One launch command | none | Missing (Needed but not in the doc) | Replay, map and API are separate commands |
| Automated checks on push | none | Missing (Needed but not in the doc) | No continuous integration set up |
| Container or locked environment | none | Missing (Needed but not in the doc) | Only `requirements.txt` |

## Model pool

Video memory use was not measured for any model. Commands run from the repository root unless stated.

| Model | Purpose, input type and stage | Input to output | Status | Train or run command |
|---|---|---|---|---|
| Transition prior and physics fallback | Tables. Fire state and spread when no weights load | Snapshot and `historical_transitions` to four probabilities per cell | Works, no saved weights; fitted at run time | Used automatically when `app/ps1/weights` cannot be loaded. CPU |
| M1 cellular automaton | Tables. Rule-based spread | 64x64 fire state, wind, terrain to spread probability | Works, no weights file. CAL01 new-fire scores .291/.423 (3/6 steps); router weight 0 | From `app/ps1` with `PYTHONPATH=.`: `python ../../docs/ps1_blackout/m1_cellular_automaton/eval_m1.py`. Used the GPU, under 100 s |
| M2 tabular blend (LightGBM, MLP, ExtraTrees) | Tables. State and 3/6-step forecast | Cell features to four probabilities | Trained; `weights/tabular.joblib`, 38 MB | Train: `python app/ps1/train.py --data data/ps1`. Run: `python app/ps1/replay.py --data data/ps1 --out out`. LightGBM uses the CPU |
| M2c CNN | Gridded tables. Spatial forecast | Channels on 64x64 to per-cell scores | Trained; `weights/cnn.pt`, 9.9 MB | Same commands as M2. GPU optional; replay also ran with the GPU hidden |
| M3 ASUFM | Satellite rasters. Next-day spread | Image channels to fire mask | Not written here; weights unavailable, folder empty | None. Source: `github.com/bronteee/fire-asufm` |
| M4 U-Net (eitanlebras) | Rasters. Next-day spread | Image channels to fire mask | Not written here; weight repository not found | None |
| M5 image reader | Thermal picture to table. Input stage | PNG or TIFF to `thermal_packets` rows | Written, a rule rather than a trained model; synthetic images only | From `app/ps1`: `python -m mm.test_mm`. CPU |
| M6 crew planner | Forecast to actions. Mitigation | Forecast, units, state to dispatches | Works; no training needed | Runs inside replay. Compare: `python app/ps1/tactical.py --data data/ps1 --out crew_policies.json`. CPU |
| M7 ResNet18-UNet (WildfireSpreadTS) | Rasters. Pretrain, then tune | Image channels to fire mask | Not written here; about 25 GB of data not downloaded | None |
| Wildfire-FM | Rasters. 12-hour occupancy, 5 km cells, California | 16 channels to 64x64 occupancy | Weights on disk (168 MB, 5 seeds); adapter written, no score recorded | From `app/ps1`: `python ../../docs/ps1_blackout/m2_ml_blend/m2_wfm_weights.py`. Needs the external weights; not re-run in this audit |
| FirePFN | Fire model; input format not checked | Not checked | Weights on disk (442 MB); no adapter | None |

## Measured results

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

| Crew policy, of 1,693 newly affected cells | Cells reached in time |
|---|---|
| Adaptive, physics forecast | 125 (about 7%) |
| Random, physics forecast, mean | 44.4 |
| Nearest | 27 |
| Greedy on the first forecast only | 21 |
| Adaptive, saved model (trained on this same fire) | 219 (about 13%) |
| Random, same setting | 34.7 |

## Gap analysis

Step numbers refer to `TODO.md` in the repository root.

| # | Gap | Effect | In the plan? | Fix |
|---|---|---|---|---|
| G1 | Plain `python -m pytest` fails on an archived `mm/test_mm.py`: `ImportError: attempted relative import with no known parent package` | A judge's first test command fails | No | Step 1.1 |
| G2 | Weights were saved with scikit-learn 1.9.1, numpy 2.5.3 and pandas 3.0.6. `requirements.txt` pins 1.10.0, 2.5.5 and 3.1.2 | Weights may fail or behave differently after a clean install. Untested | No | Step 1.2 |
| G3 | `train.py` stores versions, but loading never compares them. No data hash or commit is stored | A mismatch is silent | No | Step 1.3 |
| G4 | `mm/plugins.py` M2 entry is a CSV lookup | Router cannot forecast a new fire | No | Step 3.1 |
| G5 | Replay does not call the detector, registry, router or contract | The plan's routing claim is not true of the running system | Partly | Steps 3.1 to 3.3 |
| G6 | `predict.py` can return stored rows in `cached` mode, its default | Can be mistaken for a live run | No | Step 1.4 |
| G7 | M5 rows have step 0 and no `scenario_id` | Image input cannot enter a scenario | No | Step 3.4 |
| G8 | Burning and affected outputs are not calibrated. Blind totals of the older stored predictions ran 5 to 35% above CAL01 | Probabilities may mislead crews | Partly | Step 2.3 |
| G9 | Sensor trust and local wind were never measured | Unproven features | Partly | Step 2.2 |
| G10 | Damaged-sensor scores cover the experiment, not the saved model | Weak evidence for the robustness criterion | No | Step 2.1 |
| G11 | Fire does not react to crew work | "Mitigation" is a count of cells reached | No | Step 3.6 |
| G12 | No interactive interface or single launch command | Slower, riskier demo | Partly | Steps 4.1, 4.2 |
| G13 | No automated checks or container | Breakage can go unnoticed | No | Step 4.3 |
| G14 | `wfm_adapter.py` has a hardcoded path | Runs on one laptop only | No | Step 2.4 |
| G15 | Scoring metric, cell mask and use of the known ignition cell are unconfirmed | We may be tuning the wrong number | Partly | Step 1.6 |
| G16 | Grids above 64x64 are rejected | Fails on a larger area | No | Step 3.5 |
| G17 | Several documents and the workbook are out of date | Contradictions a judge can find | No | Step 1.5 |
| G18 | No ranked list of highest-risk cells | The main answer is buried in 61,440 rows | No | Step 3.7 |

## Open items

- `TODO: confirm`: scoring metric, which cells count, use of the known ignition cell on blind scenarios, and the exact submission hour.
- Settled by the organizers: deadline 24 December, any input or output format, own crew logic allowed, core simulation offline.
- Every open task, with options and done criteria, is in `TODO.md`.

---

# PROGRESS LOG (append-only; newest at bottom). Plan details: `FINAL_WORKFLOW_PLAN.md`

## 2026-12-22 04:55 - Current work arranged under this doc's boxes

Rule for integration: every model in the pool must output the same 4 per-cell probabilities (burning_now, affected_now, new_affected_3, new_affected_6) for a given scenario + cutoff, so the Ensemble box can combine any subset. Models plug in through the adapter (box B) and are listed in the registry JSON (box G). The shared contract is PROPOSED, not yet built.

| Doc box | Our file(s) (all under ``) | Status | CAL01 LOCO PR new3 / new6 |
|---|---|---|---|
| B Detector + mapper | none | NOT BUILT | - |
| C visible() | `app\ps1\clean.py` | DONE | - |
| D Clean | `app\ps1\clean.py`, `app\ps1\robust.py` | DONE (rerun on final blend pending) | heavy corruption blend v2 .384 / .585 |
| G Registry JSON | none | NOT BUILT | - |
| H-K Router | none | NOT BUILT | - |
| M1 CA simulator | `m1\`, `app\ps1\stages.py`, `app\ps1\prior.py` | DONE, frozen | .29 / .42 |
| M2 LightGBM + isotonic (+ boost, MLP, ExtraTrees blend v2) | `app\ps1\pipeline.py`, `m2\m2_boost.py`, `m2\m2_blend.py` | DONE | .522 / .666 |
| M2c U-Net CNN (our own, not in original doc) | `m2\m2_cnn.py`, `m2\m2_cnn_aug.py` | DONE, joins at 30% | .468 / .668 alone |
| M3 ASUFM | `sota_models\fire-asufm` | weights dead; rebuild at our scale, not started | - |
| M4 eitanlebras U-Net | `sota_models\fire-spread-forecast` | weights dead (HF repo not found); rebuild, not started | - |
| M5 Image-to-grid reader | none | NOT BUILT | - |
| M6 Greedy crew | `app\ps1\crew.py` | DONE (semantics TODO confirm) | 157/1693 true new-burning treated vs 42 random |
| Extra weights on disk (Wildfire-FM, FirePFN) | `sota_models\weights\` | downloaded, need adapter (fixed 16 ch, 12 h) | - |
| E Ensemble | `m2\m2_blend.py`, `m2\m2_cnn_blend.py` | DONE: blend 70% + CNN 30% | .547 / .698 |
| F Isotonic calibration | in `app\ps1\pipeline.py` | DONE | - |
| Outputs | `app\ps1\blind_predictions_v3.csv` (40,960 rows, 0 NaN), made by `app\ps1\predict_blind3.py` | DONE; blind truth unknown, totals 5-35% above CAL01 | - |
| Fallback M1 alone + banner | none | NOT BUILT | - |

Naive baseline: new3 .166, new6 .259.

Next step in order (starts only on user "go"): adapter + detector + registry JSON, so M3/M4/M7 and Wildfire-FM/FirePFN can be added as plug-ins without touching the ensemble. Then DEM/WorldCover/OSM, ERA5, rebuilds, rescale of blind totals, robustness rerun, docs, one push to TeamAtharva.

Every later step appends a dated entry below this line: what ran, file, number, bar passed or failed.

## 2026-12-22 04:58 - Run 2 DONE: detector + mapper, contract, registry, router, fallback (box B, G, H-K, fallback)
Files (all under `app\ps1\mm\`): `detector.py` (sniffs csv/json/jsonl/parquet by column signature, maps synonyms, reports images as unsupported), `contract.py` (validate: 4096 unique cells, 4 probs in [0,1], no NaN), `registry.json` (M1 active+fallback, M2 active, M3/M4 skip, M5 pending, M6 downstream), `plugins.py` (M1 physics live; M2 reads precomputed `blind_predictions_v3.csv`, NOT retrained here), `router.py` (runs active models, validates, averages survivors, banner "full pool" / "FALLBACK: physics model only"), `test_mm.py`.
Test `cd app/ps1 && python -m mm.test_mm`: ALL OK. Real thermal/weather/terrain detected; renamed-column JSON detected as thermal; PNG flagged image; router used M1+M2 (full pool); with M2 disabled it fell back to M1 with banner; contract rejected prob 2.0.
Limits: equal-weight average of M1 and M2 is UNSCORED (M1 .29/.42 is far weaker than M2 .547/.698, so average likely hurts; next: score on CAL01 and set weights or let M2 dominate). Detector only tested on our own files plus one synthetic rename. M5 image reader, Wildfire-FM/FirePFN plugins, M3/M4/M7 rebuilds not built. Not pushed.

### Run 3 DONE (2026-12-22 05:18) - M5 image-to-grid reader
- `app/ps1/mm/m5_image.py`: image -> grayscale 64x64 min-max grid -> thermal packets (PS1 schema, unit "norm"). Wired into `detector.detect`; corrupt image reports kind=unknown, no crash. Registry M5 now active.
- `python -m mm.test_mm` ALL OK (real PNG, corrupt PNG, fallback, contract).
- Limits: brighter=hotter, whole image = whole grid, step=0 are ASSUMPTIONS (TODO confirm). Not scored on CAL01 (no image data exists in PS1); it only proves the "any format" input path.

### Run 4 DONE (2026-12-22 05:32) - router weights scored on CAL01 (m2/m2_router_weights.py, log m2/router_weights.log)
- M1 rank-mixed into M2 blend, LOCO PR new3/new6: w0 .522/.666; w.1 .535/.680; w.2 .528/.674; w.3 .516/.665; w.5 .490/.640.
- Best gain +.013/+.014 < +.02 bar (and one fire) -> M1 weight 0, fallback only. Equal-weight average would have HURT. registry.json now has per-model `weight`; router uses weighted mean, zero-weight models only if all weighted ones fail. test_mm ALL OK.

### Run 5 DONE (2026-12-22 07:10) - robustness of FINAL blend (m2/m2_robust_final.py, logs m2/robust_final_l1.log, l2.log)
CAL01 LOCO mean PR, burning / new3 / new6. Corruption verified to reach CNN (numbers change vs clean).
- clean:   blend v2 .450/.522/.666; +30% aug CNN .448/.554/.696
- level 1 (30% lost, 15% dup, 10% garbage): blend v2 only .393/.464/.632; +30% CNN .382/.474/.656
- level 2 (50/30/25): blend v2 only .331/.384/.585; +30% CNN .324/.394/.591
- Reading: final model keeps new3/new6 above naive (.166/.259) under heavy corruption; CNN adds +.01/+.02 on new3/new6 but costs ~.01 on burning_now. New-burn drop clean->heavy: .554->.394 (-29%). Burning_now drops .448->.324.
- Limit: one fire, corruption is synthetic, same seed 0.

### Run 6 DONE (2026-12-22 08:48) - seed spread, final model (m2/m2_seed_spread.py, logs m2/seed_spread_1.log, _2.log)
CAL01 LOCO mean PR burning/new3/new6, LightGBM bag + CNN torch seeds shifted (ExtraTrees seed fixed at 0):
- seed set 0 (shipped): blend v2 .450/.522/.666; +30% CNN .448/.554/.696
- seed set 1: blend v2 .448/.525/.665; +30% CNN .458/.542/.688
- seed set 2: blend v2 .447/.523/.665; +30% CNN .451/.541/.689
- Reading: seed noise is about +-.01. CNN gain over blend v2 on new3/new6 holds in all 3 sets (+.016..+.032 new3, +.023..+.031 new6) but is smaller than the shipped seed suggested: expect ~+.02/+.025, not +.032/+.030. Quote the 3-seed mean (new3 ~.546, new6 ~.691).
- Limit: spread is over seeds only, not over fires. One fire remains the biggest weakness.

### Docs refresh DONE (2026-12-22 08:50)
app/ps1/results.md, m2/RESULTS.md: final-model section added (clean x3 seeds, corruption L1/L2, router, M5, caveats). app/ps1/results_explanation.md: "What to do next" updated. Still open: Excel refresh (mark M3 SKIP), FINAL_WORKFLOW_PLAN.md status, ONE final push (TeamAtharva only) after deadline confirmation (22 vs 24 Dec).

## 2026-12-22 23:10 - Audit against the repository (commit 24c41a2)
- Written: `AUDIT.md` and `TODO.md` in the repository root. This document's diagram, model pool, results and gap sections were replaced from `AUDIT.md`. No source code changed.
- Checks: `python -m pytest tests -q --ignore=tests/test_crew.py` 95 passed; `replay.py` finished 15 checkpoints as `trained_blend` in 80 s; plain `python -m pytest` fails while collecting an archived test.
- Main findings: the router is not used by the replay command; its M2 entry is a CSV lookup; library pins differ from the versions that saved the weights.
- Older log entries above are history. Their scores count cells in an easier way than the current "Measured results" section.
