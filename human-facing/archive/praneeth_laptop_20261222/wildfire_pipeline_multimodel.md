# Fireline PS1 "The Blackout": Multi-Model Pipeline (team decision)

Supersedes nothing. Does not overwrite `wildfire_pipeline.md` (single-model version) or the router draft in `zapfast\...\3EB0D9FC5247204E134BB2-wildfire_pipeline.md`. Linked from nowhere yet.
Basis: organizer rules (handle all data, no specific format, adaptable prototype, own operational logic, core simulation offline, deadline 24 Dec). Model details: `Wildfire_Model_Choices_v3.xlsx`.

```mermaid
flowchart TD
    A["Unknown test input<br/>CSV / JSON / Excel / GeoTIFF / npy / image"] --> B["Data-type detector<br/>+ column and unit mapper (fuzzy rename, -999, wind from/toward)"]
    B --> C["visible(packets, cutoff)<br/>keep only available_step <= cutoff"]
    C --> D["Clean: drop invalid rows, dedupe, sensor trust weights"]
    D --> R

    subgraph R["ROUTING LAYER"]
        G["Model registry (JSON)<br/>per model: data type, input features, scale, task, reported score"]
        G --> H["Stage 1: filter by data type"]
        H --> I["Stage 2: feature overlap with input"]
        I --> J["Candidate models"]
        J --> K["Stage 3: run all candidates, keep the best on the held-out cutoffs"]
    end

    subgraph P["MODEL POOL"]
        M1["M1 Stochastic cellular-automata simulator<br/>(Ghosh 2403.08817, PROPAGATOR) + thermal assimilation<br/>tabular / grid, ours, offline"]
        M2["M2 LightGBM + isotonic calibration<br/>(Ke et al., NeurIPS 2017)<br/>tabular features, ours"]
        M3["M3 ASUFM, Swin U-net + attention + focal modulation<br/>(IEEE CAI 2024, bronteee/fire-asufm)<br/>raster stack, needs Kaggle weights"]
        M4["M4 U-Net 1.94M params, eitanlebras/fire-spread-forecast-v1-small<br/>raster stack, GFS + VIIRS channels"]
        M5["M5 Image-to-grid reader<br/>(+ optional YOLO / U-Net if images appear)"]
    end

    K --> P
    P --> E["Ensemble / pick per output<br/>burning_now, affected_now, new_affected_3, new_affected_6"]
    E --> F["Isotonic calibration, cross-fitted"]
    F --> Q["Task 1: risk and state per cell"]
    Q --> S["Task 2: spread forecast 3 and 6 steps"]
    S --> T["Task 3: crew allocation, greedy, 6 units<br/>(speed, capacity, cooldown)"]
    Q --> U["Output files<br/>(GUI later, secondary)"]
    S --> U
    T --> U
    R -. "unknown type or no candidate" .-> FB["Fallback: M1 alone + banner"]
    FB --> E
```

## PS1 hackathon input (what we actually ran on)

Files in `ooty_hacks/data/ps1/`: `thermal_packets.csv` (60,533 rows, ~5,012 invalid, duplicates), `weather_packets.csv` (invalid directions and speeds), `sensor_sources.csv` (reliability drifts between checkpoints), `checkpoints.csv` (cutoffs 18, 30, 42, 54, 66; horizons 3 and 6), `scenario_catalog.csv` (CAL01 calibration, BLIND01 and BLIND02 blind, ignition C2015), `calibration_truth.csv`, `core_reference/` (`terrain.csv` with duplicates, feet and -999, `weather.csv`, `resources.csv` U1-U6, `historical_transitions.csv` 12,120 rows). Grid 64x64, 100 m, 10-minute steps. Only `available_step <= cutoff` may be used.

## How M1 + M2 are built on PS1 (`app/ps1/`)

1. `clean.py`: fix units, drop invalid rows, dedupe, `visible()` guard.
2. `stages.py`: `stage_a_features`, `wind_now` (toward = from + 180), `ignition_model`, `pair_probs`, `simulate`.
3. `prior.py`: `prior_state`, then `prior_assim` (thermal assimilation gated by `maximum_filter`, w=0.6, thr=0.5, rad=2; scale 0.5, stay 0.9).
4. `pipeline.py`: assimilation features (`asm_*`) into LightGBM (200 trees, lr .04, 15 leaves, seed 0), leave-one-cutoff-out, cross-fitted isotonic calibration.
5. `crew.py`: greedy over 6 units (speed, capacity, cooldown); semantics assumed, TODO confirm.
6. `robust.py`: corruption test (30% dropped, 15% duplicated, 10% garbage).
7. `predict_blind.py`: `blind_predictions.csv` (40,960 rows).

## Model pool (specific)

| ID | Model | Architecture | Source | Weights | Status |
|---|---|---|---|---|---|
| M1 | Probabilistic cellular-automata simulator | Grid, neighbour spread by wind, slope, fuel, moisture; gated thermal assimilation | arXiv 2403.08817; doi 10.3390/fire3030026 | none needed | built (`app/ps1/prior.py`) |
| M2 | LightGBM + isotonic | Gradient-boosted trees, GOSS + EFB | Ke et al., NeurIPS 2017 | trained by us | built (`app/ps1/pipeline.py`) |
| M3 | ASUFM | Swin U-net + spatial attention + focal modulation | IEEE CAI 2024 pp.1536-1541; github.com/bronteee/fire-asufm | Kaggle token needed | not run |
| M4 | fire-spread-forecast-v1-small | U-Net, 1.94M params, from scratch on 258 western-US fires | Hugging Face eitanlebras | public | not run |
| M5 | Image-to-grid reader | resize + threshold to 64x64 | ours | none | not built |
| M6 | Greedy crew planner | Greedy over forecast probabilities | ours | none | built (`app/ps1/crew.py`) |

## Measured so far (CAL01 only, M1+M2)

PR-AUC naive -> pipeline: burning_now .177 -> .417, affected_now .713 -> .954, new_affected_3 .166 -> .448, new_affected_6 .259 -> .632. Crew: 53% of true ignitions treated vs 14% random.

## Open items

- M3 and M4 have never been run on PS1. Scale mismatch: they were trained at 375 m to 1 km, 12 to 24 h, fixed channels. Keep them only if CAL01 improves.
- Model registry JSON not written.
- Adapter and detector not built.
- TODO confirm: scoring metric, output format, crew rules, deadline 22 vs 24 Dec.
- Publisher scores unverified (ASUFM PR-AUC ~39% from a review; eitanlebras only one held-out fire).

---

# PROGRESS LOG (append-only; newest at bottom). Plan details: `C:\Users\Som Praneeth\Documents\ooty_hacks\FINAL_WORKFLOW_PLAN.md`

## 2026-12-22 04:55 - Current work arranged under this doc's boxes

Rule for integration: every model in the pool must output the same 4 per-cell probabilities (burning_now, affected_now, new_affected_3, new_affected_6) for a given scenario + cutoff, so the Ensemble box can combine any subset. Models plug in through the adapter (box B) and are listed in the registry JSON (box G). The shared contract is PROPOSED, not yet built.

| Doc box | Our file(s) (all under `C:\Users\Som Praneeth\Documents\ooty_hacks\`) | Status | CAL01 LOCO PR new3 / new6 |
|---|---|---|---|
| B Detector + mapper | none | NOT BUILT | - |
| C visible() | `app\ps1\clean.py` | DONE | - |
| D Clean | `app\ps1\clean.py`, `app\ps1\robust.py` | DONE (rerun on final blend pending) | heavy corruption blend v2 .384 / .585 |
| G Registry JSON | none | NOT BUILT | - |
| H-K Router | none | NOT BUILT | - |
| M1 CA simulator | `m1\`, `app\ps1\stages.py`, `app\ps1\prior.py` | DONE, frozen | .29 / .42 |
| M2 LightGBM + isotonic (+ boost, MLP, ExtraTrees blend v2) | `app\ps1\pipeline.py`, `m2\m2_boost.py`, `m2\m2_blend.py` | DONE | .522 / .666 |
| M2c U-Net CNN (our own, not in original doc) | `m2\m2_cnn.py`, `m2\m2_cnn_aug.py` | DONE, joins at 30% | .468 / .668 alone |
| M3 ASUFM | `C:\Users\Som Praneeth\Documents\sota_models\fire-asufm` | weights dead; rebuild at our scale, not started | - |
| M4 eitanlebras U-Net | `C:\Users\Som Praneeth\Documents\sota_models\fire-spread-forecast` | weights dead (HF repo not found); rebuild, not started | - |
| M5 Image-to-grid reader | none | NOT BUILT | - |
| M6 Greedy crew | `app\ps1\crew.py` | DONE (semantics TODO confirm) | 157/1693 true new-burning treated vs 42 random |
| Extra weights on disk (Wildfire-FM, FirePFN) | `C:\Users\Som Praneeth\Documents\sota_models\weights\` | downloaded, need adapter (fixed 16 ch, 12 h) | - |
| E Ensemble | `m2\m2_blend.py`, `m2\m2_cnn_blend.py` | DONE: blend 70% + CNN 30% | .547 / .698 |
| F Isotonic calibration | in `app\ps1\pipeline.py` | DONE | - |
| Outputs | `app\ps1\blind_predictions_v3.csv` (40,960 rows, 0 NaN), made by `app\ps1\predict_blind3.py` | DONE; blind truth unknown, totals 5-35% above CAL01 | - |
| Fallback M1 alone + banner | none | NOT BUILT | - |

Naive baseline: new3 .166, new6 .259.

Next step in order (starts only on user "go"): adapter + detector + registry JSON, so M3/M4/M7 and Wildfire-FM/FirePFN can be added as plug-ins without touching the ensemble. Then DEM/WorldCover/OSM, ERA5, rebuilds, rescale of blind totals, robustness rerun, docs, one push to TeamAtharva.

Every later step appends a dated entry below this line: what ran, file, number, bar passed or failed.

## 2026-12-22 04:58 - Run 2 DONE: detector + mapper, contract, registry, router, fallback (box B, G, H-K, fallback)
Files (all under `C:\Users\Som Praneeth\Documents\ooty_hacks\app\ps1\mm\`): `detector.py` (sniffs csv/json/jsonl/parquet by column signature, maps synonyms, reports images as unsupported), `contract.py` (validate: 4096 unique cells, 4 probs in [0,1], no NaN), `registry.json` (M1 active+fallback, M2 active, M3/M4 skip, M5 pending, M6 downstream), `plugins.py` (M1 physics live; M2 reads precomputed `blind_predictions_v3.csv`, NOT retrained here), `router.py` (runs active models, validates, averages survivors, banner "full pool" / "FALLBACK: physics model only"), `test_mm.py`.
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
