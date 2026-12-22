# Fireline PS1 "The Blackout": Multi-Model Pipeline (team decision)

> **Historical proposal (21 Dec 2026):** This describes the proposed multi-model router pool. The current runnable PS1 path is the saved-model replay in `app/ps1/replay.py`; the detector/registry/router exists only as an experiment in `app/ps1/mm/` and is not used by `replay.py`. See `docs/ARCHITECTURE_HISTORY.md`, `app/ps1/ARCHITECTURE.md` and `docs/ps1_blackout/ORGANIZER_QUESTIONS.md` (organizer answers, 22 Dec).
>
> Supersedes nothing. Does not overwrite `wildfire_pipeline.md` (single-model version) or the router draft in `zapfast\...\3EB0D9FC5247204E134BB2-wildfire_pipeline.md`.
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
| M5 | Image-to-grid reader | resize + threshold to 64x64 | ours | none | built, passes cleaning, unscored |
| M6 | Greedy crew planner | Greedy over forecast probabilities | ours | none | built (`app/ps1/crew.py`) |

## Measured so far (CAL01 only, M1+M2)

PR-AUC naive -> pipeline: burning_now .177 -> .417, affected_now .713 -> .954, new_affected_3 .166 -> .448, new_affected_6 .259 -> .632. Crew: 53% of true ignitions treated vs 14% random.

## Open items

- M3 and M4 have never been run on PS1. Scale mismatch: they were trained at 375 m to 1 km, 12 to 24 h, fixed channels. Keep them only if CAL01 improves.
- Model registry JSON not written.
- Adapter and detector not built.
- TODO confirm: scoring metric, output format, crew rules, deadline 22 vs 24 Dec.
- Publisher scores unverified (ASUFM PR-AUC ~39% from a review; eitanlebras only one held-out fire).
