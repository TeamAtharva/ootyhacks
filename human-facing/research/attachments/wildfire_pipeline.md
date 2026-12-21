# Fireline PS1 "The Blackout": Final Pipeline

Replaces the earlier "router + 9 SOTA models + compression" design. Reason: only ASUFM has an open checkpoint, the public models predict 12-24 h at 375 m-1 km (PS1 is 10 min at 100 m), and the other datasets are inputs, not models.

```mermaid
flowchart TD
    A["Any input<br/>CSV / JSON / Excel / GeoTIFF / npy"] --> B["Adapter<br/>detect format, rename columns, fix units,<br/>wind from/toward, -999, duplicates, grid and time-step"]
    B --> C["visible(packets, cutoff)<br/>keep only available_step <= cutoff"]
    C --> D["Clean<br/>drop invalid thermal and weather rows,<br/>dedupe packets, sensor reliability weights"]
    D --> E["Stage A: wind and fuel features"]
    E --> F["M1: stochastic cellular-automata simulator<br/>scale 0.5, stay 0.9, gated thermal assimilation"]
    F --> G["M2: LightGBM, seeded"]
    G --> H["Isotonic calibration, cross-fitted"]
    H --> I["Per cell: burning_now, affected_now,<br/>new_affected_3, new_affected_6"]
    I --> J["M4: greedy crew planner, 6 units"]
    I --> K["Risk map and spread forecast"]
    J --> L["Crew plan"]
    D -. "unknown or failed format" .-> M["Fallback: simulator alone with banner"]
    M --> I
```

## Stages

| # | Stage | What it does | File |
|---|---|---|---|
| 1 | Adapter | Reads any format, maps to the PS1 schema | to build |
| 2 | Leakage guard | Only data with `available_step <= cutoff` | `app/ps1/clean.py` |
| 3 | Clean | Drops invalid rows and duplicates, weights sensors by trust | `app/ps1/clean.py` |
| 4 | Simulator (M1) | Wind- and fuel-driven spread with thermal assimilation | `app/ps1/prior.py`, `stages.py` |
| 5 | LightGBM (M2) | Corrects the simulator, leave-one-cutoff-out | `app/ps1/pipeline.py` |
| 6 | Calibration | Isotonic, probabilities sum near the truth | `app/ps1/pipeline.py` |
| 7 | Crew (M4) | Greedy placement on the forecast | `app/ps1/crew.py` |
| 8 | Blind output | `blind_predictions.csv` | `app/ps1/predict_blind.py` |

## Measured on CAL01 (PR-AUC, naive -> pipeline)

- burning_now .177 -> .417
- affected_now .713 -> .954
- new_affected_3 .166 -> .448
- new_affected_6 .259 -> .632
- Crew: 53% of cells that ignited were treated vs 14% random.
- Corrupted input (30% dropped, 15% duplicated, 10% garbage): new_affected_3 .456 -> .410.

## Cut lines

- No router, no 9-model pool, no compression, no GUI.
- M3 (pretrained U-Net) optional: only if it improves CAL01.
- Images: image-to-grid reader, not a vision model.

## Honest limits

- Single scenario (CAL01); simulator parameters tuned on it.
- Simulator alone is about as good as the pipeline on affected_now and new_affected_3.
- No truth labels for blind scenarios.
- TODO confirm: scoring metric, output format, crew action semantics, deadline (22 vs 24 Dec).
- Adapter not built yet.
