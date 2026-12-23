# `docs/vision` — external satellite/CV evidence outputs (issue #18)

Everything in this folder is **external dataset / synthetic-style demonstration, not PS1 CAL01
evidence**. Nothing here is produced by or consumed by PS1 replay, the API or the UI.

Plan: [`../COMPUTER_VISION_PLAN.md`](../COMPUTER_VISION_PLAN.md).

| File | What it is | Labels |
|---|---|---|
| [`ndws_eval.json`](ndws_eval.json) | Next Day Wildfire Spread **test split** score for persistence and the supplied SFSU U-Net weights (`seed0`–`seed2`): PR-AUC all cells, spread-only PR-AUC, Brier scores, positive counts, per-tile counts, provenance, device and library versions, seeds and runtime. | `external_dataset_only: true`, `not_ps1_data: true`, `dataset: "Next Day Wildfire Spread"`, `resolution_m: 1000`, `time_step_hours: 24`, `not_ps1_cal01_evidence: true` |
| [`modis_nilgiris_check.json`](modis_nilgiris_check.json) | MODIS MOD13Q1 NDVI/EVI read on the Nilgiris 1 km grid (EPSG:32643) at cutoff `2025-06-01T00:00:00Z`: 319 manifest items, 312 available, 7 future items rejected; full `vision-evidence-v1` per-cell record with acquisition/available/cutoff times, provenance and uncertainty flags. | `external_dataset_only: true`, `not_ps1_data: true`, `evidence_type: "vegetation_fuel_context"`, `fire_state_capable: false`, `supports_10min_fire_state: false` |

## Commands (from repository root)

```powershell
python -m pytest tests/test_vision -q

python -m app.vision.ndws_eval --ndws-dir data/vision/ndws/data `
  --weights-dir data/vision/sfsu_unet --out docs/vision/ndws_eval.json

python -m app.vision.modis --modis-dir data/vision/modis13q1/nilgiris `
  --cutoff 2025-06-01T00:00:00Z --out docs/vision/modis_nilgiris_check.json
```

In one line each on POSIX shells:

```bash
python -m app.vision.ndws_eval --ndws-dir data/vision/ndws/data --weights-dir data/vision/sfsu_unet --out docs/vision/ndws_eval.json
python -m app.vision.modis --modis-dir data/vision/modis13q1/nilgiris --cutoff 2025-06-01T00:00:00Z --out docs/vision/modis_nilgiris_check.json
```

## Measured result summary (23 Dec 2026, CPU: `torch 2.11.0+cpu`, `cuda_available=False`)

NDWS test split (1,689 tiles; 6,727,699 known cells; 84,331 next-day positives; 60,758 spread
positives), runtime 68.084 s including persistence and 3 U-Net seeds:

| Model | PR-AUC all | PR-AUC spread | Brier all | Brier spread |
|---|---|---|---|---|
| Persistence (`PrevFireMask`) | 0.1065 | 0.0092 | 0.015269 | 0.009221 |
| SFSU U-Net seed0 | 0.3549 | 0.2653 | 0.011512 | 0.009219 |
| SFSU U-Net seed1 | 0.3466 | 0.2442 | 0.011387 | 0.009240 |
| SFSU U-Net seed2 | 0.3509 | 0.2558 | 0.013221 | 0.010731 |

All rows above: **external dataset / synthetic-style demonstration, not PS1 CAL01 evidence.**
They are US-only, 1 km, next-day scores and cannot be used for PS1 100 m / 10-minute claims.

MODIS Nilgiris check (cutoff `2025-06-01T00:00:00Z`): selected
`MOD13Q1.A2025129.h25v07.061.2025148083802` (acquired 2025-05-09, available 2025-05-28),
98x129 grid EPSG:32643, 12,642/12,642 valid cells, NDVI mean 0.71329, EVI mean 0.38549,
`no_leakage_past_cutoff: true`. **Vegetation/fuel context only; not fire detection and not
10-minute fire state.**

## Environment recorded in `ndws_eval.json`

Python 3.13.12, Windows-11-10.0.26100-SP0, torch 2.11.0+cpu, numpy 2.4.4, scikit-learn 1.9.0,
safetensors 0.8.0, zarr 3.4.2, numcodecs 0.17.1, rasterio 1.5.2, pandas 3.0.1, scipy 1.17.1.
Raw data and weights stay under git-ignored `data/vision/`; `git ls-files data` is empty.

Optional vision dependencies (install locally; `requirements.txt` is intentionally unchanged):

```powershell
python -m pip install zarr==3.4.2 numcodecs==0.17.1 safetensors==0.8.0
```

- `app/vision/ndws.py` needs `numcodecs` (Blosc chunk decompression for the NDWS zarr zips).
- `app/vision/sfsu_unet.py` needs `safetensors` (loads the supplied SFSU U-Net seed weights).
- `zarr==3.4.2` is pinned for environment parity and recorded in `ndws_eval.json`; the NDWS reader itself reads zarr v2 chunks directly from the zip.
