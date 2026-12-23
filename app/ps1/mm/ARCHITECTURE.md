# `app/ps1/mm` architecture: experimental detector, router and M5 image reader

This package is an **experimental multi-model router** for PS1. It is **not** called by the supported `app/ps1/replay.py` command. Do not describe the router as live.

## Scope and status

- **Implemented:** input detection/column mapping (`detector.py`), output contract validation (`contract.py`), model registry (`registry.json`), weighted router/ensemble with fallback (`router.py`), M5 image-to-grid reader (`m5_image.py`), plugin shims (`plugins.py`), Wildfire-FM zero-shot adapter (`wfm_adapter.py`), and a manual test (`test_mm.py`).
- **Not implemented / not live:** `replay.py` does not import this package; M3/M4 weights are not present (`skip` in registry); M6 is not a plugin here; image input is not wired into replay (see limitations).

## Flow

1. **`detector.py`** reads CSV/JSON/JSONL/Parquet files, maps synonym columns, and classifies each file as `thermal`, `weather`, `terrain`, `image` (via M5) or `unknown`. Unknown or unreadable files are reported with a note, never silently guessed.
2. **`contract.py`** validates a prediction frame: exactly 4,096 unique cells, columns `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, finite values in [0, 1], sorted by `cell_id`.
3. **`router.py`** reads `registry.json`, runs each `active` model whose required input kinds exist, validates each output, and returns a weighted mean of survivors plus `{used, banner, log}`. If weighted models fail, fallback models are used with the banner `FALLBACK: physics model only`. If every model fails, it raises.
4. **`plugins.py`** provides:
   - `plugins:m1_ca` — physics-only prior/simulation from `pipeline.py`, `stages.py`, `prior.py` (the fallback; registry weight 0.0).
   - `plugins:m2_blend_cnn` — **reads stored rows from `app/ps1/blind_predictions_v3.csv`** for the requested scenario/cutoff and raises `LookupError` if absent. This is a lookup of precomputed predictions, not a model run.
5. **`m5_image.py`** converts an image (PNG/JPG/TIFF) to grayscale, resizes to 64x64, min-max normalises, and turns cells above 0.6 into thermal packet rows (unit `fraction`; the caller must add `scenario_id`).
6. **`wfm_adapter.py`** (copied from the 22 Dec handover) is a Wildfire-FM zero-shot adapter: our 64x64 grid → 16-channel tensor → 5 seed U-Nets → per-cell score. It imports weights from a hardcoded Windows path `C:\Users\Som Praneeth\Documents\sota_models\weights\RAI-Lab__Wildfire-FM` which is not in this repository, so it does not run out of the box. It is not registered in `registry.json` and not used by `replay.py`.

## Inputs and outputs

| Item | Details |
|---|---|
| Registry | `app/ps1/mm/registry.json` — models M1-M7, FirePFN and Wildfire-FM, each with `id`, `name`, `plugin`, `needs`, `status`, `weight` and a reason. M1 weight 0.0 (fallback only), M2 weight 1.0, M3/M4/M7/FirePFN/Wildfire-FM `skip`, M5 `active` (input reader), M6 `active` but no matching plugin in `PLUGINS`. **`active` here does not mean "in the demo": `replay.py` does not import `mm/`, and `plugins.py` implements only `m1_ca` and `m2_blend_cnn`. M5 is not called by replay; M6 runs directly through `app/ps1/tactical.py`. |
| Inputs | Organizer tables passed as a dict of DataFrames by `test_mm.py` or `predict.py` |
| Outputs | Per-cell DataFrame with `cell_id` + four probabilities, plus router info dict; no files written by the package itself |

## Commands

```powershell
# Requires organizer CSVs at data/ps1 (or PS1_DATA=<folder>)
cd app\ps1
$env:PS1_DATA = "D:\path\to\data\ps1"
python -m mm.test_mm
```

The manual test checks detection on real and messy inputs (renamed columns JSON, a generated PNG, a broken PNG), contract rejection, router use of M2, and fallback to M1 when M2 is skipped.
`app/ps1/predict.py` is an older experiment wrapper that imports this package; use `app/ps1/replay.py` instead.

## Evidence

- Manual test `mm/test_mm.py` exists; it could not be executed in this checkout because original PS1 data (`data/ps1/`) is absent and `lightgbm`/`torch` are not installed in the audit environment.
- `registry.json` records: M1 weight 0.0 because at weight 0.1 M1 gave only +.013/+.014, below the +.02 bar; weight 0.5 hurt; M2 uses CAL01 LOCO `.547/.698` for blend + 30% augmented CNN.
- Router weights and seed spread logs are under `docs/ps1_blackout/logs/` and `docs/ps1_blackout/m2_ml_blend/`.

## Known limitations

- **M5 image input stops at cleaning:** M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored. It assumes brighter means hotter and that the image covers the whole 64x64 grid (`TODO: confirm`).
- **M2 plugin is not a model:** `m2_blend_cnn` performs a CSV lookup keyed only by `scenario_id` and `cutoff_step`; it cannot generalise to renamed scenarios or new checkpoints, and will fail over to M1 in the router.
- **Router is not wired into replay:** the supported command uses saved weights directly (`app/ps1/forecast.py`), not this registry/router.
- **M5 assumptions:** brighter = hotter, whole image = whole 64x64 grid, `event_step = 0`; `TODO: confirm`.
- **Registry statuses:** M3 `skip` ("weights unavailable"), M4 `skip` ("HF repo not found"), M6 `active` but no plugin implementation in `PLUGINS`, M7/FirePFN/Wildfire-FM `skip`. M5 `active` is an input-reader label only; its assumptions (brighter = hotter, whole image = 64x64 grid, `event_step = 0`) are unconfirmed (`TODO: confirm`) and it has no real-image score. `replay.py` imports none of this package, so `active` must not be read as "in the supported demo".
- **Pillow dependency:** image reading imports `PIL`; Pillow was not listed in `requirements.txt` before this audit fix.
- Not evaluated as a multi-model ensemble; the router has no independent performance evidence.

## History

Added in `c96c46e` (2026-12-22) with `predict_blind3.py` and `blind_predictions_v3.csv`; `c68f4e5` later hardened adapter/grid handling in `app/ps1`; `9085616` recorded organizer answers. See `docs/ARCHITECTURE_HISTORY.md`.
