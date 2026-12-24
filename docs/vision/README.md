# `docs/vision` — external satellite/CV evidence outputs (issue #18)

Everything in this folder is **external dataset / synthetic-style demonstration, not PS1 CAL01
evidence**. Nothing here feeds the PS1 forecast or the crew plan.
The demo map shows `demo_tiles.json` in its own section, labelled as separate evidence.
The Satellite tab of the page at `/` runs the R5 model on an uploaded `.tfrecord` or GeoTIFF `.tif` file (`app/vision/upload.py`); the file is not stored.
A GeoTIFF (`app/vision/geotiff.py`) must hold all 12 layers as bands named after the layers, in the dataset's units,
on 1 km cells, with width and height in multiples of 64. Nothing is resampled or filled in. It was checked with files we
made ourselves from dataset tiles, not with a GeoTIFF from another source.

Limit: tiles in this dataset are usually centred on a fire. In the 1,689 test tiles the middle 8x8 cells burn the next day at a rate of .2004, against .0122 overall. Distance to the centre alone scores PR-AUC .1435 on all cells and .1268 on newly burning cells (R5 average: .3736 and .2834), so part of the score comes from the centring, and a tile not centred on a fire can show a false hot spot in the middle.

Plan: [`../COMPUTER_VISION_PLAN.md`](../COMPUTER_VISION_PLAN.md).

| File | What it is | Labels |
|---|---|---|
| [`ndws_eval.json`](ndws_eval.json) | Next Day Wildfire Spread **test split** score for persistence and the supplied SFSU U-Net weights (`seed0`–`seed2`): PR-AUC all cells, spread-only PR-AUC, Brier scores, positive counts, per-tile counts, provenance, device and library versions, seeds and runtime. | `external_dataset_only: true`, `not_ps1_data: true`, `dataset: "Next Day Wildfire Spread"`, `resolution_m: 1000`, `time_step_hours: 24`, `not_ps1_cal01_evidence: true` |
| [`ndws_train_eval.json`](ndws_train_eval.json) | Compact U-Net trained from scratch **on GPU (CUDA)** in `app/vision/unet_train.py` on the NDWS **train** split (14,979 tiles), 12 epochs, selected on **eval** (1,877 tiles), scored once on **test** (1,689 tiles), seed 0; includes epoch history, config, seeds, device, runtime, per-tile aggregates and persistence/SFSU-seed baselines. | `external_dataset_only: true`, `not_ps1_data: true`, `not_ps1_cal01_evidence: true`, `dataset: "Next Day Wildfire Spread"`, `resolution_m: 1000`, `time_step_hours: 24` |
| [`ndws_train_eval_seed1.json`](ndws_train_eval_seed1.json) | Same GPU compact U-Net run with **seed 1** (12 epochs, eval-selected, test scored once). | same external NDWS labels; not PS1/CAL01 evidence |
| [`modis_nilgiris_check.json`](modis_nilgiris_check.json) | MODIS MOD13Q1 NDVI/EVI read on the Nilgiris 1 km grid (EPSG:32643) at cutoff `2025-06-01T00:00:00Z`: 319 manifest items, 312 available, 7 future items rejected; full `vision-evidence-v1` per-cell record with acquisition/available/cutoff times, provenance and uncertainty flags. | `external_dataset_only: true`, `not_ps1_data: true`, `evidence_type: "vegetation_fuel_context"`, `fire_state_capable: false`, `supports_10min_fire_state: false` |
| [`modis_nilgiris_series.json`](modis_nilgiris_series.json) | Multi-date MODIS MOD13Q1 series at cutoff `2026-05-01T00:00:00Z`: 319/319 manifest items available (acquisition 2011-12-19..2025-12-19, 0 future items rejected), per-item means, per-cell means/std/latest and descriptive z-score anomalies (98x129 EPSG:32643 grid), uncertainty flags and FIRMS/fire-label comparison status `unavailable` (no fire-label files present). | `external_dataset_only: true`, `not_ps1_data: true`, `not_ps1_cal01_evidence: true`, `evidence_type: "vegetation_fuel_context"`, `fire_detection_capable: false`, `supports_10min_fire_state: false` |
| [`r5_eval.json`](r5_eval.json) | R5 U-Net from `mcybar/ndws-wildfire-spread` (five trained copies and their average) on the full NDWS test split (1,689 tiles) | external dataset, not PS1 evidence |
| `demo_tiles.json` | Three NDWS test tiles with the R5 U-Net output, shown on the demo map. Chosen by fire counts, not by score | external dataset, not PS1 evidence |
| [`m5_eval.json`](m5_eval.json) | Historical M5 first attempt on the reused 109-picture split: two brightness rules, SegFormer-B0 and U-Net; both trained models failed the false-fire rule. Superseded by grouped CV | external dataset, not PS1 evidence |
| [`m5_gate_eval.json`](m5_gate_eval.json) | Fresh 4-fold grouped capture-time-block CV of SegFormer-B0 with picture check, 738 FLAME 3 pictures, seeds 0/1, 15 epochs/fold: seed F1 .814/.807, false fire 0/90 and 1/90, all 8 fold-seed runs passed unchanged limits. M5 remains experimental | external dataset, not PS1 evidence |
| [`asufm_eval.json`](asufm_eval.json) | M3 ASUFM feasibility check (24 Dec 2026): not obtainable and not run. GitHub repo is Apache-2.0 code only (no checkpoint files or releases); README's Kaggle model link returns HTTP 404; Kaggle API `/get` returns HTTP 403 and owner/search listing returns 0 results. `metrics: null`. | `external_dataset_only: true`, `not_ps1_data: true`, `not_ps1_cal01_evidence: true`, `obtainable: false`, `metrics: null` |

## Commands (from repository root)

```powershell
python -m pytest tests/test_vision -q

python -m app.vision.ndws_eval --ndws-dir data/vision/ndws/data `
  --weights-dir data/vision/sfsu_unet --out docs/vision/ndws_eval.json

# GPU run (use the CUDA-enabled interpreter; .venv/system python here are torch 2.11.0+cpu)
C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe -m app.vision.unet_train `
  --ndws-dir data/vision/ndws/data `
  --stats data/vision/sfsu_unet/training_statistics.json `
  --baseline-json docs/vision/ndws_eval.json `
  --out docs/vision/ndws_train_eval.json --epochs 12 --device cuda
C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe -m app.vision.unet_train `
  --ndws-dir data/vision/ndws/data `
  --stats data/vision/sfsu_unet/training_statistics.json `
  --baseline-json docs/vision/ndws_eval.json `
  --out docs/vision/ndws_train_eval_seed1.json --epochs 12 --device cuda --seed 1

python -m app.vision.modis --modis-dir data/vision/modis13q1/nilgiris `
  --cutoff 2025-06-01T00:00:00Z --out docs/vision/modis_nilgiris_check.json

python -m app.vision.modis --modis-dir data/vision/modis13q1/nilgiris `
  --series --cutoff 2026-05-01T00:00:00Z --out docs/vision/modis_nilgiris_series.json
python -m app.vision.r5_eval --ndws-dir data/vision/ndws/data --out docs/vision/r5_eval.json
python -m app.vision.demo_tiles --ndws-dir data/vision/ndws/data --out docs/vision/demo_tiles.json
python app/vision/m5_train.py
python app/vision/m5_gate.py
python app/vision/m5_gate.py --score
python app/vision/m5_gate.py --export
python app/vision/m5_gate.py --cv --epochs 15 --seeds 0 1
```

In one line each on POSIX shells:

```bash
python -m app.vision.ndws_eval --ndws-dir data/vision/ndws/data --weights-dir data/vision/sfsu_unet --out docs/vision/ndws_eval.json
python -m app.vision.unet_train --ndws-dir data/vision/ndws/data --stats data/vision/sfsu_unet/training_statistics.json --baseline-json docs/vision/ndws_eval.json --out docs/vision/ndws_train_eval.json --epochs 12 --device cuda
python -m app.vision.unet_train --ndws-dir data/vision/ndws/data --stats data/vision/sfsu_unet/training_statistics.json --baseline-json docs/vision/ndws_eval.json --out docs/vision/ndws_train_eval_seed1.json --epochs 12 --device cuda --seed 1
python -m app.vision.modis --modis-dir data/vision/modis13q1/nilgiris --cutoff 2025-06-01T00:00:00Z --out docs/vision/modis_nilgiris_check.json
python -m app.vision.modis --modis-dir data/vision/modis13q1/nilgiris --series --cutoff 2026-05-01T00:00:00Z --out docs/vision/modis_nilgiris_series.json
python -m app.vision.r5_eval --ndws-dir data/vision/ndws/data --out docs/vision/r5_eval.json
python -m app.vision.demo_tiles --ndws-dir data/vision/ndws/data --out docs/vision/demo_tiles.json
python app/vision/m5_train.py
python app/vision/m5_gate.py
python app/vision/m5_gate.py --score
python app/vision/m5_gate.py --export
python app/vision/m5_gate.py --cv --epochs 15 --seeds 0 1
```

## Thermal fire reader (M5): tested, not connected (fresh CV 24 Dec 2026)

Task: mark fire pixels in an ordinary thermal picture. The answer comes from the matching temperature
file (80 C or hotter). Data: FLAME 3 subset, 738 pictures from one Oregon burn, split by capture time
(502 train, 110 practice, 109 test). Rules set before training: F1 at least .70, at least .05 above the
brightness rule, and false fire in at most 5% of the 27 no-fire test pictures (20 or more wrong pixels).
Archive counts, licence and TIFF encoding are recorded in [`M5_DATA_RESEARCH.md`](M5_DATA_RESEARCH.md).

| Method | F1 | IoU | Precision | Recall | No-fire pictures with false fire |
|---|---|---|---|---|---|
| Brightness rule | .131 | .070 | .070 | .987 | 27 of 27 |
| Current M5 rule | .051 | .026 | .031 | .147 | 27 of 27 |
| SegFormer-B0 | .769 | .625 | .868 | .691 | 18 of 27 (66.7%) |
| U-Net | .766 | .621 | .762 | .771 | 25 of 27 (92.6%) |

Decision: both trained models pass the F1 rules and fail the false-fire rule, so M5 stays unconnected.
Most no-fire pictures come from one flight that is also in training, so this check is not fully independent.
Training used `torch 2.11.0+cu128` and `transformers 5.18.0` in a separate environment. The weights are not in the repo.

### Second attempt (`app/vision/m5_gate.py`)

Changes: every training batch holds one no-fire picture, the loss also asks whether the picture has any
fire, stronger brightness changes, and the cut and picture check were chosen on practice pictures with no
false fire there. Same split and same test pictures, scored once. These test pictures had already been
scored for the first attempt, so this is not a fresh test.

| Method | F1 | IoU | Precision | Recall | No-fire pictures with false fire | Fire pictures missed |
|---|---|---|---|---|---|---|
| SegFormer-B0 with picture check (23 Dec run) | .782 | .642 | .936 | .672 | 3 of 27 (11.1%) | 1 of 82 |
| SegFormer-B0 with picture check (24 Dec rerun) | .789 | .651 | .962 | .668 | 0 of 27 (0%) | 1 of 82 |

Decision: the 23 Dec run failed the false-fire limit (3 of 27, limit 5%). A 24 Dec rerun with the same
split, seed and code (`torch 2.11.0+cu130`, `transformers 5.27.1`, best epoch 35, practice cut 3.0,
gate 5.065673828125) passed the recorded rules (F1 .789, false fire 0 of 27). The same 109 test pictures
had already been scored by the earlier attempts and come from one Oregon burn, so this is not a fresh
test; M5 stays experimental and unconnected. Export the best checkpoint for `m5_read.py` with
`python app/vision/m5_gate.py --export` (`m5.onnx`, input `x` `[1, 3, 512, 640]`, output `logits`
`[1, 1, 512, 640]`).

### Fresh grouped time-block CV (24 Dec 2026)

Replaced the reused-test claim with 4-fold grouped capture-time-block CV over all 738 FLAME 3
pictures (17 whole capture blocks, 15 s guard across train/practice/evaluation; 702 pictures scored
after guard: 612 fire, 90 no-fire; no-fire per fold 20-25). Seeds 0 and 1 SegFormer-B0 gate models
were trained 15 epochs/fold; epoch, cut and gate were chosen on practice only, and evaluation blocks
were scored once after selection. Predeclared limits stayed unchanged (F1 >= .70, gain >= .05,
false fire <= 5%).

| Seed | Folds | Mean F1 +/- std | IoU | Precision | Recall | False fire (total) | Missed fire (total) | Folds passing |
|---|---|---|---|---|---|---|---|---|
| 0 | 4 | .814 +/- .028 | .687 | .803 | .840 | 0/90 | 4/612 | 4/4 |
| 1 | 4 | .807 +/- .031 | .678 | .808 | .819 | 1/90 | 1/612 | 4/4 |
| both | 8 | .811 +/- .028 | .682 | .805 | .829 | 1/90 | 5/612 | 8/8 |

Per-fold seed F1 differences ranged from -.019 to +.010; fold variation (.763-.844) was larger than
seed variation. M5 remains experimental and unconnected (one Oregon burn, no paired PS1 thermal
images, recorded rules passed on CV only). Full fold table, per-fold brightness baselines and
provenance are in [`M5_DATA_RESEARCH.md`](M5_DATA_RESEARCH.md) and
[`m5_gate_eval.json`](m5_gate_eval.json).

## Photo and thermal checks (`http://127.0.0.1:8000/photo`)

Separate evidence only. Neither changes the PS1 forecast or the crew plan.

**Photo (`app/vision/photo.py`).** D-Fire YOLO26n, trained by its author, run with the author's cuts
(smoke .35, fire .25). Licence AGPL-3.0: anyone who uses it over a network must be offered the source.
Our outside test used pictures we collected ourselves from Openverse and Wikimedia Commons, not committed:
smoke or fire found in 11 of 14 distant ground views and 5 of 5 close flame pictures; false alarm on
5 of 40 pictures without smoke. On Pyronear lookout-camera photos it did badly: smoke found in 46 of 981,
false alarm on 13 of 148. The set is small; do not quote these as accuracy.

**Thermal (`app/vision/thermal.py`).** A fixed rule, not a model: at least 20 pixels at 80 C or more.
On the FLAME 3 subset it reports heat in 621 of 622 fire pictures and 0 of 116 no-fire pictures. FLAME 3
fire masks are themselves made from these temperatures, so this is not an independent test.

**Thermal pictures (`app/vision/m5_read.py`), added 23 Dec, experimental.** The same page also takes an
ordinary thermal picture (.jpg or .png) and reads it with the second M5 model above. The 23 Dec reused
split scored false fire in 3 of 27 (limit 5%); the fresh 24 Dec grouped CV scored 1 false fire in 90
no-fire pictures across 8 fold-seed runs, all passing the unchanged limits. It is still offered only as
a labelled experiment and is not part of the forecast or crew plan. The weights
(`data/vision/flame3/runs_gate/m5.onnx`, from `nvidia/mit-b0`, research or evaluation use only) are not
in the repository, so other computers answer "not available".

## Measured result summary (23 Dec 2026)

NDWS test split (1,689 tiles; 6,727,699 known cells; 84,331 next-day positives; 60,758 spread
positives). SFSU baseline + persistence evaluation ran on CPU (`torch 2.11.0+cpu`,
`cuda_available=False`); compact from-scratch U-Net runs used **CUDA** (`torch 2.11.0+cu130`,
device `NVIDIA GeForce RTX 4060 Laptop GPU`) in a separate temp CUDA venv
(`C:\Users\User\AppData\Local\Temp\opencode\venv_cuda`). The earlier 4-epoch CPU compact run is
superseded by the 12-epoch GPU runs below.

| Model | PR-AUC all | PR-AUC spread | Brier all | Brier spread |
|---|---|---|---|---|
| Persistence (`PrevFireMask`) | 0.1065 | 0.0092 | 0.015269 | 0.009221 |
| SFSU U-Net seed0 | 0.3549 | 0.2653 | 0.011512 | 0.009219 |
| SFSU U-Net seed1 | 0.3466 | 0.2442 | 0.011387 | 0.009240 |
| SFSU U-Net seed2 | 0.3509 | 0.2558 | 0.013221 | 0.010731 |
| Compact U-Net from scratch, seed0 GPU (best eval epoch 9/12) | 0.3601 | 0.2660 | 0.010814 | 0.008579 |
| Compact U-Net from scratch, seed1 GPU (best eval epoch 12/12) | 0.3505 | 0.2665 | 0.011058 | 0.008871 |
| R5 U-Net, average of five copies (`r5_eval.json`, GPU) | 0.3736 | 0.2834 | 0.009488 | 0.007618 |

All rows above: **external dataset / synthetic-style demonstration, not PS1 CAL01 evidence.**
They are US-only, 1 km, next-day NDWS scores and cannot be used for PS1 100 m / 10-minute or
CAL01 claims.

## Model-feasibility triage (24 Dec 2026)

No model in this triage was added to the PS1 replay, API, UI or ensemble.

- **M3 ASUFM — not obtainable, skipped, never run.** `https://github.com/bronteee/fire-asufm`
  is public Apache-2.0 code only (GitHub API tree and releases checked 24 Dec: no checkpoint
  files, `releases=[]`). The README's Kaggle link
  `https://www.kaggle.com/models/bronteli/attention-swin-u-net-with-focal-modulation-asufm`
  returns HTTP 404; Kaggle API `/get` returns HTTP 403 (`Permission 'models.get' was denied`),
  and model list/search returns 0 results. No NDWS score exists; see
  [`asufm_eval.json`](asufm_eval.json).
- **M4 eitanlebras U-Net — original still unavailable, skipped.** Hugging Face API
  `https://huggingface.co/api/models/eitanlebras/fire-spread-forecast-v1-small` returns
  HTTP 401; author listing exposes only `eitanlebras/ghosttrap-qwen2vl-2b-invariance` and HF
  search finds no `fire-spread-forecast` repo. SFSU U-Net at `data/vision/sfsu_unet` is the
  only working U-Net proxy: 3-seed mean PR-AUC all .3508 / spread .2551 on the NDWS test
  split (**external dataset, not PS1/CAL01 evidence**; [`ndws_eval.json`](ndws_eval.json)).
- **FirePFN — weights obtainable, no adapter, never scored.** `LUHAI/FirePFN` is public and
  ungated with `fire-pfn.ckpt` (223,007,524 B) and `fire-pfn-regressor.ckpt` (239,826,178 B),
  BSD-3-Clause plus OpenMDW-1.1 for the frozen Kumo-Tabular encoder; code BSD-3-Clause. It is
  a tabular in-context classifier on numeric feature rows (up to 200 features; requires
  Linux + CUDA/Triton, no CPU), not a 16-channel/12-hour raster model. NDWS/PS1 inputs are
  64x64 raster stacks, so no adapter was added and it was not run.
- **Wildfire-FM — rejection verified, stays skipped.** The recorded zero-shot older-CAL01
  blend rejection matches `docs/ps1_blackout/README.md` and `AUDIT.md`: w0 .520/.650,
  w.1 .444/.608, w.5 .268/.414, w1 .128/.216 (new3/new6; bar +.02). Weights are not in the
  repo (`app/ps1/mm/wfm_adapter.py` needs `FIRELINE_SOTA_WEIGHTS`; HF
  `RAI-Lab/Wildfire-FM` is MIT with five external seeded checkpoints). Not retrained.

Compact GPU U-Net detail (`app/vision/unet_train.py`; 320,081 parameters, channels 16/32/64,
bottleneck 64, 12 epochs, batch 64, AdamW lr 1e-3, weighted BCE with unknown -1 ignored and fire
weight x3): only the train split was used for fitting; best epoch selected on eval `pr_auc_all`;
the untouched test split was scored once after selection. Preprocessing used the supplied
training-split `training_statistics.json`. CUDA inputs were cached as float16
(`input_cache: cuda_float16_device_cache`) to avoid re-reading the zip each epoch.

- **Seed 0** (`ndws_train_eval.json`): best epoch 9, eval PR-AUC all 0.2863 / spread 0.2328;
  test PR-AUC all 0.3601 / spread 0.2660, Brier all 0.010814 / spread 0.008579. Runtime
  185.734 s total (training 173.032 s including 29.792 s cache build, test evaluation 9.59 s).
- **Seed 1** (`ndws_train_eval_seed1.json`): best epoch 12, eval PR-AUC all 0.2856 / spread
  0.2346; test PR-AUC all 0.3505 / spread 0.2665, Brier all 0.011058 / spread 0.008871. Runtime
  182.371 s total (training 170.266 s including 28.422 s cache build, test evaluation 9.343 s).
- **Comparison**: both GPU compact seeds beat persistence; seed0 exceeds all three supplied
  SFSU seeds on both PR-AUC metrics; seed1 exceeds supplied SFSU spread PR-AUC and is slightly
  below SFSU seed0/seed2 on PR-AUC all (0.3505 vs 0.3549/0.3509), so the result is a positive
  external benchmark result with a mixed seed-1 all-cell comparison, not a PS1 claim.
- **Calibration**: not added — eval was used for epoch/model selection, so no genuinely
  separate validation calibration split was available without risking selection leakage.

MODIS Nilgiris check (cutoff `2025-06-01T00:00:00Z`): selected
`MOD13Q1.A2025129.h25v07.061.2025148083802` (acquired 2025-05-09, available 2025-05-28),
98x129 grid EPSG:32643, 12,642/12,642 valid cells, NDVI mean 0.71329, EVI mean 0.38549,
`no_leakage_past_cutoff: true`. **Vegetation/fuel context only; not fire detection and not
10-minute fire state.**

MODIS Nilgiris series (cutoff `2026-05-01T00:00:00Z`): 319/319 manifest items available (0
rejected after cutoff), acquisition range 2011-12-19..2025-12-19, grid 98x129 EPSG:32643.
NDVI mean of per-item means 0.60023, latest item mean 0.67203; EVI mean of per-item means
0.36492, latest 0.37177; per-cell descriptive z-score anomalies and uncertainty flags included;
`no_leakage_past_cutoff: true`. FIRMS/fire-label comparison is `unavailable` because no FIRMS
or fire-label files are present under `data/` (no labels or causes invented). Runtime 21.39 s.
**Vegetation/fuel context only; not fire detection, not 10-minute fire state, not PS1 CAL01 evidence.**

## Environment recorded in `ndws_eval.json` (SFSU weights, CPU)

Python 3.13.12, Windows-11-10.0.26100-SP0, torch 2.11.0+cpu, numpy 2.4.4, scikit-learn 1.9.0,
safetensors 0.8.0, zarr 3.4.2, numcodecs 0.17.1, rasterio 1.5.2, pandas 3.0.1, scipy 1.17.1.

## Environment recorded in `ndws_train_eval.json` / `ndws_train_eval_seed1.json` (GPU)

`device=cuda`, `device_name=NVIDIA GeForce RTX 4060 Laptop GPU` (not the RTX 5060 mentioned in
project docs), torch 2.11.0+cu130, torch CUDA 13.0, cuDNN 91900, Python 3.13.12
(Windows-11-10.0.26100-SP0), numpy 2.5.3, numcodecs 0.17.1, safetensors 0.8.0. CUDA interpreter:
`C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe`; system Python and
`.venv` remain `torch 2.11.0+cpu`. `requirements.txt` was not edited for this GPU run.
Raw data and weights stay under git-ignored `data/vision/`; `git ls-files data` is empty.

Vision dependencies (pinned in the root `requirements.txt` by commit `007dd3c`, now on `main`, and installed in `.venv`):

```powershell
python -m pip install zarr==3.4.2 numcodecs==0.17.1 safetensors==0.8.0
```

- `app/vision/ndws.py` needs `numcodecs` (Blosc chunk decompression for the NDWS zarr zips).
- `app/vision/sfsu_unet.py` needs `safetensors` (loads the supplied SFSU U-Net seed weights).
- `zarr==3.4.2` is pinned for environment parity and recorded in `ndws_eval.json`; the NDWS reader itself reads zarr v2 chunks directly from the zip.

Optional-dependency skip check (CPU, pytest plugin autoload disabled, imports blocked to simulate
missing packages):

- Missing `numcodecs` -> `tests/test_vision/test_ndws.py` skipped (`33 passed, 1 skipped` module).
- Missing `rasterio` -> `tests/test_vision/test_modis.py` skipped (`30 passed, 1 skipped` module).
- Missing `torch` -> `tests/test_vision/test_unet.py`, `test_unet_train.py` and `test_r5_unet.py` skipped (`22 passed, 3 skipped` modules); `test_unet.py` also needs `safetensors`.
- Missing `torch` + `safetensors` + `rasterio` + `numcodecs` -> `13 passed, 5 skipped` modules (the remaining evidence, metrics and preprocessing tests need only numpy).

With `numcodecs`, `rasterio`, `safetensors` and `torch` present: `36 passed` in `tests/test_vision`.
