# Computer vision / satellite evidence plan (issue #18)

Status: **isolated NDWS evaluation, compact from-scratch U-Net baseline and MODIS
vegetation/fuel series implemented; not integrated into PS1 replay, API or UI.**
Written 23 December 2026 (updated for HEAD `1d34e7f`). Every number in this document produced by
`app/vision/` is **external dataset / synthetic-style demonstration, not PS1 CAL01 evidence**.

Label used on all outputs:

> `external dataset / synthetic-style demonstration, not PS1 CAL01 evidence`

Related files: [`app/vision/`](../app/vision/), [`tests/test_vision/`](../tests/test_vision/),
[`docs/vision/README.md`](vision/README.md), [`docs/vision/ndws_eval.json`](vision/ndws_eval.json),
[`docs/vision/modis_nilgiris_check.json`](vision/modis_nilgiris_check.json).

## 1. Purpose and scope

### Why this helps #18

Issue #18 asks whether satellite imagery can provide an **independent, evidence-labelled**
signal for (a) vegetation/fuel condition and (b) fire state, without pretending it is
real-time PS1 100 m / 10-minute data. This work starts that path in a separate package:

- establishes what imagery is actually cached on disk, with provider, resolution, time step,
  licence status and acquisition/availability latency;
- provides an offline reader for the cached external datasets;
- scores a reproducible NDWS external baseline (persistence + supplied SFSU U-Net weights)
  with fixed, unshuffled splits and explicit provenance;
- derives a per-cell vegetation/fuel evidence contract (`vision-evidence-v1`) with
  acquisition time, availability time, provenance and uncertainty flags, and rejects imagery
  that becomes available after a requested cutoff;
- keeps every output separate from PS1, CAL01, the orchestrator and the UI.

### Explicitly out of scope for this task

- No change to `app/ps1/**`, `app/api/**`, `app/ui/**`, `app/risk/**`, `app/data/**`,
  `app/crew/**`, `app/spread/**`, `requirements.txt`, existing tests or existing Markdown docs.
- No fusion into PS1 forecasts, no calibrated likelihood, no Bayesian/posterior fusion, no new
  PS1 features and no change to any CAL01 number.
- No real-time or operational claim. No satellite imagery is presented as fire truth.
- No live download in code or tests; everything runs from git-ignored `data/vision/`.
- No terrain inference from optical imagery: existing DEM files remain the only terrain source.
- No claim that MODIS NDVI/EVI can provide 10-minute fire-state evidence; it cannot.

## 2. Current verified state (23 Dec 2026)

| Item | Verified state | Evidence |
|---|---|---|
| M5 image reader | [`app/ps1/mm/m5_image.py`](../app/ps1/mm/m5_image.py) reads a PNG/JPG/TIFF to a 64x64 grayscale grid and writes `thermal_unit="fraction"` (fixed in `4258efb`), so readings are no longer dropped by [`clean.py`](../app/ps1/clean.py). It still assumes brighter = hotter, image covers the whole grid, and `event_step = 0` (`TODO: confirm`). | Code inspected; existing fixture test [`tests/test_ps1_input.py`](../tests/test_ps1_input.py) |
| Replay image input | [`app/ps1/replay.py`](../app/ps1/replay.py) takes no image files and does not import `app/ps1/mm/`. No image input is scored on CAL01. | Code inspected |
| Router / detector | [`app/ps1/mm/detector.py`](../app/ps1/mm/detector.py), [`router.py`](../app/ps1/mm/router.py) and [`registry.json`](../app/ps1/mm/registry.json) are experimental and not called by replay. M2 is a stored-CSV lookup; M3/M4 are `skip` (`weights unavailable` / `HF repo not found`); M6 has no matching plugin; `wfm_adapter.py` has a hardcoded Windows path to external weights. | [`app/ps1/mm/ARCHITECTURE.md`](../app/ps1/mm/ARCHITECTURE.md) |
| Satellite imagery in app | Before this task there was no `app/vision/` package and no satellite imagery input in replay, API or UI. | Repository inspection |
| UI | [`app/ui/build_map.py`](../app/ui/build_map.py) builds an offline map from replay output and has no imagery layer. | Code inspected |
| Cached external data | Git-ignored `data/vision/` now holds NDWS zarr zips, SFSU U-Net weights/statistics and Nilgiris MODIS MOD13Q1 NDVI/EVI GeoTIFFs (Section 3). `git ls-files data` is empty. | `git ls-files data`; file sizes listed below |
| This task | New isolated package `app/vision/` with readers, evidence contract, evaluation CLI, compact U-Net training CLI (`unet_train.py`) and MODIS multi-date series CLI; fixture tests in `tests/test_vision/`; outputs in `docs/vision/`. Nothing calls PS1. | [`app/vision/`](../app/vision/), [`tests/test_vision/`](../tests/test_vision/) |
| Training baseline + series | Compact U-Net trained from scratch **on GPU (CUDA)** on NDWS train (12 epochs, seeds 0 and 1, selected on eval, test scored once) -> `docs/vision/ndws_train_eval.json` and `docs/vision/ndws_train_eval_seed1.json`; MODIS Nilgiris multi-date series/anomalies (CPU) -> `docs/vision/modis_nilgiris_series.json`. No FIRMS/fire-label files are present under `data/`, so that comparison is reported `unavailable`. | [`app/vision/unet_train.py`](../app/vision/unet_train.py), [`app/vision/modis.py`](../app/vision/modis.py), outputs below |

Environment actually used for this task (verified): CPU evaluation/series ran with Python
3.13.12, `torch 2.11.0+cpu` (`torch.cuda.is_available() == False`), `numpy 2.4.4`,
`rasterio 1.5.2`, `scikit-learn 1.9.0`, `zarr 3.4.2`, `numcodecs 0.17.1`, `safetensors 0.8.0`.
The compact U-Net training runs used a separate CUDA-enabled venv
(`C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe`, outside the repo):
Python 3.13.12, `torch 2.11.0+cu130` (torch CUDA 13.0, cuDNN 91900), `numpy 2.5.3`,
`numcodecs 0.17.1`, `safetensors 0.8.0`, with `torch.cuda.is_available() == True` on
`NVIDIA GeForce RTX 4060 Laptop GPU` (nvidia-smi reports RTX 4060 Laptop GPU, 8,188 MiB, not the
RTX 5060 in project docs). The earlier 4-epoch CPU compact run is superseded by the GPU runs.
The three vision pins were added to the root `requirements.txt` by commit `007dd3c` and are
installed in the local `.venv`; the install line is kept for reproducing the environment
elsewhere:

```powershell
python -m pip install zarr==3.4.2 numcodecs==0.17.1 safetensors==0.8.0
```

- `app/vision/ndws.py` needs `numcodecs` (Blosc chunk decompression for the NDWS zarr zips).
- `app/vision/sfsu_unet.py` needs `safetensors` (loads the supplied SFSU U-Net seed weights).
- `zarr==3.4.2` is pinned for environment parity and recorded in
  [`ndws_eval.json`](vision/ndws_eval.json); the NDWS reader reads zarr v2 chunks directly from
  the zip.

## 3. Dataset inventory — files actually on disk (git-ignored `data/vision/`)

Licences marked `TODO: confirm` have not been verified against the primary terms page.
Cached files are never committed.

| Dataset | Provider / access | Size on disk | Native grid / resolution | Time step, task | Licence / terms | Can support PS1 100 m / 10-min tactical decision? |
|---|---|---|---|---|---|---|
| **Next Day Wildfire Spread (NDWS)** | Hugging Face `TheRootOf3/next-day-wildfire-spread`, Xarray conversion of Huot et al. (2022) Kaggle dataset. Readme: [`data/vision/ndws/README.md`](../data/vision/ndws/README.md) | `train.zarr.zip` 1,304,675,605 B; `eval.zarr.zip` 141,007,392 B; `test.zarr.zip` 132,430,651 B (~1.58 GB compressed). 18,545 tile-samples total (train 14,979; eval 1,877; test 1,689), 64x64x12 float32 features + `FireMask`; ~3.95 GB uncompressed. | 64x64 tiles at **1 km**, US-only, arbitrary x/y/time coordinates (no georeferencing). Features: `elevation, th, vs, tmmn, tmmx, sph, pr, pdsi, NDVI, population, erc, PrevFireMask`; target `FireMask` values in {-1 unknown, 0, 1}. | **Next day (24 h)**. Not a sub-daily product. | Dataset card says **CC BY 4.0**; original Kaggle terms `TODO: confirm`. | **No.** US-only, 1 km, 24 h, no georeferencing, labels are satellite detections. Useful only as an external benchmark for a next-day spread model. |
| **SFSU NDWS U-Net weights** | Hugging Face `sfsu-wildfire-spread/ndws-next-day-fire-spread` (MIT); code at `Tieahapani/Wildfire-Spread-Prediction-DeepLearning`. Readme: [`data/vision/sfsu_unet/README.md`](../data/vision/sfsu_unet/README.md) | `unet/seed{0,1,2}.safetensors` 7,739,956 B each; `unet/unet.yaml` (in_ch 13, enc [32,64,128], bottleneck 256, dropout 0.1, 1,929,889 params); `training_statistics.json`; `mlp/` (48,257 params) and `logreg/` (118 params) configs/weights. | Consumes NDWS 64x64 tiles at **1 km**: 12 raw features -> 13 channels (wind direction sin/cos, log1p on `pr`/`population`, clip/z-score, PrevFireMask as fire indicator). | **Next day (24 h)**. | **MIT** per model card; upstream repository `LICENSE` `TODO: confirm` | **No.** Same 1 km / US / 24 h mismatch as NDWS; not a PS1 tactical model. |
| **MODIS MOD13Q1 v061 Terra NDVI/EVI** | NASA LP DAAC product via Microsoft Planetary Computer STAC collection `modis-13Q1-061`. Manifest + GeoTIFFs under [`data/vision/modis13q1/nilgiris/manifest.json`](../data/vision/modis13q1/nilgiris/manifest.json) | 638 GeoTIFFs = 319 item IDs x {`250m_16_days_NDVI`, `250m_16_days_EVI`} in `manifest.json`; sample shape 432x680 int16 (clipped to Nilgiris box). Dates 2011-12-19 to 2025-12-19. Note: task notes said 312 items; disk currently has **319** (`TODO: confirm` expected archive list). | **250 m**, MODIS Sinusoidal CRS; raw int16 scale 0.0001, offset 0.0, nodata -3000. Reprojected in this task to the Nilgiris **1 km** grid (98x129, EPSG:32643). | **16-day optical composite**. Not fire-detection imagery; production/availability timestamp is encoded in the item ID (v061 items produced 2021+). | NASA open data, but exact terms/redistribution `TODO: confirm`; original MOD13Q1 Collection 6.1 user guide not attached in repo. | **No for 10-min fire state.** **Partial** for slow vegetation/fuel context (250 m, 16-day compostite, cloud/snow/quality bands not decoded in this task). |

Separate from downloaded data: candidate datasets in
[`human-facing/research/catalogs/DATASETS.md`](../human-facing/research/catalogs/DATASETS.md)
(Sentinel-2, HLS burn scars, D-Fire, FLAME 2/3, Pyro-SDIS, FIgLib, Sen2Fire, MCD64A1 burned area,
WildfireSpreadTS, etc.) are **not downloaded for this task** and are catalogued as candidates
only. No Sentinel-2, geostationary fire product or thermal imagery is on disk.

## 4. Candidate models — availability, scale mismatch and verification

Verification labels used below: **actually run (23 Dec 2026)**, **code inspected**, **weights
on disk**, **README/card only**, **catalog/registry only**, **link checked HTTP 200 (23 Dec 2026)**.
Publisher scores are not claimed as verified unless reproduced here.

| Model / reference | Link | Input resolution and time step | Weights actually available? | Verified how | Fit to PS1 64x64 / 100 m / 10-min / offline? |
|---|---|---|---|---|---|
| **SFSU NDWS U-Net** (M4-adjacent baseline, 1,929,889 params) | [HF model card](https://huggingface.co/sfsu-wildfire-spread/ndws-next-day-fire-spread), [code](https://github.com/Tieahapani/Wildfire-Spread-Prediction-DeepLearning) | NDWS 64x64 tiles, 1 km, 13 channels, next-day (24 h) fire probability. | **Yes** — three seed `.safetensors` + yaml + training statistics on disk under `data/vision/sfsu_unet/`. | **Actually run** on NDWS test split this task (`docs/vision/ndws_eval.json`); architecture and preprocessing re-implemented from upstream **code-inspected** source; 3-seed mean PR-AUC 0.3508 / spread 0.2551 reproduces README published mean 0.351 / 0.255 (README-only comparison). | **No** for PS1 tactical: 1 km, US-only, 24 h, every tile contains fire today. Useful only as a reproduced external baseline. |
| **R5 U-Net** (`mcybar/ndws-wildfire-spread`, five copies averaged) | [repo](https://github.com/mcybar/ndws-wildfire-spread), MIT | NDWS, 12 layers, 1 km; next-day fire probability | Yes, `app/vision/weights/r5/` | **Yes**: PR-AUC 0.3736 all, 0.2834 spread (`docs/vision/r5_eval.json`) | No: next-day, 1 km, US; shown as separate evidence |
| **ASUFM / M3** (Swin U-Net + attention + focal modulation) | [DOI 10.1109/CAI59869.2024.00278](https://doi.org/10.1109/CAI59869.2024.00278), [repo](https://github.com/bronteee/fire-asufm) | NDWS/North America 1 km next-day fire mask (paper abstract says North America expanded dataset 2012-2023); repo config uses 64x64, 12 channels. | **Not obtainable (24 Dec 2026).** Repo is Apache-2.0 code only: GitHub API tree/releases show no checkpoint files and `releases=[]`. README's Kaggle model link returns HTTP 404; Kaggle API `/get` returns HTTP 403 (`Permission 'models.get' was denied`), owner/search listing returns 0 results. | GitHub API tree/releases, Kaggle page/API and HF search checked 24 Dec 2026; code inspected; see [`vision/asufm_eval.json`](vision/asufm_eval.json). | **Not run / no score.** Same 1 km 24 h mismatch; no weights used. |
| **eitanlebras U-Net / M4** | [HF API eitanlebras/fire-spread-forecast-v1-small](https://huggingface.co/api/models/eitanlebras/fire-spread-forecast-v1-small) | Catalog describes a ~1.94M U-Net daily spread forecast on HF. | **Original still unavailable (24 Dec 2026):** HF API returns HTTP 401; author listing exposes only `eitanlebras/ghosttrap-qwen2vl-2b-invariance`; HF search finds no `fire-spread-forecast` repo. SFSU U-Net at `data/vision/sfsu_unet` is the only working U-Net proxy. | HF API checked 24 Dec 2026; SFSU proxy actually run on NDWS test split: 3-seed mean PR-AUC all .3508 / spread .2551 (**external dataset, not PS1/CAL01 evidence**; [`vision/ndws_eval.json`](vision/ndws_eval.json)). | **Not run as M4.** Daily scale mismatch regardless. |
| **Wildfire-FM** | [HF RAI-Lab/Wildfire-FM](https://huggingface.co/RAI-Lab/Wildfire-FM) | [Adapter docstring](../app/ps1/mm/wfm_adapter.py) says 12-hour occupancy, ~5 km cells, 16 fixed channels, California; catalog says 12 h / 16 channels. | **Weights not in repo.** HF repo is MIT with five seeded checkpoints external; adapter reads `FIRELINE_SOTA_WEIGHTS`. | Adapter **code inspected**; recorded zero-shot rejection on older CAL01 blend verified in `docs/ps1_blackout/README.md` and `AUDIT.md`: w0 .520/.650, w.1 .444/.608, w.5 .268/.414, w1 .128/.216 (new3/new6; bar +.02). HF link HTTP 200 on 24 Dec 2026; not retrained. | **No / rejected.** 5 km and 12 h scale mismatch; fixed 16-channel contract does not match our inputs. |
| **FirePFN** | [HF LUHAI/FirePFN](https://huggingface.co/LUHAI/FirePFN), [GitHub LUH-AI/FirePFN](https://github.com/LUH-AI/FirePFN), [arXiv:2612.05628](https://arxiv.org/abs/2612.05628) | **Tabular** in-context classifier (synthetic-table pretraining, 55.7M params, numeric rows up to 200 features), requires Linux + CUDA/Triton; not a 16-channel/12-hour satellite raster model. | **Publicly obtainable (24 Dec 2026):** HF repo is ungated with `fire-pfn.ckpt` 223,007,524 B and `fire-pfn-regressor.ckpt` 239,826,178 B; BSD-3-Clause plus OpenMDW-1.1 for frozen Kumo-Tabular encoder; code BSD-3-Clause. | HF API/tree and model card verified 24 Dec 2026; code/licence inspected; no adapter added because NDWS/PS1 inputs are 64x64 raster stacks, not tabular rows; not run. | **Not a CV raster model.** At most a tabular classifier; no 100 m / 10-min imagery capability. |
| **M7 ResNet18-UNet** (PS1 neural spread experiment) | [`app/ps1/neural_spread/`](../app/ps1/neural_spread/), status in [`AUDIT.md`](team/AUDIT.md) | PS1-like synthetic spread experiment; held-out synthetic fires only. | In repo but **not part of this evidence path**; absent from registry/replay. | Docs/code status inspected; not reused or modified here. | **Out of scope.** Not satellite/CV evidence; not used for #18. |
| **Smoke/fire detection (YOLO, D-Fire, Pyro-SDIS, FIgLib, Sentinel-2 active fire, etc.)** | Catalog rows DS-17 to DS-27 in [`DATASETS.md`](../human-facing/research/catalogs/DATASETS.md) | Camera/drone/Sentinel-2 tasks; varied resolutions and revisit; no cached data in `data/vision/`. | None downloaded here. | Catalog only. | **Not verified / not run.** Potential future fire-state sources, but none is a 10-minute Nilgiris product on disk. |

## 5. Architecture, integration points and fallback behaviour

### Implemented isolated evidence path (this task)

```
data/vision/ndws/data/*.zarr.zip
        |  app/vision/ndws.py (zip-prefix aware zarr v2 reader, ignores __MACOSX, fixed splits)
        v
app/vision/sfsu_preprocessing.py + sfsu_unet.py -> app/vision/metrics.py
        |  app/vision/ndws_eval.py        app/vision/unet_train.py
        v                                 v
docs/vision/ndws_eval.json        docs/vision/ndws_train_eval.json
(persistence + SFSU seeds)        (compact U-Net from scratch: train -> eval -> test once)

data/vision/modis13q1/nilgiris/{manifest.json,*.tif}
        |  app/vision/modis.py (scale/nodata, Sinusoidal -> Nilgiris 1 km grid,
        |                      acquisition/availability times, cutoff rejection)
        v
app/vision/evidence.py (vision-evidence-v1 per-cell contract)
        |  app/vision/modis.py CLI (single check or --series)
        v
docs/vision/modis_nilgiris_check.json   (vegetation/fuel context only)
docs/vision/modis_nilgiris_series.json  (multi-date context + anomalies, context only)
```

Module roles:

- [`app/vision/ndws.py`](../app/vision/ndws.py): reads zarr v2 splits directly from zip with a
  top-level `<split>.zarr/` prefix, ignoring `__MACOSX`; exposes 12 features + `PrevFireMask`
  and `FireMask` 64x64 tiles in fixed stored order (no shuffle across split boundaries).
- [`app/vision/sfsu_preprocessing.py`](../app/vision/sfsu_preprocessing.py) and
  [`app/vision/sfsu_unet.py`](../app/vision/sfsu_unet.py): exact MIT-licensed SFSU U-Net
  architecture, missing-value/log/clip/z-score cleaning, 13-channel stack and safetensors
  loader. Imported only by the vision evaluator.
- [`app/vision/metrics.py`](../app/vision/metrics.py): PR-AUC (step-wise average precision,
  ties grouped), Brier score, spread-only region (`PrevFireMask == 0`, unknown excluded),
  per-tile counts and unknown-label handling.
- [`app/vision/modis.py`](../app/vision/modis.py): reads manifest + GeoTIFFs, masks -3000,
  scales by 0.0001, reprojects Sinusoidal to the Nilgiris 1 km grid using
  `app/data/patches.py::PATCHES["nilgiris"]` and `app/data/dataset.py::frame` read-only, keeps
  `acquisition_time` (composite date) and `available_time` (v061 production timestamp from item
  ID, fallback composite end), and rejects items whose `available_time` is after the cutoff.
- [`app/vision/evidence.py`](../app/vision/evidence.py): `vision-evidence-v1` contract
  (documented docstrings + validation). Each record carries `external_dataset_only: true`,
  `not_ps1_data: true`, `fire_state_capable: false`, `supports_10min_fire_state: false`,
  separate `acquisition_time` / `available_time` / `cutoff`, provenance, grid descriptor,
  uncertainty summary, per-cell `{cell_id, row, col, ndvi, evi, valid, flags}` and a disclaimer.
  Cell IDs are local `r####c####` grid coordinates, never PS1 `C####` IDs.
- [`app/vision/ndws_eval.py`](../app/vision/ndws_eval.py): evaluation CLI writing
  [`docs/vision/ndws_eval.json`](vision/ndws_eval.json).
- [`app/vision/unet_train.py`](../app/vision/unet_train.py): trains a compact U-Net from
  scratch on NDWS train (all 14,979 tiles in stored order, chunk-aligned batch iteration),
  selects epochs on eval PR-AUC, scores test once after checkpoint selection, and writes
  [`docs/vision/ndws_train_eval.json`](vision/ndws_train_eval.json). Preprocessing statistics
  come only from the supplied training-split `training_statistics.json`; test labels are never
  used for fitting or selection.
- `app/vision/modis.py --series`: reads all items available at cutoff, builds per-item means and
  per-cell NDVI/EVI mean/std/latest plus descriptive z-score anomalies and uncertainty flags
  ([`docs/vision/modis_nilgiris_series.json`](vision/modis_nilgiris_series.json)); reports
  FIRMS/fire-label comparison `unavailable` because no label files are present.

No module in `app/vision/` imports `app.ps1`, `app.api`, `app.ui`, `app.risk`, `app.crew` or
`app.spread`. The only repository reuse is reading `app/config.py`, `app/data/patches.py` and
`app/data/dataset.py::frame` for grid geometry.

### Integration points (proposed only — none implemented here)

- **M5 image-to-grid -> `adapt.py` / `clean.py` -> `forecast.predict_snapshot` / `replay.py`**
  ([`app/ps1/mm/m5_image.py`](../app/ps1/mm/m5_image.py)): M5 already emits `fraction` rows that
  survive cleaning, but replay does not accept image files. Any future wiring must preserve the
  existing fallback to the baseline/physics forecast when imagery is absent.
- **Issue boundaries**: #17 owns map rendering (no imagery layer yet), #22 owns read-only stage
  APIs, #19 owns patch/grid data (this task only reads its grid helper), #14 owns PS1 forecast
  weights and CAL01 numbers. #18 evidence must stay separate until a documented gate passes.
- **Possible future use of vegetation evidence**: an advisory pre-fire fuel/vegetation context
  layer or feature, only after checking calibration and held-out value on local data. It cannot
  directly represent active fire.
- **Possible future fire-state evidence**: requires a thermal/fire product or detector with
  measured latency/revisit (e.g. geostationary fire product, VIIRS overpass cache, Sentinel-2
  active fire with cloud/quality handling). No such product is cached in `data/vision/` today.

### Fallback behaviour (required contract for any future integration)

| Condition | Behaviour |
|---|---|
| Imagery not present / file missing | Return `status="unavailable"` with a reason and flag; do **not** substitute zeros, clear ground or a synthetic observation. PS1 uses its existing baseline/physics fallback unchanged. |
| Unreadable / corrupt file or bad manifest entry | Raise/report a typed error (`FileNotFoundError`, `ValueError`); caller drops the evidence item with a warning; baseline predictions continue. |
| `available_time > cutoff` (future leakage) | Reject (`FutureImageryError` in `evidence.py`, enforced by `modis.select_available` and `read_item`). Never silently clamp timestamps. |
| Missing/unknown `available_time` | Treat as unavailable for cutoff-limited use; `TODO: confirm` how to derive it for new products. |
| Schema/precision validation fails (NaN-only, wrong shape, missing provenance, uncalibrated flag claimed as probability) | Reject via `validate_evidence`; do not feed into any decision. |
| Calibration held-out value not demonstrated | Keep evidence advisory/off and keep the existing baseline as the fallback; record a negative result. |

## 6. Phased implementation plan

### Phase 0 — Plan + isolated package scaffolding (done, this task)

- **Files**: [`docs/COMPUTER_VISION_PLAN.md`](COMPUTER_VISION_PLAN.md), [`app/vision/__init__.py`](../app/vision/__init__.py), this inventory, [`tests/test_vision/`](../tests/test_vision/).
- **Inputs/outputs**: no raw data read at import; outputs are documentation and fixtures only.
- **Acceptance**: plan contains all nine #18-comment sections; local links resolve; no file outside allowed ownership changed; `git ls-files data` empty.
- **Tests**: link check (local paths) and `pytest tests/test_vision -q`.
- **M5 note**: the previously requested Phase 0 "fix/verify M5 unit handling + fixture test" is already present from commit `4258efb` (`thermal_unit="fraction"`, fixture test in [`tests/test_ps1_input.py`](../tests/test_ps1_input.py)); verified by inspection, not duplicated or modified here. M5 assumptions (brighter = hotter, whole-grid coverage, step 0) remain `TODO: confirm`.
- **Must NOT claim**: that image input is wired into replay or scored; that M5 brightness is thermal truth; that the trained M5 works (it failed its false-fire rule, see [`vision/m5_gate_eval.json`](vision/m5_gate_eval.json)).

### Phase 1 — External NDWS baseline evaluation (done, this task)

- **Files**: [`app/vision/ndws.py`](../app/vision/ndws.py), [`sfsu_preprocessing.py`](../app/vision/sfsu_preprocessing.py), [`sfsu_unet.py`](../app/vision/sfsu_unet.py), [`metrics.py`](../app/vision/metrics.py), [`ndws_eval.py`](../app/vision/ndws_eval.py).
- **Inputs**: `data/vision/ndws/data/test.zarr.zip`, `data/vision/sfsu_unet/{unet/unet.yaml,unet/seed*.safetensors,training_statistics.json}`.
- **Outputs**: [`docs/vision/ndws_eval.json`](vision/ndws_eval.json) with persistence + three supplied SFSU U-Net seeds, labels `external_dataset_only: true`, `not_ps1_data: true`, `dataset: "Next Day Wildfire Spread"`, `resolution_m: 1000`, `time_step_hours: 24`, positive counts, per-tile counts, device/torch/library versions, seeds, runtime and provenance.
- **Actual run (23 Dec 2026, CPU)**: NDWS test split, 1,689 tiles, 6,727,699 valid cells, 84,331 next-day positives, 60,758 spread positives. Persistence PR-AUC all 0.1065 / spread 0.0092, Brier 0.015269 / 0.009221. SFSU U-Net: seed0 0.3549 / 0.2653 (Brier 0.011512 / 0.009219); seed1 0.3466 / 0.2442 (0.011387 / 0.009240); seed2 0.3509 / 0.2558 (0.013221 / 0.010731). 3-seed mean PR-AUC 0.3508 / 0.2551. Runtime 68.084 s for persistence + 3 seeds on CPU.
- **Acceptance**: command exits 0 and writes the JSON; metrics reproduce the published scale of the supplied baseline (3-seed mean 0.3508 vs README 0.351; spread 0.2551 vs 0.255); unknown labels (`-1`) excluded from metrics; per-tile counts sum to dataset counts.
- **Tests**: [`tests/test_vision/test_ndws.py`](../tests/test_vision/test_ndws.py) (zip prefix, `__MACOSX`, fixed unshuffled order, Blosc chunks); [`test_metrics.py`](../tests/test_vision/test_metrics.py) (PR-AUC ties/perfect/undefined, Brier, unknown/spread masks, per-tile counts); [`test_sfsu_preprocessing.py`](../tests/test_vision/test_sfsu_preprocessing.py); [`test_unet.py`](../tests/test_vision/test_unet.py).
- **Must NOT claim**: PS1/CAL01 evidence; US tactical relevance; 10-minute fire state; that the supplied SFSU U-Net is trained here (its supplied weights were evaluated; the separate compact from-scratch model is Phase 1b); that NDWS splits are temporal/geographic held-out (README says random splits).
- **Command**: `python -m app.vision.ndws_eval --ndws-dir data/vision/ndws/data --weights-dir data/vision/sfsu_unet --out docs/vision/ndws_eval.json`

### Phase 1b — Compact U-Net trained from scratch on NDWS (done, this task)

- **Files**: [`app/vision/unet_train.py`](../app/vision/unet_train.py), [`tests/test_vision/test_unet_train.py`](../tests/test_vision/test_unet_train.py).
- **Inputs**: `data/vision/ndws/data/{train,eval,test}.zarr.zip`, `data/vision/sfsu_unet/training_statistics.json` (training-split statistics), `docs/vision/ndws_eval.json` baselines (verified identical test-split counts before reuse).
- **Outputs**: [`docs/vision/ndws_train_eval.json`](vision/ndws_train_eval.json) (seed 0) and [`docs/vision/ndws_train_eval_seed1.json`](vision/ndws_train_eval_seed1.json) (seed 1) with labels `external_dataset_only: true`, `not_ps1_data: true`, `not_ps1_cal01_evidence: true`, `dataset: "Next Day Wildfire Spread"`, `resolution_m: 1000`, `time_step_hours: 24`; epoch history, config, seeds, device, runtime, per-tile aggregates and persistence/SFSU-seed baselines.
- **Config actually run**: compact U-Net 320,081 parameters, enc channels [16,32,64], bottleneck 64, dropout 0.1, 12 epochs, batch 64, AdamW lr 1e-3, weight decay 0.01, cosine scheduler, weighted BCE with unknown label -1 ignored and fire weight x3, seeds 0 and 1, device `cuda` (`NVIDIA GeForce RTX 4060 Laptop GPU`), input cache `cuda_float16_device_cache`. Train 14,979 tiles -> eval 1,877 tiles (selected `pr_auc_all`) -> test 1,689 tiles scored once after selection. No test labels used for training, early stopping, checkpoint selection or preprocessing statistics; weights kept in memory only (none saved/committed).
- **Actual GPU runs (23 Dec 2026; `torch 2.11.0+cu130`, CUDA 13.0, cuDNN 91900, Python 3.13.12)**:
  - **Seed 0** (`ndws_train_eval.json`): best epoch 9, eval PR-AUC all 0.2863 / spread 0.2328; test **PR-AUC all 0.3601, spread 0.2660, Brier all 0.010814, spread 0.008579**; runtime 185.734 s (training 173.032 s including 29.792 s cache build, test evaluation 9.59 s). Test counts: 1,689 tiles, 6,727,699 valid cells, 84,331 next-day positives, 60,758 spread positives.
  - **Seed 1** (`ndws_train_eval_seed1.json`): best epoch 12, eval PR-AUC all 0.2856 / spread 0.2346; test **PR-AUC all 0.3505, spread 0.2665, Brier all 0.011058, spread 0.008871**; runtime 182.371 s (training 170.266 s including 28.422 s cache build, test evaluation 9.343 s).
  - **Comparison on identical test split**: persistence 0.1065 / 0.0092; SFSU seeds 0.3549/0.2653, 0.3466/0.2442, 0.3509/0.2558. Compact seed0 exceeds persistence and all supplied SFSU seeds on both PR-AUC metrics; compact seed1 exceeds persistence and supplied SFSU spread PR-AUC, and is slightly below SFSU seed0/seed2 on PR-AUC all (0.3505 vs 0.3549/0.3509). Positive external benchmark overall with a mixed seed-1 all-cell comparison; not a PS1 claim.
- **Calibration**: not added — eval was used for epoch/model selection, so no genuinely separate validation calibration split was available without selection leakage.
- **Acceptance**: command exits 0; JSON records `device=cuda`, `device_name`, torch/CUDA/Python versions, exact command, runtime, per-epoch eval metrics, best epoch, test metrics, baselines and labels; baseline split counts verified; test scored once after selection.
- **Tests**: `test_unet_train.py` (weighted BCE ignores -1 and upweights fire; chunk-aligned sequential batches and 13 channels; train step changes parameters and stays finite; probability shape/range; raw preprocessing shape; device input cache/cached batches/predict_cached); existing `test_unet.py` and `test_sfsu_preprocessing.py`.
- **Must NOT claim**: PS1/CAL01 or real-fire evidence; that RTX 5060 was used (actual CUDA device was RTX 4060 Laptop GPU); that 12 epochs/2 seeds is a tuned benchmark; that NDWS random splits are temporal/spatial held-out.
- **Command** (executed with `C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe` because `python`/`.venv` here are CPU-only): `python -m app.vision.unet_train --ndws-dir data/vision/ndws/data --stats data/vision/sfsu_unet/training_statistics.json --baseline-json docs/vision/ndws_eval.json --out docs/vision/ndws_train_eval.json --epochs 12 --device cuda`; seed 1 adds `--out docs/vision/ndws_train_eval_seed1.json --seed 1`.

### Phase 2 — MODIS vegetation/fuel evidence contract + Nilgiris reader (done, this task)

- **Files**: [`app/vision/modis.py`](../app/vision/modis.py), [`app/vision/evidence.py`](../app/vision/evidence.py).
- **Inputs**: `data/vision/modis13q1/nilgiris/{manifest.json,*.tif}`, read-only grid geometry from `app/data/patches.py` and `app/data/dataset.py::frame`.
- **Outputs**: [`docs/vision/modis_nilgiris_check.json`](vision/modis_nilgiris_check.json), a validated `vision-evidence-v1` record with per-cell NDVI/EVI on the 98x129 EPSG:32643 1 km grid, acquisition/available/cutoff timestamps, provenance, uncertainty flags and explicit non-fire labels.
- **Actual check (cutoff `2025-06-01T00:00:00Z`)**: 319 items in manifest, 312 available at cutoff, 7 rejected as future; selected `MOD13Q1.A2025129.h25v07.061.2025148083802`, acquired `2025-05-09T00:00:00Z`, available `2025-05-28T08:38:02Z`, `no_leakage_past_cutoff: true`; 12,642 valid cells (fraction 1.0), NDVI mean 0.71329, EVI mean 0.38549; runtime ~2.0 s.
- **Acceptance**: cutoff rejects future `available_time`; scale 0.0001 and nodata -3000 applied; Sinusoidal -> EPSG:32643 reprojection uses the Nilgiris frame; manifest acquisition/availability times preserved; output validates against the evidence contract and is labelled `vegetation_fuel_context`, `fire_detection_capable: false`, `can_support_10min_fire_state: false`.
- **Series run (cutoff `2026-05-01T00:00:00Z`)**: 319/319 manifest items available, 0 rejected after cutoff; acquisition range 2011-12-19..2025-12-19; grid 98x129 EPSG:32643; NDVI mean of item means 0.60023, latest item mean 0.67203; EVI mean 0.36492, latest 0.37177; per-cell descriptive z-score anomalies, history/stability flags, `no_leakage_past_cutoff: true`; runtime 21.39 s. FIRMS/fire-label comparison is `unavailable` (no FIRMS/fire-label files present under `data/`; no labels/causes invented). Output [`docs/vision/modis_nilgiris_series.json`](vision/modis_nilgiris_series.json), labels `vegetation_fuel_context`, `fire_detection_capable: false`, `supports_10min_fire_state: false`, `not_ps1_cal01_evidence: true`.
- **Tests**: [`tests/test_vision/test_modis.py`](../tests/test_vision/test_modis.py) (production timestamp parsing, cutoff rejection, scale/nodata/reprojection, contract labels, series cutoff filtering, per-cell anomaly/flag contract, FIRMS-unavailable report); [`test_evidence.py`](../tests/test_vision/test_evidence.py) (contract shape, flags, missing data, cutoff violation, validation failures).
- **Must NOT claim**: fire detection; cloud-free quality (MOD13Q1 pixel-reliability/VI-quality bands are not decoded yet); 10-minute or real-time imagery; that `available_time` is always the production timestamp for other collections; that anomaly z-scores are calibrated probabilities.
- **Commands**: `python -m app.vision.modis --modis-dir data/vision/modis13q1/nilgiris --cutoff 2025-06-01T00:00:00Z --out docs/vision/modis_nilgiris_check.json` and `python -m app.vision.modis --modis-dir data/vision/modis13q1/nilgiris --series --cutoff 2026-05-01T00:00:00Z --out docs/vision/modis_nilgiris_series.json`

### Phase 3 — Fire-state evidence + calibrated likelihood (not started; gated)

- **Prerequisite**: choose and cache a **thermal/fire** product with measured revisit and
  acquisition-to-availability latency over Nilgiris, plus at least one historically replayable
  patch/event and temporally/spatially valid comparison labels (FIRMS/CAL01 where valid). Do not
  use NDVI/EVI as fire labels.
- **Files to add (future)**: e.g. `app/vision/fire_product.py`, `app/vision/calibration.py`,
  `tests/test_vision/test_fire_product.py`, output under `docs/vision/*.json`.
- **Inputs/outputs**: image/fire detections with separate acquisition/available times -> per-cell
  evidence -> calibrated likelihood on held-out periods -> report coverage, false positives,
  false negatives, latency and uncertainty.
- **Acceptance**: pre-declared metric and held-out split agreed before fitting; calibration
  checks (reliability/Brier skill vs no-skill baseline) pass; no temporal leakage; comparison
  includes any existing baseline; if no gain, record a negative result and stop.
- **Must NOT claim**: real-time coverage without measured latency/revisit; image detections as
  truth; that an uncalibrated detector score is a probability.

### Phase 4 — PS1 integration (not started; outside this task's ownership)

- **Prerequisite**: Phase 3 passes; separate issue/approval; do not edit `app/ps1/**` from a
  vision task.
- **Files (future)**: `app/ps1/mm/m5_image.py` only if fixing M5 assumptions; adapter from
  evidence contract to optional replay input; tests for absent/unreadable/late/unknown imagery
  showing the existing physical/tabular fallback still runs unchanged.
- **Acceptance**: existing CAL01 numbers unchanged when imagery absent; fallback path explicit
  in output metadata; any new score labelled with its dataset and split; tests cover missing,
  corrupt, future-dated and unvalidated evidence.
- **Must NOT claim**: operational dispatch; post-fusion posterior until likelihood is
  calibrated and held-out evaluation shows value; PS1 image input scored before it exists.

## 7. Evidence and safety gates

1. **No real-time claims without latency/revisit evidence.** NDWS is next-day 1 km US-only;
   MODIS MOD13Q1 is a 16-day 250 m composite; neither supports a claim of real-time fire state.
2. **No mixing with CAL01/PS1.** Every JSON/CLI output carries
   `external_dataset_only: true`, `not_ps1_data: true`, and
   `external dataset / synthetic-style demonstration, not PS1 CAL01 evidence`.
   NDWS/SFSU metrics are never called PS1 or CAL01 scores.
3. **No future imagery.** `available_time <= cutoff` is enforced in `modis.select_available`,
   `modis.read_item` and `evidence.build_vegetation_evidence`/`validate_evidence`; acquisition
   time is preserved separately.
4. **Raw data stays outside Git.** `data/vision/` is under git-ignored `/data/`; no zarr zip,
   GeoTIFF, weight file or organizer archive is committed (`git ls-files data` empty).
5. **Evidence, not truth.** Image/vegetation indices are unflagged evidence with explicit
   uncertainty; unknown NDWS labels (`-1`) are excluded from metrics; no calibrated probability
   is attached to vegetation indices.
6. **No terrain inference from optical imagery.** Terrain comes only from existing DEM data.
7. **Baseline remains fallback.** Any later fusion must keep the existing PS1 baseline and
   physics fallback; missing/unreadable/unvalidated/late imagery must never silently alter a
   forecast or default to a reassuring value.
8. **Advisory only.** All outputs are research scenarios/advisory evidence, not operational
   dispatch or safety-of-life decisions.
9. **Offline and reproducible.** Tests use synthetic fixtures only (no network, no full data
   dependency) and skip cleanly if optional libraries are absent. Verified with pytest plugin
   autoload disabled and imports blocked: missing `numcodecs` skips `test_ndws.py` (33 passed,
   1 skipped); missing `rasterio` skips `test_modis.py` (30 passed, 1 skipped); missing `torch`
   skips `test_unet.py`, `test_unet_train.py` and `test_r5_unet.py` (22 passed, 3 skipped;
   `test_unet.py` also needs `safetensors`); blocking all four leaves `13 passed, 5 skipped`
   modules. With optional deps installed: `36 passed`.

## 8. Open questions / `TODO: confirm`

- `TODO: confirm` licence/terms and attribution text for MODIS MOD13Q1 Collection 6.1 and for
  the original NDWS Kaggle release (Hugging Face card says CC BY 4.0; upstream MIT license file
  for SFSU code not read here).
- `TODO: confirm` whether MODIS v061 item-ID production timestamps are the right
  `available_time` basis for every use, or whether composite end time should also be recorded as
  a lower-bound availability; currently `max(production_time, acquisition_time)` is used with
  composite-end fallback.
- `TODO: confirm` why task notes said 312 MOD13Q1 items while disk has 319 item IDs / 638 files.
- `TODO: confirm` MOD13Q1 `pixel_reliability` / `VI_quality` bands are not in the cached
  GeoTIFFs; decoding/acquiring quality layers is open work before trusting NDVI/EVI for fires.
- `TODO: confirm` which historically replayable Nilgiris event/patch and which
  thermal/fire product (geostationary, VIIRS/FIRMS overpass cache, Sentinel-2 active fire) to use
  for Phase 3, including measured revision/revisit and latency.
- `TODO: confirm` M5 assumptions: brighter = hotter, image covers the whole 64x64 grid,
  `event_step = 0`; and whether any PS1 scenario will ever supply imagery.
- `TODO: confirm` organizer scoring metric and whether known ignition cell may be used for blind
  scenarios (existing `docs/ps1_blackout/ORGANIZER_QUESTIONS.md` item, unchanged).
- `TODO: confirm` whether the project should pin/document a CUDA torch environment; system
  Python and `.venv` use `torch 2.11.0+cpu` (`cuda_available=False`), so the GPU runs used a
  separate temp venv `C:\Users\User\AppData\Local\Temp\opencode\venv_cuda` with
  `torch 2.11.0+cu130` on the actual `NVIDIA GeForce RTX 4060 Laptop GPU` (not RTX 5060).
  `requirements.txt` was not changed for this task.
- `TODO: confirm` whether a temporally/spatially matched FIRMS or other fire-label comparison
  should be added for the MODIS series later; currently no label files are present under `data/`
  and the series JSON reports `fires_comparison.status = "unavailable"`.
- Licence/terms check (24 Dec 2026): Wildfire-FM HF repo MIT (weights external), FirePFN
  BSD-3-Clause plus OpenMDW-1.1 for Kumo-Tabular encoder (weights public but not downloaded),
  ASUFM GitHub code Apache-2.0 (weights unavailable). `TODO: confirm` any future redistribution
  or caching; none was cached or used in this task.

## 9. Links and source verification

Local repository links (all paths verified to exist on 23 Dec 2026):

| Reference | Link | Verification label |
|---|---|---|
| Repository rules / onboarding | [`AGENTS.md`](../AGENTS.md), [`CLAUDE.md`](../CLAUDE.md), [`ONBOARDING.md`](team/ONBOARDING.md), [`AUDIT.md`](team/AUDIT.md), [`TODO.md`](team/TODO.md), [`ISSUE_STATUS.md`](team/ISSUE_STATUS.md) | files read |
| Docs index / history | [`docs/README.md`](README.md), [`docs/ARCHITECTURE_HISTORY.md`](ARCHITECTURE_HISTORY.md) | files read |
| Findings / limitations / catalogs | [`FINDINGS.md`](../human-facing/research/FINDINGS.md), [`LIMITATIONS.md`](../human-facing/research/LIMITATIONS.md), [`DATASETS.md`](../human-facing/research/catalogs/DATASETS.md), [`RESEARCH_REFERENCES.md`](../human-facing/research/catalogs/RESEARCH_REFERENCES.md) | files read |
| M5 / detector / router / registry | [`app/ps1/mm/ARCHITECTURE.md`](../app/ps1/mm/ARCHITECTURE.md), [`m5_image.py`](../app/ps1/mm/m5_image.py), [`detector.py`](../app/ps1/mm/detector.py), [`router.py`](../app/ps1/mm/router.py), [`registry.json`](../app/ps1/mm/registry.json), [`wfm_adapter.py`](../app/ps1/mm/wfm_adapter.py) | code/README inspected |
| Grid geometry (read-only) | [`app/data/patches.py`](../app/data/patches.py), [`app/data/dataset.py`](../app/data/dataset.py), [`app/config.py`](../app/config.py) | code inspected and used |
| Cached dataset readmes/manifest | [`ndws/README.md`](../data/vision/ndws/README.md), [`sfsu_unet/README.md`](../data/vision/sfsu_unet/README.md), [`modis manifest`](../data/vision/modis13q1/nilgiris/manifest.json) | files read on disk (git-ignored) |
| New vision modules | [`ndws.py`](../app/vision/ndws.py), [`modis.py`](../app/vision/modis.py), [`evidence.py`](../app/vision/evidence.py), [`metrics.py`](../app/vision/metrics.py), [`sfsu_preprocessing.py`](../app/vision/sfsu_preprocessing.py), [`sfsu_unet.py`](../app/vision/sfsu_unet.py), [`ndws_eval.py`](../app/vision/ndws_eval.py), [`unet_train.py`](../app/vision/unet_train.py) | created/tested/run this task |
| New outputs | [`docs/vision/ndws_eval.json`](vision/ndws_eval.json), [`docs/vision/ndws_train_eval.json`](vision/ndws_train_eval.json), [`docs/vision/ndws_train_eval_seed1.json`](vision/ndws_train_eval_seed1.json), [`docs/vision/modis_nilgiris_check.json`](vision/modis_nilgiris_check.json), [`docs/vision/modis_nilgiris_series.json`](vision/modis_nilgiris_series.json), [`docs/vision/README.md`](vision/README.md) | generated/validated this task |
| New tests | [`test_ndws.py`](../tests/test_vision/test_ndws.py), [`test_modis.py`](../tests/test_vision/test_modis.py), [`test_evidence.py`](../tests/test_vision/test_evidence.py), [`test_metrics.py`](../tests/test_vision/test_metrics.py), [`test_sfsu_preprocessing.py`](../tests/test_vision/test_sfsu_preprocessing.py), [`test_unet.py`](../tests/test_vision/test_unet.py), [`test_unet_train.py`](../tests/test_vision/test_unet_train.py) | executed this task |

External links (HTTP status checked 23 Dec 2026; no publisher score is claimed verified unless
noted):

| Source | Link | Verification label |
|---|---|---|
| NDWS dataset | [Hugging Face TheRootOf3/next-day-wildfire-spread](https://huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread) | link HTTP 200; files on disk + README read |
| NDWS paper | [Huot et al., arXiv:2112.02447](https://arxiv.org/abs/2112.02447) | link HTTP 200; metadata referenced in NDWS README (paper not read in full by this task) |
| SFSU U-Net model card | [huggingface.co/sfsu-wildfire-spread/ndws-next-day-fire-spread](https://huggingface.co/sfsu-wildfire-spread/ndws-next-day-fire-spread) | link HTTP 200; weights on disk + actually run here (3-seed mean matches card) |
| SFSU code | [Tieahapani/Wildfire-Spread-Prediction-DeepLearning](https://github.com/Tieahapani/Wildfire-Spread-Prediction-DeepLearning) | link HTTP 200; architecture/cleaning code inspected and re-implemented |
| MODIS MOD13Q1 collection | [Microsoft Planetary Computer modis-13Q1-061](https://planetarycomputer.microsoft.com/dataset/modis-13Q1-061) | link HTTP 200; manifest/GeoTIFFs on disk; reader run this task |
| ASUFM paper | [DOI 10.1109/CAI59869.2024.00278](https://doi.org/10.1109/CAI59869.2024.00278) | link checked HTTP 202 (publisher redirect); abstract-only via search snippet |
| ASUFM code | [bronteee/fire-asufm](https://github.com/bronteee/fire-asufm) | link HTTP 200; Apache-2.0, code only; Kaggle model link HTTP 404 and Kaggle API `/get` HTTP 403 checked 24 Dec 2026; weights not obtainable |
| Wildfire-FM | [RAI-Lab/Wildfire-FM](https://huggingface.co/RAI-Lab/Wildfire-FM) | link HTTP 200 and HF API HTTP 200 (MIT, five seeded checkpoints) checked 24 Dec 2026; weights not in repo; adapter code inspected; rejection scores verified in docs/ps1_blackout/README.md |
| FirePFN | [LUHAI/FirePFN](https://huggingface.co/LUHAI/FirePFN), [LUH-AI/FirePFN](https://github.com/LUH-AI/FirePFN), [arXiv:2612.05628](https://arxiv.org/abs/2612.05628) | HF API/tree HTTP 200 (ungated, ckpt 223,007,524 B, BSD-3-Clause + OpenMDW-1.1), GitHub API HTTP 200 checked 24 Dec 2026; tabular classifier, not run |
| M4 eitanlebras U-Net | [HF API eitanlebras/fire-spread-forecast-v1-small](https://huggingface.co/api/models/eitanlebras/fire-spread-forecast-v1-small) | HTTP 401 checked 24 Dec 2026; author listing only ghosttrap model; SFSU U-Net is only working proxy (NDWS 3-seed mean .3508/.2551, external dataset, not PS1/CAL01 evidence) |

All other candidate datasets/models (Sentinel-2 active fire, D-Fire, FLAME, Pyro-SDIS, FIgLib,
Sen2Fire, HLS burn scars, MCD64A1, WildfireSpreadTS, etc.) are recorded in
[`DATASETS.md`](../human-facing/research/catalogs/DATASETS.md) and
[`RESEARCH_REFERENCES.md`](../human-facing/research/catalogs/RESEARCH_REFERENCES.md) as
catalog-only, not downloaded or run for this task.
