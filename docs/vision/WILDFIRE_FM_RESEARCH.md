# Wildfire-FM (RAI-Lab/Wildfire-FM) verified provenance and PS1 check

**Scope:** external California-trained comparator, **not PS1 evidence**. Wildfire-FM is trained on a
5 km EPSG:5070 California grid for a 12-hour active-fire occupancy lead. Any adapter score below is
a zero-shot external comparator only and must never be presented as PS1 100 m / 10 min evidence.

## 1. What was verified (24 Dec 2026)

* **Paper:** Yangshuang Xu, Yuyang Dai, Liling Chang, Qi Wang, Yushun Dong, *"Does Your Wildfire
  Prediction Model Actually Work, or Just Score Well?"*, arXiv:2605.18911 (submitted 2026-05-14,
  updated 2026-05-21). Verified from the arXiv abstract page title/authors/dates.
  `https://arxiv.org/abs/2605.18911` returned HTTP 200.
* **OpenReview `7EKNxwiX7s` / Preprints.org `202612.2018`:** both URLs returned HTTP 200, but the
  pages served a browser-verification page / empty shell to non-browser clients, so their contents
  were not independently verified here. The brief's "ICLR 2027" and "Preprints.org 18 Dec 2026"
  labels are therefore **unconfirmed** beyond the URL responses.
* **Official repository:** `https://huggingface.co/RAI-Lab/Wildfire-FM` (public, not gated,
  `sha=aa37f7d6ac01f7d5207bf7b8d4831525f0c170f1`, last modified 2026-10-11). HF API returned HTTP
  200 with `gated: false`, `license: mit`, and the five seeded checkpoints.
* **Licence nuance:** the HF model metadata says MIT. The repo `LICENSE` says code files are MIT,
  while bundled paper-output tables/figures/summary artifacts are released for non-commercial
  research and review use with attribution; raw provider data are not redistributed. Checkpoints
  are not explicitly categorised by the `LICENSE` text itself.
* **Architecture and exact parameter count:** `UNetSmallFlex(in_ch=16, base=32, dropout=0.1,
  norm_type="group", norm_groups=8, use_aux_spatial_head=True)` from
  `models/wildfire_fm/modeling_unet.py`: 4 encoder stages (32/64/128/256), 512 bottleneck, 4
  decoder stages with skip connections, occupancy `head` and auxiliary `aux_head`.
  **Exact count: 7,766,818 parameters.** `load_state_dict` matched all 66 keys (`strict=True`).
  Forward pass on `[1, 16, 64, 64]` returns `[1, 1, 64, 64]` logits.
* **Checkpoints:** five seeds (`1, 7, 42, 99, 123`) at
  `models/wildfire_fm/checkpoints/seed_<s>/best_firms_prauc.pt`, each **31,092,197 bytes**
  (31.09 MB), downloaded anonymously (no token) and SHA-256 matched against
  `checkpoint_manifest.json`:
  * seed 1: `4a8f7e500bbdf222b33e2bc056d7e6202b526745c75dca26abc478bee9b2d84f`
  * seed 7: `6a07d34302f63937e8e74c43c651cf3859b74bc95a5b68e37ffb2f37739a0b30`
  * seed 42: `2ba80ddfdcf173a425eafc1d40dfd06088ac6f3e588e9adb866660df84694346`
  * seed 99: `d5ce9d77c84167a7e24e3953c1f939fa7f621ceb905ac4d33e27eae523c0f5f8`
  * seed 123: `4629a54134efb0e6fe5dabc177630923e4f4b5520ceff5076a36c03ae45cfbab`
* **Input contract from `models/wildfire_fm/input_channels.json`:** tensor `[channel, y, x]`,
  strict channel order, **no normalization** (`applied: false`), native units:
  `0 t2m` (K), `1 d2m` (K), `2 u10` (m/s), `3 v10` (m/s), `4 cape` (J/kg, surface instant),
  `5 sp` (Pa), `6 blh` (m), `7 vis` (m), `8 prate` (kg m-2 s-1), `9 tp` (kg m-2),
  `10 firewx_valid` (1.0 everywhere in released CA cache), `11 static_valid` (fraction in
  {0,.25,.5,.75,1}), `12 fuel_fbfm40` (categorical), `13 canopy_cover`, `14 housing_density`,
  `15 population` (provider-native). Invalid values <= -9000, NaN, +/-inf are zero-filled.
* **Grid/scope:** California, EPSG:5070, 5000 m, 12 h target lead; released checkpoints are
  California regional weights, not nationwide (`training_scope.json`). CONUS template exists, no
  CONUS checkpoint released.
* **Training recipe (templates + checkpoint `config`):** `training/train_cold_tiled_mainline.py`
  with `training/configs/` templates: tile size 32, batch size 32, 10 epochs, AdamW,
  lr 2e-4, weight decay 1e-4, `loss_type: bce`, `pos_weight_source: tiles` with cap 50,
  auxiliary spatial head radius 2 / loss weight 0.5, CA split Jun-Aug 2024 train / Sep val /
  Oct test. Configuration splits a single California regional dataset; this is not PS1 data.

### Corrections to the brief

* Parameter count is 7,766,818 (not only an estimate of 7.7-8.0M), and `use_aux_spatial_head=True`
  is required to match the released state dict (the `UNetSmallFlex` default is `False`).
* The fixed 16-channel layout and units above are taken from the checked-in
  `input_channels.json`; the brief's `TODO: confirm` unit strings are confirmed there.
* The release config uses tile-derived `pos_weight` capped at 50; a fixed positive weight of 10
  was not found in the released config/checkpoint metadata. `loss_type` is `bce` (other focal
  losses exist in code but are not enabled in this CA template/checkpoint config).
* HF repo size is not ~165 MB of 5 checkpoints alone: 5 checkpoints total 155,460,985 bytes; the
  full repo includes paper/reproduction assets much larger than the checkpoints.
* Only code files are explicitly MIT in `LICENSE`; bundled paper artifacts carry a
  non-commercial research/review notice.

## 2. Local weights setup (never committed)

Weights were placed outside the repository at
`D:\ArchivedLargeStuff\Documents\OotyHacks\sota_weights\RAI-Lab__Wildfire-FM` and the adapter was
pointed at them with:

```powershell
$env:FIRELINE_SOTA_WEIGHTS = "D:\ArchivedLargeStuff\Documents\OotyHacks\sota_weights"
```

Downloaded official files (anonymous `https://huggingface.co/RAI-Lab/Wildfire-FM/resolve/main/...`):
`LICENSE`, `README.md`, `requirements.txt`, `data_sources/DATA_SOURCES.md`,
`docs/artifact_map.md`, `docs/hugh_handoff_status.md`,
`models/wildfire_fm/{modeling_unet.py,tiled_inference.py,input_channels.json,checkpoint_manifest.json,training_scope.json,README.md}`,
`training/{build_phase1_cache_regional_hrrr.py,train_cold_tiled_mainline.py,NATIONWIDE_RETRAINING.md,README.md}`,
`training/configs/*`, `data_downloader/hrrr_downloader.py`, and the five
`models/wildfire_fm/checkpoints/seed_*/best_firms_prauc.pt` files.
`huggingface_hub` was not installed in the project venv, so anonymous `Invoke-WebRequest` downloads
were used; no token was used and no weight file is tracked by git.

## 3. Zero-shot PS1 CAL01 comparison (existing adapter)

Command (from `app/ps1`, using the project CPU venv):

```powershell
cd app\ps1
..\..\..\ootyhacks\.venv\Scripts\python.exe ..\..\docs\ps1_blackout\m2_ml_blend\m2_wfm_weights.py
```

Output (CAL01 leave-one-cutoff-out, rank-average; `w_M1` is the weight on Wildfire-FM in this
script; bar was +0.02 over the saved blend `w=0` .520/.650):

| Wildfire-FM weight | `new_affected_3` | `new_affected_6` |
|---:|---:|---:|
| 0.0 (blend only) | 0.520 | 0.653 |
| 0.1 | 0.440 | 0.610 |
| 0.2 | 0.374 | 0.549 |
| 0.3 | 0.336 | 0.510 |
| 0.5 | 0.268 | 0.414 |
| 1.0 (Wildfire-FM alone) | 0.128 | 0.216 |

The known rejection reproduces: every nonzero Wildfire-FM weight lowers both heads; the recorded
`w0 .520/.650 -> w.1 .444/.608 -> w.5 .268/.414 -> w1 .128/.216` is reproduced within ~0.003
(0.653 vs 0.650 at `w0`, 0.440 vs 0.444 and 0.610 vs 0.608 at `w=.1`). Wildfire-FM's 5 km /
12 h / California zero-shot score is far below the blend; it is not PS1 100 m / 10 min evidence.

## 4. One bounded Option A attempt: weather sentinel/preprocessing alignment

Inspecting the PS1 weather packets showed sentinel/damaged values feeding the adapter's uniform
weather means: `temp_c = -999`, `humidity_pct = -999`, and `humidity_pct = 145` (e.g. CAL01 cutoff
54 had mean temp -7.44 C and cutoff 42 mean humidity -7.92%). The bounded attempt filtered weather
values to physical ranges (temp -60..60 C, humidity 1..100%) before averaging and clamped dewpoint
<= temperature; it changed nothing else (16-channel order, native units, no normalization, five
seed average, no retraining, no PS1 data leakage).

Candidate output with the same command and protocol:

| Wildfire-FM weight | `new_affected_3` | `new_affected_6` | delta vs baseline (3 / 6) |
|---:|---:|---:|---:|
| 0.0 (blend only) | 0.520 | 0.653 | 0 / 0 |
| 0.1 | 0.440 | 0.610 | 0 / 0 |
| 0.2 | 0.374 | 0.548 | 0 / -0.001 |
| 0.3 | 0.336 | 0.509 | 0 / -0.001 |
| 0.5 | 0.267 | 0.413 | -0.001 / -0.001 |
| 1.0 (Wildfire-FM alone) | 0.128 | 0.215 | 0 / -0.001 |

The change did not improve either head (all deltas <= 0, versus the required >= +0.02 on
`new_affected_3` or `new_affected_6`). It was therefore **reverted**; `build_input` on the branch
stays numerically identical to the existing adapter. This is a negative result. (For reference,
the current saved replay M2 scores are .547/.698 in `registry.json`; the candidate did not even
improve on the script's blend-only baseline .520/.653, let alone reach +.02 over saved replay.)

## 5. Verdict and gate

**NO-GO; keep `skip`.** Baseline reproduced the known rejection (every nonzero weight degraded both
heads). The single bounded Option A attempt (filtering damaged -999/RH>100 PS1 weather sensors before
the adapter's station weather means) produced no gain (0 to -0.001 PR-AUC) and was reverted. Option B fine-tuning on
NDWS was not attempted: NDWS is 1 km next-day external data isolated from PS1 and cannot enter the
CAL01 replay gate; no compatible PS1 fine-tuning recipe exists in the official release. Wildfire-FM
remains California-trained 5 km / 12 h external comparator evidence only; the adapter now carries an
explicit scope constant/docstring stating it is **not PS1 100 m / 10 min evidence**.

## 6. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

`FIRELINE_SOTA_WEIGHTS=D:\ArchivedLargeStuff\Documents\OotyHacks\sota_weights`:
**348 passed, 2 skipped, 9 warnings in 152.30s (0:02:32)**.
Focused run `pytest tests\test_vision\test_wildfire_fm.py -q`: **2 passed in 7.13s**.

Tests added: `tests/test_vision/test_wildfire_fm.py` (scope text check; weight-dependent contract
and score check skipped if `FIRELINE_SOTA_WEIGHTS` is not set).

## 7. Predeclared bounded transfer/fine-tune experiment (written before fitting, 24 Dec 2026)

**Scope labels:** external California-trained 5 km / 12 h comparator; **not PS1 100 m / 10 min
evidence**. The fine-tuned result remains external evidence only and is never wired into PS1 replay.
CAL01 is one fire also used for tuning elsewhere in the project.

**Hypothesis:** zero-shot Wildfire-FM fails on new spread mainly because (1) its 16-channel input
has no current-fire state and (2) its California 5 km occupancy features are mismatched to PS1.
Fine-tuning all five official seeded checkpoints on simulator-generated PS1 fires, using one unused
zero channel for visible current-fire state and the PS1 `new_affected_6` target, will test whether a
small transfer step can recover enough spread ranking to clear the +0.020 gate.

**One bounded change:** extend the adapter's 16-channel `build_input` with an optional cleaned
thermal input; when supplied, channel 15 (`population`, otherwise all zero in this adapter) is
overwritten with a visible current-fire state mask in **fraction 0..1**: per-cell maximum of
`thermal_value * quality_hint` over cleaned thermal packets with `available_step <= cutoff` and
`event_step >= cutoff - 6`, zero where no reading; no value normalization, channel count stays 16.
The zero-shot path (`th=None`) is unchanged. Fine-tune the five official seed checkpoints
(1/7/42/99/123) separately with `new_affected_6` as the single binary target, masked to
`burnable == 1 and affected_now == 0`. Loss: masked `BCEWithLogits` with training-split
`pos_weight = min(20, neg/pos)` (same for all seeds). Optimizer AdamW, lr 1e-4, weight decay 1e-4,
batch 4, up to 10 epochs, per-seed checkpoint selection on synthetic validation fires by mean
fire-level PR-AUC averaged over `new_affected_3` and `new_affected_6` (tie-break earliest epoch,
patience 3). Five fine-tuned seeds are averaged by mean sigmoid.

**Data split (no CAL01):** synthetic fires generated by `app/ps1/synthetic.py` from the shared
terrain and the **BLIND01** weather template only; `CAL01` rows are filtered out before generation.
Train fires `SYN100..SYN107` (8 fires), validation fires `SYN108..SYN109` (2 fires), fire seed
`1000 + id`, cutoffs `synthetic.CUTOFFS`; spread rule fitted on `historical_transitions` with the
existing every-5th holdout rule. `calibration_truth`/CAL01 is not loaded until all checkpoints are
frozen and is used only for the held-out LOCO gate.

**Evaluation and gate:** same CAL01 leave-one-cutoff-out protocol and weights
`W = (0, .1, .2, .3, .5, 1.0)` as
`docs/ps1_blackout/m2_ml_blend/m2_wfm_weights.py`, with before (zero-shot) and after (fine-tuned)
scored in one frozen harness. Promotion requires `new_affected_3` or `new_affected_6` to improve by
at least **+0.020** over the saved blend `w=0` baseline without leakage. Otherwise record the
negative result and revert any adapter behavioural change (scope labels remain). Evidence:
`docs/vision/wildfire_fm_eval.json`; code under `app/vision/wildfire_fm/`; learned weights kept
only in a temporary external folder (never committed).

### 7.1 Result (24 Dec 2026) — negative, gate not met

Executed on `NVIDIA GeForce RTX 4060 Laptop GPU` (`cuda`, torch `2.11.0+cu130`, CUDA 13.0,
Python 3.13.12, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1). External labels:
California-trained 5 km / 12 h comparator, **not PS1 100 m / 10 min evidence**; CAL01 is one fire
also used for tuning; never wired into replay; learned weights were written only to
`C:\Users\User\AppData\Local\Temp\opencode\wfm_finetune` and are not committed.

Training (no CAL01 rows; BLIND01 weather template; train SYN100–107, val SYN108–109; 40 train /
10 val snapshots; pos_weight capped at 20; 2,351 positive vs 144,813 negative masked cells;
five official seeds; selected epochs 3/1/4/1/1, validation selection scores
0.0691/0.0714/0.0549/0.0538/0.0437):

```powershell
$env:FIRELINE_SOTA_WEIGHTS = "D:\ArchivedLargeStuff\Documents\OotyHacks\sota_weights"
$env:OMP_NUM_THREADS = "4"
C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe -m app.vision.wildfire_fm.train --data data/ps1 --out-dir C:\Users\User\AppData\Local\Temp\opencode\wfm_finetune
```

Training runtime **56.28 s**. Gate evaluation command:

```powershell
C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe -m app.vision.wildfire_fm.eval_ps1 --ft-dir C:\Users\User\AppData\Local\Temp\opencode\wfm_finetune --out docs/vision/wildfire_fm_eval.json --device cuda
```

Evaluation runtime **1,414.357 s** (CAL01 LOCO; same protocol as `m2_wfm_weights.py`; before
zero-shot and after fine-tuned scored in one frozen harness). A fresh run of the existing
`m2_wfm_weights.py` on this synced checkout reproduced zero-shot `w_M1 0` 0.520/0.653, `0.1`
0.440/0.610, `0.5` 0.268/0.414 and `1.0` 0.128/0.216 (matching the earlier table within rounding).

| Wildfire-FM weight | Before zero-shot new3 / new6 | After fine-tuned new3 / new6 | After delta vs zero-shot |
|---:|---:|---:|---:|
| 0.0 (blend only) | 0.518458 / 0.652737 | 0.518458 / 0.652737 | 0 / 0 |
| 0.1 | 0.445660 / 0.609913 | 0.500945 / 0.638596 | +0.055 / +0.029 |
| 0.2 | 0.377904 / 0.547625 | 0.453245 / 0.607312 | +0.075 / +0.060 |
| 0.3 | 0.340290 / 0.508306 | 0.408635 / 0.571743 | +0.068 / +0.063 |
| 0.5 | 0.269408 / 0.412831 | 0.338964 / 0.504176 | +0.070 / +0.091 |
| 1.0 (Wildfire-FM alone) | 0.128123 / 0.215893 | 0.182985 / 0.300338 | +0.055 / +0.084 |

Fine-tuning clearly improved Wildfire-FM's own CAL01 ranking (alone **0.128→0.183** new3 and
**0.216→0.300** new6) and improved every nonzero blend weight relative to zero-shot, but **every
blend weight still stayed below the blend-only `w=0` baseline 0.518458 / 0.652737**. Best
improvement over saved blend `w=0` was **0.000 / 0.000**, far below the +0.020 promotion bar.
**Gate failed; negative result.** Per predeclaration, the adapter behavioural change was reverted:
`app/ps1/mm/wfm_adapter.py` is the existing zero-shot adapter plus explicit scope labels only.
The experimental channel-15 current-fire builder lives under `app/vision/wildfire_fm/` so the
experiment remains reproducible without changing the adapter or PS1 replay. Evidence:
`docs/vision/wildfire_fm_eval.json`.

### 7.2 Tests on this checkout (24 Dec 2026)

```powershell
$env:FIRELINE_SOTA_WEIGHTS = "D:\ArchivedLargeStuff\Documents\OotyHacks\sota_weights"
.\.venv\Scripts\python.exe -m pytest tests/test_vision/test_wildfire_fm.py -q
```
Result: **3 passed in 7.85s**.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```
Result: **2 failed, 354 passed, 2 skipped, 9 warnings in 296.38s**. Both failures were in
`tests/test_vision/test_asufm.py::test_eval_json_is_labelled_and_has_required_metrics` and
`tests/test_vision/test_model_feasibility.py::test_asufm_eval_records_external_ndws_only_after_from_scratch_training`,
from another agent's in-progress ASUFM work; no Wildfire-FM test failed.

## 8. Final no-go decision (24 Dec 2026)

**Permanently retire Wildfire-FM for PS1; keep `skip`; no further GPU training or bounded
experiments.** This follows the latest research brief and the local evidence above.

Reasons, checked against this repository:

1. **Target and input mismatch is structural.** Released checkpoints predict 12-hour 5 km
   California occupancy from 16 native-unit channels with no current-fire state; PS1 predicts
   30/60-minute new spread at 100 m. FIRMS labels are the occupancy target, not an input, and the
   paper's spread tasks freeze the backbone and train a separate task head under a different
   contract.
2. **The two credible PS1 attempts are already done and negative.** Zero-shot degraded every
   blend weight (w0 .520/.653 → w1 .128/.216). The one bounded synthetic transfer (8 training
   fires SYN100–107, 2 validation fires SYN108–109, channel 15 visible current-fire mask, target
   `new_affected_6`, five official seeds) improved Wildfire-FM alone to .183/.300 and improved
   every nonzero weight relative to zero-shot, but every weight stayed below blend-only w0
   .518458/.652737; best gain over w0 was **0.000** (bar +0.020). No CAL01 data was used for
   training or selection.
3. **No remaining bounded idea is credible.** A frozen-backbone head needs the matching 16-channel
   5 km domain that PS1 lacks; replacing the 16-channel stem turns the model into a PS1-native
   U-Net, already explored and bounded by M7 (#25) across 30 synthetic fires/3 runs without
   clearing +0.020. A score stacker has no complementary signal because nonzero Wildfire-FM weights
   only lower the blend. More fine-tuning on 7.77M parameters with 8–10 synthetic fires cannot
   constrain the model and has no second real fire for validation.

Labels remain explicit everywhere: external **California-trained, 5 km, 12 h** comparator, **not
PS1 100 m / 10 min evidence** and **not PS1/CAL01 evidence**; CAL01 is one fire also used for
tuning elsewhere. `registry.json` remains `skip` (proposed reason update only); `replay.py` is
untouched; no new weights or raw data were committed. `docs/vision/wildfire_fm_eval_v2.json` was
not created because no new experiment was run.

Verification on synced `nightly` (24 Dec 2026): `pytest tests/test_vision/test_wildfire_fm.py -q`
→ **3 passed in 5.93s**; `pytest tests -q` → **2 failed, 356 passed, 2 skipped, 9 warnings in
228.92s**, both failures in another agent's ASUFM tests (`test_asufm.py` and
`test_model_feasibility.py`), no Wildfire-FM failure.
