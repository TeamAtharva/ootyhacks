# M4 proxy research and verified provenance (24 Dec 2026)

This note records what was verified locally against the repository, local data, and public sources
before running the bounded NDWS proxy experiment. Everything here is **external dataset evidence
(NDWS, US-only, 1 km, next-day) — not PS1 data and not PS1 CAL01 evidence**.

## 1. Original M4 weights are unavailable

* Model id: `eitanlebras/fire-spread-forecast-v1-small`.
* Checked `https://huggingface.co/api/models/eitanlebras/fire-spread-forecast-v1-small` on
  24 Dec 2026: **HTTP 401 Unauthorized**.
* Public search found no obtainable weights, fork, mirror, or archive, and no training code.
* Action: keep M4 marked `skip`; **SFSU U-Net is only a proxy for M4** and is evaluated/reported
  separately. No original M4 score exists on the NDWS test split.

## 2. SFSU baseline facts (verified)

* Weights/model card: `https://huggingface.co/sfsu-wildfire-spread/ndws-next-day-fire-spread`,
  API returned HTTP 200, licence **MIT**.
* Code repository: `https://github.com/Tieahapani/Wildfire-Spread-Prediction-DeepLearning` was
  cloned on 24 Dec 2026. Root `LICENSE` is **MIT** (`Copyright (c) 2026 wf-spread contributors`).
  Earlier search-index claims that the repo was unavailable are outdated.
* Architecture from local `unet.yaml` and `src/wfspread/models/unet.py`:
  * 3 encoder/decoder levels `32 / 64 / 128`, bottleneck `256`, dropout `0.1`, `in_ch: 13`,
    **1,929,889 parameters**.
* Upstream training defaults verified in `configs/train/default.yaml` and
  `src/wfspread/train/`:
  * AdamW, `weight_decay: 0.01`, peak `lr: 3e-4`, `min_lr: 1e-6`, `warmup_epochs: 2`,
    cosine decay, `grad_clip: 1.0`, `max_epochs: 100`, `patience: 15`,
    weighted BCE (`pos_weight: 3.0`, unknown `-1` ignored), full `64x64` tiles.
  * `precision: 32-true` by default; logits/loss/eval remain float32.
* **Wind augmentation was already vector-consistent upstream.** `src/wfspread/data/transforms.py`
  `transform_tile` applies random horizontal flip, vertical flip, and 90-degree rotations, and
  turns wind direction with the tile:
  * horizontal flip `360 - th`;
  * vertical flip `(180 - th) % 360`;
  * counter-clockwise rotation `k * 90`: `(th - 90k) % 360`.
  So the brief's concern that wind channels might be left unrotated was checked and does not apply.
* Training-split cleaning (`scripts/data/clean.py`) removes duplicate training tiles and tiles whose
  entire next-day mask is unknown; eval and test are never filtered or reordered.
* Local `training_statistics.json` supplies the frozen train-split clipping/normalisation statistics;
  preprocessing in `app/vision/sfsu_preprocessing.py` reproduces the supplied test scores
  (`docs/vision/ndws_eval.json`).

## 3. Bounded experiment actually run

Script: `app/vision/m4_proxy.py` (new, owned). Tests: `tests/test_vision/test_m4_proxy.py`.

* Warm-start each of `seed0`, `seed1`, `seed2` from the corresponding local SFSU checkpoint.
* Train on NDWS `train` only (duplicate and all-unknown tiles removed with the upstream SHA-256 rule);
  select on `eval`; open and score `test` once after all checkpoints are frozen.
* Preprocessing uses the supplied frozen `training_statistics.json`; never refit on eval/test.
* Augmentation: full `64x64` tiles with random D4 flips/90-degree rotations and wind sin/cos vector
  correction matching upstream formulas.
* Loss: `0.7 * masked weighted BCE (pos_weight=3) + 0.3 * masked Soft Dice`; label `-1` ignored.
* Schedule: AdamW, `lr=1e-4` to `min_lr=1e-6`, 1-epoch linear warmup then cosine, weight decay 0.01,
  gradient clipping 1.0, batch size 64, max 10 epochs, early stopping patience 4 on eval selection
  score `0.5 * (PR-AUC all + PR-AUC spread)`.
* Parameter EMA decay 0.995 per optimizer step; evaluate/select EMA weights.
* Float32 model/loss (device input cache float16) for parity with upstream default precision; no
  test-time augmentation was used (kept out of this bounded run).
* Eval keep/reject gate: every seed must improve both all-pixel and spread PR-AUC on `eval`.
  Test is still scored once and reported regardless of the gate, with the verdict recorded in
  `docs/vision/m4_proxy_eval.json`.
* Nothing is saved as model weights or wired into PS1 replay, API, or UI.

References compared in `docs/vision/m4_proxy_eval.json`:

| Model | PR-AUC all | PR-AUC spread |
|---|---|---|
| SFSU mean (seed0-seed2) | 0.3508 | 0.2551 |
| Compact U-Net (seed0 GPU, best eval epoch 9/12) | 0.3601 | 0.2660 |
| R5 U-Net (average of five) | 0.3736 | 0.2834 |
| Persistence | 0.1065 | 0.0092 |

## 4. Commands

```powershell
# original M4 availability check (returned HTTP 401)
Invoke-WebRequest -Uri 'https://huggingface.co/api/models/eitanlebras/fire-spread-forecast-v1-small' -UseBasicParsing

# upstream code verification (cloned to a temporary directory)
git clone --depth 1 https://github.com/Tieahapani/Wildfire-Spread-Prediction-DeepLearning.git <temp>

# proxy experiment (CUDA venv; local NDWS data and SFSU weights read from the sibling checkout)
C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe -m app.vision.m4_proxy `
  --ndws-dir ..\ootyhacks\data\vision\ndws\data `
  --weights-dir ..\ootyhacks\data\vision\sfsu_unet `
  --out docs/vision/m4_proxy_eval.json `
  --epochs 10 --batch-size 64 --lr 1e-4 --weight-decay 0.01 `
  --warmup-epochs 1 --min-lr 1e-6 --ema-decay 0.995 --patience 4 `
  --positive-weight 3.0 --bce-weight 0.7 --dice-weight 0.3 --device cuda

# tests (CPU-safe fixtures)
.\.venv\Scripts\python.exe -m pytest tests/test_vision -q
.\.venv\Scripts\python.exe -m pytest tests -q
```

The exact executed command, device, library versions, runtime, per-seed and ensemble metrics, and
eval gate are recorded in `docs/vision/m4_proxy_eval.json`.

## 5. Result and verdict (24 Dec 2026)

Run: CUDA `NVIDIA GeForce RTX 4060 Laptop GPU`, torch `2.11.0+cu130`, Python `3.13.12`,
runtime `820.65s`. Train-only cleaning kept `14,521 / 14,979` tiles (`424` duplicates, `35` empty
tiles, `458` union removed); eval `1,877` tiles; test scored once on all `1,689` tiles
(`84,331` next-day positives, `60,758` spread positives). All seeds selected epoch 1 by the eval
selection score and stopped after 5 epochs.

**Test split (external NDWS evidence, not PS1/CAL01):**

| Model | PR-AUC all | PR-AUC spread | Brier all | Brier spread |
|---|---|---|---|---|
| Persistence (recomputed) | 0.1065 | 0.0092 | 0.015269 | 0.009221 |
| SFSU seed mean (reference / recomputed) | 0.3508 | 0.2551 | 0.012040 | 0.009730 |
| SFSU 3-seed ensemble (recomputed) | 0.3612 | 0.2659 | 0.011719 | 0.009437 |
| Fine-tuned seed0 | 0.3580 | 0.2690 | 0.012933 | 0.009849 |
| Fine-tuned seed1 | 0.3549 | 0.2584 | 0.012935 | 0.010011 |
| Fine-tuned seed2 | 0.3585 | 0.2655 | 0.014388 | 0.010944 |
| **Fine-tuned per-seed mean** | **0.3571** | **0.2643** | 0.013419 | 0.010268 |
| **Fine-tuned 3-seed ensemble** | **0.3643** | **0.2715** | 0.013069 | 0.009971 |
| Compact U-Net reference (seed0) | 0.3601 | 0.2660 | 0.010814 | 0.008579 |
| R5 U-Net reference (avg of five) | 0.3736 | 0.2834 | 0.009488 | 0.007618 |

**Eval gate: FAILED.** None of the three fine-tuned seeds improved both metrics on eval relative
to its matching SFSU seed (all-pixel delta `-0.0006 / -0.0027 / -0.0037`; spread delta
`-0.0006 / -0.0028 / -0.0036` on seed0/1/2). Test was still scored once after freezing, as required.

**Verdict: reject as a promoted improvement; exploratory external NDWS result only.**
The test ensemble (`0.3643 / 0.2715`) beats the SFSU 3-seed mean (`+0.0135 / +0.0164`),
the recomputed SFSU ensemble (`+0.0031 / +0.0056`), and the compact U-Net reference
(`+0.0042 / +0.0055`), but loses to R5 (`-0.0093 / -0.0119`); the per-seed mean loses to the
compact U-Net (`-0.0030 / -0.0017`). Brier scores are worse than SFSU on both all and spread cells
(ensemble `0.013069 / 0.009971` vs SFSU `0.012040 / 0.009730`), and the pre-registered eval gate
failed for every seed. Do not wire into PS1 replay/API/UI and do not claim original M4 performance:
SFSU is only a proxy and M4 weights remain unavailable.

## 6. Predeclared v2 experiments (before scoring test, 24 Dec 2026)

The v1 result is preserved in `docs/vision/m4_proxy_eval.json`. Its checkpoints were not saved and
are not reused. Before opening the NDWS test split for v2, two bounded experiments were fixed:

1. **Gentle warm-started fine-tune with epoch-0 eval fallback.**
   Warm-start each SFSU seed, train on the deduplicated NDWS train split with vector-consistent D4
   augmentation and masked weighted BCE only (`pos_weight=3`, no Dice), AdamW `lr=2e-5`,
   `min_lr=2e-6`, `warmup_epochs=0`, `weight_decay=0.01`, EMA `0.995`, batch size `64`, max `2`
   epochs, patience `2`. Per seed on eval, compare end-of-epoch EMA candidates against epoch-0
   original SFSU weights. Accept a candidate only if **both** eval PR-AUC all and PR-AUC spread are
   `>=` epoch-0 and mean(all, spread) is higher; otherwise keep epoch-0. Gate passes when no seed
   regresses on either metric; strict positive gain on all seeds is reported separately.
2. **Eval-chosen probability blend with R5.**
   Proxy ensemble = equal mean of selected seed0-seed2 maps. R5 average = equal mean of the local
   five-copy R5 weights. Blend = `alpha * proxy + (1 - alpha) * R5` with predeclared candidates
   `alpha in {0.0, 0.1, ..., 1.0}`. Choose `alpha` **only on eval** maximizing
   `0.5 * (PR-AUC all + PR-AUC spread)`, ties to lower `alpha`. Freeze alpha and checkpoints before
   opening and scoring test once.

Success rule: promote only if selected `alpha > 0`, blend eval score beats pure R5 eval score, and
blend test PR-AUC all **and** spread both beat R5 reference `.3736 / .2834` and recomputed R5 test.
Otherwise record a negative result and do not promote. All outputs remain external NDWS evidence
only (`external_dataset_only=true`, `not_ps1_data=true`, `not_ps1_cal01_evidence=true`).

### Execution note and result (24 Dec 2026)

Before the test split was opened, Experiment 1 fine-tuning was skipped because concurrent GPU jobs
from other agents saturated the GPU; its predeclared epoch-0 SFSU fallback was therefore used for
all three seeds (`seed0`–`seed2` unchanged, so the eval regression from v1 is removed with deltas
`0.0 / 0.0` on every seed; strict positive gain on all seeds is `false`). Experiment 2 ran on eval,
froze `alpha_on_proxy = 0.3`, and then scored test once. New JSON:
`docs/vision/m4_proxy_eval_v2.json`. Device: CUDA `NVIDIA GeForce RTX 4060 Laptop GPU`,
torch `2.11.0+cu130`, Python `3.13.12`, runtime `327.49s` (test scoring `89.44s`).

**Eval (selection only, 1,877 tiles):**

| Model | PR-AUC all | PR-AUC spread | selection score |
|---|---:|---:|---:|
| SFSU baseline ensemble (selected proxy) | 0.3075 | 0.2612 | 0.2843 |
| R5 five-seed average | 0.3210 | 0.2720 | 0.2965 |
| **Blend alpha=0.3 proxy / 0.7 R5 (selected)** | **0.3237** | **0.2765** | **0.3001** |

**Test (scored once, 1,689 tiles; 84,331 all positives / 60,758 spread positives):**

| Model | PR-AUC all | PR-AUC spread | Brier all | Brier spread |
|---|---:|---:|---:|---:|
| SFSU seed0 (fallback) | 0.3549 | 0.2653 | 0.011511 | 0.009219 |
| SFSU seed1 (fallback) | 0.3466 | 0.2442 | 0.011387 | 0.009240 |
| SFSU seed2 (fallback) | 0.3509 | 0.2558 | 0.013221 | 0.010731 |
| SFSU proxy ensemble | 0.3612 | 0.2659 | 0.011719 | 0.009437 |
| R5 five-seed average (recomputed) | 0.3736 | 0.2834 | 0.009488 | 0.007618 |
| **Frozen blend alpha=0.3 proxy / 0.7 R5** | **0.3775** | **0.2870** | 0.009678 | 0.007777 |
| Persistence | 0.1065 | 0.0092 | 0.015269 | 0.009221 |

**Verdict: promoted under the predeclared external-benchmark rule, with caveats.**
The frozen blend beats R5 on both test PR-AUC metrics (`+0.0039` all, `+0.0036` spread), SFSU
(`+0.0267 / +0.0319`), compact U-Net (`+0.0174 / +0.0210`), and persistence; Brier is slightly
worse than R5 (`+0.000190` all, `+0.000159` spread) but better than SFSU. It is an ensemble of the
external R5 average and the original SFSU proxy, **not** a new fine-tuned M4/SFSU gain; original M4
weights remain unavailable and SFSU remains only a proxy. Nothing is wired into PS1 replay/API/UI.
