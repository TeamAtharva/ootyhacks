# ASUFM — verified sources, architecture, adapter and training provenance

**Scope:** external Next Day Wildfire Spread (NDWS) evidence only. This is
**not PS1 data and not PS1/CAL01 evidence**. ASUFM is not wired into PS1
replay, the API, the UI, `app/ps1/mm/registry.json` or the crew plan.

## 1. Verified sources and licence

- **Paper:** B. Li and R. Rad, "Wildfire Spread Prediction in North America
  Using Satellite Imagery and Vision Transformer," *2024 IEEE Conference on
  Artificial Intelligence (CAI)*, Singapore, 2024, pp. 1536–1541.
  DOI: `10.1109/CAI59869.2024.00278`.
  Verified via the repository README citation and the IEEE Computer Society
  CSDL record (`https://www.computer.org/csdl/proceedings-article/cai/2024/540900b536/1Z06nQq5Lva`);
  no public arXiv preprint was found in the searches performed on 24 Dec 2026.
- **Reference code:** `https://github.com/bronteee/fire-asufm`
  (default branch `main`, commit
  `688dda94dec9e3b22f149f2b9335d3b38fd2277f`, last pushed 2024-08-10).
  GitHub API reports licence **Apache-2.0**. The files README, LICENSE,
  requirements.txt, configs/asufm.py, data_utils.py, dataset.py, train.py,
  main.py, evaluate.py, metrics_loss.py, `model/asufm/*` and
  `model/focalnet/focalnet.py` were fetched and inspected.
- **Official weights:** still unavailable (no checkpoint files/releases;
  README's Kaggle model page returns HTTP 404, as recorded in the earlier
  `docs/vision/asufm_eval.json` feasibility check). We do **not** wait for
  them: the model is implemented and trained from scratch on local NDWS.
  CAL01 is not used anywhere.
- **Attribution shipped with the code:** `app/vision/asufm/LICENSE`
  (Apache-2.0 text) and `app/vision/asufm/NOTICE` (upstream copyright
  `Bronte Sihan Li, 2023/2024`, repository/commit, paper DOI, and a list of
  significant modifications). Upstream acknowledges Attention Swin U-Net
  (`NITR098/AttSwinUNet`), Next Day Wildfire Spread (Google Research,
  Apache-2.0), Focal Modulation Networks (Microsoft FocalNet) and Face
  Parsing (`Jo-dsa/SemanticSeg`). Focal Modulation's upstream header retains
  Microsoft's MIT notice; the adapted code here comes from the Apache-2.0
  fire-asufm repository.

## 2. What the research brief got wrong / left open

The brief was treated as notes and every item was checked against the paper
record and the actual reference repository:

| Brief item | Verified reality |
|---|---|
| `DATA_STATS` tuples mostly `TODO` | Full exact table below, copied from `fire-asufm/data_utils.py` (identical to Google Research NDWS stats). |
| Swin hyperparameters `TODO` | `configs/asufm.py`: `image_size=64`, `patch_size=4`, `embed_dim=96`, `depths=[2,2,2,2]`, `num_heads=[3,6,12,24]`, `window_size=8`, `mlp_ratio=4`, `drop_path_rate=0.1`, `qkv_bias=True`, `focal=True`, `mode="swin"`. |
| `window_size=7` / `patch_size=4` crash worry | Upstream uses `window_size=8`. Blocks clamp `window_size=min(input_resolution)` and set `shift_size=0` whenever `min(resolution) <= window_size`. Stage grids are 16, 8, 4, 2: stage 0 uses window 8 (block 1 shifted by 4), stages 1–3 use windows 8, 4, 2 with no shift. No padding hack is used. |
| Focal modulation `focal_level`/window `TODO` | Encoder blocks use `focal_window=3`, `focal_level=1`, `focal_factor=2` (one 3×3 depthwise conv + global-pool gate) in **all four encoder stages**. Decoder blocks set `focal=False`; upstream still constructs unused `FocalModulation` submodules in decoder blocks when the config has `focal=True`, which is why the default model has ~35.1M parameters. |
| "Cross-Contextual Attention" on skips | The repo has a `CrossTransformer` branch (`mode="cross_contextual_attention"`), but both ASUFM configs (`get_asufm_12_configs`, `get_asfum_6_configs`) use `mode="swin"`. With `skip_num=3` (int) and `spatial_attention="1"`, the decoder's `skip_num == '3'` string checks do not match, so encoder attention maps are computed but not injected. We preserve this exact reference behaviour (including the double skip concat) for state-dict/forward fidelity; `mode="cross_contextual_attention"` is still available if explicitly requested. |
| Paper Eq. 2–7 `LN(FM(...))` then `LN` | Reference `SwinTransformerBlockFM.forward` does `norm1(x) -> FocalModulation -> norm1` with the residual from the pre-`norm1` token (`shortcut`). Decoder `BasicLayer_up` never activates FM. |
| Loss | Weighted BCE with logits, `pos_weight=3.0` (paper Eq. 8). `metrics_loss.py` also defines Focal/Tversky losses, but `main.py` selects `loss_function='bce'`. |
| Input features | The paper's NDWS description has 12 channels; `data_utils.py::INPUT_FEATURES` lists 12; `configs/asufm.py` has both `get_asufm_12_configs` (12 ch) and `get_asfum_6_configs` (6 ch). Upstream `main.py` actually trains the 6-feature subset `elevation, th, sph, pr, NDVI, PrevFireMask`. This run uses the canonical **12-channel** `get_asufm_12_configs`; the adapter and model also support the 6-feature subset. |
| TensorFlow dependency | Only needed for TFRecord parsing in the reference. The local NDWS data are zarr zips, so the new adapter is pure NumPy and uses the existing `app.vision.ndws` reader; no TensorFlow, `timm`, `einops` or `ml_collections` is required. |

**Fidelity proof (development check):** loading the reference `model/asufm`
and `model/focalnet` code with minimal stubs for `timm`/`einops` and comparing
against `app/vision/asufm/model.py` gave identical `state_dict` keys and
shapes, identical parameter counts (12-ch: 35,057,056; 6-ch: 35,047,840), and
max absolute forward-output difference `0.0` for both configs on `(2,C,64,64)`
random inputs with shared weights.

## 3. Exact feature order and preprocessing mapping

Local zarr arrays in `data/vision/ndws/data/{train,eval,test}.zarr.zip`
(`app/vision/ndws.py::FEATURES`) have the **same 12 names in the same order**
as `fire-asufm/data_utils.py::INPUT_FEATURES`. The adapter stacks channels
channel-first in this exact order (no reordering) and applies
`clip(x, min_clip, max_clip)` then `(x - mean) / std` per channel:

| Ch | Zarr layer → ASUFM channel | Physical quantity (unit) | `min_clip` | `max_clip` | `mean` | `std` |
|---:|---|---|---:|---:|---:|---:|
| 0 | `elevation` | elevation (m) | 0.0 | 3141.0 | 657.3003 | 649.0147 |
| 1 | `th` | wind direction (deg clockwise from N) | 0.0 | 360.0 | 190.32976 | 72.59854 |
| 2 | `vs` | wind speed (m/s) | 0.0 | 10.024310074806237 | 3.8500874 | 1.4109988 |
| 3 | `tmmn` | minimum temperature (K) | 253.15 | 298.94891357421875 | 281.08768 | 8.982386 |
| 4 | `tmmx` | maximum temperature (K) | 253.15 | 315.09228515625 | 295.17383 | 9.815496 |
| 5 | `sph` | specific humidity (kg/kg) | 0.0 | 1.0 | 0.0071658953 | 0.0042835088 |
| 6 | `pr` | precipitation (mm) | 0.0 | 44.53038024902344 | 1.7398051 | 4.482833 |
| 7 | `pdsi` | Palmer Drought Severity Index | -6.12974870967865 | 7.876040384292651 | -0.0052714925 | 2.6823447 |
| 8 | `NDVI` | NDVI (scaled index) | -9821.0 | 9996.0 | 5157.625 | 2466.6677 |
| 9 | `population` | population density (people/km²) | 0.0 | 2534.06298828125 | 25.531384 | 154.72331 |
| 10 | `erc` | Energy Release Component (BTU/ft²) | 0.0 | 106.24891662597656 | 37.326267 | 20.846027 |
| 11 | `PrevFireMask` | previous-day fire mask (-1/0/1) | -1.0 | 1.0 | 0.0 | 1.0 |

Target `FireMask` is next-day fire (-1 unknown, 0 no fire, 1 fire) and is never
normalized. The adapter maps `FireMask == -1` to an excluded mask (`valid_mask`),
and `spread_mask = valid & (PrevFireMask == 0)`. This is a deliberate
correctness fix over upstream `dataset.py` (which casts `FireMask > 0` in
train mode and passes `-1` through unmodified) and matches the project's
existing NDWS metric guardrails (`app/vision/metrics.py`).

The 6-feature subset used by upstream `main.py` is
`elevation, th, sph, pr, NDVI, PrevFireMask` (canonical channels
`0, 1, 5, 6, 8, 11`); requesting a non-canonical order is rejected.

Adapter files:
- `app/vision/asufm/data.py`: `DATA_STATS`, `clip_and_normalize`,
  `raw_to_inputs`, `raw_target`, `valid_mask`, `spread_mask`,
  `iter_split_batches`, `build_cache`.
- Cache format: normalized inputs as host NumPy `float16` (matching upstream
  `tf.cast(..., tf.float16)`), labels as `int8`, read in zarr time-chunk blocks
  so each compressed chunk is decompressed once per pass.

Local split counts verified from the archives:
- train 14,979 tiles; eval 1,877 tiles; test 1,689 tiles (64×64, 1 km, 24 h).
- test: 6,727,699 valid cells, 190,445 unknown labels, 84,331 next-day
  positives, 60,758 spread positives, 65,135 previous-day positives.

## 4. Model and training configuration

Model (`app/vision/asufm/model.py`, pure PyTorch):
- `PatchEmbed`: Conv2d `patch_size=4, stride=4`, 12→96, LayerNorm.
- Encoder: 4 stages, dims `96/192/384/768`, depths `[2,2,2,2]`, heads
  `[3,6,12,24]`, Swin blocks with Focal Modulation (`focal=True`) and
  `PatchMerging` after stages 0–2. Relative-position window attention;
  attention masks built for shifted stage-0 block 1.
- Decoder: `PatchExpand` ×2 twice, `FinalPatchExpand_X4` once, 1×1 Conv2d
  logit head (`bias=False`), output `(B,1,64,64)` raw logits; sigmoid is
  applied at inference. Decoder blocks wrap Swin attention without active FM
  (unused FM modules retained for state-dict fidelity). Skip fusion follows
  upstream's double concatenation + linear projection for `mode="swin"`.
- Parameter count: 35,057,056 (12-ch) / 35,047,840 (6-ch).

Training (`app/vision/asufm/train.py`), following verified upstream
`main.py`/`train.py` defaults unless noted:
- optimizer AdamW, `lr=1e-4`, `weight_decay=0.05`, `amsgrad=True`;
  gradient clip 1.0.
- batch size 16, 10 epochs, seed 0 (to align with the compact U-Net seed-0
  baseline; upstream default seed is 42).
- per-step linear warm-up (5% of steps) then cosine annealing to 0;
  reference uses `CosineAnnealingLR` + `pytorch_warmup.UntunedLinearWarmup`.
- loss: masked weighted BCE with logits, fire weight ×3.0, mean over valid
  pixels; `FireMask == -1` excluded (correction vs upstream).
- precision: the clean rerun suite uses `--no-amp` (float32 on CUDA), which
  was faster than bf16 autocast here and avoids scaler/underflow issues.
  The earlier bf16 run (0.3476 / 0.2534) is superseded by the clean runs
  below; the code still supports bf16 autocast when `--no-amp` is omitted.
- baseline protocol: no spatial augmentation (`sampling='original'`, as
  upstream `main.py`).
- selection: best **eval** `pr_auc_all`; test split is opened only after the
  best checkpoint is selected and is scored once.
- runtime device/versions/command are recorded in `docs/vision/asufm_eval.json`.
  The best checkpoint may be saved to a git-ignored temp path outside the
  repository and reloaded for the single test scoring pass; no weights are
  committed.

### Predeclared comparison and improvement protocol (recorded before fitting)

1. **Clean baseline (12-channel):** rerun `--features 12 --epochs 10
   --batch-size 16 --seed 0` and `--seed 1` on CUDA so both seeds have complete
   end-to-end JSON written in one run (no reconstruction), with per-tile
   prediction score aggregates and temp-checkpoint reload before test scoring.
2. **Feature-subset comparison:** run the upstream `main.py` 6-feature subset
   (`elevation, th, sph, pr, NDVI, PrevFireMask`) with `--features 6 --epochs
   10 --batch-size 16 --seed 0`, identical split, loss, schedule and selection.
3. **Predeclared single improvement candidate — D4 dihedral augmentation with
   consistent wind-direction rotation:** train the canonical 12-channel config
   with `--augment-d4 --epochs 10 --batch-size 16 --seed 0`, training only
   (eval/test unchanged). Rationale: 64x64 NDWS tiles have no canonical
   orientation and spread positives are sparse; random D4 transforms (identity,
   90/180/270° rotations, horizontal/vertical flips, and two diagonal
   reflections) multiply the effective training set and may improve
   generalisation/eval PR-AUC. The `th` channel is rotated consistently under
   the stored south-up convention (row 0 = southern edge, column 0 = western
   edge; wind azimuth clockwise from north): `th' = a*th + b (mod 360)` with
   (a,b) = (1,0), (1,90), (1,180), (1,270), (-1,0), (-1,180), (-1,90),
   (-1,270) for the eight transforms respectively. No other architecture,
   loss, schedule or augmentation change is tried; selection remains eval
   `pr_auc_all` and test is scored once after selection.
4. **Comparison rule:** report seed0/seed1 mean and spread (std min/max) on the
   same 1,689-tile test split; choose the improvement only if its eval-selected
   test score beats the clean 12-channel seed0 baseline on both PR-AUC all and
   PR-AUC spread (no test-based selection of hyperparameters; only the one
   predeclared candidate is run).

## 5. Dependencies and environment

No new packages were installed and the shared `.venv` was not modified.
The implementation needs only `torch`, `numpy` and `numcodecs` (via the
existing NDWS zip reader). Tests ran with `../ootyhacks/.venv` (CPU,
`torch 2.11.0+cpu`); training used the existing separate CUDA environment
`C:\Users\User\AppData\Local\Temp\opencode\venv_cuda` (`torch 2.11.0+cu130`,
NVIDIA GeForce RTX 4060 Laptop GPU). The `ootyhacks-nightly` worktree has no
`.venv` of its own, so commands were run from the worktree root with the
sibling worktree's existing interpreter and the sibling worktree's local NDWS
data (`../ootyhacks/data/vision/ndws/data`).

## 6. Commands

```powershell
# tests (from ootyhacks-nightly worktree; sibling shared venv)
..\ootyhacks\.venv\Scripts\python.exe -m pytest tests/test_vision/test_asufm.py tests/test_vision/test_model_feasibility.py -q
..\ootyhacks\.venv\Scripts\python.exe -m pytest tests -q

# primary clean run (GPU temp env); written directly to docs/vision/asufm_eval.json
C:\Users\User\AppData\Local\Temp\opencode\venv_cuda\Scripts\python.exe -u -m app.vision.asufm.train `
  --ndws-dir ..\ootyhacks\data\vision\ndws\data --out docs/vision/asufm_eval.json `
  --weights-out C:\Users\User\AppData\Local\Temp\opencode\asufm_seed0_best.pt `
  --epochs 10 --batch-size 16 --seed 0 --no-amp --eval-batch-size 64 --test-batch-size 64 `
  --companions C:\Users\User\AppData\Local\Temp\opencode\asufm_eval_seed1.json `
               C:\Users\User\AppData\Local\Temp\opencode\asufm_eval_6ch_seed0.json `
               C:\Users\User\AppData\Local\Temp\opencode\asufm_eval_d4_seed0.json

# companion runs (same flags; out/weights paths changed)
#   seed 1:   --seed 1
#   6-feat:   --features 6 --seed 0
#   D4:       --augment-d4 --seed 0
```

## 7. Results and honesty note

All four clean runs used 10 epochs, batch 16, seed 0/1 as listed, CUDA
(`NVIDIA GeForce RTX 4060 Laptop GPU`, torch `2.11.0+cu130`), float32
(`--no-amp`), eval-selected best checkpoint, temp checkpoint reload, and one
test scoring pass. Every run exited 0 and wrote its JSON directly.

**Clean 12-channel seed table (test split, 1,689 tiles):**

| Run | Best eval epoch | PR-AUC all | PR-AUC spread | Brier all | Brier spread | Runtime s |
|---|---:|---:|---:|---:|---:|---:|
| ASUFM 12-ch seed 0 | 10 | 0.346784 | 0.255767 | 0.011430 | 0.009162 | 992.3 |
| ASUFM 12-ch seed 1 | 6 | 0.349314 | 0.257371 | 0.011502 | 0.009232 | 1326.9 |
| **Mean ± std (population)** | — | **0.348049 ± 0.001265** | **0.256569 ± 0.000802** | **0.011466 ± 0.000036** | **0.009197 ± 0.000035** | — |
| Min / max | — | 0.346784 / 0.349314 | 0.255767 / 0.257371 | 0.011430 / 0.011502 | 0.009162 / 0.009232 | — |

Per-tile prediction aggregates are in `docs/vision/asufm_eval.json`:
`tile_brier_mean 0.01122538`, `tile_pr_auc_mean 0.49454` over 1,487 tiles with
defined tile PR-AUC; each `per_tile` row now carries `brier` and `pr_auc`.
Best eval metrics: seed 0 `pr_auc_all 0.290362`, `pr_auc_spread 0.239483`,
`brier_all 0.012745`; seed 1 `pr_auc_all 0.287296`, `pr_auc_spread 0.238714`,
`brier_all 0.012668`.

**12-channel vs upstream 6-feature subset (seed 0, same split/protocol):**

| Features | Best eval epoch | PR-AUC all | PR-AUC spread | Brier all | Brier spread | Runtime s |
|---|---:|---:|---:|---:|---:|---:|
| 12-ch canonical (`get_asufm_12_configs`) | 10 | 0.346784 | 0.255767 | 0.011430 | 0.009162 | 992.3 |
| 6-ch upstream `main.py` subset | 7 | 0.342181 | 0.254757 | 0.011150 | 0.008959 | 1201.0 |
| 12-ch − 6-ch | — | +0.004603 | +0.001010 | +0.000280 | +0.000203 | — |

The canonical 12-channel config beats the 6-feature subset on both PR-AUCs
(and the 12-ch seed-1 run also beats it on both); the 6-feature run has
slightly lower Brier.

**Predeclared improvement candidate — D4 augmentation (rejected):**

| Run | Best eval epoch | PR-AUC all | PR-AUC spread | Brier all | Brier spread | Runtime s |
|---|---:|---:|---:|---:|---:|---:|
| 12-ch seed 0 baseline | 10 | 0.346784 | 0.255767 | 0.011430 | 0.009162 | 992.3 |
| 12-ch seed 0 + D4 (`th` rotated) | 9 | 0.332166 | 0.239940 | 0.012052 | 0.009654 | 952.2 |

D4 augmentation reduced both test PR-AUCs (−0.0146 all, −0.0158 spread) and
raised Brier; best eval PR-AUC fell from 0.290362 to 0.271346. Per the
predeclared rule the candidate is **rejected** and the baseline stays.

**Comparison with project baselines (test split):**

| Model | PR-AUC all | PR-AUC spread | Brier all | Brier spread |
|---|---:|---:|---:|---:|
| Persistence | 0.1065 | 0.0092 | 0.015269 | 0.009221 |
| SFSU U-Net mean (3 seeds) | 0.3508 | 0.2551 | — | — |
| Compact U-Net seed0 | 0.3601 | 0.2660 | 0.010814 | 0.008579 |
| R5 U-Net (5-copy average) | 0.3736 | 0.2834 | 0.009488 | 0.007618 |
| ASUFM 12-ch seed 0 | 0.346784 | 0.255767 | 0.011430 | 0.009162 |
| ASUFM 12-ch seed 1 | 0.349314 | 0.257371 | 0.011502 | 0.009232 |
| **ASUFM 12-ch 2-seed mean** | **0.348049** | **0.256569** | **0.011466** | **0.009197** |

**Verdict:** The clean 2-seed ASUFM mean beats the previous reconstructed
0.3476 / 0.2534 PR-AUC record on both metrics (seed 1 alone beats it on both;
clean seed 0 is −0.0008 all but +0.0024 spread, with worse Brier than the
earlier bf16 run; that earlier record is superseded). Against project
baselines, ASUFM beats persistence by a large margin, is **below SFSU U-Net
mean on PR-AUC all (−0.0028) but slightly above it on PR-AUC spread (+0.0015)**,
and remains below compact U-Net seed0 and R5 U-Net on both PR-AUCs. All
results are external NDWS (US-only, 1 km, next-day) evidence, **not PS1/CAL01
evidence**; ASUFM is not wired into replay, registry, API or UI.

**Clean provenance:** `docs/vision/asufm_eval.json` was written directly by
the primary seed-0 run at the end of its single test scoring pass (exit 0),
with `provenance.completed_in_one_run: true`, no post-hoc reconstruction, and
the three companion JSONs (seed 1, 6-ch, D4) embedded as `companion_runs` /
`all_runs` plus `multi_seed_summary`. Best checkpoints were saved to git-
ignored temp paths (`C:\Users\User\AppData\Local\Temp\opencode\...`), reloaded
from disk, and used for test scoring; no weights are committed. The JSON now
contains real per-tile prediction aggregates (`score_aggregates_available:
true`, per-tile `brier` and `pr_auc`), not only label counts. The earlier
post-hoc reconstruction caveat no longer applies.
