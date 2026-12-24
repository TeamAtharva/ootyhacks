# M5 data research (verified 24 Dec 2026)

Provenance notes for the experimental M5 thermal-picture reader. Nothing here is PS1 data or PS1
evidence.

## FLAME 3 computer-vision subset (Sycan Marsh)

- Dataset: `https://www.kaggle.com/datasets/brycehopkins/flame-3-computer-vision-subset-sycan-marsh`
  (version 1, last updated 2024-05-21, owner Bryce Hopkins).
- Paper: Hopkins et al., *FLAME 3 Dataset* (`https://arxiv.org/html/2412.02831v2`).
- Licence: **MIT** on the live Kaggle Data Card and `kaggle datasets download` output
  (`License(s): MIT`). The CC BY 4.0 claim in one secondary paper did not match the live card.
- Archive: `flame-3-computer-vision-subset-sycan-marsh.zip` (6.23 GiB; 2,952 files, 7,535,535,691
  bytes listed by the Kaggle files API).
- Verified archive folders and counts:
  - `FLAME 3 CV Dataset (Sycan Marsh)/Fire/Thermal/Raw JPG/` - 622 `.JPG`
  - `FLAME 3 CV Dataset (Sycan Marsh)/Fire/Thermal/Celsius TIFF/` - 622 `.TIFF`
  - `FLAME 3 CV Dataset (Sycan Marsh)/No Fire/Thermal/Raw JPG/` - 116 `.JPG`
  - `FLAME 3 CV Dataset (Sycan Marsh)/No Fire/Thermal/Celsius TIFF/` - 116 `.TIFF`
  - Also present: Fire/No Fire `RGB/Raw` and `RGB/Corrected FOV`, not used by M5.
- Mapping into `data/vision/flame3/` (only the two thermal modalities):
  - `fire/jpg/*.JPG` (622), `fire/tiff/*.TIFF` (622)
  - `nofire/jpg/*.JPG` (116), `nofire/tiff/*.TIFF` (116)
- Download command used (credentials from the user's Kaggle configuration, never printed or
  committed):

  ```powershell
  kaggle datasets download -d brycehopkins/flame-3-computer-vision-subset-sycan-marsh `
    -p data/vision/flame3_raw
  ```

- Verified TIFF encoding on extracted files: single-band `float32`, `640x512` pixels (width 640,
  height 512), values already in degrees C with no scale/offset, finite values only (for example
  `fire/tiff/00001.TIFF` spans -22.79 C to 573.02 C). Raw thermal JPEGs are `640x512` RGB images
  (converted to brightness `L` by M5) with EXIF `DateTime` (tag 306, for example
  `2022:10:26 19:00:51`) used for capture-time splitting.

## SegFormer-B0 backbone (`nvidia/mit-b0`)

- Repository: `https://huggingface.co/nvidia/mit-b0`, commit
  `80983a413c30d36a39c20203974ae7807835e2b4`.
- Files downloaded locally into `data/vision/flame3/mit-b0/`: `.gitattributes` (690 B),
  `README.md` (3,346 B), `config.json` (70,043 B), `preprocessor_config.json` (272 B),
  `pytorch_model.bin` (14,380,029 B). `tf_model.h5` was skipped.
- Upstream licence: NVIDIA Source Code License for SegFormer
  (`https://github.com/NVlabs/SegFormer/blob/master/LICENSE`), research/evaluation only; the
  fine-tuned weights inherit that restriction.
- Loaded locally with `transformers 5.27.1`, `torch 2.11.0+cu130`,
  `SegformerForSemanticSegmentation.from_pretrained(..., num_labels=1, local_files_only=True)`
  (new `decode_head.*` parameters initialized as expected).

## Training and export environment

- The repository `.venv` pins the CPU/ONNX runtime dependencies from `requirements.txt` and does not
  include `transformers`.
- Training and ONNX export used a separate CUDA environment
  (`C:\Users\User\AppData\Local\Temp\opencode\venv_cuda`) with `torch 2.11.0+cu130` (CUDA available
  on `NVIDIA GeForce RTX 4060 Laptop GPU`), `transformers 5.27.1`, `onnx 1.24.0`,
  `onnxruntime 1.32.0`, `onnxscript 0.7.2`.
- Split and threshold selection follow `app/vision/m5_train.py` and `app/vision/m5_gate.py`: grouped
  by capture time, chosen by picture counts before training; practice pictures choose the epoch,
  pixel cut and picture gate; the 109 test pictures (including 27 no-fire pictures) are scored once.
- ONNX export (`app/vision/m5_gate.py --export`): input `x` of shape `[1, 3, 512, 640]` float32,
  output `logits` of shape `[1, 1, 512, 640]`, bilinear upsample with `align_corners=False`,
  opset 17, legacy TorchScript exporter (`dynamo=False`).
- Verified 24 Dec run: split 502 train / 110 practice / 109 test (82 fire, 27 no-fire; 17 pictures
  left out by the time guard, matching the committed split). Best gate epoch 35: practice F1 .809,
  cut 3.0, gate 5.065673828125; held-out test F1 .789, IoU .651, precision .962, recall .668,
  false fire 0 of 27 no-fire pictures (0%, limit 5%), 1 of 82 fire pictures missed. The recorded
  rules pass on this run, but the same test pictures were scored by earlier attempts and are from
  one burn, so M5 stays experimental and is not wired into PS1 replay, forecast or crew plan.
- ONNX load verified: `onnxruntime` reports input `x [1, 3, 512, 640] tensor(float)` and output
  `logits [1, 1, 512, 640] tensor(float)`. `read_picture` smoke test on `fire/jpg/00001.JPG` and a
  PNG conversion returns `fire_found=true`, 8787 fire pixels; `nofire/jpg/00001.JPG` returns
  `fire_found=false`.

## Grouped capture-time-block CV (fresh evaluation, 24 Dec 2026)

Replaced the reused 109-picture test claim with a fresh grouped cross-validation over all 738 FLAME 3
thermal pictures. The 17 capture-time blocks from `m5_train.blocks` (600 s session gap, 90 s blocks
for the long no-fire flight) were split into four disjoint folds, balancing fire and no-fire counts.
Every block stays whole inside one part of a fold; the 15 s `m5_train.guard` is applied across
train/practice/evaluation so no picture within 15 s of another part is scored. All 738 pictures were
assigned to blocks/folds; **702 were scored after the guard** (612 fire, 90 no-fire; 36 evaluation
pictures were left out by the 15 s guard). Evaluation folds have 20-25 no-fire pictures each (the
original reused split had 27), so the false-fire limit is checked on each fold's actual share.

Within each fold, remaining blocks were split into train and practice (whole blocks; practice near
18% fire / 20% no-fire). Seed 0 and seed 1 SegFormer-B0 gate models were trained from `nvidia/mit-b0`
for 15 epochs each; the best epoch, pixel cut and picture gate were chosen on practice pictures only.
The evaluation blocks were scored once after selection. The brightness baseline cut was also chosen
on practice only. Predeclared limits remain F1 >= .70, gain over brightness >= .05, false-fire <= 5%.
Command: `python app/vision/m5_gate.py --cv --epochs 15 --seeds 0 1`.

| Fold | Seed | F1 | IoU | Precision | Recall | False fire / no-fire | Missed fire | Gain vs brightness | Pass |
|---|---|---|---|---|---|---|---|---|---|
| 1 (180 pics: 159F/21N; bright F1 .004) | 0 | .782 | .642 | .727 | .846 | 0/21 (0%) | 0/159 | +.777 | yes |
| 1 | 1 | .763 | .617 | .787 | .741 | 0/21 (0%) | 0/159 | +.759 | yes |
| 2 (192 pics: 168F/24N; bright F1 .074) | 0 | .844 | .729 | .765 | .939 | 0/24 (0%) | 0/168 | +.769 | yes |
| 2 | 1 | .828 | .706 | .729 | .958 | 0/24 (0%) | 0/168 | +.754 | yes |
| 3 (165 pics: 145F/20N; bright F1 .072) | 0 | .799 | .666 | .917 | .708 | 0/20 (0%) | 4/145 | +.728 | yes |
| 3 | 1 | .809 | .680 | .901 | .734 | 1/20 (5.0%) | 1/145 | +.737 | yes |
| 4 (165 pics: 140F/25N; bright F1 .180) | 0 | .831 | .711 | .801 | .864 | 0/25 (0%) | 0/140 | +.651 | yes |
| 4 | 1 | .829 | .708 | .816 | .843 | 0/25 (0%) | 0/140 | +.649 | yes |

Aggregate across folds (mean +/- sample std):

| Seed | F1 | IoU | Precision | Recall | False fire (total) | Missed fire (total) | Folds passing |
|---|---|---|---|---|---|---|---|
| 0 | .814 +/- .028 | .687 +/- .040 | .803 +/- .082 | .840 +/- .096 | 0/90 (0.0%) | 4/612 | 4/4 |
| 1 | .807 +/- .031 | .678 +/- .043 | .808 +/- .072 | .819 +/- .105 | 1/90 (1.1%) | 1/612 | 4/4 |
| both (8 runs) | .811 +/- .028 | .682 +/- .039 | .805 +/- .072 | .829 +/- .094 | 1/90 (1.1%) | 5/612 | 8/8 |

Seed variation: per-fold seed differences in F1 (seed 1 minus seed 0) ranged from -.019 to +.010;
both seeds passed all four folds under the unchanged limits. Fold variation (F1 .763-.844) is larger than seed variation,
reflecting the small number of capture blocks and one Oregon burn. These CV results supersede the
reused-test claim and are stored in `docs/vision/m5_gate_eval.json`; M5 remains experimental and is
not wired into PS1 replay, forecast or crew plan.
