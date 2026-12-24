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
