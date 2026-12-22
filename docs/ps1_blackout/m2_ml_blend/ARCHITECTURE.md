# M2 ML / blend / CNN experiment architecture

## Scope and status

Implemented PS1 experiments extending the M2 LightGBM + isotonic pipeline: boosted features, a bagged LightGBM + MLP + ExtraTrees blend, a small U-Net CNN baseline, CNN+blend rank averaging, dihedral CNN augmentation, and blend-v2 corruption tests.

These are hand-run experiment scripts. They are **not** imported by `app/ps1/pipeline.py` and are not part of a runtime router. Blend v2 blind predictions exist separately; the CNN is not included in `blind_predictions_v2.csv`.

## Inputs and flow

All modules import PS1 data/helpers through `app/ps1` and read organizer PS1 CSVs (`data/ps1/` at repo root, not present in this checkout) plus `stages`/`pipeline` helpers. Retained outputs are stdout logs under `docs/ps1_blackout/logs/` and summaries in [`RESULTS.md`](RESULTS.md).

| Module | Role |
|---|---|
| `m2_eval.py` | `make_fit`, `add_feats`, `run`: reproduces the v1 baseline and sweeps bagging, spatial features, tree size/count and regularization under honest CAL01 leave-one-cutoff-out. |
| `m2_boost.py` | `boost_feats`: adds evidence time-profile, cumulative strong counts, recency, distance to strong evidence and neighbour aggregates. |
| `m2_blend.py` | `make_blend`: weighted average of 5-seed bagged LightGBM + GPU MLP bag + ExtraTrees (default weights 0.5/0.3/0.2) on boost features; plugs into `m2_eval.run`. |
| `m2_cnn.py` | Small U-Net (3 levels, width 32) on 64x64 stacked feature maps; 5-seed average; LOCO on CAL01. |
| `m2_cnn_blend.py` | Rank-averages blend-v2 probabilities with CNN predictions over CNN weights 0.0/0.3/0.5/0.7/1.0. |
| `m2_cnn_aug.py` | Reruns CNN+blend with dihedral flips/rotations and 600 steps. |
| `m2_robust.py` | Patches `stages.clean_thermal` corruption before imports and reruns blend v2 at corruption level 1 (30% lost/15% dup/10% garbage) or level 2 (50%/30%/25%). |
| `m2_robust_final.py` | Reruns the corruption test on the final blend + 30% augmented CNN at corruption levels 1 and 2; retained logs `robust_final_l1.log`, `robust_final_l2.log`. |
| `m2_router_weights.py` | Sweeps M1 physics weight mixed into the blend; confirms M1 weight 0 (at 0.1 only +.013/+.014, below the +.02 bar). |
| `m2_seed_spread.py` | Repeats the CNN+blend LOCO experiment with different seed offsets (seed 0/1/2); retained logs `seed_spread_1.log`, `seed_spread_2.log`. |
| `m2_wfm_weights.py` | Wildfire-FM zero-shot variant of `m2_router_weights.py` (copied from the 22 Dec handover). It imports `app/ps1/mm/wfm_adapter.py`, which needs external Wildfire-FM weights not present in this repository. `wfm_weights.log` in the handover was empty (not copied). |
| `m2_eval.py` also serves as the baseline harness for later scripts; imports use the original flat layout. |

## Results

From [`RESULTS.md`](RESULTS.md) (CAL01 LOCO mean PR-AUC, burning / affected / new3 / new6):

- Baseline v1 `.417/.954/.448/.632`; variants stayed near a plateau (best small changes within noise; extra features + leaves 7 + bag5 `.458/.647` on new3/new6). Brier stayed 0.070-0.071 (new3) and 0.094-0.098 (new6).
- CNN alone `.375 / — / .468 / .668`, below the blend. Rule set beforehand: join only if CNN beats blend by > .02; it did not.
- Blend v2 `.450/.956/.522/.666`.
- CNN+blend weight sweep: at 0.3 CNN, `.446 / — / .547 / .698`, meeting the pre-set `> +.02` gain rule on new3/new6 (burning -0.004). Other weights: 0.5 `.432/.536/.696`, 0.7 `.411/.515/.689`, 1.0 `.375/.468/.668`.
- Augmented CNN at weight 0.3: `.448/.554/.696`; gain over non-augmented within noise.
- Robustness blend v2: level 1 `.393/.954/.464/.632`; level 2 `.331/.946/.384/.585`. New3 remains above naive `.166`; Brier new3 0.069/0.073, new6 0.094/0.102.

## Commands

The module docstrings were updated to the post-reorganisation paths, and most scripts' `sys.path.insert` now points at `HERE/../../../app/ps1`. `m2_boost.py` and `m2_blend.py` rely on `app/ps1` already being on `sys.path` (running with cwd `app/ps1`). To be safe across older scripts, set `PYTHONPATH` to `app/ps1` while cwd is `app/ps1`:

```powershell
cd app\ps1
$env:PYTHONPATH = (Get-Location).Path
python ..\..\docs\ps1_blackout\m2_ml_blend\m2_eval.py
python ..\..\docs\ps1_blackout\m2_ml_blend\m2_boost.py
python ..\..\docs\ps1_blackout\m2_ml_blend\m2_blend.py
python ..\..\docs\ps1_blackout\m2_ml_blend\m2_cnn.py
python ..\..\docs\ps1_blackout\m2_ml_blend\m2_cnn_blend.py
python ..\..\docs\ps1_blackout\m2_ml_blend\m2_cnn_aug.py
python ..\..\docs\ps1_blackout\m2_ml_blend\m2_robust.py 1
python ..\..\docs\ps1_blackout\m2_ml_blend\m2_robust.py 2
```

Requirements: PS1 data under `data/ps1/`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `torch` (GPU optional). Scripts write stdout only, so redirect to a log if rerunning; retained logs are in `docs/ps1_blackout/logs/`.

## Verification in this audit

- `python -m compileall -q docs/ps1_blackout/m2_ml_blend` passed.
- No experiment was executed here: `lightgbm`, `torch`, `pytest` and PS1 CSVs are absent. Retained numbers come from the committed reports/logs.

## Limitations

- One calibration fire, five correlated cutoff folds, parameters and blend weights chosen on CAL01; no true held-out test.
- Blend/CNN gains over v1 are small relative to noise (differences below .02 are not meaningful for these folds).
- CNN is not included in blind v2 predictions; blind accuracy cannot be measured because truth is unavailable.
- The retained scripts' docstring paths and hardcoded `sys.path` are stale after reorganisation; only the `PYTHONPATH` invocation above restores the original import target.
- Official scoring metric and output format remain `TODO: confirm`.
- GPU-specific timings and the `RTX 5060` environment were not re-verified.

## History

M2 harness and blend/CNN results arrived in `60ed002` (2026-12-22); augmentation and v2 robustness in `e397662`; backup and requirements in `f32a4ad`; directory rename and final summaries in `dab7a7a`. See `docs/ARCHITECTURE_HISTORY.md`.
