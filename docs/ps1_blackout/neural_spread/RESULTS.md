# M7 synthetic spread comparison

**Keep M7 experimental.** M7 led mean average precision on all four targets in this run. The advantage over the matched U-Net was just 0.000961 at 30 minutes and 0.006878 at 60 minutes. The refitted blend gave lower Brier error for both spread horizons. The matched U-Net also gave marginally lower affected-state Brier error than M7.

Only three of the four held-out fires contributed spread positives. At 30 minutes M7 beat the matched U-Net on SYN007 and lost on SYN008 and SYN009. At 60 minutes M7 beat the refitted blend only on SYN009, where its PR-AUC was 0.256784 versus 0.17413 for the blend. That one fire was enough to reverse the mean comparison. No registry or replay change is recommended from this split.

These are synthetic fires sharing our simulator assumptions. They provide no real-fire validation. CAL01 remains one fire also used for tuning, with optimistic scores. This experiment used neither its truth nor its saved weights. No blind scores are inferred.

## Mean PR-AUC (higher is better)

| Model | Burning | Affected | New 30 min | New 60 min |
|---|---:|---:|---:|---:|
| M7 | 0.341980 | 0.777133 | 0.111872 | 0.199368 |
| Matched small U-Net | 0.331503 | 0.748073 | 0.110910 | 0.192489 |
| Native CNN + blend affected | 0.327186 | 0.696884 | 0.098042 | 0.193397 |
| Refitted blend | 0.339509 | 0.689864 | 0.090826 | 0.184483 |
| Physics fallback | 0.067942 | 0.640690 | 0.017464 | 0.036078 |

## Mean Brier (lower is better)

| Model | Burning | Affected | New 30 min | New 60 min |
|---|---:|---:|---:|---:|
| M7 | 0.016577 | 0.016749 | 0.007191 | 0.015286 |
| Matched small U-Net | 0.017103 | 0.016747 | 0.007523 | 0.015375 |
| Native CNN + blend affected | 0.022881 | 0.019177 | 0.010773 | 0.020263 |
| Refitted blend | 0.016761 | 0.020182 | 0.007098 | 0.014721 |
| Physics fallback | 0.044571 | 0.174172 | 0.014725 | 0.042572 |

## M7 by held-out fire

Each column lists burning, affected, 30-minute spread and 60-minute spread in that order. Counts are cell-checkpoint observations.

| Fire | Positive observations | M7 PR-AUC | M7 Brier |
|---|---|---|---|
| SYN006 | 0 / 5 / 0 / 0 | null / 0.403297 / null / null | 0.000678 / 0.002399 / 0.000316 / 0.001473 |
| SYN007 | 943 / 3032 / 299 / 674 | 0.378324 / 0.934912 / 0.099818 / 0.176400 | 0.036254 / 0.031928 / 0.014436 / 0.030778 |
| SYN008 | 396 / 1086 / 179 / 387 | 0.366059 / 0.882009 / 0.082040 / 0.164918 | 0.015575 / 0.015551 / 0.008843 / 0.018451 |
| SYN009 | 332 / 1256 / 105 / 212 | 0.281558 / 0.888314 / 0.153756 / 0.256784 | 0.013802 / 0.017116 / 0.005167 / 0.010441 |

SYN006 contributes only to affected PR-AUC and to all four Brier means. SYN007–009 have positives for every target. Among the training fires only SYN002 lacks active-burning and spread positives. See [full precision scores, counts and configuration](../outputs/neural_spread.json) and [training protocol](ARCHITECTURE.md).

## Verification and environment

- Based on main at `f62e2fc`. The ignored organizer inputs were restored locally from the archived PS1 release. No dataset, checkpoint, downloaded weights or model registry changes are included.
- The run trained on SYN000–005 and tested SYN006–009, with 67 feature channels and five checkpoints per fire. The matched networks each used five seeds and 600 updates per seed. The native CNN has only three heads. The affected estimate in its comparison comes from the blend and is subsequently constrained by CNN burning.
- All 80 model/fire/target records matched the archived evaluation's row and positive counts. Independent per-fire averaging reproduced all 40 reported means to within 1e-12. Physics PR-AUC and Brier matched the archive exactly. The blend was refitted and its results differ slightly from the archive. All comparisons here use the current run.
- CUDA training ran on NVIDIA GeForce RTX 5060 Laptop GPU with Python 3.14.10 and PyTorch 2.15.0+cu134 (CUDA 13.4). The locally available pinned PyTorch 2.11.0+cpu build had no CUDA. Tests ran with that pinned CPU build on Python 3.12.16. No dependency files changed. Training runtime was 1142.071 seconds. Both environments used OMP_NUM_THREADS=4 and OPENBLAS_NUM_THREADS=1.
- Commands below ran from the repository root. All exited 0. Pytest cache and automatic bytecode writes were disabled. Local absolute environment paths in warnings are shortened to `<env>`.

<details>
<summary>Validation commands and output</summary>

```text
python -m pytest tests/test_neural_spread.py -q
.....                                                                    [100%]
5 passed in 31.71s

python -m pytest tests -q
........................................................................ [ 67%]
..................................                                       [100%]
============================== warnings summary ===============================
..\auditenv\Lib\site-packages\fastapi\testclient.py:1
  <env>\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyPacked has no __module__ attribute

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyObject has no __module__ attribute

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type swigvarlink has no __module__ attribute

tests/test_risk_trust.py::test_platt_calibration_improves_miscalibrated_scores
tests/test_risk_trust.py::test_trust_layer_end_to_end_synthetic
tests/test_risk_trust.py::test_coverage_by_trust_both_methods_and_empty_subsets
tests/test_risk_trust.py::test_trust_layer_low_support_and_group_flags
tests/test_risk_trust.py::test_trust_layer_low_support_and_group_flags
tests/test_risk_trust.py::test_synthetic_selftest_is_labelled_and_complete
tests/test_risk_trust.py::test_build_report_missing_data_is_explicit
  <env>\Lib\site-packages\sklearn\linear_model\_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
    warnings.warn(depr_msg, FutureWarning)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
106 passed, 11 warnings in 132.89s (0:02:12)

python -m compileall -q app/ps1/neural_spread
```

Compileall produced no output.

</details>

<details>
<summary>Training and evaluation command and output</summary>

```text
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5
{"train": ["SYN000", "SYN001", "SYN002", "SYN003", "SYN004", "SYN005"], "test": ["SYN006", "SYN007", "SYN008", "SYN009"], "seed": 0, "seeds": [0, 1, 2, 3, 4], "cutoffs": [18, 30, 42, 54, 66], "steps_per_seed": 600, "batch": 16, "crop": 40, "learning_rate": 0.002, "model_class": "ResNet18UNet", "width": 16, "comparator": "models.make_unet (four heads)", "blend_config": {"bag": 5, "lgb_trees": 300, "et_trees": 300, "mlp_epochs": 40, "cnn_seeds": 5, "cnn_steps": 600}, "device": "cuda", "cuda_available": true, "device_name": "NVIDIA GeForce RTX 5060 Laptop GPU", "torch_version": "2.15.0+cu134", "cuda_version": "13.4", "python": "3.14.10", "versions": {"numpy": "2.5.4", "pandas": "3.1.2", "lightgbm": "4.7.0", "scikit-learn": "1.10.0", "scipy": "1.18.1"}}
  out-of-fold 1/6
  out-of-fold 2/6
  out-of-fold 3/6
  out-of-fold 4/6
  out-of-fold 5/6
  out-of-fold 6/6
  out-of-fold 1/6
  out-of-fold 2/6
  out-of-fold 3/6
  out-of-fold 4/6
  out-of-fold 5/6
  out-of-fold 6/6
  out-of-fold 1/6
  out-of-fold 2/6
  out-of-fold 3/6
  out-of-fold 4/6
  out-of-fold 5/6
  out-of-fold 6/6
  out-of-fold 1/6
  out-of-fold 2/6
  out-of-fold 3/6
  out-of-fold 4/6
  out-of-fold 5/6
  out-of-fold 6/6
small_unet seed 0 complete
small_unet seed 1 complete
small_unet seed 2 complete
small_unet seed 3 complete
small_unet seed 4 complete
ResNet18UNet seed 0 complete
ResNet18UNet seed 1 complete
ResNet18UNet seed 2 complete
ResNet18UNet seed 3 complete
ResNet18UNet seed 4 complete
trained_blend {'burning_now': 0.33950912253631405, 'affected_now': 0.689863927099896, 'new_affected_3': 0.09082566005414906, 'new_affected_6': 0.18448344917497084} {'burning_now': 0.016760692747115682, 'affected_now': 0.020182072763875285, 'new_affected_3': 0.00709839810686636, 'new_affected_6': 0.014720510295584945}
physics_baseline {'burning_now': 0.06794249606850368, 'affected_now': 0.640689542706835, 'new_affected_3': 0.017464431134194307, 'new_affected_6': 0.0360777834040897} {'burning_now': 0.04457116316393424, 'affected_now': 0.1741720607064463, 'new_affected_3': 0.014724608048799903, 'new_affected_6': 0.04257162631735725}
native_cnn_with_blend_affected {'burning_now': 0.32718629772680663, 'affected_now': 0.6968841785733322, 'new_affected_3': 0.09804241403491071, 'new_affected_6': 0.19339652382567832} {'burning_now': 0.022880507043842445, 'affected_now': 0.0191774815341839, 'new_affected_3': 0.010772956313953896, 'new_affected_6': 0.02026274816436579}
small_unet_4head {'burning_now': 0.3315033106274821, 'affected_now': 0.748072948418335, 'new_affected_3': 0.11091020103590406, 'new_affected_6': 0.19248941380085904} {'burning_now': 0.017102770504595376, 'affected_now': 0.016747282893934783, 'new_affected_3': 0.007522937450199288, 'new_affected_6': 0.015375110748740548}
m7 {'burning_now': 0.341980484481684, 'affected_now': 0.7771329871959727, 'new_affected_3': 0.11187152661939737, 'new_affected_6': 0.19936760599517436} {'burning_now': 0.016577229430768652, 'affected_now': 0.016748566885400443, 'new_affected_3': 0.007190561401044628, 'new_affected_6': 0.015285687098960112}
docs/ps1_blackout/outputs/neural_spread.json runtime_seconds=1142.071
```

</details>
