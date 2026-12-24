# CHAITYANYASOLVING

## Three independent GPU runs · issue #25

[Decision](RESULTS.md) · [Protocol fixed before training](FOLLOWUP.md) · [Score tables and fire support](FOLLOWUP_SCORES.md) · [Machine-readable evidence](../outputs/neural_spread_followup.json) · [QA comment](https://github.com/TeamAtharva/ootyhacks/issues/25#issuecomment-7965831010)

**Decision — retain the experimental `skip` status.** On 25 eligible synthetic fires, M7 won only 12 spread comparisons at 30 minutes and seven at 60 minutes against the full blend. Both mean differences were negative. Removing one fire at a time did not reverse either pooled comparison. The earlier eight-fire result below did not generalize to these splits. These fires use the same simulator and terrain. CAL01 is one scenario used for tuning elsewhere. No independent real-fire validation was added.

### What was run

| Run | Simulator seeds, train / validate / test | Initialization | Positive test fires, burning / affected / new 30 / new 60 | Seconds |
|---|---|---|---|---:|
| 0 | 30–39 / 40–43 / 44–53 | 0–4 | 7 / 10 / 7 / 7 | 3,688.835 |
| 1 | 1030–1039 / 1040–1043 / 1044–1053 | 5–9 | 8 / 10 / 8 / 8 | 3,768.342 |
| 2 | 2030–2039 / 2040–2043 / 2044–2053 | 10–14 | 10 / 10 / 10 / 10 | 4,145.749 |

1. Pulled `main` before starting. The experiment launched from the working tree based on `50fd6f4`. Subsequent rebases preserved the implementation, default tensor layout and original split. Upstream added demo features and a separate damaged-CAL01 evaluator without changing the shared training and scoring functions used by M7.
2. Reused the existing persistence, heat-distance, physics, native CNN and refitted blend predictors. Compared width 32 (491,364 parameters), width 44 (917,976) and M7 (919,796) with identical crops and schedules. Every run refit the blend and networks from scratch. No downloaded weights, saved models or production changes.
3. Fitted M7 and blend Platt maps on the four validation fires of each run. Tested each predictor under standard, light and heavy packet damage against identical labels. Only M7 calibration met the Brier, ECE and PR-AUC checks under standard conditions. Under heavy damage, its affected-now ranking and Brier both worsened. No calibrated model is deployed.
4. Used the 30 test fires for reporting only. Added paired hierarchical bootstrap intervals, a strict majority check in every run and a threshold of +0.020 PR-AUC against the best comparator. The five quiet fires still count for Brier. The JSON keeps their undefined spread PR-AUC values as null.
5. After saving the output, independently recomputed all 240 model/condition/target/metric means, strict win counts, leave-one-fire-out ranges and 216 paired mean gains. Directly indexing the 10,000 replicate draws reproduced all 456 percentile intervals to within 1e−12. Verified 72 distinct simulation seeds, the validation assignments and the CUDA device in all three configurations.

### CUDA execution

Local organizer inputs were already available in the ignored data directory. The CUDA environment used Python 3.14.10, torch 2.15.0+cu134, CUDA 13.4, NVIDIA GeForce RTX 5060 Laptop GPU, NumPy 2.5.4, pandas 3.1.2, LightGBM 4.7.0, scikit-learn 1.10.0 and SciPy 1.18.1. This differs from the pinned CPU test environment. The existing shared blend emitted scikit-learn’s future warning about logistic regression’s `C` argument. It completed successfully. The combined runtime includes scoring and aggregation and excludes interpreter startup and file serialization.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5 --out docs/ps1_blackout/outputs/neural_spread_followup.json
```

Exit 0. The following lines are the synthetic-only run times and final standard-condition console scores. Each model line gives PR-AUC followed by Brier. The JSON has the complete configurations, reliability bins, per-fire evidence and damage scores. Repetitive fitting progress is omitted.

```text
Run 0 runtime_seconds=3688.835
Run 1 runtime_seconds=3768.342
Run 2 runtime_seconds=4145.749
persistence {'burning_now': 0.036888756595948806, 'affected_now': 0.10354009122045486, 'new_affected_3': 0.010188174807197943, 'new_affected_6': 0.021083804627249358} {'burning_now': 0.024346186803770355, 'affected_now': 0.13467180805484144, 'new_affected_3': 0.008490145672664953, 'new_affected_6': 0.017569837189374472}
distance {'burning_now': 0.036888756595948806, 'affected_now': 0.10354009122045486, 'new_affected_3': 0.022236138067725855, 'new_affected_6': 0.04101057598406059} {'burning_now': 0.024346186803770355, 'affected_now': 0.13467180805484144, 'new_affected_3': 0.011197506407038304, 'new_affected_6': 0.030927195490534184}
trained_blend {'burning_now': 0.35557308407562827, 'affected_now': 0.7412877991719565, 'new_affected_3': 0.10444907149266534, 'new_affected_6': 0.2000470867936069} {'burning_now': 0.0167931145182928, 'affected_now': 0.02004335232192485, 'new_affected_3': 0.007952757551472836, 'new_affected_6': 0.015440295780226345}
physics_baseline {'burning_now': 0.05873702714675714, 'affected_now': 0.5587643900882256, 'new_affected_3': 0.016201458725111723, 'new_affected_6': 0.030827027935751497} {'burning_now': 0.04767536580673745, 'affected_now': 0.18787067983664507, 'new_affected_3': 0.016287305983422994, 'new_affected_6': 0.04542852438126526}
native_cnn_with_blend_affected {'burning_now': 0.3136341660531855, 'affected_now': 0.7465259765060289, 'new_affected_3': 0.09512550066944772, 'new_affected_6': 0.17889022664694543} {'burning_now': 0.02566403476029813, 'affected_now': 0.022378836792688168, 'new_affected_3': 0.013977642297166467, 'new_affected_6': 0.02652762710967507}
small_unet_4head {'burning_now': 0.31613356180206525, 'affected_now': 0.7466954174606408, 'new_affected_3': 0.1029636343460298, 'new_affected_6': 0.19138376482299574} {'burning_now': 0.017443039778286113, 'affected_now': 0.019769499250043003, 'new_affected_3': 0.007974095595039999, 'new_affected_6': 0.015404609294146226}
unet_w44 {'burning_now': 0.321083003539151, 'affected_now': 0.7477343243748729, 'new_affected_3': 0.10172569833252144, 'new_affected_6': 0.1900596965867839} {'burning_now': 0.017628090904350732, 'affected_now': 0.020008219927809, 'new_affected_3': 0.007953785190071554, 'new_affected_6': 0.015351772376727562}
m7 {'burning_now': 0.3160818874221958, 'affected_now': 0.7475348945287279, 'new_affected_3': 0.09489430995002573, 'new_affected_6': 0.17820761660374845} {'burning_now': 0.018409251544282846, 'affected_now': 0.023626872029526527, 'new_affected_3': 0.008063777371845089, 'new_affected_6': 0.015706222799255275}
m7_platt {'burning_now': 0.316081886765841, 'affected_now': 0.7474981570662969, 'new_affected_3': 0.09489430969269338, 'new_affected_6': 0.17820414214385705} {'burning_now': 0.017285890003828994, 'affected_now': 0.017595148796176442, 'new_affected_3': 0.00798127432594354, 'new_affected_6': 0.015471913363542176}
trained_blend_platt {'burning_now': 0.35557308407562827, 'affected_now': 0.7411341457029768, 'new_affected_3': 0.10444907149266534, 'new_affected_6': 0.19984877690813532} {'burning_now': 0.016887924708509985, 'affected_now': 0.020728197450772402, 'new_affected_3': 0.007992072965115142, 'new_affected_6': 0.015555774884592389}
neural_spread_followup.json runtime_seconds=11603.902
```

### Validation on current main

CPU validation used Python 3.12.16 and torch 2.11.0 with the new dependency pins in isolated test directories. The first suite passed 147 tests. After upstream introduced upload and vision tests, the first rerun of `python -m pytest tests -q` returned `6 failed, 205 passed, 8 warnings in 273.42s (0:04:33)`. Upload requests returned HTTP 500 under the long Windows sandbox temp path. Setting TEMP and TMP to a shorter writable directory outside the repository resolved all six without changing the API. `python -m pytest tests/test_api/test_uploads.py -q` gave `20 passed, 1 warning in 4.20s`. The next full run gave `211 passed, 8 warnings in 276.32s (0:04:36)`. Another pull added tests. Final commands and output follow, with machine-specific path prefixes shortened.

```text
python -m pytest tests/test_neural_spread.py -q
..............                                                           [100%]
14 passed in 17.99s

python -m pytest tests -q
........................................................................ [ 32%]
........................................................................ [ 64%]
........................................................................ [ 96%]
........                                                                 [100%]
============================== warnings summary ===============================
..\auditenv\Lib\site-packages\fastapi\testclient.py:1
  <work>\auditenv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyPacked has no __module__ attribute

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type SwigPyObject has no __module__ attribute

<frozen importlib._bootstrap>:488
  <frozen importlib._bootstrap>:488: DeprecationWarning: builtin type swigvarlink has no __module__ attribute

tests/test_ps1_replay.py::test_probabilities_are_between_0_and_1
tests/test_ps1_replay.py::test_fallback_is_visible
tests/test_ps1_replay.py::test_top_risk_fallback_labels_and_remapped_cells
tests/test_ps1_replay.py::test_top_risk_fallback_labels_and_remapped_cells
  <repo>\app\ps1\replay.py:63: UserWarning: MANIFEST.json is missing: no data hash, and library versions of the weights were not checked
    bundle, problem = train.load(weights_dir or train.WEIGHTS_DIR), None

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
224 passed, 8 warnings in 452.68s (0:07:32)

python -m compileall -q app/ps1/neural_spread
```

Compilation exited 0 with no output. The full suite warnings came from dependency deprecations and replay tests using temporary weights without a manifest. No test was excluded by name. Training used CUDA separately.

### What remains

Only three independent training populations and one terrain contribute here. The bootstrap intervals do not account for searching across comparators. The simulator, sensor corruption assumptions and the single previously tuned CAL01 scenario cannot validate real deployment. Independent fires with organizer truth are needed before reconsidering the model. The #14 record already says `skip` with a null plugin. The supported replay, weights, registry, CAL01 artifacts and requirements remain unchanged by this work.

## Earlier follow-up to issue #25 · expanded evidence

[Evaluator and tests](https://github.com/TeamAtharva/ootyhacks/commit/89da480) · [Commands and validation output](RESULTS.md#execution-and-checks) · [All per-fire scores](EXPANDED.md) · [Expanded JSON](../outputs/neural_spread_expanded.json)

**Decision.** Keep the experiment separate from replay. The spread ranking advantage survived the parameter control and removal of any single test fire on standard packets. The blend still won active-burning PR-AUC. Under severe damage M7 produced worse spread Brier error than persistence, and its extra calibration hurt 60-minute Brier. No registry entry is recommended.

### What changed after the original run

| Original evidence gap | Change and result |
|---|---|
| Four test fires, three with spread | Fixed SYN000–009 for training, SYN010–013 for calibration and SYN014–021 for final scoring. All eight test fires had affected positives. SYN019 had no active-burning or spread positives, so those three PR-AUC values are null. Keep all its Brier scores. |
| Parameter mismatch | Kept the original width-32 comparator (491,364 parameters) and added width 44 (917,976) beside M7 (919,796). Matched crop and augmentation streams, five seeds and 600 updates each. M7 beat width 44 on spread PR-AUC on 6/7 fires at 30 minutes and 7/7 at 60. |
| Missing simple controls | Added sensor-state persistence and distance from recent heat. Spread PR-AUC was 0.009622 / 0.020140 for persistence and 0.019170 / 0.035851 for distance, against M7 at 0.115689 / 0.215620 under standard conditions. |
| Single-fire sensitivity | Against the refitted blend M7 won 5/7 and 6/7 spread comparisons. Removing one eligible fire at a time always left a positive mean margin. The [tables](EXPANDED.md) retain negatives, ties, observed ranges, sample SDs by training seed and individual-fire results. |
| No validation-only calibration | Fit monotone Platt maps only on validation fires. On standard packets only M7 passed the whole-model Brier and PR-AUC rule. Extra blend calibration made both spread Brier scores worse. Coefficients and reliability counts are saved. |
| Sensor outages | Recreated full trajectories and checked undamaged packets and labels before applying light and heavy degradations. The frozen M7 60-minute PR-AUC fell from 0.215620 to 0.187326 and 0.091851 respectively. |
| Secondary transfer check | Restored the ignored CAL01 truth locally. Scored the frozen synthetic M7 once without tuning. CAL01 is one organizer fire used for tuning elsewhere. [Scores](EXPANDED.md#separate-cal01-check) remain outside synthetic averages. |
| Output location | Added repository-root default resolution and explicit `--out`. Used a new filename, preserving the original JSON. The path test changes directories without writing to the tracked output. |

### Execution record

The requested D: drive was still unavailable. The verified isolated checkout was pulled with `git pull --rebase origin main` at `0f62c70`. Only M7 paths and M7 sections of shared documents changed. The full run executed the original blend's 40 out-of-fold fits and 15 paired neural training runs before validation-only calibration and matched scoring. No model checkpoints were exported.

A separate shortened CPU fixture initially raised `ValueError: unknown checkpoint 3 for scenario 'SYN000'` because the simulator's default cutoff tuple had already been bound. Passing the chosen cutoffs explicitly fixed the fixture. It then exercised all ten variants and three damage conditions. The full run used the unchanged standard cutoffs throughout. All requested validation commands passed.

```powershell
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5 --expanded --cal01 --out docs/ps1_blackout/outputs/neural_spread_expanded.json
python -m pytest tests/test_neural_spread.py -q
python -m pytest tests -q
python -m compileall -q app/ps1/neural_spread
```

Runtime was 3,571.235 seconds on the RTX 5060 Laptop GPU. The locally installed CUDA torch version was 2.15.0+cu134. The pinned 2.11.0 CPU build ran 11 focused and 112 total passing tests. Eleven dependency warnings remain. See [results](RESULTS.md) for command output and the [architecture](ARCHITECTURE.md) for training settings.

### Remaining evidence gaps

Test new terrain and independent weather banks, repeat the entire train/validation split, isolate each corruption type, and check calibration transfer under outages. Five training seeds characterize network initialization and batching on this one split. Synthetic comparisons and one tuned organizer scenario do not establish operational reliability. The #14 owner retains the registration decision.

## Original issue #25 work log

The following record is historical. Its test fires are now part of expanded training. The original commands and results below belong only to the first split.

PS1 The Blackout · [Issue #25](https://github.com/TeamAtharva/ootyhacks/issues/25) · [Forecast work #14](https://github.com/TeamAtharva/ootyhacks/issues/14) · [Experiment commit 47cc73e](https://github.com/TeamAtharva/ootyhacks/commit/47cc73e16769adb868f327fb30367189041a143d)

**Decision — keep M7 experimental.** On the same four held-out synthetic fires, M7 ranked first on mean PR-AUC for all four outputs. Its advantage over the matched U-Net was 0.000961 at 30 minutes and 0.006878 at 60 minutes. The refitted blend had lower Brier error at both horizons. Only three evaluation fires had any spread positives. The evidence supports a larger experiment before changing replay.

[Run history](#run-history) · [Scoring and means](#what-the-run-measured) · [Per-fire results](#per-fire-score-ledger) · [Reproduction](#reproduce-the-run) · [Checks](#validation-and-evidence-checks) · [Follow-up](#what-remains-open)

## Question and boundaries

Can a small residual encoder improve cell-level forecasts at the actual PS1 scale? The experiment follows [TODO step 2.6](../../team/TODO.md) and the evidence rules in [ONBOARDING](../../team/ONBOARDING.md). It is separate from the regional risk experiments, crew simulation, image adapter and model router.

Each 64 × 64 grid represents 4,096 cells at 100 m resolution. Ten-minute steps turn horizons of three and six steps into 30 and 60 minutes. The model estimates active burning, cumulative affected state and new spread at both horizons. A newly affected cell was unaffected at the checkpoint and becomes affected by the horizon.

The data come from our own simulator. Training and evaluation fires share its assumptions, terrain and weather bank. This experiment provides no independent real-fire evidence. CAL01 is a single scenario also used for tuning. Neither its truth nor its saved weights were used here. No BLIND01 or BLIND02 accuracy is claimed.

## Run history

| Stage | Work completed | Evidence or constraint |
|---|---|---|
| 1. Establish baseline | Checked the clean Desktop clone and GitHub main at [f62e2fc](https://github.com/TeamAtharva/ootyhacks/commit/f62e2fc). Reviewed the audit, current architecture, evidence rules and synthetic benchmark. | The requested D: drive was unavailable. Work proceeded in an isolated checkout of the same revision. |
| 2. Restore inputs | Located the archived organizer PS1 release in local Git history, verified archive integrity and extracted nine CSV inputs into ignored `data/ps1/`. Left out calibration truth. | No raw data, archives or local credentials were added to the change. |
| 3. Resolve compute | Verified the GPU with PyTorch and a CUDA tensor allocation. Used the existing CUDA installation with the available LightGBM package. | The pinned local torch build was CPU-only. See the environment table below. |
| 4. Build models | Implemented a residual U-Net from scratch and adapted the existing small U-Net output layer in memory. | No torchvision, external training dataset, pretrained weights or weights download. |
| 5. Generate data | Learned the simulator's spread rule on historical transitions after holding out every fifth sorted scenario. Generated ten fires with simulated missing, duplicate, invalid and delayed readings. | The spread-rule check used 2,483 transitions. Average precision was 0.534673 with positive fraction 0.196939. This checks the generator separately from M7. |
| 6. Separate fires | Trained on SYN000–005 and evaluated on SYN006–009. Used steps 18, 30, 42, 54 and 66 for each. | 30 training grids and 20 test grids. No fire crossed the split. |
| 7. Refit baseline | Rebuilt the complete synthetic blend. Four targets each used six out-of-fold fits across training fires. | All 24 folds completed. The original three-head CNN was refitted as part of this bundle. |
| 8. Exercise CUDA | Ran a separate two-update check on random tensors for each matched architecture. | Both returned `(2, 4, 64, 64)`. The smoke test used 68 placeholder channels. The measured run used 67 real feature channels from the pipeline. |
| 9. Train comparison | Completed seeds 0–4 for each matched network at 600 updates per seed. | 3,000 updates per architecture. Five predictions were averaged per architecture. The scores describe ensembles, not individual seeds. |
| 10. Score and verify | Scored all five predictors on the same generated truth and checked counts and means against the evidence files. | End-to-end evaluation took 1,142.071 seconds (19 minutes 2.071 seconds). No per-stage timing or individual seed scores were recorded. |
| 11. Deliver | Validated the code, pulled main, pushed the isolated eight-file experiment, verified the remote SHA and fast-forwarded the Desktop checkout. | This issue report documents that completed run. It adds no training or production changes. |

## Implementation map

All eight files below arrived in the [original experiment commit](https://github.com/TeamAtharva/ootyhacks/commit/47cc73e16769adb868f327fb30367189041a143d). The present report is the only file added for issue #25.

| File | Purpose |
|---|---|
| [Package entry](../../../app/ps1/neural_spread/__init__.py) | Keeps the challenger separate from replay and registration. |
| [model.py](../../../app/ps1/neural_spread/model.py) | Residual blocks, encoder, skip decoder, matched baseline and probability constraints. |
| [fit.py](../../../app/ps1/neural_spread/fit.py) | Seeded batches, augmentation, loss, optimization and ensemble inference. |
| [evaluate.py](../../../app/ps1/neural_spread/evaluate.py) | Fire generation, split checks, feature alignment, baseline refits, scoring and JSON export. |
| [test_neural_spread.py](../../../tests/test_neural_spread.py) | CPU-safe shape, constraint, seed, split and metric tests. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Data contract and model design. |
| [RESULTS.md](RESULTS.md) | Original summary and expandable console transcripts for training and validation. |
| [neural_spread.json](../outputs/neural_spread.json) | Full-precision scores, class prevalence, per-fire counts, feature names, versions, seeds and runtime. |

### How the comparison was kept fair

- **Inputs.** `clean.build_snapshot` uses packets available by the checkpoint. `features.build` produces heat histories, neighborhood summaries, estimated state and simulated spread. Training-only quantile scaling and identical feature order are shared across the paired networks. Labels are aligned by cell ID.
- **M7.** A full-resolution 3 × 3 stem feeds four stages of two residual blocks at widths 16, 32, 64 and 128. The final three stages downsample. Three bilinear upsampling blocks join the encoder skips. A 1 × 1 head produces four logits.
- **Matched U-Net.** The existing three-level width-32 `models.make_unet` receives a four-channel output convolution in memory. This isolates the architecture comparison without editing the shared implementation.
- **Paired training.** Each update uses 16 crops of 40 × 40, horizontal flips and quarter turns. A separate seeded crop generator keeps both networks on the same windows. Both optimize unweighted binary cross-entropy over burnable cells and four unconditional targets with AdamW at 0.002.
- **Inference.** Average sigmoid probabilities over the five full-grid predictions. Zero rock cells, enforce affected ≥ burning and 60-minute ≥ 30-minute spread. No extra calibrator was fitted to the matched networks.
- **Original CNN.** The existing network predicts burning and two conditional spread heads. Its missing affected estimate is borrowed from the refitted blend. Each spread probability is multiplied by one minus that estimate. The final constraint can raise affected to match CNN burning. Its affected score therefore measures a hybrid.
- **Refitted blend.** Used the existing full blend and default `forecast.predict_snapshot` including the CNN rank contribution and conditional spread adjustment. The existing training configuration used five bags, 300 LightGBM trees, 300 Extra Trees, 40 MLP epochs and five CNN seeds at 600 steps each.
- **Physics.** Used `replay.physics_forecast` with the same historical ignition estimator. No CAL01 checkpoint was loaded.

## What the run measured

The scorer joins predictions to truth by fire, checkpoint and cell, then restricts evaluation to burnable cells. Each held-out fire has 19,450 scored cell-checkpoint pairs, or 77,800 across the test set per target. A cell can appear at several checkpoints. Counts describe observations, not unique hectares.

| Fire | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| SYN000 (train) | 666 | 2045 | 208 | 455 |
| SYN001 (train) | 86 | 364 | 39 | 72 |
| SYN002 (train) | 0 | 15 | 0 | 0 |
| SYN003 (train) | 581 | 1962 | 274 | 535 |
| SYN004 (train) | 303 | 1059 | 130 | 258 |
| SYN005 (train) | 702 | 2346 | 242 | 507 |
| SYN006 (test) | 0 | 5 | 0 | 0 |
| SYN007 (test) | 943 | 3032 | 299 | 674 |
| SYN008 (test) | 396 | 1086 | 179 | 387 |
| SYN009 (test) | 332 | 1256 | 105 | 212 |

SYN002 had no burning or new-spread positives during training checkpoints. Test fire SYN006 had just five affected observations. For every model its other three PR-AUC entries are null. Those entries contribute neither a zero nor a one to the arithmetic mean. All four fires contribute to affected PR-AUC and to every Brier mean. Training labels had no role in the held-out scoring denominators.

### Mean PR-AUC

The repository calls scikit-learn average precision PR-AUC. Higher values mean that positives tend to rank nearer the top. These values are not accuracy percentages.

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | 0.341980 | 0.777133 | 0.111872 | 0.199368 |
| Matched U-Net | 0.331503 | 0.748073 | 0.110910 | 0.192489 |
| Native CNN + blend affected | 0.327186 | 0.696884 | 0.098042 | 0.193397 |
| Refitted blend | 0.339509 | 0.689864 | 0.090826 | 0.184483 |
| Physics | 0.067942 | 0.640690 | 0.017464 | 0.036078 |

### Mean Brier error

Brier is the mean squared difference between a predicted probability and a binary outcome. Lower is better. Both tables give equal weight to each fire with a defined score. All computations use unrounded values. Tables show six decimal places.

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | 0.016577 | 0.016749 | 0.007191 | 0.015286 |
| Matched U-Net | 0.017103 | 0.016747 | 0.007523 | 0.015375 |
| Native CNN + blend affected | 0.022881 | 0.019177 | 0.010773 | 0.020263 |
| Refitted blend | 0.016761 | 0.020182 | 0.007098 | 0.014721 |
| Physics | 0.044571 | 0.174172 | 0.014725 | 0.042572 |

### Where the average hides a loss

Each entry below is M7 minus the comparator. Positive PR-AUC differences favor M7. Positive Brier differences favor the comparator.

| Comparator | PR-AUC 30 min | PR-AUC 60 min | Brier 30 min | Brier 60 min |
| --- | ---: | ---: | ---: | ---: |
| Matched U-Net | +0.000961 | +0.006878 | -0.000332 | -0.000089 |
| Native CNN + blend affected | +0.013829 | +0.005971 | -0.003582 | -0.004977 |
| Refitted blend | +0.021046 | +0.014884 | +0.000092 | +0.000565 |
| Physics | +0.094407 | +0.163290 | -0.007534 | -0.027286 |

| Fire | 30 min vs matched | 60 min vs matched | 30 min vs blend | 60 min vs blend |
| --- | ---: | ---: | ---: | ---: |
| SYN007 | +0.012109 | +0.001770 | +0.001015 | -0.014113 |
| SYN008 | -0.006214 | -0.000074 | -0.015612 | -0.023888 |
| SYN009 | -0.003011 | +0.018939 | +0.077735 | +0.082653 |

These per-fire differences are PR-AUC only. M7 ranked 30-minute spread ahead of the matched network on SYN007 alone. For 60-minute spread it beat the blend on SYN009 alone. That one result outweighed both losses. As a sensitivity check, the average 60-minute PR-AUC difference versus the blend across SYN007 and SYN008 is -0.019000. This descriptive calculation leaves the original split and reported means intact.

## Per-fire score ledger

### SYN006

**PR-AUC**

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | null | 0.403297 | null | null |
| Matched U-Net | null | 0.299912 | null | null |
| Native CNN + blend affected | null | 0.081387 | null | null |
| Refitted blend | null | 0.081387 | null | null |
| Physics | null | 1.000000 | null | null |

**Brier error**

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | 0.000678 | 0.002399 | 0.000316 | 0.001473 |
| Matched U-Net | 0.001387 | 0.003169 | 0.000812 | 0.002371 |
| Native CNN + blend affected | 0.001044 | 0.006629 | 0.001147 | 0.002489 |
| Refitted blend | 0.000688 | 0.006080 | 0.000224 | 0.000973 |
| Physics | 0.027632 | 0.211265 | 0.006651 | 0.024045 |

### SYN007

**PR-AUC**

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | 0.378324 | 0.934912 | 0.099818 | 0.176400 |
| Matched U-Net | 0.367203 | 0.933163 | 0.087709 | 0.174630 |
| Native CNN + blend affected | 0.366025 | 0.935160 | 0.099962 | 0.192594 |
| Refitted blend | 0.369126 | 0.920831 | 0.098803 | 0.190513 |
| Physics | 0.113271 | 0.670237 | 0.027688 | 0.061818 |

**Brier error**

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | 0.036254 | 0.031928 | 0.014436 | 0.030778 |
| Matched U-Net | 0.036458 | 0.031290 | 0.014808 | 0.030757 |
| Native CNN + blend affected | 0.047028 | 0.033567 | 0.020984 | 0.040146 |
| Refitted blend | 0.036888 | 0.038257 | 0.014397 | 0.030573 |
| Physics | 0.065971 | 0.169855 | 0.022599 | 0.059734 |

### SYN008

**PR-AUC**

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | 0.366059 | 0.882009 | 0.082040 | 0.164918 |
| Matched U-Net | 0.345352 | 0.867628 | 0.088254 | 0.164993 |
| Native CNN + blend affected | 0.331047 | 0.879125 | 0.092566 | 0.197046 |
| Refitted blend | 0.373181 | 0.875993 | 0.097652 | 0.188806 |
| Physics | 0.037062 | 0.400732 | 0.010567 | 0.021444 |

**Brier error**

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | 0.015575 | 0.015551 | 0.008843 | 0.018451 |
| Matched U-Net | 0.015993 | 0.015915 | 0.009127 | 0.018225 |
| Native CNN + blend affected | 0.021674 | 0.017983 | 0.012198 | 0.022232 |
| Refitted blend | 0.015469 | 0.016671 | 0.008649 | 0.017568 |
| Physics | 0.050324 | 0.185622 | 0.019349 | 0.056593 |

### SYN009

**PR-AUC**

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | 0.281558 | 0.888314 | 0.153756 | 0.256784 |
| Matched U-Net | 0.281955 | 0.891589 | 0.156767 | 0.237845 |
| Native CNN + blend affected | 0.284487 | 0.891864 | 0.101600 | 0.190550 |
| Refitted blend | 0.276221 | 0.881245 | 0.076022 | 0.174132 |
| Physics | 0.053495 | 0.491790 | 0.014139 | 0.024971 |

**Brier error**

| Model | Burning | Affected | New 30 min | New 60 min |
| --- | ---: | ---: | ---: | ---: |
| M7 | 0.013802 | 0.017116 | 0.005167 | 0.010441 |
| Matched U-Net | 0.014573 | 0.016615 | 0.005344 | 0.010147 |
| Native CNN + blend affected | 0.021776 | 0.018531 | 0.008763 | 0.016184 |
| Refitted blend | 0.013997 | 0.019720 | 0.005123 | 0.009768 |
| Physics | 0.034357 | 0.129946 | 0.010299 | 0.029915 |

## Reproduce the run

Start at the repository root with the organizer inputs available locally. Reference tables can live under `data/ps1/core_reference/`. The evaluation needs terrain, weather packets, the historical transition bank and the supporting PS1 tables used by `clean.read_tables`. Keep these files outside version control. The evaluation command replaces the JSON output on completion. Preserve a copy of the existing results separately before a comparison run.

| Setting | Measured value |
|---|---|
| Training device | NVIDIA GeForce RTX 5060 Laptop GPU, 8,151 MiB reported by the driver |
| CUDA check | `torch.cuda.is_available() == True`, CUDA 13.4 |
| Training interpreter | Python 3.14.10, torch 2.15.0+cu134 |
| Training libraries | numpy 2.5.4, pandas 3.1.2, lightgbm 4.7.0, scikit-learn 1.10.0, scipy 1.18.1 |
| CPU test interpreter | Python 3.12.16, torch 2.11.0+cpu, CUDA unavailable in that build |
| Thread limits | `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, four PyTorch CPU threads in the evaluator |
| Repeatability | Run seed 0. Fire seed = 1000 × run seed + fire index. Network seeds 0–4. Deterministic cuDNN convolution settings. Identical results across different hardware or library versions are not guaranteed. |

The installed GPU environment differed from the repository torch pin. Requirements stayed unchanged. No CUDA run on the pinned build is claimed. Training used in-memory ensembles and saved metrics only. Recreating a model requires retraining.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5
```

The command selects CUDA when available and otherwise runs on CPU. Timing covers data reading through scoring. Interpreter startup and JSON serialization are excluded.

## Validation and evidence checks

The following are the recorded results of the implementation run. This Markdown follow-up rechecked the saved evidence without retraining. Expand the [original transcripts](RESULTS.md#verification-and-environment) for the complete commands, warnings, 24 fold messages, seed progress and full-precision printed values.

```powershell
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
python -m pytest tests/test_neural_spread.py -q
python -m pytest tests -q
python -m compileall -q app/ps1/neural_spread
```

| Command | Recorded output | Exit |
|---|---|---:|
| Focused pytest | `5 passed in 31.71s` | 0 |
| Full pytest | `106 passed, 11 warnings in 132.89s (0:02:12)` | 0 |
| Compileall | No output | 0 |
| Training and evaluation | `docs/ps1_blackout/outputs/neural_spread.json runtime_seconds=1142.071` | 0 |

The five CPU cases cover both architectures' finite 4 × 64 × 64 maps, probability bounds, rock masking and order constraints, same-seed reproducibility and different-seed variation, rejection of empty or overlapping splits, and zero-positive handling. The full suite reported one Starlette test-client deprecation, three SWIG warnings and seven scikit-learn logistic regression warnings. The numbered test suite was run with the explicit `tests` path.

### Independent checks on the saved artifact

1. Verified the saved [JSON](../outputs/neural_spread.json) is marked synthetic-only and contains five predictors, four test fires and four targets. Git blob ID at the implementation commit is `4ebc9a0ed57327a2d465e546725bb68a8d2d1c58`.
2. Compared all 80 records to the [earlier synthetic benchmark](../synthetic_scores.json). Row counts and positives matched, and null PR-AUC occurred exactly when positive counts were zero.
3. Recomputed 40 means from the per-fire records to within 1e-12. All defined metrics fell in [0, 1]. Physics PR-AUC and Brier matched exactly. The newly refitted blend differs slightly from the older run, so the comparison tables consistently use the refit.
4. Confirmed the implementation commit added only the eight listed files. No updates to production replay, model registry, shared training code, shared tests, requirements, saved weights or team status documents were needed.

## What remains open

- Repeat on more independent fires with a fixed evaluation plan. Track how often each horizon improves and whether one fire still drives the mean.
- Measure robustness under heavier sensor outages, delayed packets and contradictory readings. The current generator includes degradation, but this run does not isolate each failure mode.
- Test calibration using a separate validation set before scoring on untouched fires. The blend currently has lower spread Brier error.
- Keep any registration decision with the #14 owner. No registry entry, live router, operational deployment, CAL01 re-score or blind validation is part of issue #25.
