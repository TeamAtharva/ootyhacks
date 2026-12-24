# PS1 neural spread experiment

This package tests whether a residual encoder improves short-horizon fire maps. The registry records a `skip` decision with no plugin. Replay never calls M7. All training is from scratch. It uses no torchvision, network requests, external weights or CAL01 weights. Models live only in memory.

## Three independent runs for #25

The default CLI now follows the [predeclared protocol](FOLLOWUP.md). From the repository root, with the ignored PS1 inputs available, use a separate output path to preserve both previous reports.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5 --out docs/ps1_blackout/outputs/neural_spread_followup.json
```

The base seed starts three full evaluations. Each regenerates the train, validation and test fires and refits the full blend, its native CNN and the three paired networks. The numbered fire names repeat but their simulator seeds differ. Each member block starts at the run seed times the larger of the requested member count and the blend's seed counts. The command above trains 45 four-head members and 15 native CNN members across the runs. The five members in one ensemble see the same fires. They are never counted as independent evaluations.

The original architectures, standard-packet calibration fits and packet stress tests below apply to each run. The new calibration decision also requires a strict ECE reduction for every target. ECE is computed on the pooled burnable observations **within** each run, then averaged across runs. No CAL01 rows enter any decision.

### Reading the follow-up JSON

* `runs` holds the three configurations, device and library versions, simulator seeds, class counts, per-member variation, Platt coefficients, ten-bin reliability tables, per-run scores and runtimes.
* `models` and `damage.light` / `damage.heavy` contain per-fire scores under `fires["run:SYNnnn"]`. The same keys apply to every predictor. `across_fires` gives denominators, averages, ranges, sample SDs and confidence intervals. For comparators it also includes ties, strict raw M7 wins and leave-one-fire-out margins. Gains are M7 minus comparator for PR-AUC and comparator minus M7 for Brier.
* Each of 10,000 bootstrap draws samples three runs with replacement and ten fires with replacement for each chosen run. Every method and condition uses the same draws. Mask null PR-AUC **after** resampling and drop empty draws for that metric. The 2.5th and 97.5th percentiles describe uncertainty under this simulator and split design. Three clusters cannot establish stable coverage across training populations.
* `decisions` applies the predeclared thresholds to standard packets only. The review flag cannot enable a plugin. Overall time includes data loading, refits, all damage conditions and the bootstrap, excluding interpreter startup and serialization.

### Bounded follow-up attempts (24 Dec 2026)

Four single-change synthetic-only follow-ups were evaluated on the same run/fire
seeds, validation fires and untouched test fires, all using the existing
follow-up comparator JSON. They are documented separately with predeclared
hypotheses and results:

| Attempt | Module | Protocol / result |
|---|---|---|
| Validation-selected checkpoints (300/450/600) | `improve.py` | [IMPROVEMENT.md](IMPROVEMENT.md); 0.112153 / 0.199201 PR-AUC, gate missed |
| OneCycleLR + EMA(0.99), 1,000 steps | `schedule_ema.py` | [SCHEDULE_EMA.md](SCHEDULE_EMA.md); best **0.114469 / 0.207577**, gate missed |
| Prevalence-weighted BCE + soft-Dice + spread head weights | `loss_weighting.py` | [LOSS_WEIGHTING.md](LOSS_WEIGHTING.md); 0.107825 / 0.193875, worse calibration, rejected |
| Full 64×64 windows + 8-px reflect-pad shift | `full_grid.py` | [FULL_GRID.md](FULL_GRID.md); 0.111399 / 0.198887, gate missed |

All missed the +0.020 PR-AUC bar (best gains +0.010020 / +0.007529 over blend
0.104449 / 0.200047); M7 remains `skip` and outside replay. All numbers are
synthetic simulator evidence only.

## Expanded protocol for issue #25

The [expanded evaluation](EXPANDED.md) took 3,571.235 seconds on a CUDA RTX 5060 Laptop GPU. Raw M7 scored 0.115689 / 0.215620 spread PR-AUC on standard packets and 0.049480 / 0.091851 under heavy damage. It remains experimental. The original split and scores below are historical.

Run this from the repository root with local organizer inputs. The command uses the same feature pipeline and full blend training as the original experiment.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5 --expanded --cal01 --out docs/ps1_blackout/outputs/neural_spread_expanded.json
```

Without `--out`, the evaluator writes **the original report location** at `docs/ps1_blackout/outputs/neural_spread.json` relative to the repository root, even from a different working directory. An explicit relative `--out` resolves from the current directory. Use the expanded filename above or a fresh path to protect the first run. The command creates missing parent directories. From outside the checkout, the package must also be on the Python import path.

### Partitions and information available

| Partition | Fires | Grids | Permitted use |
|---|---|---:|---|
| Training | SYN000–009 | 50 | Learn the feature scaler, neural weights and refitted blend. Each of the four blend targets uses ten out-of-fold fire fits. |
| Validation | SYN010–013 | 20 | Fit per-target calibration maps on standard packets only. |
| Final test | SYN014–021 | 40 per condition | Compare fixed predictors on matched observations. Each fire counts once per metric when defined. |
| Optional CAL01 | One organizer scenario | 5 | Run the frozen raw M7 ensemble once. Kept outside synthetic summaries. |

The first experiment's test fires SYN006–009 are now part of training. They do not contribute to the expanded test. The test fires share the generator, terrain and weather bank, so these are distinct seeded simulations rather than independent geography or field evidence. CAL01 was used for tuning elsewhere, including simulator assumptions. Do not use it to select a winner.

The table below describes parameters **per network member** at 67 channels. All three paired networks train from scratch for 600 updates per member with seeds 0–4. Training batches, augmentations, loss, optimizer and output constraints are the same as in the original run below. The shared original CNN in the blend retains its own training objective.

| Predictor | Parameters | Purpose |
|---|---:|---|
| M7 | 919,796 | Residual encoder, base width 16 |
| Original four-head U-Net | 491,364 | Width 32, same training schedule but fewer parameters |
| Capacity control | 917,976 | Width 44, 1,820 fewer parameters than M7 (0.198%). This controls parameter count, not compute or receptive field. |

### New reference predictions

Both simple predictors use the same cleaned thermal evidence available by the checkpoint. Burning means a quality-weighted reading above 0.5 in the latest three event steps. Affected means the cell ever crossed that threshold. Rock cells are excluded. These estimates use no truth labels.

- **Persistence** carries this state forward, assigning zero probability to new spread. Constant scores produce average precision equal to prevalence on fires with positives.
- **Distance** keeps the same current estimates. For cells with no prior heat detection it uses exp(−d) at 30 minutes and exp(−d/2) at 60 minutes, with Euclidean distance d in cells to the nearest inferred burning cell. If there is no source it predicts zero spread. These fixed scores are uncalibrated heuristics.

### Paired corruption

The evaluator repeats the generator with the same fire seed and checks all five checkpoint truth grids and all original standard thermal packets for equality. It calls `synthetic.degrade_sensors` on every trajectory step, including steps between checkpoints. It changes only the thermal table. All predictors see identical snapshots within each condition. No retraining or recalibration occurs under damage.

| Condition | Missing | Duplicated | Invalid | Extra arrival delay |
|---|---:|---:|---:|---:|
| Standard simulator | 3.3% | 2.2% | 1% | 0 steps |
| Light | 30% | 15% | 10% | 1 step |
| Heavy | 70% | 30% | 20% | 3 steps |

The original sampled delays still apply. The proportions are sampling probabilities. Missing and invalid values occupy disjoint intervals of the same random draw. Duplicates are sampled separately and later deduplicated. The heavy condition leaves approximately 10% valid before filtering by arrival. This is a combined stress test and cannot attribute a change to one corruption type.

### Calibration and comparisons

For each of raw M7 and the default refitted blend, fit a separate sigmoid of log-odds per target on validation fires only. Clip input probabilities to [0.000001, 0.999999]. Minimize binary log loss with L-BFGS-B, slope in [0.001, 20] and intercept in [−30, 30]. A one-class validation target retains its original probabilities. Apply the original PS1 constraints after calibration. The blend already includes its original internal calibration. Here “raw blend” means its ordinary output before any extra map.

Report both variants without changing the production predictor. The diagnostic for retaining a whole calibrated model requires lower mean Brier on every target and no PR-AUC decrease larger than 0.005 per target on the standard held-out fires. Undefined PR-AUC cannot pass. This is a reporting rule, never an input to calibration. Predicted probabilities are pooled over burnable test observations in ten equal-width reliability bins. ECE is the count-weighted mean absolute difference between observed frequency and average prediction in nonempty bins.

Use the shared scorer on each fire. Report per-fire means, observed minima and maxima, sample standard deviations, and strict paired wins over each comparator. Exclude undefined PR-AUC only from its own denominator. For margins, positive always favors raw M7. Remove one eligible fire at a time to show whether the sign of a mean difference depends on a single fire. Observed ranges are descriptive, not confidence bounds. Separate training-seed summaries use individual members on the standard test inputs. They do not estimate variance from retraining the whole blend or changing the terrain.

[Expanded scores](../outputs/neural_spread_expanded.json) include `models` for standard packets, `damage` for light and heavy, `training_seed_variance`, `calibration`, `standard_calibration_gate` and optional `cal01_check`. The synthetic-only flag describes the comparison. The CAL01 section is separately labeled. See the [measured results](RESULTS.md) and [work log](CHAITYANYASOLVING.md).

## Original six-train, four-test protocol

From the repository root with PS1 dependencies installed, place the organizer tables under the ignored `data/ps1/` directory. Reference tables may be in `core_reference/`. Use the organizer terrain, weather packets and historical transitions with the scenario and checkpoint tables required by `clean.read_tables`. Calibration truth is unnecessary. See [results](RESULTS.md) for the measured environment.

```powershell
python -m app.ps1.neural_spread.evaluate --legacy --data data/ps1 --seed 0 --steps 600 --members 5 --out neural_spread_legacy.json
python -m pytest tests/test_neural_spread.py -q
python -m pytest tests -q
python -m compileall -q app/ps1/neural_spread
```

The evaluation selects CUDA when PyTorch exposes it and otherwise uses CPU. Use `--legacy` for the original split. The explicit path above protects the tracked default. Runtime starts before reading the data and ends after scoring, excluding interpreter startup and result serialization. The JSON records the device, versions, feature order, positive counts, scores and training settings. The steps and members arguments control the two matched networks. The original blend always uses `models.FULL`.

## Data and split

1. Follow `forecast_eval.evaluate_held_out_fires`. Fit the generating rule with every fifth sorted historical scenario held out, then call `synthetic.add_fire` with seed 1000 × run seed + fire index. Its simulated packet delays, missingness, duplicates and invalid readings are preserved.
2. Use SYN000–005 for training and SYN006–009 for evaluation. Each has five checkpoints at steps 18, 30, 42, 54 and 66. The unit of separation is an entire fire. All fires share the organizer terrain and weather bank.
3. Use `clean.build_snapshot` and `features.build` at each cutoff. Only available packets enter the snapshot. Heat histories, sensor and neighborhood features, and simulated spread estimates form an ordered 64 × 64 feature grid. Each cell is 100 m square and a step is ten minutes. The ignition estimator uses the historical transitions, as in the existing evaluation.
4. Refit `train.fit` on the six training fires. Reuse its training-only quantile transform and feature list for both networks. Align training labels by cell ID. Held-out labels enter scoring and positive counts only.

## Models

| JSON key | Implementation |
|---|---|
| `m7` | 3 × 3 stem, four residual stages of two basic blocks each at widths 16, 32, 64 and 128. The last three stages halve resolution. Three bilinear upsampling stages concatenate encoder skips and apply residual blocks. A 1 × 1 convolution emits four logits. |
| `small_unet_4head` | Existing `models.make_unet` at width 32 with the final 1 × 1 layer replaced in memory to emit four logits. This is the matched architecture comparison. |
| `native_cnn_with_blend_affected` | The original three-head CNN from the refitted bundle. Multiply its conditional spread scores by one minus the blend's affected estimate. The subsequent ordering constraint can raise affected to match CNN burning, so the affected score can differ from the blend. This hybrid cannot measure an independent CNN affected score. |
| `trained_blend` | Existing `forecast.predict_snapshot`, including the original CNN rank contribution and default unconditional spread adjustment. |
| `physics_baseline` | Existing `replay.physics_forecast` with the historical ignition estimator. |

The paired networks see the same seeded batches of 16 random 40 × 40 training crops, horizontal flips and quarter turns. Both optimize unweighted binary cross-entropy over burnable pixels and all four targets with AdamW (learning rate 0.002). Both predict unconditional new spread directly. The original CNN instead trains on still-unaffected cells for its two future heads and uses class weighting. Native CNN scores are a secondary check.

At inference, average five members' sigmoid probabilities on full grids. Zero rock cells and enforce affected ≥ burning and 60-minute ≥ 30-minute spread. Each grid contains 4,096 cells. No extra calibrator is fitted for the paired networks. Seeds and deterministic cuDNN convolution settings reduce variability, though identical floating-point results across environments are not guaranteed.

## Scoring

The four targets in order are `burning_now`, `affected_now`, `new_affected_3` and `new_affected_6`. Use `forecast_eval.score` over all burnable cells across all five checkpoints per fire, including already affected cells. PR-AUC uses sklearn average precision. A target with no positives receives JSON null and is excluded only from that target's unweighted fire mean. Brier score is mean squared probability error and includes every fire. Higher PR-AUC and lower Brier are preferable. Results on this small shared simulator are descriptive and cannot establish real-fire performance.
