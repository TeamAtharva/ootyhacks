# PS1 neural spread experiment

This package tests whether a residual encoder improves short-horizon fire maps. It has no replay, router or registry integration. All training is from scratch. It uses no torchvision, network requests, external weights or CAL01 weights. Models live only in memory.

## Reproduce

From the repository root with PS1 dependencies installed, place the organizer tables under the ignored `data/ps1/` directory. Reference tables may be in `core_reference/`. Use the organizer terrain, weather packets and historical transitions with the scenario and checkpoint tables required by `clean.read_tables`. Calibration truth is unnecessary. See [results](RESULTS.md) for the measured environment.

```powershell
python -m app.ps1.neural_spread.evaluate --data data/ps1 --seed 0 --steps 600 --members 5
python -m pytest tests/test_neural_spread.py -q
python -m pytest tests -q
python -m compileall -q app/ps1/neural_spread
```

The evaluation selects CUDA when PyTorch exposes it and otherwise uses CPU. It replaces `docs/ps1_blackout/outputs/neural_spread.json` on completion. Runtime starts before reading the data and ends after scoring, excluding interpreter startup and result serialization. The JSON records the device, versions, feature order, positive counts, scores and training settings. The steps and members arguments control the two matched networks. The original blend always uses `models.FULL`.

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
