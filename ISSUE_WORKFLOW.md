# Issue workflow: PS1 plus beyond-mission extensions

PS1 remains the minimum offline deliverable. The core workstreams below have distinct file ownership and can start with fixtures in parallel. The team's stance is that going beyond PS1's requirements gives the project an edge and is not wasted effort; the extensions target measurable generalization, calibrated trust, computer-vision evidence, and a transparent interface. None blocks the PS1 replay.

```mermaid
flowchart LR
    subgraph core["Core PS1 delivery"]
        I13["#13 Packet snapshots<br/>CPU-only; no GPU"]
        I14["#14 State reconstruction<br/>and CAL01 forecasts"]
        I2["#2 Tactical simulation<br/>and crew policies"]
        I15["#15 Offline replay<br/>and packaging"]
        I13 --> I14
        I14 --> I2
        I13 --> I15
        I14 --> I15
        I2 --> I15
    end

    subgraph extensions["Beyond PS1: value-add work"]
        I19["#19 Multi-biome data foundation"]
        I20["#20 Cross-biome transfer evaluation"]
        I21["#21 Calibrated trust and uncertainty"]
        I22["#22 Typed offline stage APIs"]
        I23["#23 Grounded explanation evaluation"]
        I19 --> I20
        I20 --> I21
        I19 --> I18
        I14 --> I22
        I2 --> I22
        I21 -. optional trust stage .-> I22
        I14 -. measured outputs .-> I23
        I20 -. held-out results .-> I23
        I21 -. trust evidence .-> I23
        I22 -. response fixtures .-> I23
        I23 -. optional scorecard .-> I17
        I22 --> I17
        I18 -. imagery layer when validated .-> I17
        I18["#18 Satellite/CV evidence fusion"]
        I17["#17 Transparent 2D map UI"]
    end
```

## Core PS1 workstreams

| Issue | Ownership | Handoff |
|---|---|---|
| [#13 - CPU-only packet snapshots](https://github.com/TeamAtharva/ootyhacks/issues/13) | `app/ps1/clean.py`, `tests/test_ps1_input.py` | Publishes `load_snapshot(scenario_id, cutoff_step)` with normalized tables; packet rows obey `available_step <= cutoff_step`. No local GPU, CUDA, or model weights. Suitable for a work laptop. |
| [#14 - state reconstruction and CAL01 forecasts](https://github.com/TeamAtharva/ootyhacks/issues/14) | PS1 state/forecast modules and focused tests | Consumes #13's snapshot; emits per-cell `burning_now`, `affected_now`, `new_affected_3`, and `new_affected_6` probabilities. |
| [#2 - tactical simulation and crew policies](https://github.com/TeamAtharva/ootyhacks/issues/2) | `app/ps1/crew.py`, tactical module, focused tests | Consumes #14 forecast records and resource data. Owns movement/capacity/cooldown and policy logic; closed #3 was consolidated here. |
| [#15 - offline replay and packaging](https://github.com/TeamAtharva/ootyhacks/issues/15) | Replay CLI, setup docs, integration tests | Starts with fixtures and integrates #13/#14/#2. Validates ten blind checkpoints without claiming unavailable blind scores. |

Use synthetic fixtures to start all four tracks immediately. Keep PS1 outputs offline-capable and CPU-runnable. Do not edit another track's owned files; request an interface change first.

## Beyond-PS1 extensions

| Issue | Ownership | Dependency / outcome |
|---|---|---|
| [#19 - multi-biome data foundation](https://github.com/TeamAtharva/ootyhacks/issues/19) | `app/data/unified.py`, dataset tests/docs | Nilgiris plus verified, geographically distinct patches; shared schema, source coverage, label gaps, and provenance. Does not block PS1. |
| [#20 - cross-biome transfer evaluation](https://github.com/TeamAtharva/ootyhacks/issues/20) | `app/risk/biome_eval.py`, tests/report | Consumes #19's data contract; fixed held-out folds and matched simple baselines. |
| [#21 - calibrated trust and uncertainty](https://github.com/TeamAtharva/ootyhacks/issues/21) | `app/risk/trust.py`, tests/report | Uses validation-only calibration and untouched holdouts from #19/#20; reports insufficient-data cases rather than false confidence. |
| [#22 - typed offline stage APIs](https://github.com/TeamAtharva/ootyhacks/issues/22) | `app/api/`, contract tests | Adapts available #14/#2 outputs and optionally #21; no dispatch side effects. Can start with fixtures. |
| [#23 - grounded explanation evaluation](https://github.com/TeamAtharva/ootyhacks/issues/23) | `eval/grounded/`, validator and tests | Provider-neutral, curated evidence cases; scores numeric faithfulness, provenance, uncertainty, and unsupported-claim handling without model training. |
| [#18 - satellite/CV evidence fusion](https://github.com/TeamAtharva/ootyhacks/issues/18) | `app/vision/`, tests | Uses #19's patch/grid contract; first establishes source latency, revisit, coverage, license, and held-out value. |
| [#17 - transparent 2D map UI](https://github.com/TeamAtharva/ootyhacks/issues/17) | `app/ui/`, tests | Consumes #22 and may show #18 imagery only when validated. Displays actual model inputs, outputs, individual evidence, provenance, and only validated weights. |

The order in the diagram communicates useful handoffs, not a requirement to wait for an upstream issue to close. Use fixture contracts to parallelize setup and tests. The UI must label scenario output honestly and must not invent model weights, explanations, or performance claims.

### Dataset-scope context

The team discussion below asks whether the data should focus only on South India and suggests representative patches across biomes and locations. Use it as context for #19; verify each patch's ecoregion and data coverage rather than assuming labels.

![Team discussion on dataset geography and biome diversity](docs/figures/biome-data-scope.png)

## Historical issues

- New tailored issues #19, #20, #21, #22, and #23 replace useful portions of closed #5, #4, #6, #11, and #8.
- #17 expands the useful UI goal from closed #9. #18 takes a better-fitted satellite/CV route than the closed NDWS-specific #7.
- AdaptionAI-specific work, tiny-model fine-tuning, and the proposed multi-model router remain closed pending concrete platform and held-out evaluation evidence.
- Raw data and organizer archives stay outside Git. Keep license/provenance notes and separate PS1 evidence from regional research results.
