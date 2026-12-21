# Issue workflow: order and parallel tracks

This is a dependency map for the 11 open issues in `TeamAtharva/ootyhacks`, based on their current scopes. It is an execution order, **not a dated schedule**: the issue set does not establish reliable dates or effort estimates. Work within each parallel phase can proceed concurrently; downstream work can start when its listed inputs are ready.

```mermaid
flowchart LR
    I1["#1 AdaptionAI strategy<br/>cross-cutting umbrella"]

    subgraph P1["1 · Parallel foundations"]
        direction TB
        I5["#5 Unified six-patch dataset"]
        I2["#2 Tactical simulator<br/>64×64, 100 m, 10-min"]
        I7["#7 NDWS spread benchmarks"]
    end

    subgraph P2["2 · Parallel evaluation tracks"]
        direction TB
        I4["#4 Leave-one-biome-out<br/>risk evaluation"]
        I6["#6 Risk calibration<br/>and conformal trust"]
        I3["#3 Crew constraints<br/>and re-staging evaluation"]
    end

    I11["#11 Stage APIs<br/>contracts and confirmation gate"]

    subgraph P3["3 · Parallel experience / AI preparation"]
        direction TB
        I9["#9 Incident decision UI"]
        I8["#8 Grounded command dataset<br/>and rubric"]
    end

    I10["#10 Tiny AutoScientist<br/>model benchmark"]

    I5 --> I4
    I4 --> I6
    I2 --> I3

    I2 --> I11
    I3 --> I11
    I4 --> I11
    I6 --> I11
    I7 --> I11

    I11 --> I9
    I2 --> I9
    I3 --> I9
    I4 --> I9
    I6 --> I9
    I7 --> I9

    I3 --> I8
    I4 --> I8
    I6 --> I8
    I7 --> I8
    I11 --> I8
    I8 --> I10
    I11 --> I10

    I1 -. "strategy guides; not a prerequisite gate" .-> I8
    I1 -. "strategy guides; not a prerequisite gate" .-> I10
    I1 -. "strategy guides; not a prerequisite gate" .-> I11
```

## Reading the order

1. **Start in parallel:** build the shared data foundation (#5), the tactical simulator (#2), and the NDWS spread benchmark (#7). The spread benchmark can use NDWS while the six-patch data pipeline is being built.
2. **Evaluate in parallel where inputs allow:** #4 needs #5; #6 follows the risk model/evaluation; #3 needs the tactical simulator in #2.
3. **Integrate:** #11 exposes the deterministic stages through documented API contracts and keeps dispatch behind explicit human confirmation. API contracts can be sketched earlier, but end-to-end integration needs the stages and metrics to exist.
4. **Build the interface and grounded AI dataset in parallel:** #9 consumes API outputs and simulator/evaluation results; #8 uses actual tool outputs and measured results rather than invented examples. Both can begin design earlier, but their acceptance evidence depends on upstream work.
5. **Benchmark adaptation last:** #10 compares base, adapted, and hosted models on held-out scenarios after grounded examples and callable tools are available. Do not treat the adaptation strategy in #1 as a reason to skip baseline gates.

## Issue index

| Issue | Workstream |
|---|---|
| [#1](https://github.com/TeamAtharva/ootyhacks/issues/1) | AdaptionAI strategy (cross-cutting umbrella) |
| [#2](https://github.com/TeamAtharva/ootyhacks/issues/2) | Tactical simulator |
| [#3](https://github.com/TeamAtharva/ootyhacks/issues/3) | Crew constraints and re-staging evaluation |
| [#4](https://github.com/TeamAtharva/ootyhacks/issues/4) | Leave-one-biome-out risk evaluation |
| [#5](https://github.com/TeamAtharva/ootyhacks/issues/5) | Unified six-patch dataset |
| [#6](https://github.com/TeamAtharva/ootyhacks/issues/6) | Risk calibration and conformal trust |
| [#7](https://github.com/TeamAtharva/ootyhacks/issues/7) | NDWS spread benchmarks |
| [#8](https://github.com/TeamAtharva/ootyhacks/issues/8) | Grounded command dataset and custom rubric |
| [#9](https://github.com/TeamAtharva/ootyhacks/issues/9) | Incident decision UI |
| [#10](https://github.com/TeamAtharva/ootyhacks/issues/10) | Tiny AutoScientist benchmark |
| [#11](https://github.com/TeamAtharva/ootyhacks/issues/11) | Stage API contracts and confirmation gate |

Dependencies here mean **useful inputs or integration order**, not that one issue must be fully closed before another can start. Keep model outputs labelled as research/scenario results, and update this map if issue scopes change.
