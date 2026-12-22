# Issue Workflow

**This file is now a minimal stub.** The consolidated workflow, ownership, and handoffs live in **[ONBOARDING.md](ONBOARDING.md#3-live-issue-registry-cross-verified)**.

### Mermaid Dependency Diagram (Core PS1 + Extensions)

```mermaid
flowchart LR
    subgraph core["Core PS1 Delivery"]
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

    subgraph extensions["Beyond PS1: Value-Add Work"]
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

**Use fixture contracts to parallelize.** The diagram shows useful handoffs, not blocking requirements. See ONBOARDING.md for ownership tables and dependency details.