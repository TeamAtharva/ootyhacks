# Issue Workflow

**This file is now a minimal stub.** The consolidated workflow, ownership, and handoffs live in [ONBOARDING.md](ONBOARDING.md#3-live-issue-registry-cross-verified).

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
        I18["#18 Satellite/CV evidence fusion"]
        I17["#17 Transparent 2D map UI"]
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
    end
```

> **Use fixture contracts to parallelize.** The diagram shows useful handoffs, not blocking requirements. See ONBOARDING.md for ownership tables and dependency details.

## PS1 build order (22 December 2026)

Task codes are explained in [ONBOARDING.md section 4](ONBOARDING.md#4-ps1-implementation-plan-who-builds-what).

```mermaid
flowchart LR
  S1[S1 load_snapshot - Sai] --> P3[P3 predict_snapshot - Praneeth]
  P1[P1 port code] --> P2[P2 save weights] --> P3 --> P4[P4 remove impossible values]
  P4 --> S4[S4 crew plan - Sai]
  N1[N1 requirements - Niranjan] --> N2[N2 read requests] --> N3[N3 replay]
  P4 --> N3
  S4 --> N3 --> N4[N4 offline tests: PROTOTYPE]
  C1[C1 spread rule - Chaitanya] --> C2[C2 fires] --> C3[C3 dirty sensors] --> C5[C5 unseen-fire test]
  C4[C4 scores] --> C5
  P3 --> C5
  C5 --> C6[C6 local wind]
```

### How each member's agent works

1. Pull `main`. Create a branch named after the task, for example `ps1/s1-load-snapshot`.
2. Read ONBOARDING section 4, `app/ps1/ARCHITECTURE.md` and the placeholder file.
3. Build one task. Remove `NotImplementedError` and the skip on its tests.
4. Run `python -m pytest tests`.
5. Open a pull request that names the issue. Another member reviews it.
6. Update the table in `ISSUE_STATUS.md`.

Nobody waits: S4 and N3 start with made-up forecasts that have the columns in ONBOARDING section 4.2. Say clearly in the pull request when a result used made-up data.
