# Architecture and progress

For [issue #24](https://github.com/TeamAtharva/ootyhacks/issues/24) (closed 23 Dec). Reconciled on 23 December 2026 with the current checkout (HEAD `8991418`). Open issues now active in this diagram: #17, #18, #19, #20, #21, #25 and #26; closed as completed: #2, #12, #14, #15, #22 (and #23, #24). The diagram source is [`ARCHITECTURE_PROGRESS.mmd`](ARCHITECTURE_PROGRESS.mmd). Evidence is in [`AUDIT.md`](team/AUDIT.md), and the work left is in [`TODO.md`](team/TODO.md).

Across the 42 status blocks (the original 41 plus M7 #25 outside replay), **21 are implemented, 14 are partial and 7 are not implemented**. TOP, GUI and CI are now implemented (`b2b91ea`, `ac0a593`); VER, CAL and BR are partial; M5, M7 and Wildfire-FM remain disconnected/rejected as described in [`AUDIT.md`](team/AUDIT.md).

**How to read it**

- Green: implemented. Yellow: code exists but is incomplete or not connected. Gray: planned, not started. Red: needed, but not in the original plan.
- Solid arrow: runs today. Dotted arrow: not connected yet.
- Dotted line without an arrowhead, to a blue box: the related GitHub issue. The table below has the same links.
- Issue [#12](https://github.com/TeamAtharva/ootyhacks/issues/12) is the parent of the PS1 work, so it is not drawn. [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) is closed, but its router is not connected to the replay command.

```mermaid
flowchart TD
    subgraph IN["1. Ingestion and preprocessing"]
        A["Organizer CSV tables<br/>data/ps1/*.csv<br/>IMPLEMENTED"]:::done
        A2["Excel and NumPy files<br/>no reader<br/>NOT IMPLEMENTED, planned"]:::pending
        A3["Thermal image (M5)<br/>mm/m5_image.py, fraction, not wired<br/>PARTIAL"]:::partial
        DET["Detector and mapper<br/>mm/detector.py<br/>PARTIAL"]:::partial
        GLUE1["Glue: detector output to replay tables<br/>not written<br/>NOT IMPLEMENTED, gap"]:::missing
        AD["Aliases, units, missing files, small grids<br/>adapt.py<br/>IMPLEMENTED"]:::done
        CL["Cutoff filter, clean, dedupe<br/>clean.py<br/>IMPLEMENTED"]:::done
        TR["Sensor trust scores<br/>source_trust.py<br/>PARTIAL"]:::partial
        WI["Local wind<br/>wind.py<br/>PARTIAL"]:::partial
    end

    subgraph RT["2. Metadata routing"]
        REG["Registry<br/>mm/registry.json<br/>PARTIAL"]:::partial
        R1["Stage 1: data type filter<br/>mm/router.py<br/>PARTIAL"]:::partial
        R2["Stage 2: feature overlap<br/>not written<br/>NOT IMPLEMENTED, planned"]:::pending
        R3["Stage 3: best on held-out cutoffs<br/>mm/router.py, fixed weights<br/>PARTIAL"]:::partial
        GLUE2["Glue: M2 plugin calls saved weights<br/>mm/plugins.py is a CSV lookup<br/>NOT IMPLEMENTED, gap"]:::missing
    end

    subgraph MD["3. Models and ensemble"]
        FE["Features<br/>stages.py, prior.py, features.py<br/>IMPLEMENTED"]:::done
        M2["M2 tabular blend<br/>models.py, weights/tabular.joblib<br/>IMPLEMENTED"]:::done
        CNN["M2c CNN, 30 percent<br/>models.py, weights/cnn.pt<br/>IMPLEMENTED"]:::done
        FB["Physics fallback, labelled<br/>replay.py<br/>IMPLEMENTED"]:::done
        M1["M1 cellular automaton<br/>docs/ps1_blackout/m1_cellular_automaton<br/>PARTIAL"]:::partial
        WFM["Wildfire-FM<br/>mm/wfm_adapter.py, scored, rejected<br/>SKIP"]:::partial
        MX["M3 ASUFM, M4 U-Net, FirePFN<br/>not in demo; weights unavailable or scale mismatch<br/>SKIP"]:::pending
        M7["M7 ResNet18-style U-Net<br/>3 runs + bounded follow-ups, best .1145/.2076<br/>gate not met; registry skip, outside replay"]:::partial
        VER["Version and data check when weights load<br/>train.py warns on mismatch<br/>PARTIAL"]:::partial
        FC["Mix, calibrate, apply limits<br/>forecast.py<br/>IMPLEMENTED"]:::done
        CAL["Calibrate burning and affected<br/>tested, left out<br/>PARTIAL"]:::partial
    end

    subgraph RK["4. Risk ranking"]
        T1["State and 30/60 min risk per cell<br/>forecasts.csv<br/>IMPLEMENTED"]:::done
        TOP["Ranked top-risk list<br/>top_risk.csv, 20 per checkpoint<br/>IMPLEMENTED"]:::done
    end

    subgraph SM["5. Simulation and mitigation"]
        CR["Crew plan<br/>tactical.py<br/>IMPLEMENTED"]:::done
        SY["Synthetic fires<br/>synthetic.py<br/>IMPLEMENTED"]:::done
        MIT["Fire reacts to crew work<br/>not written<br/>NOT IMPLEMENTED, gap"]:::missing
    end

    subgraph EV["6. Evaluation"]
        LOO["Leave one checkpoint out<br/>train.py --check<br/>IMPLEMENTED"]:::done
        HO["Held-out synthetic fires<br/>forecast_eval.py<br/>IMPLEMENTED"]:::done
        MET["Official metric<br/>TODO: confirm<br/>NOT IMPLEMENTED, gap"]:::missing
    end

    subgraph UI["7. Interface and delivery"]
        RUN["One launch command and replay outputs<br/>run_demo.py, replay.py<br/>IMPLEMENTED"]:::done
        MAP["Offline map, top-risk panel<br/>ui/build_map.py, ui/map.html<br/>IMPLEMENTED"]:::done
        API["Result API and upload/run<br/>api/main.py, api/runs.py<br/>IMPLEMENTED"]:::done
        GUI["Upload and run interface<br/>POST /v1/runs, offline page<br/>IMPLEMENTED"]:::done
        CI["Automated checks, one launch command<br/>.github/workflows/tests.yml, run_demo.py<br/>IMPLEMENTED"]:::done
    end

    subgraph OT["8. Mission 01 and shared work, outside the PS1 run"]
        BIO["Multi-biome data<br/>app/data/dataset.py, patches.py<br/>PARTIAL"]:::partial
        TF["Cross-biome transfer<br/>app/risk/transfer.py<br/>IMPLEMENTED"]:::done
        TRU["Trust across regions, 5 of 6 patches<br/>app/risk/trust.py<br/>IMPLEMENTED"]:::done
        BR["Grounded briefing checks<br/>eval/grounded/, reference self-check<br/>PARTIAL"]:::partial
    end

    A --> AD --> CL --> FE
    A2 -.-> DET
    A3 -.-> DET
    DET -.-> GLUE1 -.-> AD
    CL -.-> TR -.-> FE
    CL -.-> WI -.-> FE

    REG -.-> R1 -.-> R2 -.-> R3 -.-> GLUE2 -.-> M2
    M1 -.-> R3
    WFM -.-> R3
    MX -.-> R3

    FE --> M2 --> FC
    FE --> CNN --> FC
    VER -.-> M2
    FE --> FB --> T1
    FC --> T1
    CAL -.-> FC

    T1 --> CR --> RUN
    T1 --> RUN
    T1 --> TOP --> GUI
    CR -.-> MIT
    SY --> HO
    M2 --> HO
    M2 --> LOO
    MET -.-> LOO

    RUN --> MAP
    RUN --> API
    API --> GUI
    CI --> RUN

    BIO --> TF
    BIO --> TRU

    subgraph IS["GitHub issues"]
        I2["#2 Crew planning"]:::issue
        I13["#13 Packet input"]:::issue
        I14["#14 State and forecasts"]:::issue
        I15["#15 Offline replay"]:::issue
        I16["#16 Multi-model plan, closed"]:::issue
        I25["#25 M7 synthetic evaluation"]:::issue
        I17["#17 2D map"]:::issue
        I18["#18 Image evidence"]:::issue
        I19["#19 Multi-biome data"]:::issue
        I20["#20 Transfer"]:::issue
        I21["#21 Prediction trust"]:::issue
        I22["#22 Stage APIs"]:::issue
        I23["#23 Briefing checks"]:::issue
    end

    CR -.- I2
    SY -.- I2
    MIT -.- I2
    A -.- I13
    A2 -.- I13
    DET -.- I13
    GLUE1 -.- I13
    AD -.- I13
    CL -.- I13
    TR -.- I13
    WI -.- I14
    FE -.- I14
    M2 -.- I14
    CNN -.- I14
    FB -.- I14
    VER -.- I14
    FC -.- I14
    CAL -.- I14
    T1 -.- I14
    LOO -.- I14
    HO -.- I14
    MET -.- I14
    RUN -.- I15
    CI -.- I15
    REG -.- I16
    R1 -.- I16
    R2 -.- I16
    R3 -.- I16
    GLUE2 -.- I16
    M1 -.- I16
    WFM -.- I16
    MX -.- I16
    M7 -.- I25
    MAP -.- I17
    TOP -.- I17
    GUI -.- I17
    A3 -.- I18
    BIO -.- I19
    TF -.- I20
    TRU -.- I21
    API -.- I22
    GUI -.- I22
    BR -.- I23

    click I2 "https://github.com/TeamAtharva/ootyhacks/issues/2"
    click I13 "https://github.com/TeamAtharva/ootyhacks/issues/13"
    click I14 "https://github.com/TeamAtharva/ootyhacks/issues/14"
    click I15 "https://github.com/TeamAtharva/ootyhacks/issues/15"
    click I16 "https://github.com/TeamAtharva/ootyhacks/issues/16"
    click I25 "https://github.com/TeamAtharva/ootyhacks/issues/25"
    click I17 "https://github.com/TeamAtharva/ootyhacks/issues/17"
    click I18 "https://github.com/TeamAtharva/ootyhacks/issues/18"
    click I19 "https://github.com/TeamAtharva/ootyhacks/issues/19"
    click I20 "https://github.com/TeamAtharva/ootyhacks/issues/20"
    click I21 "https://github.com/TeamAtharva/ootyhacks/issues/21"
    click I22 "https://github.com/TeamAtharva/ootyhacks/issues/22"
    click I23 "https://github.com/TeamAtharva/ootyhacks/issues/23"

    subgraph LG["Legend"]
        L1["Implemented"]:::done
        L2["Partial or needs wiring"]:::partial
        L3["Pending, planned"]:::pending
        L4["Missing, not in original plan"]:::missing
    end

    classDef done fill:#2e7d32,stroke:#1b5e20,color:#ffffff
    classDef partial fill:#f9a825,stroke:#c17900,color:#000000
    classDef pending fill:#9e9e9e,stroke:#616161,color:#000000
    classDef missing fill:#c62828,stroke:#8e0000,color:#ffffff
    classDef issue fill:#e3f2fd,stroke:#1565c0,color:#000000
```

## Status table

Paths are relative to `app/ps1/`, except `ui/` and `api/`, which are under `app/`, and paths that start with `app/`, `docs/` or `data/`.

| Block | File or note | Status | Issue |
|---|---|---|---|
| Organizer CSV tables | data/ps1/*.csv | Implemented | [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) |
| Excel and NumPy files | no reader | Not implemented, planned | [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) |
| Thermal image (M5) | mm/m5_image.py, `fraction`, not wired into replay | Partial | [#18](https://github.com/TeamAtharva/ootyhacks/issues/18) |
| Detector and mapper | mm/detector.py | Partial | [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) |
| Glue: detector output to replay tables | not written | Not implemented, gap | [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) |
| Aliases, units, missing files, small grids | adapt.py | Implemented | [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) |
| Cutoff filter, clean, dedupe | clean.py | Implemented | [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) |
| Sensor trust scores | source_trust.py | Partial | [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) |
| Local wind | wind.py | Partial | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| Registry | mm/registry.json | Partial | [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) |
| Stage 1: data type filter | mm/router.py | Partial | [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) |
| Stage 2: feature overlap | not written | Not implemented, planned | [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) |
| Stage 3: best on held-out cutoffs | mm/router.py, fixed weights | Partial | [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) |
| Glue: M2 plugin calls saved weights | mm/plugins.py is a CSV lookup | Not implemented, gap | [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) |
| Features | stages.py, prior.py, features.py | Implemented | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| M2 tabular blend | models.py, weights/tabular.joblib | Implemented | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| M2c CNN, 30 percent | models.py, weights/cnn.pt | Implemented | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| Physics fallback, labelled | replay.py | Implemented | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| M1 cellular automaton | docs/ps1_blackout/m1_cellular_automaton | Partial | [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) |
| Wildfire-FM | mm/wfm_adapter.py, scored, rejected (`skip`) | Partial, left out | [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) |
| M3 ASUFM, M4 U-Net, FirePFN | not in demo; weights unavailable or scale mismatch (`skip`) | Not implemented, skipped | [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) |
| M7 residual U-Net | [Three synthetic runs, paired intervals and bounded follow-ups (best 0.114469 / 0.207577, gate not met)](ps1_blackout/neural_spread/RESULTS.md) | Experimental, registry `skip`, outside replay | [#25](https://github.com/TeamAtharva/ootyhacks/issues/25) |
| Version and data check when weights load | train.py warns on mismatch, MANIFEST.json | Partial | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| Mix, calibrate, apply limits | forecast.py | Implemented | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| Calibrate burning and affected | tested, left out | Partial | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| State and 30/60 min risk per cell | forecasts.csv | Implemented | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| Ranked top-risk list | top_risk.csv, /v1/top-risk, map panel (`b2b91ea`, `ac0a593`) | Implemented | [#17](https://github.com/TeamAtharva/ootyhacks/issues/17) |
| Crew plan | tactical.py | Implemented | [#2](https://github.com/TeamAtharva/ootyhacks/issues/2) |
| Synthetic fires | synthetic.py | Implemented | [#2](https://github.com/TeamAtharva/ootyhacks/issues/2) |
| Fire reacts to crew work | not written | Not implemented, gap | [#2](https://github.com/TeamAtharva/ootyhacks/issues/2) |
| Leave one checkpoint out | train.py --check | Implemented | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| Held-out synthetic fires | forecast_eval.py | Implemented | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| Official metric | TODO: confirm | Not implemented, gap | [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) |
| One launch command and replay outputs | run_demo.py, replay.py | Implemented | [#15](https://github.com/TeamAtharva/ootyhacks/issues/15) |
| Offline map, top-risk panel | ui/build_map.py, ui/map.html | Implemented | [#17](https://github.com/TeamAtharva/ootyhacks/issues/17) |
| Result API and upload/run | api/main.py, api/runs.py | Implemented | [#22](https://github.com/TeamAtharva/ootyhacks/issues/22) |
| Upload and run interface | app/api/runs.py, app/ui/map.html, `POST /v1/runs` (`ac0a593`) | Implemented | [#17](https://github.com/TeamAtharva/ootyhacks/issues/17), [#22](https://github.com/TeamAtharva/ootyhacks/issues/22) |
| Automated checks, one launch command | .github/workflows/tests.yml, run_demo.py | Implemented | [#15](https://github.com/TeamAtharva/ootyhacks/issues/15) |
| Multi-biome data | app/data/dataset.py, patches.py | Partial | [#19](https://github.com/TeamAtharva/ootyhacks/issues/19) |
| Cross-biome transfer | app/risk/transfer.py | Implemented | [#20](https://github.com/TeamAtharva/ootyhacks/issues/20) |
| Trust across regions, 5 of 6 patches | app/risk/trust.py | Implemented | [#21](https://github.com/TeamAtharva/ootyhacks/issues/21) |
| Grounded briefing checks | eval/grounded/, 100 held-out cases; reference self-check only | Partial | [#23](https://github.com/TeamAtharva/ootyhacks/issues/23) |

When a block changes, update its colour and status text in the `.mmd` file, then copy the diagram and the status into this file.
