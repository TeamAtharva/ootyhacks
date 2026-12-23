Here's a prompt you could give to generate those diagrams:

---

## Prompt: Generate Repo Orientation Diagrams

Create two Mermaid diagrams for onboarding a new team member to the `ootyhacks` repo:

### 1. Directory Structure Map (`docs/ARCHITECTURE_HISTORY.md` + repo root)
```mermaid
graph TD
    %% Root
    ootyhacks["ootyhacks/ (git repo)"]
    
    %% Top-level dirs
    ootyhacks --> app["app/ (runnable code)"]
    ootyhackacks --> docs["docs/ (submission-facing docs)"]
    ootyhacks --> human["human-facing/ (internal docs)"]
    ootyhacks --> tests["tests/"]
    ootyhacks --> incoming["incoming/ (staging, outside git)"]
    
    %% app/ subdirs
    app --> data["app/data/ (fetch, grid, FWI, features, patches)"]
    app --> risk["app/risk/ (LightGBM ablation, transfer)"]
    app --> spread["app/spread/ (CA simulator, correction)"]
    app --> crew["app/crew/ (CVaR + greedy planner)"]
    app --> ps1["app/ps1/ (PS1 trust-first pipeline)"]
    
    %% docs/ subdirs
    docs --> canon["Canonical: DATASET_INFO, SOLUTION_APPROACH, SUBMISSION_DOSSIER, PIPELINE_DIAGRAM, FINAL_ARCHITECTURE"]
    docs --> ps1b["ps1_blackout/ (PS1 reports, M1/M2 experiments)"]
    docs --> arch["ARCHITECTURE_HISTORY.md + README.md"]
    docs --> archived["archived/ (old router/PS1 designs)"]
    docs --> figs["figures/ (canonical submission figures)"]
    
    %% human-facing/ subdirs
    human --> hf_hack["hackathon/ (rules, planning, submission)"]
    human --> hf_res["research/ (FINDINGS, LIMITATIONS, catalogs, attachments)"]
    human --> hf_arch["archive/ (received_20261222 snapshots)"]
    
    %% ps1_blackout detail
    ps1b --> reports["reports/ (PS1_FULL_REPORT, results, explainer)"]
    ps1b --> m1["m1_cellular_automaton/ (GPU ensemble)"]
    ps1b --> m2["m2_ml_blend/ (blend v2, CNN, corruption)"]
    ps1b --> pipeline_bak["pipeline/ (backup of app/ps1)"]
    ps1b --> outputs["outputs/ (blind preds, cal01, crew, robust)"]
    ps1b --> logs["logs/"]
```

### 2. Two-Track Architecture Overview (from `docs/ARCHITECTURE_HISTORY.md`)

```mermaid
flowchart LR
    subgraph M1["Mission 01 Prototype (4 Indian regions)"]
        D1["app/data.fetch<br/>→ raw rasters, CSVs"]
        G1["app/data.grid<br/>→ fine.npz, cells.parquet"]
        F1["app/data.features<br/>→ days/{year}.parquet"]
        R1["app/risk.model<br/>→ risk_{region}.json<br/>LightGBM + isotonic"]
        T1["app/risk.transfer<br/>→ risk_transfer.json<br/>leave-one-region-out"]
        S1["app/spread.evaluate<br/>→ spread_{region}.json<br/>CA vs persistence/buffer"]
        C1["app/spread.correct<br/>→ spread_correction_{region}.json<br/>LightGBM residual (loses)"]
        CR1["app/crew.evaluate<br/>→ crew_{region}_{N}.json<br/>CVaR < greedy"]
    end

    subgraph P1["PS1 Blackout (64×64, 10-min steps)"]
        CL["app/ps1.clean<br/>visible() guard"]
        PR["app/ps1.prior<br/>physics prior + gated assimilation"]
        A["app/ps1.pipeline<br/>Stage A: sensor → belief (LightGBM)<br/>Stage B: belief + CA → forecast (LightGBM)<br/>LOCO + isotonic cal"]
        PB["app/ps1.predict_blind<br/>→ blind_predictions.csv"]
        CR2["app/ps1.crew<br/>greedy 6 units"]
        RB["app/ps1.robust<br/>corruption test"]
    end

    subgraph E1["PS1 Experiments (docs/ps1_blackout/)"]
        M1exp["m1_cellular_automaton/<br/>GPU ensemble, LOCO tune"]
        M2exp["m2_ml_blend/<br/>boost, blend v2 (LGBM+MLP+ET),<br/>CNN U-Net, CNN+blend, aug, robust"]
    end

    D1 --> G1 --> F1 --> R1
    R1 --> T1
    R1 --> S1
    S1 --> C1
    R1 --> CR1
    
    CL --> PR
    CL --> A
    PR --> A
    A --> PB
    A --> CR2
    A --> RB
    
    A -.-> M1exp
    A -.-> M2exp
    
    style M1 fill:#e8f5e9
    style P1 fill:#e3f2fd
    style E1 fill:#fff3e0
```

---

### Key things to highlight
- **Two distinct tracks** (green vs blue) — don't conflate 4-region transfer with PS1's single-fire CAL01 scores
- **`docs/ps1_blackout/` = experiments/backups**, `app/ps1/` = runnable entry points
- **`human-facing/` = internal**, `docs/` = submission-facing
- **Negative results are features**: spread loses to buffer, CVaR loses to greedy, transfer uses target region's fire-history features
- **Everything with `TODO: confirm` is unverified** (metric, format, licences, crew rules, deadline hour and time zone)