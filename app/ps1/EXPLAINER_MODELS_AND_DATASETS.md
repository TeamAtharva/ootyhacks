# Plain-language explainer: results, "7 datasets = 7 models", and the organizer rules

> **Historical copy (22 Dec 2026):** Canonical current PS1 documentation: [`docs/ps1_blackout/README.md`](../../docs/ps1_blackout/README.md) and [`docs/ps1_blackout/reports/EXPLAINER_MODELS_AND_DATASETS.md`](../../docs/ps1_blackout/reports/EXPLAINER_MODELS_AND_DATASETS.md).

Supersedes nothing; it is a new explainer. Linked from nowhere yet.
User instruction (m01065): "what can we infere from this? ... GIVE ME PROS AND CONS OF THE CURRENT SITUATION ... ONLY A LAYMAN BASED .MD FILE GENEERATE MERMAID ARCHITECUTRE DIAGRAM".

## 1. What we can infer from our results
1. **Our weak spot is "where is the fire right now".** If the simulator is told the true fire state it scores about 0.8. Fed our estimate it scores about 0.45. The sensor packets are noisy, so the state estimate is the bottleneck, not the physics.
2. **Physics does most of the work.** The simple spread simulator alone scores almost the same as the full pipeline on two targets. The packets add a real gain only for "burning right now" (0.32 to 0.42).
3. **Cleaning and the no-future-data rule matter.** Raw thermal evidence injected everywhere made results far worse (0.90 down to 0.35). Evidence only helps when it is trusted near the simulated fire.
4. **The system degrades gently.** With 30% of packets lost, 15% duplicated and 10% garbage, it loses 0.02 to 0.05 PR. The naive method falls more.
5. **Our proof is thin.** One scenario, parameters tuned on it, blind truth unknown. We can say "works well on the calibration fire", not "best".
6. **Crew planning works on top of the forecast.** On CAL01 with the physics forecast, the Adaptive planner reaches 125 of 1,693 cells before they burn, versus 44.4 at random. On synthetic fires the simpler Greedy policy does better.

## 2. Why one dataset has several different models
They are **competing research papers**, not parts of one machine.
- **NDWS (Next Day Wildfire Spread), 3 rows:** ASUFM, LinU-Mamba and the autoencoder are three groups who each built a model on the same data to beat the previous one. They answer the same question ("which cells burn tomorrow") in different ways and report different metrics (PR-AUC 0.37 vs F1 42% vs PR-AUC 0.284). You pick one; you do not add them up.
- **Mesogeos, 3 rows:** two different tasks and two test protocols. Becker (Transformer) and the Gated Transformer both predict next-day fire danger, but under different test setups, so their scores (0.889 vs 0.858) are not comparable. The U-Net predicts final burned area, a different question.
- **The other datasets:** the Excel shows one model each, and they are study-specific (a susceptibility map, a monthly ignition count). Most are paper-only with no downloadable weights.

## 3. "7 datasets, 7 code runs, 7 models, put them in a workflow of 9"
Facts from the Excel (checked 21 Dec 2026):
- Only **ASUFM** has an open checkpoint. Most others are "paper only" or "author training code".
- A dataset is an input, not a model. FIRMS, ERA5, DEM, WorldCover, OSM, MCD64A1 and the Fire Atlas are data sources. They give features, not a finished fire predictor.
- Those models predict other things (daily danger, susceptibility, monthly counts) at 375 m to 5 km and 12 to 24 hours. PS1 is 100 m cells every 10 minutes with hidden state. Their outputs do not line up with PS1 and cannot be averaged with it.
- Training 7 models ourselves in the time left, each with its own data format, gives 7 things to debug and nothing proven to beat our current system.

## 4. Pros and cons
**Today's setup: one pipeline** (clean, trust sensors, simulate, forecast, calibrate, crew)
- Pros: one thing to explain and demo; built and measured; works offline; handles dirty data; full control of logic.
- Cons: tuned on one scenario; assumes the known ignition cell; blind scores unknown; so far built for PS1's file layout.

**"7 datasets = 7 models = 9-model workflow"**
- Pros: looks broad; impressive on a slide; shows we read the literature.
- Cons: only 1 downloadable checkpoint; mismatched tasks, grids and time steps; no way to measure that it beats ours; high risk of a broken demo; hard to explain which model decided what.

## 5. What the organizers actually said
| Organizer statement | What it means for us |
|---|---|
| "Handle all data, no specific format; it is about how your system handles various attributes" | Build a data adapter, not more models. Different columns and units must be recognised and mapped. |
| "Prototype with adaptability for different data" | Show the same system running on a second dataset type. |
| "Design your own operational logic" | Our simulate-and-assimilate logic is fine. |
| "Core simulation must be offline" | No API calls in the core. Our pipeline is offline. |
| Judged on: data processing and accuracy, simulation reliability, resource optimisation, adaptability, robustness, bonus mission, technical innovation | We cover accuracy, simulation, resources (crew) and robustness. Adaptability is the gap. |
| Deadline 24 December | Confirmed by the organizers. Hour and time zone TODO: confirm. |

## 6. Recommendation: multiple datasets yes, 9 models no
Do "multiple datasets" through a **data adapter**, with one model per job:
1. The adapter reads any file, detects columns (cell, time, thermal, wind, fuel), converts units, and applies the no-future-data rule.
2. PS1 layout: run the full pipeline.
3. Another fire dataset (FIRMS points, weather, terrain): run the same spread and risk engine on a grid built from it.
4. Unrecognised: say so, run the spread model alone, and show a warning banner.
5. Optional: use the public datasets (terrain, land cover, FIRMS) as extra input features to the same model, not as separate models.

## 7. Diagrams
```mermaid
flowchart TD
    A[Any fire data files<br/>PS1 packets, FIRMS, weather, terrain] --> B[Data adapter<br/>find columns, fix units, drop duplicates]
    B --> C[No-future-data guard<br/>only what was known at the time]
    C --> D[Cleaned fire map<br/>where fire is, wind, fuel]
    D --> E[Spread engine<br/>one model learns how fire moves]
    D --> F[Sensor trust<br/>which sources to believe]
    F --> E
    E --> G[Forecast<br/>cells burning in 30 and 60 minutes]
    G --> H[Calibration<br/>make the percentages honest]
    H --> I[Crew planner<br/>send units where risk is highest]
    I --> J[Output<br/>predictions plus crew plan]
    K[Other published models<br/>ASUFM, Transformers, U-Net] -.reference only, not run.-> L[Comparison table in the report]
```

```mermaid
flowchart LR
    subgraph Rejected[Rejected: 7 datasets, 7 models]
        D1[FIRMS] --> M1[Model 1]
        D2[ERA5] --> M2[Model 2]
        D3[DEM] --> M3[Model 3]
        D4[Others] --> M4[Models 4 to 7]
        M1 --> R[Router]
        M2 --> R
        M3 --> R
        M4 --> R
        R --> X[Different tasks, scales and times: cannot be combined or scored]
    end
    subgraph Chosen[Chosen: one system, many datasets]
        E1[FIRMS, ERA5, DEM, terrain, packets] --> AD[Adapter] --> ONE[One spread and risk model] --> OUT[Forecast and crew plan]
    end
```
