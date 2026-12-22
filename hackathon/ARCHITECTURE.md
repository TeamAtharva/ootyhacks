# Architecture

```mermaid
flowchart LR
    D[Data: fire history, weather, terrain, fuel] --> R[Risk model: LightGBM + SHAP]
    R --> S[Spread simulator: cellular automaton]
    S --> C[Crew optimiser: OR-Tools]
    C --> A[Agent: DeepSeek via OpenRouter]
    A --> P[API: FastAPI]
    P --> U[UI: Streamlit map]
```

## Stages
Each stage is one module behind one endpoint, so it can be swapped without touching the rest. Names are proposed.

| Stage | Module | Endpoint | In | Out |
|---|---|---|---|---|
| Data | `app/data` | `POST /data` | Region, dates | Feature grid |
| Risk | `app/risk` | `POST /risk` | Feature grid | Risk per cell, top reasons |
| Spread | `app/spread` | `POST /simulate` | Ignition cells, wind, hours | Burn probability per cell |
| Crew | `app/crew` | `POST /plan` | Burn map, crews, roads | Assignments and routes |
| Agent | `app/agent` | `POST /agent` | Question or alert | Plan with explanation |

The API exposes every stage, and the UI talks only to the API. The agent calls stages as tools and never invents numbers.
