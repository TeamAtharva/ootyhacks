# Wildfire Pipeline: Workflow Diagram

> Historical pre-PS1 proposal. The open issues listed below are brainstormed gaps from that architecture, not current GitHub tasks. Use root `ISSUE_STATUS.md` and `ISSUE_WORKFLOW.md` for current issue status.

## Goal

Four tasks, one GUI:

1. **Risk ranking**: which maps/regions are most likely to have fire tomorrow (weather, terrain, vegetation, wind direction).
2. **Fire spread**: given a fire has started, how it grows (physics-style cellular automaton + correction steps).
3. **Crew allocation**: where to place crews to cut risk and suppress the fire.
4. **GUI** (secondary): visualize all of the above.

## Pipeline Diagram

```mermaid
flowchart TD
    A["Unknown test input<br/>(any data type)"] --> B{"Data type detection"}

    B -->|CSV / tabular<br/>weather, intensity, wind| C["Tabular"]
    B -->|Image| D["Image"]
    B -->|Thermal / heat map| E["Thermal"]
    B -->|Other / unknown| F["Fallback handler<br/>(TBD)"]

    C --> G
    D --> G
    E --> G
    F --> G

    subgraph R["ROUTING LAYER"]
        G["Model registry<br/>JSON/text metadata per model:<br/>data type, features, suitability, SOTA score"]
        G --> H["Stage 1: filter by data type<br/>(drop incompatible models)"]
        H --> I["Stage 2: feature overlap<br/>input features vs model features"]
        I --> J["Candidate set<br/>(e.g. M6, M7)"]
        J --> K{"Pick among candidates"}
        K -->|Option A| L["Similarity to each model's<br/>training data + SOTA score weight<br/>(voting / weighted)"]
        K -->|Option B| M["Run all candidates,<br/>compare outputs"]
    end

    L --> N["Selected model(s)<br/>Mx"]
    M --> N

    subgraph X["MODEL POOL (SOTA models, one per dataset)"]
        N --> O["M1 ... M9<br/>(compressed: quantization / pruning / distillation)<br/>runs on 4060 / 5060 laptops,<br/>split across up to 3 laptops"]
    end

    O --> P["Model output<br/>(prediction / feature estimates)"]

    P --> Q["Task 1: Risk ranking<br/>(tomorrow's fire likelihood per region)"]
    P --> S["Task 2: Fire spread simulation<br/>(cellular automaton + correction steps)"]
    Q --> S
    S --> T["Task 3: Crew allocation<br/>(minimize danger, maximize suppression)"]

    Q --> U["GUI / map view"]
    S --> U
    T --> U
```

## Step List

| # | Stage | What happens |
|---|-------|--------------|
| 1 | Input | Test data arrives. Type unknown: CSV, image, thermal heat map, others. |
| 2 | Type detection | Classify input into tabular / image / thermal / unknown. |
| 3 | Routing, stage 1 | Registry filter: remove models whose data type does not match. |
| 4 | Routing, stage 2 | Rank remaining models by feature overlap with the input. |
| 5 | Routing, tie-break | Narrow to top 2. Choose via similarity + SOTA score weight, or run both and compare. Decide later based on compute cost. |
| 6 | Inference | Run selected model(s). Models compressed for laptop GPUs. |
| 7 | Task 1 | Risk ranking of regions. |
| 8 | Task 2 | Fire spread: cellular automaton, with correction steps. |
| 9 | Task 3 | Crew allocation from spread + risk. |
| 10 | GUI | Show risk map, spread, crew placement. |

## Open Issues Noted

- **Rigid schema matching**: feature matching assumes input columns line up with model features. Needs fuzzy/semantic feature matching or a mapping layer.
- **Number of models**: 9 is an assumption (one per dataset), not fixed.
- **Multi-model run vs single pick**: depends on compute cost.
- **Unknown fourth data type**: fallback path undefined.

## Model Compression Tools (for 4060/5060 laptops)

- Quantization: bitsandbytes (8/4-bit), GPTQ, AWQ, llama.cpp / GGUF, ONNX Runtime, TensorRT.
- Pruning: torch.nn.utils.prune, Torch-Pruning.
- Distillation: train a small student from the SOTA teacher.
