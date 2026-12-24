# Fireline: detailed pipeline

```mermaid
flowchart TB
    subgraph S1["1. INPUT"]
        direction LR
        I1["Heat readings<br/>drone, ground sensor, satellite"]
        I2["Weather<br/>wind, humidity"]
        I3["Land<br/>height, fuel, rock"]
        I4["Crews and<br/>past fire behaviour"]
    end
    subgraph S2["2. CLEAN"]
        direction LR
        C1["Recognise each file<br/>by name and columns"] --> C2["Convert to<br/>common units"] --> C3["Remove repeats and<br/>impossible values"] --> C4["Hide readings that<br/>had not arrived yet"]
    end
    subgraph S3["3. CURRENT STATE: 64 x 64 squares of 100 m"]
        direction LR
        T1["Latest heat per square<br/>and how old it is"] --> T2["How much each<br/>source is trusted"] --> T3["Likely start point<br/>of the fire"]
    end
    subgraph S4["4. PHYSICS SPREAD MODEL (no training)"]
        P1["Fire moves to 8 neighbour squares<br/>using wind, slope, fuel, moisture"]
    end
    subgraph S5["5. MACHINE LEARNING TEAM"]
        direction LR
        M1["LightGBM<br/>5 boosted tree models<br/>50%"] --> V["Weighted<br/>average"]
        M2["Neural network (MLP)<br/>5 models<br/>30%"] --> V
        M3["ExtraTrees<br/>300 random trees<br/>20%"] --> V
    end
    subgraph S6["6. SHARPEN"]
        direction LR
        K1["Isotonic calibration<br/>30 and 60 min percentages"] --> K2["U-Net re-ranker<br/>30% of the risk ORDER<br/>total stays the same"]
    end
    subgraph S7["7. SAFETY GUARD"]
        G1["No fire on rock. Values 0 to 100%.<br/>Burning is never more than burnt or burning.<br/>30 min is never more than 60 min."]
    end
    subgraph S8["8. FOUR ANSWERS PER SQUARE"]
        direction LR
        O1["Burning now"]
        O2["Burnt or burning"]
        O3["New in 30 min"]
        O4["New in 60 min"]
    end
    subgraph S9["9. ACT"]
        direction LR
        A1["Fire map and<br/>top 20 risk squares"] --> A2["Crew planner (rules)<br/>arrive in 36 min,<br/>capacity, rest, no overlap"] --> A3["A person<br/>approves"]
    end
    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9
    S3 -. "fire looks unfamiliar" .-> B["Backup: sensor tracker<br/>follows the live readings"]
    B -.-> S7
    S4 -. "trained models fail" .-> S7
```
