Here is a consolidated, deduplicated version combining both outputs into a single cohesive guide.

---

## 1. Technical Deconstruction of Mission 01 ("The Fireline")

Wildfire management is not a single prediction task; it is a **closed-loop spatio-temporal control problem** under high uncertainty. Mission 01's six technical pillars form a causal pipeline:

1. **Terrain & Fuel Modeling (Static & Semi-Static State):** Translates raw elevation (30 m Copernicus DEM GLO-30) and land-cover/NDVI rasters into physical fire-behavior variables—slope, aspect, curvature, topographic ruggedness, and fuel load/moisture. Steep uphill slopes accelerate radiative and convective pre-heating, and terrain channels wind. Optionally converts terrain into directed graphs where edge weights encode uphill/downwind spread resistance.
2. **Predictive AI (Ignition & Spread Risk):** Estimates *where* fires will start or *how* perimeters will evolve using historical thermal anomalies, meteorology, and vegetation indices. Tabular classifiers (e.g., LightGBM) capture non-linear patterns like human-activity proxies and drought lag, while spatio-temporal vision models (U-Net, ConvLSTM, or 3D ViTs like Prithvi-EO-2.0) predict next-day burned perimeters—facing extreme class imbalance (<2% burning pixels) and spatial/temporal distribution shift.
3. **Physics-Based Simulation (Mechanistic Rollout):** Models fire-front propagation using physical laws (e.g., Rothermel surface spread equations in `SimFire` with Navier-Stokes wind fields, or C++ front-tracking in `ForeFire`) driven by wind vectors, slope, and fuel. Unlike black-box ML, physics engines remain plausible under shifted weather regimes and support **counterfactual interventions** (e.g., "what happens if we cut a 50 m firebreak on this ridge?").
4. **Multi-Agent / Autonomous Decision-Making (Dynamic Control):** Coordinates heterogeneous software agents (ground crews, water tankers, scout drones) operating under partial observability and shifting weather via Multi-Agent Reinforcement Learning (MARL, e.g., MAPPO in PettingZoo + SimFire) or decentralized heuristic policies.
5. **Resource Optimization (Constrained Allocation):** Solves combinatorial dispatch problems—routing limited crews and water across slope-penalized road networks and placing finite firebreaks to minimize expected burned area or Wildland-Urban Interface (WUI) loss. Solvers like **Google OR-Tools** (MILP / VRPTW) compute optimal or near-optimal allocations in under 2 seconds.
6. **Decision Support (Human-in-the-Loop Command):** Translates raw rasters, uncertainty cones, and solver schedules into actionable, auditable incident-command plans, letting rangers run rapid "what-if" counterfactual tests (wind reversals, blocked roads, crew cuts) with quantified outcomes (hectares saved, containment ETA, asset risk) and without hallucinated coordinates or spread rates.

---

## 2. Winning AI/ML System vs. Superficial Code-and-UI Wrapper

The OOTY HACKS evaluation portal explicitly filters out thin UI wrappers and generic LLM outputs, advancing only the Top 40 teams from Round 1 (early Dec 20) to live presentations.

| Judging Criterion | Superficial Wrapper (Eliminated in Round 1) | Winning AI/ML Submission (Top 40 & Finals) |
| --- | --- | --- |
| **Problem-Statement Alignment** | Generic "fire dashboard" showing static NASA FIRMS pins or a chatbot answering FAQs. | End-to-end software-only pipeline directly linking terrain/weather inputs to predictive spread, suppression strategy, and measurable operational outputs (hectares saved, ETA slack, IoU). |
| **Research Depth** | Uncited heuristics (e.g., `risk = 0.5*temp + 0.5*wind`) or single-prompt ChatGPT summaries. | Grounded in wildfire science (Rothermel ROS, dNBR burn severity, ERA5 soil-moisture lag, slope-wind coupling) with explicit citations in `README.md` / `RESEARCH.md` and benchmarked against a documented baseline. |
| **Dataset Clarity** | Dumps uncleaned CSVs, vague "satellite data" mentions, or synthetic/leaked splits with no CRS or provenance. | Documented data card: exact bounding box (e.g., Nilgiris `11.1°N–11.7°N, 76.2°E–77.0°E`), resolution alignment (30 m DEM to 375 m VIIRS), missing-data handling, temporal splits to prevent leakage, and open licenses. |
| **Innovation** | Standard single-model classification, basic Folium map, or off-the-shelf API call. | **Hybridization:** coupling physics + ML (e.g., Monte Carlo wind ensembles, ML residual correction, or closed-loop simulation-to-OR-Tools counterfactual optimization). |
| **Technical Complexity** | Single notebook + Streamlit form or single LLM API call + React frontend; no quantitative evaluation. | Multi-stage reproducible backend (`rasterio` ingestion/alignment, calibrated ML/physics engine, OR/RL solver) with spatio-temporal CV, quantitative metrics (Dice/IoU, Brier score, optimality gap), and ablation tables. |
| **Unique Insights** | Generic statements ("wind makes fire spread faster") or reporting only overall accuracy. | Quantified domain findings—e.g., Western Ghats slope-aspect dominance below 15 km/h wind, or "cost of delay" (hectares lost per 30-minute dispatch lag / optimal vs. greedy crew dispatch). |
| **Acknowledged Weaknesses** | Claims "98–99% accuracy" and ignores edge cases or failure modes. | Dedicated limitations section: 375 m VIIRS detection lag, 1 km vs. 30 m resolution mismatch, unmodeled crown-fire spotting/embers, ERA5 coarse valley wind grids, cloud-cover blind spots, and compute latency. |
| **Midnight Secret Mission Extensibility** | Hardcoded coordinates, fixed wind vectors, static crew counts, monolithic scripts. | **Parameterized, config-driven architecture** (hot-reloadable weather/ignition JSON, road-graph edge weights, live resource-cap sliders) so Hour-12 twists integrate in <30 minutes. |

*Note on Mandatory AI Credits:* The briefing requires using the provided AI credits during development. Use them purposefully—for structured scenario synthesis, natural-language-to-simulation parameter translation, post-hoc explainability, or tool-calling over verified physics/OR outputs—never as a substitute for the core ML/simulation engine.

---

## 3. Five Concrete Project Angles for Team 0TY141

### Quick Comparison Matrix

| Project Angle | Primary Datasets | Core Engine | 24h Feasibility | Compute Needs | Round 1 Readiness (Early Dec 20) | Midnight Twist Resilience | Portal "Anti-Wrapper" Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Probabilistic Hybrid Spread Forecaster** | NASA FIRMS, GLO-30 DEM, Open-Meteo ERA5 | `pyforefire` (Monte Carlo) + LightGBM | **Very High** | CPU-only | Fast baseline in 4–5 hrs | **High / Excellent** (weather/ignition JSON) | Very High |
| **2. Counterfactual Firebreak & Crew Optimizer** | NASA FIRMS, GLO-30 DEM, Open-Meteo, OSM | `pyforefire` / `SimFire` + Google OR-Tools | **High** | CPU-only | Fast baseline in 5–6 hrs | **Very High / Excellent** (fleet/road sliders) | Very High |
| **3. Spatio-Temporal Neural Forecaster + Nilgiris Transfer** | Next Day Wildfire Spread / WildfireSpreadTS + GLO-30 | ResUNet / ConvLSTM + Physics Priors | **Medium** | 1× GPU (T4 / RTX, 8–16 GB) | Risky if training stalls | **Moderate** (fast inference; slow retraining) | Very High |
| **4. Multi-Agent Containment Simulator (MARL)** | GLO-30 DEM + Synthetic/Historical Ignitions | `SimFire` + PettingZoo + CleanRL (MAPPO) | **Low–Medium (Risky)** | 1× GPU (T4 / RTX, 1–3h train) | High risk of poor convergence | **Mixed** (strong wind-reversal demo; fragile OOD) | High (if converged) |
| **5. Grounded Incident Command Co-Pilot** | FIRMS, GLO-30, Open-Meteo (in DuckDB Spatial) | Tool-calling LLM + `GIS-MCP` + `pyforefire` + OR-Tools | **Medium–High** | CPU + AI Credits (optional 8 GB local Ollama) | Fast if tool surface stays tight | **Very High / Excellent** (add 1 tool/param) | High (if physics/OR leads) |

---

### Angle 1: Probabilistic Hybrid Spread Forecaster (Nilgiris Testbed)

* **Core Technical Challenge:** Deterministic fire-spread models fail when wind fluctuates in complex mountain terrain like the Nilgiris. The goal is fusing 30 m static topography with noisy hourly weather to produce calibrated **probabilistic burn-probability contours** (6h–24h horizon) rather than a single brittle polygon.
* **End-to-End Architecture:** `NASA FIRMS` (VIIRS 375 m live/historical ignitions) + `Copernicus GLO-30 DEM` (`rasterio`/NumPy slope/aspect/fuel grid) + `Open-Meteo ERA5/IFS` (hourly wind/soil moisture) $\rightarrow$ **LightGBM** ignition/fuel-dryness risk scorer $\rightarrow$ **ForeFire (`pyforefire`)** Monte Carlo ensemble (20–50 runs perturbing wind/moisture) $\rightarrow$ Confidence contour polygons (50%, 80%, 95% burn probability) in **MapLibre GL / Deck.gl** 3D terrain playback.
* **24-Hour Feasibility & Compute:** **Very High.** CPU-only (sub-second to a few seconds per ensemble). *(OS note: `pyforefire` ships self-contained wheels for Linux/macOS; Windows requires WSL or Docker.)*
* **Primary Limitations:** Approximates surface fire (Rothermel) without crown-fire spotting; relies on NDVI/land-cover fuel proxies and coarse ERA5 wind grids unless downscaled for valley channeling.
* **Judging Differentiator:** Delivers calibrated **probabilistic uncertainty cones** (Brier score / reliability diagram against historical FIRMS progressions) with local Nilgiris relevance.

### Angle 2: Closed-Loop Firebreak & Crew Dispatch Optimizer

* **Core Technical Challenge:** Predicting fire spread is only half the problem; commanders must jointly optimize *where* to cut firebreaks and *how* to route limited crews/water tankers before the front hits villages or reserve forests (WUI assets).
* **End-to-End Architecture:** Active fire perimeter (`FIRMS`) + `GLO-30 DEM` + `OSM` road/water network $\rightarrow$ **ForeFire / SimFire** forward rollout to compute cell-level arrival times $\rightarrow$ **Google OR-Tools** (MILP firebreak placement + VRPTW crew routing maximizing protected asset value subject to arrival-time windows) $\rightarrow$ Interactive command dashboard comparing **"No Action" vs. "Greedy Baseline" vs. "OR-Tools Optimized"**.
* **24-Hour Feasibility & Compute:** **High.** CPU-only; OR-Tools solves 50–200 node dispatch problems in <2 seconds. *(Note: `simfire 2.0.1` strictly requires **Python 3.9** due to PyGame dependencies—verify immediately before committing.)*
* **Primary Limitations:** Simplified crew travel speeds on slope-penalized OSM trails (unless dynamically penalized by smoke/fire proximity) and idealized firebreak breaching physics.
* **Judging Differentiator:** **Quantified counterfactual impact**—exact hectares saved, WUI structures protected, and arrival ETA slack—plus instant re-optimization when a road is blocked or crew capacity is cut at midnight.

### Angle 3: Spatio-Temporal Neural Forecaster with Physics Priors & Residual Benchmark

* **Core Technical Challenge:** Overcoming extreme class imbalance (<2% burning pixels) and temporal autocorrelation in satellite next-day fire-spread forecasting while avoiding spatial data leakage, explaining dominant drivers, and transferring to unseen Indian terrain.
* **End-to-End Architecture:** `Next Day Wildfire Spread` (18,445 64×64 1 km TFRecord rasters) or `WildfireSpreadTS` (375 m daily multi-modal cubes) using strict week-based temporal splits $\rightarrow$ **ResUNet / ConvLSTM** trained with Focal/Dice or Tversky loss, augmented with engineered physics channels (uphill wind-alignment dot product $\vec{w} \cdot \nabla z$) $\rightarrow$ Ablation vs. Logistic Regression / Random Forest / Vanilla U-Net + Grad-CAM/permutation driver attribution $\rightarrow$ Zero-shot inference demo on a `Nilgiris GLO-30 + FIRMS + ERA5` patch.
* **24-Hour Feasibility & Compute:** **Medium.** Requires a single T4/RTX GPU (8–16 GB VRAM) for 1–3 hours of training (`Next Day Wildfire Spread` is smaller and faster to load than `WildfireSpreadTS`), leaving a tighter window for UI and midnight adaptation.
* **Primary Limitations:** 1 km resolution limits tactical suppression granularity; US-trained weights face domain shift when transferred to Western Ghats vegetation.
* **Judging Differentiator:** **Rigorous ML methodology**—strict leakage-free spatial/temporal splits, Dice/IoU/PR-AUC ablation tables, and a physics-feature ablation showing *why* domain priors outperform raw deep learning.

### Angle 4: Multi-Agent Wildfire Containment Simulator (MARL)

* **Core Technical Challenge:** Training heterogeneous autonomous agents (aerial scouts, ground crews, water tankers) to collaboratively build containment lines around a dynamic, non-stationary fire front under partial observability and sudden wind shifts.
* **End-to-End Architecture:** Terrain/fuel grid (`GLO-30` cropped to 64×64 or SimFire procedural layers) $\rightarrow$ **SimFire** wrapped in **PettingZoo** $\rightarrow$ **CleanRL / Ray RLlib (MAPPO)** policy trained against a greedy heuristic baseline $\rightarrow$ Side-by-side live replay dashboard with agent trajectories, reward curves, and containment timelines.
* **24-Hour Feasibility & Compute:** **Low–Medium (Highest Risk).** Requires a single T4/RTX GPU (1–3+ hours of training) and careful reward shaping. If convergence destabilizes before Round 1, you risk having no working model. *(Same `simfire 2.0.1` Python 3.9 constraint applies.)*
* **Primary Limitations:** Sample inefficiency and sim-to-real gap; policies often overfit to small 64×64 grids or specific wind regimes unless domain-randomized.
* **Judging Differentiator:** Live **zero-shot resilience demo**—flipping wind direction mid-simulation so MARL agents autonomously reposition to flank the new fire head while a static heuristic fails.

### Angle 5: Tool-Grounded Incident Command Co-Pilot (Agentic Decision Support)

* **Core Technical Challenge:** Forest rangers cannot write Python scripts or GIS queries during an active fire, yet standard LLMs hallucinate coordinates, distances, and fire behavior. The goal is forcing every spatial query, spread forecast, and dispatch plan through deterministic physics and OR tools.
* **End-to-End Architecture:** `DuckDB Spatial` (storing Nilgiris `FIRMS`, `GLO-30` stats, `Open-Meteo` forecasts) $\rightarrow$ Agent orchestrator (**LangGraph / PydanticAI** using mandatory AI credits, with local `Ollama` / `Qwen3` / `Gemma 3` fallback) issuing structured tool calls to **`GIS-MCP`**, **`pyforefire`/`SimFire`**, and **`OR-Tools`** $\rightarrow$ Split-screen UI where natural-language ranger queries (*"What if wind shifts NW at 30 km/h and Highway 67 closes?"*) update the 3D map and dispatch table live.
* **24-Hour Feasibility & Compute:** **Medium–High.** Fast to wire if you keep the tool surface tight (3–4 deterministic Python tools). Runs on CPU with cloud AI credits (+ optional 8 GB GPU for local Ollama fallback).
* **Primary Limitations:** Tool-calling latency; risk of being misperceived as a "chatbot wrapper" if the underlying physics/OR outputs and ablations are not front-and-center in the UI.
* **Judging Differentiator:** **Zero-hallucination agentic decision support** that naturally utilizes mandatory AI credits while remaining backed by verifiable physics and OR math.

---

## 4. Immediate Decision Criteria: How to Commit in 15 Minutes

1. **Audit Hardware & Python Environment First:**
* **No dedicated GPU / CPU-only laptops:** Eliminate Angles 3 and 4 immediately—do not gamble Round 1 on slow training loops. Choose **Angle 1** or **Angle 2**.
* **SimFire vs. ForeFire check:** `pyforefire` requires Linux/macOS (or WSL/Docker on Windows), while `simfire 2.0.1` strictly requires **Python 3.9** (`>=3.9, <3.10`). If neither is ready, swap in a clean vectorized NumPy Rothermel cellular automaton.


2. **Match Your Strongest Engineer's Skillset:**
* **Geospatial / Data Science:** **Angle 1** (Monte Carlo ensembles + LightGBM + 3D Deck.gl map on Nilgiris).
* **Algorithms / Backend / Systems:** **Angle 2** (OR-Tools + Physics simulation—rock-solid, fast to debug, undeniable counterfactual metrics).
* **PyTorch / Deep Learning + GPU ready:** **Angle 3** (fastest path to quantitative ML benchmarks and ablations for Round 1).


3. **Round 1 (Early Dec 20) Survival Rule:**
* Commit a **working baseline, clean dataset card, and at least one quantitative evaluation table** to Git by **Hour 10 (2:00 AM)**—*before* polishing the UI.


4. **Recommended Default for Team 0TY141 (Highest EV / Lowest Risk):**
* **Combine Angle 1 + Angle 2** as your core engine (**"Probabilistic Spread + Counterfactual Dispatch"**): run a fast CPU Monte Carlo spread ensemble (`pyforefire` or vectorized Rothermel CA) over a real Nilgiris `FIRMS + GLO-30 + Open-Meteo` testbed, feed the burn-probability raster into **Google OR-Tools** to optimize firebreak/crew dispatch, and pair it with a lightweight **Angle 5** natural-language scenario/briefing layer powered by your **mandatory AI credits** and strictly grounded in the solver's JSON output.
