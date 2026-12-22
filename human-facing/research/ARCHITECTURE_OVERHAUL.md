### 0. Audit of Supplied Project Files

**Artifact scope warning:** The supplied bundle contains repository documentation, issue summaries, `requirements.txt`, and `.claude/agents/explore.md`, **not** the executable Python modules under `app/` or `tests/`, raw result files (`research/results/*.json`, `*.csv`), raw rasters, or `problemStatement.pdf`. Every claim below therefore reflects what the repository *documents* rather than direct code execution.

> **Historical proposal, not current issue plan.** References below to the "Issue #4" `fireline-ml-handoff` refer to a separate pre-migration tracker/checkout and its unverified CPU pilot, not current TeamAtharva issue #4 or its tailored successor #20. Current issues and owners are listed in root `ISSUE_STATUS.md` and `ISSUE_WORKFLOW.md`; the experiment priorities below are not active commitments.

#### 1. Implemented vs. Issue-Reported Pilots vs. Proposed

| Category | Components | Evidence in Supplied Files |
| --- | --- | --- |
| **Documented as implemented in local checkout** | `app/config.py` (4 Indian regions); `app/data/` (`features`, `fetch`, `fetch_patches`, `firms_check`, `fwi`, `grid`, `osm`, `patches`); `app/risk/` (`metrics`, `model`, `transfer`); `app/spread/` (`ca`, `correct`, `evaluate`); `app/crew/` (`evaluate`, `plan`); 11 passing `pytest` tests | Listed in `README.md`, `SOLUTION_APPROACH_CONCRETE_FINAL.md`; `requirements.txt` pins only 12 core libraries (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `ortools`, `rasterio`, `python-dotenv`, `httpx`, `osmium`, `pyarrow`, `pytest`) |
| **External pre-migration issue #4 handoff (`fireline-ml-handoff`, commit `4b61f364...`) — NOT in local checkout** | `app/risk/compare.py`, `app/risk/explain.py`, `app/spread/ndws.py`; LightGBM + TreeSHAP pilot (46% top-5% capture on 303 positive cell-days; 44 ms p95 over 10,656 cells); LightGBM vs. XGBoost/blends; neighborhood LightGBM spread pilot (val AP 0.159 vs. 0.143 distance vs. 0.121 compact U-Net) | Previously treated as an unreproduced external pilot; these scripts/results are not in the current checkout and do not describe current TeamAtharva issue #4 or its replacement #20 |
| **Proposed / Planned only (NOT built)** | Stage 2 trust layer (temperature scaling, split conformal sets, untrusted flag $u(c,t)$); Stage 3 physics-residual U-Net (`logit(p_CA) + U-Net(x)`) and NDWS pretraining; Stage 5 FastAPI, Streamlit/pydeck UI, LLM/Adaption Labs agent (`app/api/`, `app/agent/`, `app/eval/`, `ui/`); unified `xarray` `dataset.py` and six-patch `lobo.py`; TerraMind, Perceiver IO, and N1–N5 proposals | Confirmed absent from `requirements.txt` (no `shap`, `torch`, `xgboost`, `fastapi`, `streamlit`, `pydeck`, `xarray`) and marked "Planned / Not built" in `SOLUTION_APPROACH_CONCRETE_FINAL.md`

 |

#### 2. Current Task Definitions, Grids, Features/Labels, Splits, Metrics, and Baselines

* **Risk Ranking (Stage 1):** Binary classification on wildland cell-days at **1 km resolution** (Nilgiris: $98 \times 129$ grid, 10,656 wildland cells). Features: daily Open-Meteo reanalysis weather + derived Canadian FWI (`app/data/fwi.py`), GLO-30 DEM (elevation, slope, aspect, relief), ESA WorldCover 2021, OSM distances to roads/villages, past-season fire counts, and recent 3-day detections. Label: NASA FIRMS VIIRS S-NPP (`type == 0`) detection on day $t$ (sparse satellite detections, not verified ignitions). Split: chronological train 2012–2020, val 2021–2022, test 2023–2025 (4,837,824 cell-days, 1,409 positives, 0.03% base rate); plus 4-region Indian leave-one-region-out (LORO). Metrics: top-5% daily capture, PR-AUC, ROC-AUC. Baselines: FWI-only (6% capture, PR-AUC 0.0005), cell fire-history-only (28%, PR-AUC 0.0015), weather+FWI (15%, PR-AUC 0.0011).
* **Spread Simulation (Stage 3):** Next-day progression simulated on a **100 m** Rothermel-style cellular automaton (`app/spread/ca.py`), evaluated via **IoU at 400 m** on 40 held-out Nilgiris events (2023–2025; fitted on 20 events from 2012–2020; LightGBM correction trained on 177 train / 4 val / 40 test events). Baselines: persistence (0.167 IoU) and 200 m buffer (0.172 IoU). CA scored 0.155 (rate hit lower bound 5 m/h); LightGBM local features scored 0.113; LightGBM + CA scored 0.106.
* **Crew Placement (Stage 4):** Stage $K=5$ crews across candidate cells using straight-line distance $\times 1.4$ (assumed 25 km/h road, 3 km/h foot, 45-minute radius) on 60 fire days (348 real fire cells, 2023–2025). Metrics: % real fires reachable within 45 min, mean and worst-10% simulated damage (weighted hectares). Baselines: no crews (0% reach, 150.5 mean damage), random (10%, 134.0–136.6), fixed hotspots (39%, 113.2–113.9), greedy on daily risk map (**47% reach, 94.0 mean damage**). Challenger: 2-stage OR-Tools CVaR MIP (60–300 scenarios, 20 s limit, solver gap unlogged) reached 34–41% and 103.9–107.2 mean damage—overfitting to in-sample scenarios.



#### 3. Supporting Result Files, Inconsistencies, and Evidence Gaps

Reported results cite `research/results/risk_nilgiris.json`, `risk_transfer.json`, `spread_nilgiris.json`, `spread_correction_nilgiris.json`, `crew_nilgiris_{60,150,300}.json`, `patch_cards.csv`, `firms_patch_counts.csv`, `weather_fire_correlation.csv`, and `dataset_summary.json`—**none of which are included in this repo/bundle**. Specific contradictions and gaps found across the docs:

* **Critical target-day weather leakage risk:** `PROBLEM_STATEMENT_CONCRETE_FINAL.md` defines Task A using only information available at the end of day $t-1$, but `LIMITATIONS.md` admits *"Day-of ERA5 used as input"* (reanalysis, not forecast, and potentially day-$t$ weather). This must be audited in `app/data/features.py` immediately.
* **Conflicting transfer tables:** `FINDINGS.md` (`risk_transfer.json`) reports LORO vs. fire-history top-5% capture as Nilgiris 36% vs. 28%, Uttarakhand 20% vs. 10%, Central 25% vs. 14%, Mizoram 20% vs. 18%. `MODEL_COMBINATION.md` reports a pooled model vs. fire history as Nilgiris 34.7% vs. 26.7%, Uttarakhand 24.2% vs. 10.4%, Central 27.3% vs. 14.6%, Mizoram 21.5% vs. 16.3%. Even the fire-history baseline differs across tables without explanation.
* **Four regions vs. six patches disconnect:** Local transfer results cover `nilgiris`, `uttarakhand`, `central`, `mizoram`, yet `DATASET_INFO.md` notes Uttarakhand, Central, and Mizoram have *no raw data on disk*. Meanwhile, the six cross-biome patches (`nilgiris`, `kumaon`, `simlipal`, `kutai`, `blue_mountains`, `wood_buffalo`) have no transfer runs yet.
* **Broken chronological split for episodic/Southern-Hemisphere patches:** Wood Buffalo has **0 detections in 2020–2021** and **1 cell-day in 2021–2022** (while 2023 holds 66% of its 14-year total); Blue Mountains has 85–86% of detections in 2013 and 2019 and peaks in **December** (a Jan 1 calendar cut splits active megafires). **Nilgiris (Dec–Apr)** also crosses Jan 1, creating seasonal leakage if split by calendar year.
* **Data-on-disk and MCD64A1 status contradictions:** `PIPELINE_DIAGRAM.md` claims FIRMS coordinates are missing and `LIMITATIONS.md` claims Nilgiris rasters/weather are missing, while `DATASET_INFO.md` and `FINDINGS.md` report them fetched. Likewise, `SOLUTION_APPROACH_CONCRETE_FINAL.md` marks the MODIS MCD64A1 cross-check "Not run," whereas `DATASET_INFO.md` reports 15.8% FIRMS-to-MCD64A1 match (vs. 0.4% shuffled null) on 4,450 Nilgiris detections (2012–2016)—a window that does not overlap the 2023–2025 test set.
* **Calibration mislabeling & minor numeric drift:** `FINDINGS.md` states the risk model was *"calibrated 2021–2022"*, contradicting `SOLUTION_APPROACH_CONCRETE_FINAL.md` (calibration is not built). `DATASET_INFO.md` contains a 10× area typo (`1,000 km2` for $100 \times 100\text{ km}$, vs. `10,000 km²` in `PIPELINE_DIAGRAM.md`), and `PIPELINE_DIAGRAM.md` models Parquet scaling at 500 m rather than 1 km. Crew baseline damage drifts slightly across files (113.2 vs. 113.9; 136.6 vs. 134.0).
* **Unconfirmed infrastructure & legal terms:** The local RTX 5060 (8 GB VRAM) / 24 GB RAM / Kaggle GPU quota must be confirmed before committing to neural training; licenses for FIRMS, Open-Meteo, GLO-30, and MCD64A1 remain `TODO: confirm`.



---

### 1. Evidence-Based Architecture Overhaul Recommendation

Keep the four stages **decoupled with explicit typed interfaces** rather than merging them into an end-to-end neural network. Decoupling prevents spread-model errors from corrupting patrol ranking, preserves auditability (TreeSHAP + explicit conformal flags), and matches your sparse-label, low-compute regime.

#### Stage 1: Daily Risk Ranking (1 km Wildland Grid)

* **Conservative Baseline (Retain & Harden):** **LightGBM + TreeSHAP**, trained as **two explicitly separated tracks**:
1. **Track A — New-Detection Risk (Strict Patrol Prioritization):** Excludes all active-fire lags ($t-1$ to $t-3$) and same-event spatial neighbors to eliminate fire-persistence shortcuts. Uses strictly $t-1$ meteorological/FWI lags (cumulative drought, VPD, soil moisture, multi-day humidity/wind summaries per Kondylatos et al., 2022), terrain, WorldCover, OSM proximity, and multi-year climatology.
2. **Track B — Continuation / Active-Monitoring Risk:** Adds 1–3 day lagged detections and neighborhood fire context.


* **Why GBDTs remain primary:** Grinsztajn et al. (2022) show tree ensembles consistently beat deep neural nets on medium-scale heterogeneous tabular data with uninformative features and irregular thresholds; your Nilgiris base rate (0.03%) and coarse 25 km weather do not support high-capacity spatial transformers.
* **Primary Challengers:**
1. **Spatially-enriched LightGBM / CatBoost** adding multi-scale neighborhood summaries ($3\times 3$, $5\times 5$ fuel/slope/VPD gradients) and **biome-invariant normalized features** (per-patch z-scored/percentile VPD, soil moisture, and FWI anomalies—critical because your own profiling showed weather signs match across biomes while magnitudes shift).


2. **Temporal-Tabular Sequence Model (1D-CNN / Temporal ConvNet or lightweight GRU/LSTM over 10–14 day weather/moisture trajectories + static features)**, motivated by Kondylatos et al. (2022) and Mesogeos Track A (Kondylatos et al., 2023), where antecedent moisture memory outperforms single-day snapshots.


* **Promote/Reject Rule:** Promote a challenger only if it beats the locked LightGBM baseline on **both** median fire-year top-5% capture ($\ge +2$ pp) and PR-AUC across $\ge 4/6$ patches under Leave-One-Biome-Out (LOBO) *without* relying on target-day or active-fire leakage, while maintaining $<2\times$ inference latency.

#### Stage 2: Uncertainty, Calibration & Trust Layer

* **Conservative Baseline:** **Post-hoc Platt / Temperature Scaling (sigmoid logit calibration)** fit on strictly held-out fire-years (never isotonic regression on rare 0.03% classes, which overfits step functions; Niculescu-Mizil & Caruana, 2005; Guo et al., 2017), paired with **prior-shift adjustment** if training negatives are subsampled (e.g., 30:1).
* **Primary Challengers (for the "Untrusted" Flag & Coverage Guarantees):**
1. **Conformal Risk Control (CRC; Angelopoulos et al., 2024)** on daily top-$k$ / risk-thresholded patrol sets to bound expected False Negative Rate (missed active fire cells) on in-distribution years, replacing standard split conformal intervals (which are vacuous for binary 0.03% labels).
2. **Weighted / Adaptive Conformal Inference (ACI; Gibbs & Candès, 2021; Barber et al., 2023; Tibshirani et al., 2019)** + **Mahalanobis / Isolation-Forest covariate-shift detector** in standardized feature space for cross-biome deployment. When a new forest patch lies outside training feature support (e.g., Wood Buffalo boreal slope/road regime or Kutai peat/year-round rain), emit an explicit `OUT_OF_SUPPORT / UNTRUSTED` flag rather than pretending split-conformal coverage holds across biomes (it does **not** without exchangeability!).


* **Promote/Reject Rule:** Retain calibration only if Expected Calibration Error (ECE in log-spaced probability bins) and Brier Skill Score (BSS) improve over raw LightGBM logits on held-out test years, and CRC/ACI empirical miscoverage stays within $\pm 3\%$ of nominal $\alpha$ on temporal holdouts while correctly flagging $>80\%$ of high-error LOBO transfers.

#### Stage 3: Next-Day Spread Scenario (Reframed Around New Growth, Not Total Mask)

* **Root cause of current failure:** Your local 100 m CA + LightGBM correction lost to a 200 m buffer (0.155 / 0.106 vs. 0.172 IoU) because (a) VIIRS daily detections are sparse overpass points, not contiguous 100 m perimeters, (b) CA spread rate hit its 5 m/h floor, and (c) evaluating total next-day mask IoU rewards persistence over actual front movement.


* **Conservative Baseline:** **Multi-ring distance + anisotropic wind/slope kernel baseline** + **Persistence / 200 m–500 m Buffer**, explicitly evaluated on **new-growth pixels only** ($Y_{t+1} \setminus Y_t$) alongside total footprint, F1/IoU at calibrated thresholds, and predicted-to-observed area ratio (per Gopakumar & Pannozzo, 2026).
* **Primary Challengers (staged):**
1. **Neighborhood LightGBM (from the external pre-migration CPU pilot) trained strictly on candidate rings ahead of the active front** (inspired by FireGraphNet's candidate-ring formulation; Kanmani et al., 2026) with explicit directional features: wind-alignment $\cos(\theta_{ij} - \theta_{\text{wind}})$, uphill elevation delta $\Delta z_{ij}$, fuel continuity, and non-burnable barriers. Runs on CPU in milliseconds.
2. **Compact 2D U-Net / Residual CNN** trained on **new-growth masked focal/Tversky loss**, pretrained **only on shared channels** of **NDWS** (Huot et al., 2022) or **WildfireSpreadTS** (Gerard et al., 2023) if GPU + download are confirmed—benchmarked head-to-head against neighborhood LightGBM on identical inputs.
3. **Differentiable Physics-Parameterized CA** (calibrating Rothermel wind/slope/fuel weights via gradient descent against Global Fire Atlas spread speeds and/or MCD64A1 daily burn-date progressions, following Zhenirovskyy et al., 2026)—strictly labeled *counterfactual scenario engine*, never an operational perimeter forecast, until it beats the anisotropic wind/distance baseline.


* **What NDWS can and cannot do:** NDWS (1 km, US-only, 18,545 $64\times 64$ tiles, **no lat/lon, date, or biome metadata**) can *only* serve as a US-domain architecture ablation bench and optional encoder pretraining on shared physical channels (DEM, wind, temp, humidity, precip, prev-fire mask). It **cannot** validate cross-biome transfer, **cannot** validate 100 m Nilgiris dynamics, and **cannot** guarantee event-disjoint splits without careful verification.
* **Promote/Reject Rule:** Reject any spread model that fails to beat both persistence/buffer **and** the anisotropic wind-distance baseline on **new-growth PR-AUC, thresholded F1/IoU, and area-ratio calibration ($0.7\text{–}1.5\times$ observed area)** across event-grouped held-out fires. Until then, keep spread strictly tagged as an unvalidated scenario.

#### Stage 4: Crew Staging / Pre-Positioning

* **Conservative Baseline (Retain & Upgrade):** **Risk-Weighted Maximal Covering Location Problem (MCLP)** solved **exactly** via OR-Tools MIP (or submodular greedy, which has a provable $1 - 1/e \approx 63.2\%$ optimality guarantee; Church & ReVelle, 1974; Nemhauser et al., 1978) over the **entire calibrated daily risk map**, replacing straight-line $\times 1.4$ travel times with shortest-path **OSM road-graph travel times + off-road slope-penalized foot egress**.
* **Why CVaR lost:** Sample-average CVaR over 60–300 discrete Monte Carlo ignitions introduces massive sampling variance on a 10,656-cell rare-event map (0.03% base rate), causing the solver to overfit to sampled draws while the full-map greedy policy integrated exact expected risk across every cell.


* **Primary Challenger:** **Exact Full-Map Weighted MCLP with Risk-Averse Power/Concave Asset Weights or Budgeted Uncertainty Set** (e.g., weighting cells by $\hat{p}_c^{\text{cal}} \cdot \text{WUI\_value}_c$ plus a conformal upper-bound bonus $u_c$ for uncertain high-value WUI cells, or exact two-stage stochastic integer programming with variance-reduced stratified scenarios and logged MIP optimality gap $<1\%$; Gallego Arrubla et al., 2014). **Do not** adopt end-to-end Decision-Focused Learning / SPO+ (Elmachtoub & Grigas, 2022; Mandi et al., 2024) yet—without real dispatch/damage ground truth, differentiating through synthetic assumed speeds optimizes your assumptions, not reality.
* **Promote/Reject Rule:** Promote an optimizer over full-map greedy only if it achieves statistically significant gains (paired bootstrap across test fire-days) on **real-fire 45-min reach** *and* out-of-sample simulated WUI damage, with solver optimality gap logged ($<1\%$) and sensitivity bands across $\pm 30\%$ travel-speed assumptions.

---

### 2. Model Candidate Comparison Matrix

| Candidate | Task | Evidence Basis | Data Requirements | Compute Cost | Strengths | Risks | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **LightGBM + TreeSHAP (2-track: No-Lag vs. With-Lag)** | Risk | Strong project baseline (46% capture; 32% no-lag); peer-reviewed tabular SOTA (Grinsztajn et al., 2022)

 | 1 km tabular features + FIRMS labels (available for Nilgiris; needed for 6 patches) | Very low (CPU, seconds–minutes) | Best rare-event tabular accuracy, native missingness handling, exact TreeSHAP explanations | Relies on fire-history/recent lags if not split; poor raw-spatial extrapolation without normalized anomalies | **Now (Baseline)** |
| **Spatially-Enriched & Anomaly-Normalized GBDT (LightGBM / CatBoost)** | Risk / LOBO | Directly addresses project's observed cross-biome weather magnitude shift

 | Same 1 km grid + $3\times 3$/$5\times 5$ spatial aggregations + per-patch weather percentiles | Low (CPU) | Removes biome scale shift; captures local slope/fuel neighborhoods without neural overfitting | Still tabular; cannot learn complex multi-week spatiotemporal wave patterns | **Now (Challenger 1)** |
| **1D-CNN / GRU Temporal-Tabular Model** | Risk | Peer-reviewed gains from antecedent moisture memory (Kondylatos et al., 2022; Mesogeos 2023) | Continuous daily weather sequences (14–30 day lookback); **blocked in Kutai** until full-year weather is fetched | Low–Moderate (fits easily on 8 GB GPU or CPU) | Learns nonlinear cumulative drought/humidity lag dynamics directly from sequences | Needs gap-free temporal sequences; higher tuning burden; less transparent than TreeSHAP | **Later (Challenger 2, after weather gaps fixed)** |
| **Platt / Temp Scaling + CRC / ACI + OOD Flag** | Uncertainty | Peer-reviewed (Niculescu-Mizil & Caruana, 2005; Gibbs & Candès, 2021; Angelopoulos et al., 2024) | Held-out calibration fire-years; unlabeled target-patch covariates for OOD | Negligible (CPU) | Directly solves RQ5; gives honest calibrated rates and explicit cross-biome untrusted flags | Split conformal fails under spatial shift unless paired with OOD/weighted/adaptive methods | **Now (Mandatory Stage 2)** |
| **Anisotropic Wind-Slope Distance Kernel** | Spread | FireGraphNet ring-distance baseline insight (Kanmani et al., 2026) | Active fire mask + wind vector + DEM slope | Negligible (CPU) | Strong, fast, honest physical baseline; far stronger bar than isotropic 200 m buffer | Pure heuristic; ignores fuel discontinuities and firebreaks | **Now (Baseline)** |
| **Candidate-Ring Neighborhood LightGBM** | Spread | External pre-migration CPU pilot (val AP 0.159 > 0.143 distance > 0.121 U-Net); FireGraphNet new-growth framing

 | Aligned fire masks + directional wind/slope/fuel features on candidate rings | Low (CPU, fast) | Fast, explainable, handles sparse labels, avoids full-raster class imbalance | Limited receptive field (local rings only); misses long-range spotting | **Now (Challenger 1)** |
| **Compact 2D U-Net (New-Growth Masked Loss)** | Spread | Peer-reviewed NDWS / WildfireSpreadTS baselines (Huot et al., 2022; Gerard et al., 2023) | Dense $64\times 64$ rasters (NDWS or WSTS for pretraining + MCD64A1/VIIRS locally) | Moderate (8 GB GPU / Kaggle GPU; confirm hardware) | Captures 2D spatial shape, barriers, and multi-cell wind corridors | Prone to severe over-prediction on AP (Gopakumar & Pannozzo, 2026); US-to-India channel/domain mismatch | **Later (Challenger 2, after NDWS/MCD64A1 ready)** |
| **Differentiable Physics-Parameterized CA** | Spread | Peer-reviewed (Zhenirovskyy et al., 2026, *Ecological Informatics*) | Contiguous multi-day perimeters / Global Fire Atlas speeds + DEM/wind/fuel | Moderate (GPU/JAX or PyTorch) | Preserves physical interpretability and counterfactual firebreak interventions | Requires dense multi-day perimeter data assimilation; overkill for sparse VIIRS points | **Later (Research track if perimeter data acquired)** |
| **Directed GNN (FireGraphNet-style)** | Spread | Recent preprint (Kanmani et al., 2026): 1.6–1.9× AP over distance baseline on 12 h perimeters | High-res sub-daily perimeters + rich landscape embeddings + edge barriers | Moderate–High (GPU) | Explicitly encodes directional wind/slope/barrier edges; supports firebreak edits | Depends on 12 h contiguous perimeters absent in your current VIIRS dataset | **Later (Only with sub-daily perimeter data)** |
| **Full-Map Exact MCLP (OR-Tools) + OSM Routing** | Crew | Classic OR foundation (Church & ReVelle, 1974); beats CVaR in project tests via greedy proxy

 | Calibrated daily risk map + OSM road graph | Very low (CPU, <2 s) | Eliminates Monte Carlo scenario overfitting; provably optimal on exact expected coverage | Ignores multi-fire congestion/simultaneous ignitions unless capacitated | **Now (Baseline)** |
| **Stratified 2-Stage Stochastic / Conformal-Weighted MIP** | Crew | Peer-reviewed initial-attack SIP (Gallego Arrubla et al., 2014) | Calibrated risk + uncertainty bounds + WUI asset layer + OSM graph | Low–Moderate (CPU, OR-Tools) | Handles worst-case WUI risk without small-sample CVaR variance | Requires logged optimality gap and validated damage/asset weights | **Later (Challenger 1)** |
| **TerraMind / Prithvi-EO / Perceiver IO** | Risk / Spread | General EO / multimodal transformers (unbenchmarked on this task) | Multi-band Sentinel-1/2 / HLS imagery cubes (not in repo) | High (exceeds 8 GB VRAM for full fine-tuning) | Strong representations *when* raw optical/SAR imagery is the primary input | Mismatched to 1 km tabular inputs; severe overfitting risk on 0.03% sparse labels; high engineering drag | **Not Recommended** |
| **MARL (SimFire + PPO) / End-to-End DFL (SPO+)** | Crew / Control | SimFire (Tapley et al., 2023); DFL (Elmachtoub & Grigas, 2022; Mandi et al., 2024) | Verified simulator + real dispatch/suppression ground truth (missing) | High (GPU hours + unstable tuning) | Conceptually appealing for dynamic containment | Massive sim-to-real gap; optimizes assumed travel speeds & broken spread sim; fails scientific scrutiny | **Not Recommended** |

---

### 3. Annotated Bibliography (Verified Primary Sources)

*Note on comparability across papers:* Metrics across wildfire papers are **not directly comparable** to Fireline because studies differ in (i) label source (agency-verified ignition polygons like EFFIS vs. VIIRS 375 m active-fire hotspots vs. MODIS 500 m burned area), (ii) spatial/temporal resolution (12 h H3 cells vs. 24 h 1 km tiles vs. 8-day $0.25^\circ$ cubes), (iii) negative sampling ratios (which directly shift PR-AUC base rates), and (iv) whether active-fire persistence is included in the target.

#### A. Rare-Event Spatiotemporal Risk, Spatial CV & Tabular vs. Neural Models

1. **Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022).** *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS 2022 Datasets & Benchmarks (**Peer-reviewed**). URL: [https://arxiv.org/abs/2207.08815](https://arxiv.org/abs/2207.08815) | DOI: `10.48550/arXiv.2207.08815`.
* *Relevance:* Demonstrates across 45 benchmarks that GBDTs outperform neural networks on irregular, noisy tabular features—justifying LightGBM as Fireline's conservative risk backbone.


2. **Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017).** *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.* *Ecography*, 40(8), 913–929 (**Peer-reviewed**). DOI: `10.1111/ecog.02881` | URL: [https://doi.org/10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).
* *Relevance:* Establishes that random CV drastically underestimates extrapolation error under spatiotemporal autocorrelation; mandates temporal and spatial/biome block CV.


3. **Ploton, P., Mortier, F., Réjou-Méchain, M., et al. (2020).** *Spatial validation reveals poor predictive performance of large-scale ecological mapping models.* *Nature Communications*, 11, 4540 (**Peer-reviewed**). DOI: `10.1038/s41467-020-18321-y` | URL: [https://pubmed.ncbi.nlm.nih.gov/32917875/](https://pubmed.ncbi.nlm.nih.gov/32917875/).
* *Relevance:* Proves random splits allow tree models to memorize spatial coordinates/autocorrelated proxies, collapsing under spatial holdouts—directly motivating Fireline's LOBO and no-history transfer tests.


4. **Kondylatos, S., Prapas, I., Ronco, M., Papoutsis, I., Camps-Valls, G., Piles, M., Fernández-Torres, M.-Á., & Carvalhais, N. (2022).** *Wildfire Danger Prediction and Understanding With Deep Learning.* *Geophysical Research Letters*, 49 (**Peer-reviewed**). DOI: `10.1029/2022GL099368`.
* *Relevance:* Compares RF, XGBoost, LSTM, and ConvLSTM against FWI in Greece; shows soil moisture, relative humidity (2 days prior), cumulative temperature/precip, and last-day wind drive skill. *Incomparability:* Uses Mediterranean burned-area/ignition datacube and balanced/subsampled evaluation, not 0.03% base-rate VIIRS detections.


5. **Kondylatos, S., Prapas, I., Camps-Valls, G., & Papoutsis, I. (2023).** *Mesogeos: A multi-purpose dataset for data-driven wildfire modeling in the Mediterranean.* NeurIPS 2023 Datasets & Benchmarks, Oral (**Peer-reviewed**). URL: [https://arxiv.org/abs/2306.05144](https://arxiv.org/abs/2306.05144) | Dataset DOI: `10.5281/zenodo.7473331` (CC BY 4.0).
* *Relevance:* Canonical 1 km daily xarray datacube design separating danger forecasting (Track A) from burned-area size (Track B); strong engineering template for `app/data/dataset.py`.


6. **Karasante, I., Alonso, L., Prapas, I., et al. (2025).** *SeasFire cube – a multivariate dataset for global wildfire modeling.* *Scientific Data*, 12, 368 (**Peer-reviewed**). DOI: `10.1038/s41597-025-04546-3` | Preprint: [https://arxiv.org/abs/2312.07199](https://arxiv.org/abs/2312.07199) (CC BY 4.0).
* *Relevance:* Global Zarr earth-system cube demonstrating seasonal/teleconnection wildfire predictors. *Incomparability:* Coarse $0.25^\circ$, 8-day resolution targets seasonal forecasting rather than 1 km daily patrol ranking.


7. **Saito, T., & Rehmsmeier, M. (2015).** *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* *PLOS ONE*, 10(3), e0118432 (**Peer-reviewed**). DOI: `10.1371/journal.pone.0118432` | URL: [https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432).
* *Relevance:* Shows ROC-AUC hides early-retrieval failure under extreme imbalance (like Fireline's 0.03% base rate), justifying PR-AUC + top-$k$ capture as primary risk metrics.



#### B. Next-Day Wildfire Spread, Persistence Shortcuts & Physics Hybrids

8. **Huot, F., Hu, R. L., Goyal, N., Sankar, T., Ihme, M., & Chen, Y.-F. (2022).** *Next Day Wildfire Spread: A Machine Learning Dataset to Predict Wildfire Spreading From Remote-Sensing Data.* *IEEE Transactions on Geoscience and Remote Sensing*, 60, 1–13 (**Peer-reviewed**). DOI: `10.1109/TGRS.2022.3192974` | URL: [https://arxiv.org/abs/2112.02447](https://arxiv.org/abs/2112.02447) | HF Zarr mirror: [https://huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread](https://huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread) (CC BY 4.0).
* *Relevance:* Defines the 1 km $64\times 64$ US spread benchmark (11 channels + previous MODIS mask). Confirmed via HF card to lack spatiotemporal coordinates/biome metadata, limiting it to US benchmarking and shared-channel pretraining.


9. **Gerard, S., Zhao, Y., & Sullivan, J. (2023).** *WildfireSpreadTS: A dataset of multi-modal time series for wildfire spread prediction.* NeurIPS 2023 Datasets & Benchmarks (**Peer-reviewed**). DOI: `10.52202/075280-3258` | URL: [https://proceedings.neurips.cc/paper_files/paper/2023/hash/ebd545176bdaa9cd5d45954947bd74b7-Abstract-Datasets_and_Benchmarks.html](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ebd545176bdaa9cd5d45954947bd74b7-Abstract-Datasets_and_Benchmarks.html).
* *Relevance:* 607 US fire events (2018–2021) at 375 m VIIRS resolution with multi-day windows (23 channels); proves multi-day time-series inputs beat single-day snapshots, though 48.4 GB size and US-only scope constrain immediate venue/local use.


10. **Gopakumar, A., & Pannozzo, M. (2026).** *WildfireSpreadBench: The Metric Decides the Model in Wildfire Spread Prediction.* NeurIPS 2026 Tackling Climate Change with ML Workshop (**Workshop paper / Preprint**). URL: [https://arxiv.org/abs/2609.22191](https://arxiv.org/abs/2609.22191) | DOI: `10.48550/arXiv.2609.22191`.
* *Relevance:* **Crucial methodological warning:** On WildfireSpreadTS, the highest-AP model (BCE U-Net) flagged 4–5× the actual burned area and ranked 5th/6th on F1/IoU (UTAE flagged 16–23×). Mandates pairing AP with thresholded F1/IoU and **predicted-to-observed area ratio ($R/P$)**.


11. **Kanmani, A. P., Esparza, M., & Mostafavi, A. (2026).** *FireGraphNet: Sub-daily wildfire spread prediction with directed graph neural networks.* (**Preprint**). URL: [https://arxiv.org/abs/2610.19191](https://arxiv.org/abs/2610.19191).
* *Relevance:* Masks already-burned cells ($y=-1$) and predicts **newly burned** candidate rings ahead of the front using directional edge features (wind alignment, elevation delta, fuel continuity, barriers); achieves 1.62–1.9× AP over distance baselines and shows even a CNN matches ranking once trained strictly on *new growth*. Directly motivates Fireline's new-growth reframing.


12. **Zhenirovskyy, M., Matei, I., Vuppala, R., Kurihana, T., & Wonga, H. Y. (2026).** *Neural-Parameterized Cellular Automata for Wildfire Spread.* *Ecological Informatics*, 97, 103928 (**Peer-reviewed**). DOI: `10.1016/j.ecoinf.2026.103928` | URL: [https://arxiv.org/abs/2606.11676](https://arxiv.org/abs/2606.11676).
* *Relevance:* Multi-scale CNN predicts spatially varying CA spread, wind, and slope parameters in JAX, retaining IoU $>0.6$ over 72 h *after a 10-day perimeter assimilation window*. *Incomparability:* Requires dense multi-day observed perimeters on large US fires, explaining why Fireline's 1-day sparse VIIRS CA cannot yet match such figures.


13. **Giglio, L., Boschetti, L., Roy, D. P., Humber, M. L., & Justice, C. O. (2018).** *The Collection 6 MODIS burned area mapping algorithm and product.* *Remote Sensing of Environment*, 217, 72–85 (**Peer-reviewed**). DOI: `10.1016/j.rse.2018.08.005` | URL: [https://pubmed.ncbi.nlm.nih.gov/30220740/](https://pubmed.ncbi.nlm.nih.gov/30220740/).
* *Relevance:* Documents MCD64A1 (500 m / 463 m hybrid reflectance + active-fire product), confirming why it misses small Nilgiris burns (explaining your 15.8% match rate) and carries date uncertainty.


14. **Andela, N., Morton, D. C., Giglio, L., et al. (2019).** *The Global Fire Atlas of individual fire size, duration, speed and direction.* *Earth System Science Data*, 11, 529–552 (**Peer-reviewed**). DOI: `10.5194/essd-11-529-2019` | URL: [https://essd.copernicus.org/articles/11/529/2019/](https://essd.copernicus.org/articles/11/529/2019/).
* *Relevance:* Confirms Global Fire Atlas is derived directly from MCD64A1 (so it is **not** independent of MCD64A1) and assumes 463 m/day for single-day fires—critical context when calibrating CA spread speeds against Atlas rasters.



#### C. Calibration, Uncertainty & Conformal Prediction Under Distribution Shift

15. **Niculescu-Mizil, A., & Caruana, R. (2005).** *Predicting Good Probabilities with Supervised Learning.* ICML 2005, pp. 625–632 (**Peer-reviewed**). DOI: `10.1145/1102351.1102430`.
* *Relevance:* Establishes that boosted trees distort probabilities into sigmoid shapes and that Platt scaling reliably calibrates boosted trees while isotonic regression overfits when positive counts are limited.


16. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017 (**Peer-reviewed**). URL: [https://arxiv.org/abs/1706.04599](https://arxiv.org/abs/1706.04599) | DOI: `10.48550/arXiv.1706.04599`.
* *Relevance:* Defines temperature scaling, reliability diagrams, and ECE; essential if any neural challenger (1D-CNN or U-Net) is introduced.


17. **Tibshirani, R. J., Barber, R. F., Candès, E. J., & Ramdas, A. (2019).** *Conformal Prediction Under Covariate Shift.* NeurIPS 2019 (**Peer-reviewed**). URL: [https://arxiv.org/abs/1904.06019](https://arxiv.org/abs/1904.06019) | DOI: `10.48550/arXiv.1904.06019`.
* *Relevance:* Introduces likelihood-ratio weighted conformal prediction for covariate shift ($P_X$ changes while $P_{Y|X}$ holds)—directly relevant to cross-region transfer, while highlighting that biome shift also shifts $P_{Y|X}$ (requiring OOD abstention).


18. **Gibbs, I., & Candès, E. J. (2021).** *Adaptive Conformal Inference Under Distribution Shift.* NeurIPS 2021, Oral (**Peer-reviewed**). URL: [https://arxiv.org/abs/2106.00170](https://arxiv.org/abs/2106.00170) | DOI: `10.48550/arXiv.2106.00170`.
* *Relevance:* Online threshold update $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$ maintains long-run empirical coverage across non-stationary fire seasons without requiring exchangeability.


19. **Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023).** *Conformal prediction beyond exchangeability.* *The Annals of Statistics*, 51(2), 816–845 (**Peer-reviewed**). DOI: `10.1214/23-AOS2276` | URL: [https://arxiv.org/abs/2202.13415](https://arxiv.org/abs/2202.13415).
* *Relevance:* Provides finite-sample coverage-gap bounds under distribution drift via weighted quantiles—supports decaying weights across older fire years.


20. **Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024).** *Conformal Risk Control.* ICLR 2024 (**Peer-reviewed**). URL: [https://arxiv.org/abs/2208.02814](https://arxiv.org/abs/2208.02814) | DOI: `10.48550/arXiv.2208.02814`.
* *Relevance:* Generalizes split conformal prediction to control expected monotone losses such as **False Negative Rate (missed fire cells)** in segmentation and patrol-zone thresholding.


21. **Mao, H., Martin, R., & Reich, B. J. (2024).** *Valid Model-Free Spatial Prediction.* *Journal of the American Statistical Association*, 119, 904–914 (**Peer-reviewed**). DOI: `10.1080/01621459.2022.2147531` | URL: [https://arxiv.org/abs/2006.15640](https://arxiv.org/abs/2006.15640).
* *Relevance:* Shows how spatially weighted conformal prediction restores local validity on non-stationary spatial fields—explaining why global split conformal thresholds misbehave across heterogeneous terrain.



#### D. Crew Staging, Stochastic Optimization & Predict-Then-Optimize

22. **Church, R., & ReVelle, C. (1974).** *The Maximal Covering Location Problem.* *Papers in Regional Science*, 32(1), 101–118 (**Peer-reviewed**). DOI: `10.1111/j.1435-5597.1974.tb00902.x`.
* *Relevance:* Exact integer-programming formulation for positioning $K$ crews to maximize covered expected risk within a 45-minute travel threshold—faster and variance-free compared to Monte Carlo CVaR.


23. **Nemhauser, G. L., Wolsey, L. A., & Fisher, M. L. (1978).** *An analysis of approximations for maximizing submodular set functions—I.* *Mathematical Programming*, 14(1), 265–294 (**Peer-reviewed**). DOI: `10.1007/BF01588971`.
* *Relevance:* Explains mathematically *why* Fireline's greedy crew planner performed so strongly: coverage is monotone submodular, so greedy guarantees $\ge 63.2\%$ of exact optimum (and typically $>95\%$ in practice) with zero scenario-sampling noise.


24. **Gallego Arrubla, J. A., Ntaimo, L., & Stripling, C. (2014).** *Wildfire initial response planning using probabilistically constrained stochastic integer programming.* *International Journal of Wildland Fire*, 23(6), 825–838 (**Peer-reviewed**). DOI: `10.1071/WF13204` | URL: [https://connectsci.au/wf/article/23/6/825/23548/Wildfire-initial-response-planning-using](https://connectsci.au/wf/article/23/6/825/23548/Wildfire-initial-response-planning-using).
* *Relevance:* Canonical two-stage stochastic integer programming framework integrating fire behavior, risk, and initial-attack containment budgets—shows the scenario richness and containment-capacity modeling needed before stochastic optimization beats deterministic coverage.


25. **Elmachtoub, A. N., & Grigas, P. (2022).** *Smart "Predict, then Optimize".* *Management Science*, 68(1), 9–26 (**Peer-reviewed**). DOI: `10.1287/mnsc.2020.3922` | URL: [https://arxiv.org/abs/1710.08005](https://arxiv.org/abs/1710.08005).
* *Relevance:* Defines SPO+ loss for training predictors directly for linear-optimization regret. Useful as a future reference *only* once real operational dispatch/loss labels exist.


26. **Mandi, J., Kotary, J., Berden, S., Mulamba, M., Bucarey, V., Guns, T., & Fioretto, F. (2024).** *Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities.* *Journal of Artificial Intelligence Research (JAIR)* (**Peer-reviewed**). URL: [https://arxiv.org/abs/2307.13565](https://arxiv.org/abs/2307.13565).
* *Relevance:* Comprehensive DFL benchmark showing DFL only pays off when downstream objective parameters have reliable ground truth—explaining why Fireline should keep risk prediction and crew optimization decoupled today.


27. **Tapley, A., Dotter, M., Doyle, M., et al. (2023).** *Reinforcement Learning for Wildfire Mitigation in Simulated Disaster Environments.* NeurIPS 2023 Climate Change AI Workshop, Proposals (**Workshop paper / Open-source repo**). URL: [https://arxiv.org/abs/2311.15925](https://arxiv.org/abs/2311.15925) | Repo: [https://github.com/mitrefireline/simfire](https://github.com/mitrefireline/simfire) (Apache-2.0).
* *Relevance:* Documents SimFire's Rothermel/LANDFIRE RL setup and confirms why MARL is unsuitable for Fireline's current constraints (US LANDFIRE dependency, sim-to-real gap, high training instability).



---

### 4. Reproducible Experiment Matrix

#### Split Design Redesign (Fixing Episodic & Cross-Year Flaws)

Do **not** use a uniform Jan–Dec `2012–2020 / 2021–2022 / 2023–2025` split across all six patches:

1. **Fire-Year Alignment:** Define region-specific fire years so no fire season is cut in half:
* *Nilgiris:* Oct 1–Sep 30 (contains Dec–Apr peak).
* *Blue Mountains:* Jul 1–Jun 30 (contains Oct–Jan peak).
* *Kumaon, Simlipal, Wood Buffalo:* Jan 1–Dec 31.
* *Kutai:* Full 12-month calendar year (only after fetching missing Dec–May weather).


2. **Temporal Holdout + Rolling Origin (Within-Patch):** Lock **Fire-Years 2023–2025** as an untouched final test set. Replace the fixed 2021–2022 validation window (which has 1 positive cell-day in Wood Buffalo!) with **rolling fire-year cross-validation** across 2012–2022 (e.g., 3 expanding folds: val `{2017–18}`, `{2019–20}`, `{2021–22}`) for hyperparameter tuning and calibration pooling. Report **per-fire-year metrics** and **event-cluster bootstrap 95% CIs** (block-bootstrapped by fire-week/event, never i.i.d. cell-days!).
3. **Six-Patch Leave-One-Biome-Out (LOBO):** Train on 5 patches (2012–2022), evaluate zero-shot on held-out patch (2023–2025), AND run **few-shot local adaptation curves** (0%, 10%, 25%, 100% of held-out patch's 2012–2022 history). Always report **per-patch scores** alongside median across patches—never a single pooled number dominated by Kumaon (39,535 cell-days) or Wood Buffalo 2023.

#### Experiment Table

| ID | Stage | Models Compared | Locked Baselines | Splits | Primary Metrics (+ 95% Event-Bootstrap CI) | Required Ablations | Promotion Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **E1** | Historical external-pilot reproduction / leakage audit | Local LightGBM vs. external `compare.py` (LightGBM, XGBoost, 50:50 blend; not in this checkout) | FWI-only; Cell fire-history; Weather+FWI | Nilgiris fire-years: Train 2012–20, Val 2021–22 (rolling), Test 2023–25 (locked) | Top-5% daily capture; PR-AUC (with base rate printed); ROC-AUC; p95 latency | (a) Day $t$ vs. strict $t-1$ weather; (b) **Track A (no 1–3d fire lags)** vs. **Track B (with lags)**; (c) TreeSHAP stability | Historical proposal only; current issue work is listed in root `ISSUE_WORKFLOW.md` |
| **E2** | Risk — Cross-Biome LOBO | LightGBM baseline vs. Anomaly-Normalized + Spatial-Neighborhood LightGBM/CatBoost vs. 1D-CNN/GRU (once sequences complete) | Target-patch fire-history only; Target-patch FWI; Local-only upper bound | 6-patch LOBO (train 5 patches 2012–22, test held-out 2023–25); + 0/10/25/100% local recovery | Per-patch Top-5% capture & PR-AUC; median across 6 patches; zero-shot vs. local gap | (a) Raw vs. per-patch percentile/z-score weather; (b) With vs. without target fire-history input (**true zero-history transfer**); (c) Forest-only mask vs. all wildland (crop-burn check) | Beat target fire-history on $\ge 4/6$ patches under Track A & beat vanilla LightGBM by $\ge +2$ pp median capture |
| **E3** | Uncertainty & Trust | Raw LightGBM vs. Platt scaling (prior-corrected) vs. CRC (FNR control) vs. ACI (online) + Mahalanobis OOD flag | Uncalibrated LightGBM logits; Fixed split-conformal threshold | Rolling temporal folds (within-patch) + LOBO (out-of-biome shift) | Log-binned ECE; Brier Skill Score; Realized FNR / coverage vs. target $1-\alpha$; Flagged-area fraction; AUROC of OOD flag on high-error transfers | (a) Effect of 30:1 negative subsampling prior correction; (b) Global vs. per-patch calibration; (c) In-biome vs. LOBO coverage collapse | Improve BSS & log-ECE on test years; empirical FNR within $\pm 3\%$ of $\alpha$ on temporal test; OOD flag triggers on shifted biomes |
| **E4** | Spread — Local Nilgiris & MCD64A1 | Candidate-Ring Neighborhood LightGBM vs. Differentiable/Calibrated CA vs. Compact U-Net (if NDWS/GPU ready) | Persistence; 200 m & 500 m buffer; **Anisotropic wind-slope distance kernel** | Event-grouped chronological split (disjoint multi-day fire episodes; 2023–2025 locked test; zero same-event overlap) | **New-growth ($Y_{t+1}\setminus Y_t$)** PR-AUC, F1, IoU at val-tuned threshold; Total-mask IoU; **Predicted/Observed Area Ratio ($R/P$)** | (a) Total mask vs. new-growth only; (b) Ring depth (1 vs. 2–5 rings ahead); (c) VIIRS vs. MCD64A1/Atlas cross-check on overlapping years | Beat **both** 200 m buffer and anisotropic wind-slope kernel on new-growth PR-AUC & F1 with $R/P \in [0.7, 1.5]$ |
| **E5** | Spread — NDWS Benchmark (Isolated) | Neighborhood LightGBM vs. Compact U-Net (BCE vs. Focal/Tversky) vs. Physics-residual U-Net (if CA aligned) | Persistence; Buffer; Anisotropic wind-slope kernel | NDWS train/val/test (document duplicate/event-overlap audit) | Same as E4 (New-growth AP, F1, IoU, $R/P$) | (a) All 11 NDWS channels vs. **shared-only channels** matching local India data; (b) Zero-shot transfer to Nilgiris 1 km masks | Only promote U-Net pretraining if shared-channel U-Net beats neighborhood LightGBM on NDWS *and* improves E4 |
| **E6** | Crew Staging | Exact Full-Map MCLP (OR-Tools) vs. Conformal-Weighted MCLP vs. Stratified 2-Stage SIP (logged gap $<1\%$) | No crews; Random; Fixed historical hotspots; Full-map greedy | Locked 2023–2025 fire days (strictly out-of-sample risk inputs; fresh simulation test draws) | % real fires reached ($\le 45$ min); Mean & worst-10% out-of-sample damage; Solver optimality gap & runtime | (a) Straight-line $\times 1.4$ vs. **OSM road-network routing**; (b) Sensitivity sweep: $\pm 30\%$ road/foot speeds & $K \in \{3, 5, 8\}$ crews; (c) Track A vs. Track B risk inputs | Statistically significant gain (paired day-level bootstrap) over greedy on **both** real-fire reach and out-of-sample damage, gap $<1\%$ |

---

### 5. Prioritized Data-Gap List (Blocking Dependencies)

Before launching model overhauls, confirm **hardware** (verify actual GPU model/VRAM and RAM on the execution machine vs. Kaggle quota) and close these data gaps in strict priority order:

| Priority | Missing / Unverified Artifact | Blocks Experiment(s) | Exact Action Needed | Can Run Locally Now? |
| --- | --- | --- | --- | --- |
| **P0 (Historical proposal)** | **External `fireline-ml-handoff` checkout and pilot artifacts (not in this repo)** | Historical E1 reproduction | Reconcile the external commit only if the team later chooses to pursue this separate research direction | Not part of current issue plan |
| **P1 (Critical)** | **Coordinate-level FIRMS VIIRS S-NPP (2012–2025) for all 6 patches** | E2, E3, E4 | Verify full 2012–2025 CSVs (currently docs show 2012–2016 India CSVs on disk, missing 2017–2025 & non-India patches); store under `FIRELINE_DATA` outside Git | Needs `FIRMS_MAP_KEY` / country archive download |
| **P2 (Critical)** | **Full-year Open-Meteo weather for Kutai (Dec–May) + Nilgiris off-season + unified 14-day lag tables** | E2 (LOBO & 1D-CNN/GRU), E3 | Refetch Kutai for all 12 months (currently 68.3% fire coverage) and verify zero missing dates across fire-year boundaries | Yes (free Open-Meteo API, non-commercial terms to confirm) |
| **P3 (High)** | **Unified 6-patch grid (`app/data/dataset.py`) + Parquet cell-day tables + OSM road graphs** | E2, E3, E6 | Build patch-partitioned Parquet (`patch=<p>/fire_year=<y>`) at 1 km; extract routable OSM road graphs (noting Wood Buffalo has only 44 ways—must flag road-feature absence) | Yes, once P1–P2 complete |
| **P4 (High)** | **MODIS MCD64A1 v061 & Global Fire Atlas for 2017–2025 (beyond 2012–2016) + Atlas `ignitions.csv`** | E4 (spread validation & label audit) | Extend Nilgiris Planetary Computer MCD64A1 + Zenodo Atlas fetch to cover the 2023–2025 test years; sweep spatial/date match tolerances | Yes (anonymous Planetary Computer + Zenodo) |
| **P5 (Medium)** | **NDWS Zarr (`TheRootOf3/next-day-wildfire-spread`, 1.58 GB)** — optional **WildfireSpreadTS** only on cloud/Kaggle (48.4 GB) | E5 (shared-channel U-Net pretraining) | Download NDWS to `FIRELINE_DATA` (not Git); map exact overlapping physical channels with local 1 km grid | Needs download + confirmed GPU |
| **P6 (Medium)** | **WUI / Settlement Exposure Weights & License Verification** | E6 (WUI-weighted MCLP) & Submission compliance | Document asset weights (e.g., OSM buildings/population/WorldCover built-up); confirm exact redistribution terms for FIRMS, Open-Meteo, GLO-30, MCD64A1 | Partially local; licenses require primary check |

---

### 6. What Not to Do

1. **Do not report Track B (with 1–3 day fire lags) as "ignition prediction."** On Nilgiris, removing 3-day fire lags drops top-5% capture from 46% to 32%. Mixing active-fire persistence into a risk score measures *where fire is already burning*, not where a new fire will start. Always report Track A (no active-fire lags) and Track B separately.


2. **Do not use day-$t$ reanalysis weather as a feature without flagging it as an upper-bound oracle.** If `app/data/features.py` feeds day-$t$ Open-Meteo reanalysis into predicting day-$t$ FIRMS detections, that is target-day leakage relative to an operational morning patrol briefing.
3. **Do not split Nilgiris (Dec–Apr) or Blue Mountains (Oct–Jan) on January 1, or validate Wood Buffalo on 2021–2022.** Calendar cuts leak active multi-week fire episodes across splits, and a 1-positive validation set in Wood Buffalo destroys tuning and calibration validity.
4. **Do not claim "cross-biome generalization" from 4 Indian regions—or from LOBO models that still ingest the target region's own fire-history column.** Passing a target district's historical fire count into a transferred model tests *model-weight transfer with local history*, not cold-start transfer to unmapped districts. Report both with and without target fire-history features.
5. **Do not claim standard split-conformal coverage guarantees across unseen biomes.** Split conformal prediction guarantees $1-\alpha$ coverage *only* under exchangeability. Across biomes ($P_{X,Y}$ shift), coverage will collapse; you must measure realized LOBO coverage empirically and pair it with an explicit OOD untrusted flag.
6. **Do not evaluate spread models on Average Precision alone or on total next-day masks.** As Gopakumar & Pannozzo (2026) and Kanmani et al. (2026) show, total-mask evaluation rewards persistence, and high-AP neural models routinely over-predict burned area by 4–23×. Always report **new-growth ($Y_{t+1} \setminus Y_t$) metrics + predicted-to-observed area ratio**.
7. **Do not treat Global Fire Atlas as independent validation of MODIS MCD64A1.** The Global Fire Atlas is algorithmically derived from MCD64A1 (Andela et al., 2019); agreement between them is circular.
8. **Do not ship TerraMind, Perceiver IO, MARL, or an ensemble blend without winning a matched benchmark.** None of those fix your actual bottlenecks (sparse overpass labels, day-$t$ reanalysis gap, missing Kutai weather, unrouted straight-line crew speeds, and unbuilt calibration). Fix data alignment, leakage, and honest baselines first.
