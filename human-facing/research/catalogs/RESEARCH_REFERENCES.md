# Research reference catalog

Canonical inventory of papers, models, repositories and benchmarks referenced in this project. Each entry records the claim, source, verification status and how (or whether) it is adapted. Items marked `TODO: confirm` have not been verified against the primary source; do not cite them as established fact.

## A. Fire risk, transfer and calibration

| ID | Source | Claim / finding | How we adapt / reference | Verification |
|---|---|---|---|---|
| RR-01 | Stark et al., arXiv:2609.34602 | Cross-region AUC drop 0.15-0.18; 8 local blocks beat 59k pixels from elsewhere | Motivates transfer gap measurement and 10/25/100% few-label curves | Abstract + sections 3.1, 4.1-4.5, 6 reviewed; full paper not read |
| RR-02 | arXiv:2511.11680 (RF+SHAP, California) | Random CV 0.997 vs spatial CV 0.6155 | Justifies leave-one-biome-out; never report random CV alone | Abstract only; `TODO: confirm` |
| RR-03 | Mesogeos, orion-ai-lab/mesogeos, arXiv:2306.05144, Zenodo 7473331 | Mediterranean 1 km daily datacube; Track A: LSTM F1 0.793, Transformer AUPRC 0.870 | Template for patch datacube; possible extra transfer region | Code cloned; paper abstract read |
| RR-04 | PMID 39885073 (Similipal, XGB/AdaBag/RF/GBM) | Susceptibility map for Similipal patch | Feature list and local baseline | Abstract only |
| RR-05 | PMID 38503392 (Odisha) | MODIS-based susceptibility 2001-2022 | Local context for Simlipal | Abstract only |
| RR-06 | PMID 40064085 (Goa, Western Ghats) | AHP + ML susceptibility | Western Ghats context for Nilgiris | Abstract only |
| RR-07 | PMID 39891812 (India-wide) | ML spatial prediction | Cited as gap: no transfer test | Abstract only |
| RR-08 | PMID 32302833 | Burn indices and productivity, 2016 Uttarakhand fires | Kumaon patch context | Abstract only |
| RR-09 | arXiv:2603.22331 (Conformal risk control for wildfire) | FNR ≤ 0.05 guarantee; standard thresholds capture 7-72% of true spread; SAFE/MONITOR/EVACUATE zones; code released | Replaces/extends split conformal in trust layer (Stage 2) | Abstract + method summary read; code not inspected |
| RR-10 | arXiv:2207.13250 (Xu et al.) | Time-series conformal sets for fire magnitude, California | Citation for temporally dependent conformal | Abstract only |
| RR-11 | arXiv:2605.03148 (WildfireUQ-FCER), jonasvilhofunk/WildfireUQ-FCER | Calibration measured near fire boundaries | Evaluate calibration only around fire front | Repo found; not run |
| RR-12 | arXiv:2603.26975 (Conditional flow matching) | Ensembles of fire arrival times | Idea for generating CVaR scenarios | Abstract only |
| RR-13 | arXiv:2511.11680 | Random vs spatial CV gap for susceptibility mapping | Reinforces leave-one-biome-out design | Same as RR-02 |

## B. Spread modelling and benchmarks

| ID | Source | Claim / finding | How we adapt / reference | Verification |
|---|---|---|---|---|
| RR-14 | NDWS, arXiv:2112.02447, google-research/simulation_research/next_day_wildfire_spread (Apache-2.0) | Benchmark with no geo metadata | Pretraining only; cannot do leave-one-biome-out | Code seen; dataset card read |
| RR-15 | HF sfsu-wildfire-spread/ndws-next-day-fire-spread | 1.93M-param U-Net; test PR-AUC 0.351; persistence 0.107, LR 0.202, MLP 0.232 | U-Net backbone and baseline ladder | Model card read; weights not downloaded |
| RR-16 | arXiv:2604.07675 (FireSenseNet) | Evaluation shortcuts inflate F1 by >44%; previous-day mask dominates | Report with and without previous fire mask | Abstract only |
| RR-17 | arXiv:2609.17763 (Auditable NDWS) | Wind/slope attention bias, retrieval logit correction; ensemble F1 0.4292, AUC-PR 0.3790 | Closest to physics-prior + learned residual | Abstract only |
| RR-18 | arXiv:2503.14150 | CNN vs Transformer on NDWS; UNet and Swin-UNet best | Model choice evidence | Abstract only |
| RR-19 | arXiv:2602.11672 (TD-FusionUNet) | NDWS U-Net variant | Optional comparison | Abstract only |
| RR-20 | orion-ai-lab/wildfirespread (IEEE Access 2026) | U-Net on Mesogeos, ~9,500 fires, 64x64 km, 10 days | Training loop reference | Repo seen; not run |
| RR-21 | sweta-sahu/next-day-wildfire-spread-prediction-and-reporting | Swin-UNet, Mistral report, FastAPI | Layout reference for agent/API | Repo seen |
| RR-22 | jfitzg7/paying-attention-to-wildfire (MIT) | Attention models on NDWS | Reference | Repo seen |
| RR-23 | SebastianGer/WildfireSpreadTS (NeurIPS 2023) | 48 GB spread time series | Not used: too large | Skipped |

## C. Physics and cellular automata

| ID | Source | Claim / finding | How we adapt / reference | Verification |
|---|---|---|---|---|
| RR-24 | arXiv:2606.11676 (Neural-parameterized CA, JAX) | CNN outputs CA spread/wind/slope parameters | Basis for M1 and neural correction ideas | Abstract only |
| RR-25 | arXiv:2502.18738 (PyTorchFire) | Differentiable GPU CA | Fit CA parameters by gradient | Abstract only |
| RR-26 | arXiv:2406.14591 (PINN level set) | Physics-informed spread | Background only | Abstract only |
| RR-27 | Ghosh et al., arXiv:2403.08817; doi 10.3390/fire3030026 (PROPAGATOR) | Probabilistic CA fire spread | PS1 M1 simulator design (spread prob from wind/slope/fuel/moisture) | Paper abstract read; equations not verified |
| RR-28 | Rothermel (1972/1983) | Surface fire spread model | Driver variables (fuel, moisture, wind, slope) borrowed for CA | Textbook reference; not implemented directly |

## D. Crew dispatch and optimisation

| ID | Source | Claim / finding | How we adapt / reference | Verification |
|---|---|---|---|---|
| RR-29 | arXiv:1811.03272 (Two-stage stochastic asset protection) | Two-stage model with uncertain wind-change timing | Closest match to dispatch under uncertainty | Abstract only |
| RR-30 | arXiv:2605.04510 (Predictive and prescriptive AI for suppression) | Crew-assignment IP + double ML for confounding | Full version of our simplified OR-Tools model | Abstract only |
| RR-31 | arXiv:2411.01428 (Distributionally robust, trust-aided fusion) | Trust parameter in ambiguity set, wildfire case | Links trust flag to dispatch | Abstract only |
| RR-32 | arXiv:2411.16144 (Drone swarm predict-then-optimize) | MIP + chance-constrained robust optimisation | Evaluation pattern for our optimiser | Abstract only |
| RR-33 | arXiv:2606.13633 (Aerial suppression, hybrid CNN-CA) | Scored against greedy and random baselines | Same baseline set for our crew plan | Abstract only |
| RR-34 | arXiv:2601.14238 (FireCastRL) | RL for fire response | Out of scope: we skip MARL | Noted only |
| RR-35 | PMC3326015, arXiv:2410.02765 | Stochastic suppression trade-offs | Background | Not read |

## E. Models evaluated or considered for PS1 Blackout (from spreadsheets)

| ID | Model / item | Source | Task | Reported score | Weights available? | Status |
|---|---|---|---|---|---|---|
| RM-01 | Stochastic CA simulator + thermal assimilation (ours) | arXiv:2403.08817; `app/ps1/prior.py` | PS1 hidden state / forecast | CAL01 LOCO new3 .274, new6 .405 (deterministic); .290/.418 (GPU n=300) | Built by us | Built |
| RM-02 | LightGBM + isotonic (ours) | Ke et al., NeurIPS 2017; `app/ps1/pipeline.py` | PS1 state belief / forecast | CAL01 LOCO burning .417, affected .954, new3 .448, new6 .632 (v1) | Trained by us | Built |
| RM-03 | LightGBM + boost features (ours) | `docs/ps1_blackout/m2_ml_blend/m2_boost.py` | PS1 forecast | CAL01 LOCO burning .443, new3 .496, new6 .648 | Trained by us | Experiment |
| RM-04 | Blend v2 (LGBM + MLP bag + ExtraTrees) | `docs/ps1_blackout/m2_ml_blend/m2_blend.py` | PS1 forecast | CAL01 LOCO burning .450, new3 .522, new6 .666 | Trained by us | Experiment |
| RM-05 | CNN U-Net (small, 32-width) | `docs/ps1_blackout/m2_ml_blend/m2_cnn.py` | PS1 forecast | CAL01 LOCO burning .375, new3 .468, new6 .668 | Trained by us | Experiment |
| RM-06 | Blend v2 + CNN rank-avg (w=0.3) | `docs/ps1_blackout/m2_ml_blend/m2_cnn_blend.py` | PS1 forecast | CAL01 LOCO burning .446, new3 .547, new6 .698 | Ensemble of built models | Experiment |
| RM-07 | Augmented CNN + blend | `docs/ps1_blackout/m2_ml_blend/m2_cnn_aug.py` | PS1 forecast | CAL01 LOCO burning .448, new3 .554, new6 .696 | Experiment | Experiment |
| RM-08 | Greedy crew planner (ours) | `app/ps1/crew.py` | PS1 crew allocation | 53% of treated cells hit true new fire vs 14% random | Built by us | Built |
| RM-09 | ASUFM (Swin U-Net + attention + focal modulation) | Li et al., IEEE CAI 2024; brontee/fire-asufm | Next-day fire mask | PR-AUC 39% (MDPI review) | Kaggle checkpoint (needs token) | Not run |
| RM-10 | eitanlebras/fire-spread-forecast-v1-small (U-Net 1.94M) | Hugging Face model card | Daily spread forecast | Held-out Tamarack fire day 12: advance AUC-PR 0.541 | Public HF weights | Optional, untested |
| RM-11 | LinU-Mamba | Paper only | Next-day fire mask | F1 42.22% ± 0.29 pp | No public weights | Not planned |
| RM-12 | Convolutional autoencoder | Original NDWS paper | Next-day fire mask | PR-AUC 0.284 | No public weights | Reference baseline |
| RM-13 | Temporal Transformer (Becker et al.) | Mesogeos Track A | Next-day danger | AUPRC 0.889, F1 0.813 | Training code only | Reference |
| RM-14 | Gated Transformer Network | Mesogeos Track A fixed | Next-day danger | AUPRC 0.858 | Training code only | Reference |
| RM-15 | U-Net + EfficientNet-B1 | Mesogeos Track B fixed | Final burned area | AUPRC 0.418 | Training code only | Reference |
| RM-16 | Coordinate-free GCC (LightGBM) | Paper only | Hotspot classification | F1 0.868, PR-AUC 0.93 | Paper only | Reference |
| RM-17 | ECMWF PoF (XGBoost) | Author capsule | Daily active fire | Normalized composite 1.00 | Capsule only | Reference |
| RM-18 | XGBoost susceptibility | Paper only | Wildfire susceptibility | ROC-AUC 0.908, PR-AUC 0.623 | Paper only | Reference |
| RM-19 | XGBoost burn severity | Paper only | Burn severity regression | R² 0.70, RMSE 0.11 | Paper only | Reference |
| RM-20 | 500-tree RF (OSM) | Paper only | Susceptibility | ROC-AUC 0.848 Austria, 0.717 Czechia | Paper only | Reference |
| RM-21 | Sentinel-2 50-tree RF | Paper only | Retrospective burned area | 2.9% commission, 24.4% omission | Paper only | Reference |
| RM-22 | Full-feature RF | Paper only | Monthly ignition counts | R² 0.63 on 2012-2016 | Paper only | Reference |
| RM-23 | Host calibration benchmark | Organizer materials | 30/60-min spread | No public score verified | Host synthetic | Not usable |
| RM-33 | Wildfire-FM | `TODO: confirm` (weights reported downloaded outside this repo in `SUMMARYOFWORK.TXT`) | 12 h / fixed 16 channels / ~5 km | No score in repo | Not present in this checkout | Not scored; fixed channels and 12 h scale do not match PS1 (100 m / 10 min) |
| RM-34 | FirePFN | `TODO: confirm` (weights reported downloaded outside this repo in `SUMMARYOFWORK.TXT`) | 12 h / fixed channels | No score in repo | Not present in this checkout | Not scored; scale mismatch |

## F. Key method references (not wildfire-specific)

| ID | Source | Relevance |
|---|---|---|
| RM-24 | Niculescu-Mizil & Caruana, 2005 (Platt scaling / isotonic regression) | Calibration background |
| RM-25 | Guo et al., 2017 (Temperature scaling) | Calibration for neural nets |
| RM-26 | Angelopoulos et al., 2024 (Conformal Risk Control) | FNR control for patrol sets |
| RM-27 | Gibbs & Candès, 2021 (Adaptive Conformal Inference) | Online conformal |
| RM-28 | Barber et al., 2023 (Weighted conformal) | Covariate shift |
| RM-29 | Tibshirani et al., 2019 (Conformal prediction) | Foundation |
| RM-30 | Rockafellar & Uryasev, 2000 (CVaR linear form) | Crew optimiser formulation |
| RM-31 | Gallego Arrubla et al., 2014 (Exact weighted MCLP) | Dispatch optimisation reference |
| RM-32 | Elmachtoub & Grigas, 2022; Mandi et al., 2024 (SPO+/Decision-Focused Learning) | Not adopted; no ground truth |

## G. Source spreadsheets and received files (for provenance)

| File | Location | Description |
|---|---|---|
| Wildfire_Datasets_Master.xlsx | `human-facing/research/attachments/` | 28 datasets with evidence level and in-repo status |
| Model_Download_Checklist.xlsx | `human-facing/research/attachments/` | 13 items (M1-M6, libs, extras); M1/M2/M6 Done, M3-M5 not started |
| Wildfire_Model_Choices_v3.xlsx | `human-facing/research/attachments/` | 8 model rows with architecture, weights, status |
| Fireline_Datasets.xlsx | `human-facing/hackathon/inputs/` and `human-facing/research/attachments/` | 22 datasets + starter pack + readme; checked 19 Dec |
| Fireline_Benchmark_Model_Downloads.xlsx | `docs/ps1_blackout/` | 17 benchmark rows; checked 21 Dec |
| OOTY_HACKS_Resource_Bank.docx / .md | `human-facing/hackathon/reference/` and `human-facing/hackathon/inputs/` | Part A Mission 01, Part B Mission 02, C1-C7 rules/prep/attribution |
| Fireline_Ignition_Causes_100.docx | `human-facing/research/attachments/` | 100 causes, 8 categories, 30/47/23 verification; FIRMS has no cause labels |
| Fireline_Datasets_1.xlsx | `human-facing/hackathon/inputs/` | Updated 22 Dec handover dataset inventory (23 rows, adds "How the size was found") |
| PS2_THE_GHOST_POPULATION_Participant_Mission.pdf | `human-facing/hackathon/reference/` | Mission 02 briefing received in the 22 Dec handover; not part of current Fireline/PS1 scope |
| Wildfire-FM adapter | `app/ps1/mm/wfm_adapter.py` | Copied from 22 Dec handover; needs external weights and is not wired into `replay.py` |
| m2_wfm_weights.py | `docs/ps1_blackout/m2_ml_blend/` | Wildfire-FM weight sweep variant; not run |
| problemStatement.pdf | `human-facing/research/attachments/` | Mission 01 official constraints |
| PS1_THE_BLACKOUT_Participant_Release.pdf | `docs/ps1_blackout/` | PS1 bonus mission briefing |
| PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip | `docs/ps1_blackout/` | Organizer data packet (11 CSVs) |
| wildfire_pipeline.md / _multimodel.md | `human-facing/research/attachments/` and `received_20261222/` | Earlier architecture drafts |

## H. Verification status

- **Verified in this repo**: RR-01 (sections read), RR-14 (code seen), RR-27 (abstract read), RM-01..RM-08 (code present, results in `docs/ps1_blackout/reports/` and `m1`/`m2` `RESULTS.md`). RM-01..RM-07 are also the saved/replay model lineage documented in `app/ps1/ARCHITECTURE.md`.
- **Abstract / README only**: RR-02..RR-08, RR-10..RR-13, RR-15..RR-23, RR-24..RR-26, RR-29..RR-35.
- **Not verified**: All licence fields, all publisher-reported scores for RM-09..RM-23 and RM-33..RM-34, all `TODO: confirm` items in `DISCLOSURE.md` and `DATA_CARDS.md`.
- **Received but not canonical**: Files under `human-facing/archive/received_20261222/` and `human-facing/research/received_20261222/` are snapshots; prefer `docs/` and `human-facing/hackathon/` for current material.

## I. Cross-references

- Dataset catalog: `human-facing/research/catalogs/DATASETS.md`
- Model combination decisions: `human-facing/research/MODEL_COMBINATION.md`
- Prior work notes: `human-facing/research/PRIOR_WORK.md`
- Architecture overhaul proposal: `human-facing/research/ARCHITECTURE_OVERHAUL.md`
- Disclosure log: `human-facing/hackathon/submission/DISCLOSURE.md`
- Findings / limitations: `human-facing/research/FINDINGS.md`, `human-facing/research/LIMITATIONS.md`
