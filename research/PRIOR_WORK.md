# Prior work: papers, models and repositories

Searched 20 Dec 2026 (arXiv, PubMed, GitHub, Hugging Face).
Status: read from abstracts and READMEs only. Full text not read. Verify each claim before citing it in the submission. TODO: confirm.

## Gap we fill
No source found combines (a) a measured, calibrated cross-biome transfer gap for fire models, (b) a flag for when a forecast should not be trusted, and (c) crew placement that is robust to that uncertainty.
- Conformal fire work covers spread in California only.
- Dispatch papers assume the spread forecast is trusted.
- Indian fire ML papers use random-split susceptibility maps and do not test transfer.

## 1. Risk and transfer
| Source | What it shows | How we adapt it |
|---|---|---|
| Stark et al., arXiv:2609.34602 | Cross-region skill drops 0.15 to 0.18 AUC. 8 local labelled blocks beat 59,000 pixels from elsewhere | Motivates the transfer gap and the 10/25/100% few-label curve |
| arXiv:2511.11680 (RF + SHAP, California) | Random CV about 0.997, spatial CV 0.6155 | Justifies leave-one-biome-out validation. We never report random CV alone |
| Mesogeos, github.com/orion-ai-lab/mesogeos, arXiv:2306.05144, Zenodo 10.5281/zenodo.7473331 | Mediterranean 1 km daily datacube, EFFIS ignitions. Track A: LSTM F1 0.793, Transformer AUPRC 0.870 | Template for our patch datacube. Possible extra transfer region |
| PMID 39885073 (Similipal, XGB/AdaBag/RF/GBM) | Susceptibility map for our simlipal patch | Feature list and local baseline |
| PMID 38503392 (Odisha) | MODIS-based susceptibility 2001 to 2022 | Local context |
| PMID 40064085 (Goa, Western Ghats) | AHP plus ML susceptibility | Western Ghats context for the Nilgiris |
| PMID 39891812 (India-wide) | ML spatial prediction | Cited as the gap: no transfer test |
| PMID 32302833 | Burn indices and productivity, 2016 Uttarakhand fires | Kumaon patch context |

## 2. Calibration and the "do not trust" flag
| Source | What it shows | How we adapt it |
|---|---|---|
| arXiv:2603.22331 (conformal risk control for wildfire) | FNR <= 0.05 guarantee. Standard thresholds capture only 7 to 72% of true spread. SAFE / MONITOR / EVACUATE zones. Code released | Replace or extend split conformal in N2. The three zones become our trust flag |
| arXiv:2207.13250 (Xu et al.) | Time-series conformal sets for fire magnitude, California | Citation for temporally dependent conformal |
| arXiv:2605.03148 (WildfireUQ-FCER), github.com/jonasvilhofunk/WildfireUQ-FCER | Calibration measured near fire boundaries | Evaluate calibration only around the fire front |
| arXiv:2603.26975 (conditional flow matching) | Ensembles of fire arrival times | Idea for generating CVaR scenarios |

## 3. Spread
| Source | What it shows | How we adapt it |
|---|---|---|
| NDWS, arXiv:2112.02447, google-research/simulation_research/next_day_wildfire_spread (Apache-2.0) | Benchmark with no geo metadata | Pretraining only. Cannot do leave-one-biome-out on it |
| Hugging Face sfsu-wildfire-spread/ndws-next-day-fire-spread | 1.93M-param U-Net. Test PR-AUC 0.351. Persistence 0.107, logistic regression 0.202, MLP 0.232 | U-Net backbone and baseline ladder |
| arXiv:2604.07675 (FireSenseNet) | Claims evaluation shortcuts inflate F1 by over 44%. Previous-day fire mask dominates | Report with and without the previous fire mask |
| arXiv:2609.17763 (auditable NDWS) | Wind and slope attention bias, retrieval logit correction. Ensemble F1 0.4292, AUC-PR 0.3790 | Closest to N1 and N5 (physics prior plus learned residual) |
| arXiv:2503.14150 | CNN vs Transformer on NDWS. UNet and Swin-UNet best | Model choice evidence |
| arXiv:2602.11672 (TD-FusionUNet) | NDWS U-Net variant | Optional comparison |
| github.com/orion-ai-lab/wildfirespread (IEEE Access 2026) | U-Net on Mesogeos, about 9,500 fires, 64 x 64 km, 10 days | Training loop reference |
| github.com/sweta-sahu/next-day-wildfire-spread-prediction-and-reporting | Swin-UNet, Mistral report, FastAPI | Layout reference for our agent and API |
| github.com/jfitzg7/paying-attention-to-wildfire (MIT) | Attention models on NDWS | Reference |
| github.com/SebastianGer/WildfireSpreadTS (NeurIPS 2023) | 48 GB spread time series | Not used: too large for the timeline |

## 4. Physics and cellular automata
| Source | What it shows | How we adapt it |
|---|---|---|
| arXiv:2606.11676 (neural-parameterized CA, JAX) | A CNN outputs CA spread, wind and slope parameters | Basis for N1 and N4 |
| arXiv:2502.18738 (PyTorchFire) | Differentiable GPU CA | Fit CA parameters by gradient |
| arXiv:2406.14591 (PINN level set) | Physics-informed spread | Background only |

## 5. Crew dispatch
| Source | What it shows | How we adapt it |
|---|---|---|
| arXiv:1811.03272 (two-stage stochastic asset protection) | Two-stage model with uncertain wind-change timing | Closest match to N3 |
| arXiv:2605.04510 (predictive and prescriptive AI for suppression) | Crew-assignment IP plus double ML for confounding | Full version of what we build as a simplified OR-Tools model |
| arXiv:2411.01428 (distributionally robust, trust-aided fusion) | Trust parameter in the ambiguity set, wildfire case | Links our trust flag to dispatch |
| arXiv:2411.16144 (drone swarm predict-then-optimize) | MIP plus chance-constrained robust optimisation | Evaluation pattern |
| arXiv:2606.13633 (aerial suppression, hybrid CNN-CA) | Scored against greedy and random baselines | Same baseline set for our crew plan |
| arXiv:2601.14238 (FireCastRL) | RL for fire response | Out of scope: we skip MARL |
| PMC3326015, arXiv:2410.02765 | Stochastic suppression trade-offs | Background |

## Not yet searched
India or FSI deep-learning papers, ignition-cause work, CVaR facility-location theory.

## Skipped on purpose
CHIRPS, Sentinel-2, WildfireSpreadTS (48 GB), TS-SatFire (71 GB), FLAME.


## Follow-up: Stark et al. transfer study (20 Dec 2026)
Source: https://arxiv.org/html/2609.34602v1. Reviewed sections 3.1, 4.1-4.5 and 6; this is not yet a full-paper review.

The task is burned-versus-control pixel discrimination, not daily ignition forecasting. The primary cross-region experiment uses four 2023 Mediterranean/Macaronesian fires, pre-fire descriptors, 10 m pixels and sampled controls. Two nearby fires support a separate temporal comparison.

On matched spatial folds, mean within-fire to held-out-fire ROC AUC was 0.865 to 0.690 for TESSERA, 0.854 to 0.707 for AlphaEarth and 0.765 to 0.711 for Sentinel-2 indices (section 4.3). The embedding advantage largely disappears across fires; this is not evidence that the indices always win.

Eight labelled target blocks, 11-26% of target training blocks, recovered much of the embedding advantage. Adding remote-fire pixels to target blocks could make the probe worse than target-only training (section 4.4). Do not assume the same gains for FIRMS cell-days or for a particular label percentage.

Limitations: the study covers a small set of fires, sampled controls and a limited temporal comparison. Its scores are not operational daily ignition forecasts at natural prevalence.

Implication for Fireline: predefine region and year splits before tuning. Compare within-region and leave-one-region-out performance with an untouched target test set; evaluate zero and few local labels, including target-only versus pooled training. Report PR-AUC, top-k and calibration alongside ROC AUC, and document prevalence. Treat target labels as adaptat
\\\
