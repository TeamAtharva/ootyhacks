# Disclosure log

Submit this with the project. Add a row when you start using anything. Times are IST.

| Type | Name and version | Source | Licence | Used for | Added by | Time |
|---|---|---|---|---|---|---|
| AI model | DeepSeek V4.1 Flash (`openrouter/deepseek/deepseek-v4.1-flash-1214`) | OpenRouter via OpenCode | Terms: TODO: confirm | Fireline dashboard, playback, pipeline summary and navigation changes; UI checks | TODO: confirm | 24 Dec 2026 |
| AI assistant | GitHub Copilot (GPT-6 Luna) | VS Code | Terms: TODO: confirm | Corpus classification, editorial consolidation, folder organization, and repository-path updates | TODO: confirm | 20 Dec 2026 |
| AI model | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | Anthropic | Proprietary; terms TODO: confirm | Repo docs and config; code | Sai Reddy | 19 Dec 19:50 |
| AI model | Claude Opus (Mission 01 work), version TODO: confirm | Anthropic | Proprietary; terms TODO: confirm | Plans, repeated errors, final checks | TODO: confirm | TODO: confirm |
| AI model | Claude Haiku 5.5 (`claude-haiku-5-5`) | Anthropic | Proprietary; terms TODO: confirm | GitHub repo creation; file and code search | Sai Reddy | 19 Dec, TODO: confirm |
| AI tool | Claude Code (run through T3 Code), versions TODO: confirm | Anthropic; T3 Code | TODO: confirm | Coding assistant | Sai Reddy | 19 Dec, TODO: confirm |
| Document | OOTY HACKS Resource Bank | Team prep file; how it was made TODO: confirm | TODO: confirm | Candidate datasets and tools | TODO: confirm | 19 Dec |
| Dataset | NASA FIRMS VIIRS active fire, 2012-2025 (India, Indonesia, Australia, Canada country files; 2011 files return HTTP 404) | NASA country archive endpoint | NASA open data; TODO: confirm terms | Fire labels; 56 country files downloaded 22 Dec into git-ignored `data/raw/firms_country` and six-patch tables built | Sai Reddy | 19-20 Dec, expanded 22 Dec |
| Dataset | Open-Meteo historical weather | open-meteo.com | TODO: confirm | Weather features | Sai Reddy | 19-20 Dec |
| Dataset | Copernicus DEM GLO-30 | AWS open data | Copernicus licence; TODO: confirm | Terrain | Sai Reddy | 19-20 Dec |
| Dataset | ESA WorldCover 2021 v200 | AWS open data | CC BY 4.0 | Fuel map | Sai Reddy | 19-20 Dec |
| Dataset | OpenStreetMap India zone extracts | Geofabrik | ODbL 1.0 | Roads and villages | Sai Reddy | 19-20 Dec |
| Dataset | Next Day Wildfire Spread | Hugging Face | CC BY 4.0 | Scoring next-day spread models in `docs/vision/ndws_eval.json`; three test tiles shown on the map as separate evidence; not used by the PS1 forecast | Sai Reddy | 19-20 Dec |
| Method | Canadian Fire Weather Index (Van Wagner 1987) | Canadian Forest Service publication | TODO: confirm | Weather feature and baseline | Sai Reddy | 19-20 Dec |
| Library | numpy 2.5.3 | PyPI | BSD-3-Clause and others | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | pandas 3.0.6 | PyPI | BSD-3-Clause | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | scipy 1.18.1 | PyPI | BSD-3-Clause; TODO: confirm | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | scikit-learn 1.9.1 | PyPI | BSD-3-Clause | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | lightgbm 4.7.0 | PyPI | MIT | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | rasterio 1.5.2 | PyPI | BSD-3-Clause | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | openpyxl 3.1.5 | PyPI | MIT | Reads Excel input files (`app/ps1/ingest.py`) | Assistant | 24 Dec |
| Library | pdfplumber 0.11.11 (with pdfminer.six 20260107, pypdfium2 5.16.0) | PyPI | MIT; pypdfium2 BSD-3-Clause or Apache-2.0 | Reads tables in PDF input files (`app/ps1/formats.py`) | Assistant | 24 Dec |
| Library | osmium 4.4.0 | PyPI | BSD-2-Clause | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | pyarrow 26.0.1 | PyPI | Apache-2.0 | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | httpx 0.29.0 | PyPI | BSD-3-Clause | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | python-dotenv 1.2.4 | PyPI | BSD-3-Clause | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Library | pytest 9.2.0 | PyPI | MIT | Data and model pipeline | Sai Reddy | 19-20 Dec |
| Research | Literature and repository survey, see `../../research/PRIOR_WORK.md` (arXiv, PubMed, GitHub, Hugging Face). Read from abstracts and READMEs only | arXiv, PubMed, GitHub, Hugging Face via Claude Code search tools | Per source, TODO: confirm | Design ideas and baselines. No code copied yet | Sai Reddy | 20 Dec |
| Dataset | Mesogeos datacube, arXiv:2306.05144, doi 10.5281/zenodo.7473331 | https://github.com/orion-ai-lab/mesogeos | TODO: confirm | Candidate extra transfer region and datacube template. Not downloaded | TODO: confirm | 20 Dec |
| Model | U-Net checkpoints sfsu-wildfire-spread/ndws-next-day-fire-spread | Hugging Face | MIT | Scored on US next-day data (`docs/vision/ndws_eval.json`) for comparison only; not used by the PS1 forecast or crew plan | TODO: confirm | 20 Dec |
| Model | R5 U-Net weights from mcybar/ndws-wildfire-spread, five copies, saved in `app/vision/weights/r5/` | GitHub release weights-v1 | MIT; some constants from Google Research, Apache-2.0; notices kept beside the weights | Trained by its author, not by us. Scored on US next-day data (`docs/vision/r5_eval.json`); saved output for three tiles is shown on the map (`docs/vision/demo_tiles.json`) and `/satellite` runs it on uploaded `.tfrecord` or GeoTIFF files; part of its score comes from tiles being centred on fires (`docs/vision/README.md`); not used by the PS1 forecast or crew plan | Praneeth | 23 Dec |
| Dataset | FLAME 3 computer vision subset, Sycan Marsh (738 pictures) | https://www.kaggle.com/datasets/brycehopkins/flame-3-computer-vision-subset-sycan-marsh | TODO: confirm | Training and testing the thermal fire reader (M5); files not in the repo | Praneeth | 23 Dec |
| Model | SegFormer-B0 starting weights (nvidia/mit-b0) | https://huggingface.co/nvidia/mit-b0 | NVIDIA licence, non-commercial, research or evaluation only | M5 experiment only, two attempts; both failed the false-fire rule, not connected, weights not in the repo | Praneeth | 23 Dec |
| Model | D-Fire YOLO26n fire and smoke detector (`fire_smoke_yolo26n.onnx`), saved in `app/vision/weights/dfire/` | https://github.com/Omair446/fire-smoke-detection | AGPL-3.0 (Ultralytics), stated in the model file and README; the repository has no licence file | Trained by its author, not by us. `/photo` runs it on uploaded pictures; separate evidence, not used by the PS1 forecast or crew plan | Praneeth | 23 Dec |
| Dataset | D-Fire, used by that model's author | https://github.com/gaiasd/DFireDataset | CC0 1.0 for the collection; images stay under their providers' terms; credit Center for Wildfire Research (FESB) | Not downloaded by us | Praneeth | 23 Dec |
| Library | onnxruntime 1.32.0 | PyPI | MIT | Runs the photo detector | Praneeth | 23 Dec |
| Library | transformers 5.18.0 | https://github.com/huggingface/transformers | Apache-2.0 | M5 training only, separate environment | Praneeth | 23 Dec |
| Code | Candidate references: orion-ai-lab/wildfirespread, orion-ai-lab/mesogeos, jonasvilhofunk/WildfireUQ-FCER, google-research/simulation_research (NDWS, Apache-2.0), jfitzg7/paying-attention-to-wildfire (MIT), sweta-sahu/next-day-wildfire-spread-prediction-and-reporting | GitHub | Per repo, TODO: confirm | Reference only. Nothing copied. Record the licence here before any code is reused | TODO: confirm | 20 Dec |
| Library | pandas, numpy, scipy, shapely, matplotlib (versions TODO: confirm) | PyPI | Per package, TODO: confirm | `../../research/profile_data.py` read-only profile of patch data | Sai Reddy | 20 Dec |
| Library | pyarrow 25.0.1 | PyPI | Per package, TODO: confirm | Parquet read/write test of our weather CSVs, OSM JSON and a synthetic table (scratch files, not committed); planned format for processed tables | Sai Reddy | 20 Dec |
| Dataset | MODIS MCD64A1 v061 burned area, Nilgiris clip 2012-2016 | Microsoft Planetary Computer STAC (`modis-64A1-061`), anonymous signed URLs | Per source, TODO: confirm | Independent cross-check of FIRMS labels, `../../research/fetch_burned_area.py` | Praneeth | 20 Dec |
| Dataset | Global Fire Atlas, Nilgiris clip 2012-2016 (day of burn, speed, direction, fire line) | Zenodo record 17669692 | Per record, TODO: confirm | Independent cross-check and spread-speed reference. Ignition table: 46 Nilgiris events, `../../research/results/atlas_ignitions_nilgiris.json` | Praneeth | 20 Dec |
| Library | matplotlib (version TODO: confirm) | PyPI | PSF-based | Figures in `../../research/make_dataset_report.py` | Praneeth | 20 Dec |
| Planning | Adaption Labs Adaptive Data, AutoScientist, and Inference Stack | Proposed platform features; documentation not yet treated as source evidence | TODO: confirm | Proposed grounded dataset, offline checkpoint and hosted command stack. No production use or benchmark completed | TODO: confirm | 21 Dec |
| Planning document | `../../research/MODEL_COMBINATION.md` | Team analysis of measured and proposed model combinations | Internal project work | Model-combination decision record | TODO: confirm | 21 Dec |
| Attachment set | PS1 blackout packet ZIP, app scripts, wildfire XLSX inventories and pipeline Markdown files | Team-provided 22 Dec 2026 files under `new_content/` | Per attachment and source; TODO: confirm | Tactical PS1 implementation, dataset/model records and received-archive preservation | GitHub Copilot | 22 Dec 2026 |
| Document | Architecture records (8 components + history + catalogs) | This repository | Internal project work | Separates implemented behavior from proposals; inputs/outputs, commands, evidence, limitations, commit-linked history | Assistant | 22 Dec 2026 |
| Document | Dataset catalog | `human-facing/research/catalogs/DATASETS.md` | Internal project work | 29 core + reference datasets with source, format, licence status, implementation status | Assistant | 22 Dec 2026 |
| Document | Research reference catalog | `human-facing/research/catalogs/RESEARCH_REFERENCES.md` | Internal project work | 35+ papers/models/repos with claims, verification status, adaptation notes | Assistant | 22 Dec 2026 |
| Library | PyTorch 2.11.0 | PyPI | BSD-style | CNN part of the PS1 forecast | Praneeth | 22 Dec |
| Library | joblib 1.6.0 | PyPI | BSD-3-Clause | Saving the PS1 trained weights | Praneeth | 22 Dec |
| Library | FastAPI 0.142.2, uvicorn 0.54.0 | PyPI | MIT, BSD-3-Clause | PS1 results API and local upload page | Praneeth | 22 Dec |
| Model | PS1 forecast weights (LightGBM, neural net, ExtraTrees, CNN) in `app/ps1/weights/` | Trained by the team | Internal project work | Trained only on organizer CAL01 truth and `historical_transitions.csv`. No pretrained weights used | Praneeth | 22 Dec |
| Dataset | Synthetic fires from `app/ps1/synthetic.py` | Generated from organizer `historical_transitions.csv` | Per organizer data, TODO: confirm | Unseen-fire scoring only. Not evidence about real fires | Praneeth | 22 Dec |
| Library | Pillow 12.1.1 | PyPI | HPND (MIT-CMU style); TODO: confirm | Reading images in `app/ps1/mm/m5_image.py` (M5 image reader) | Assistant | 22 Dec 2026 |
| Model | Wildfire-FM | https://huggingface.co/RAI-Lab/Wildfire-FM | TODO: confirm | Tested through `app/ps1/mm/wfm_adapter.py` and rejected because it lowered our scores (`app/ps1/mm/registry.json`). Weights not committed | TODO: confirm | 22 Dec 2026 |
| Model | FirePFN | https://huggingface.co/LUHAI/FirePFN | TODO: confirm | Downloaded and inspected; never run. Weights not committed | TODO: confirm | 22 Dec 2026 |
| Method | Mission 01 Stage 2 trust layer: prior-shift + Platt/logit calibration, split-conformal binary sets and absolute-residual intervals, robust feature-distance OOD and low-support/`untrusted` flags, both-method trusted/untrusted coverage | Implemented in `app/risk/trust.py`; uses already-disclosed numpy and scikit-learn; no new library | Internal project work; numpy/scikit-learn licences as above | Validation-only trust code, synthetic-fixture tests (`tests/test_risk_trust.py`, 16 passed), and real per-patch measurements for nilgiris/kutai/simlipal/blue_mountains/kumaon in `results/trust_report.json` (`status: partial`, `real_data_measured: true`); wood_buffalo `insufficient_data`; `lightgbm`/`rasterio`/`pyarrow` installed from requirements.txt | Assistant | 22 Dec 2026 |
| Method | PS1 tactical crew uncertainty policy: 200 sampled independent Bernoulli fire futures per checkpoint + lower-tail CVaR (alpha 0.9, risk weight 0.5) | Implemented in `app/ps1/tactical.py`; uses already-disclosed numpy and pandas; no new library | Internal project work; numpy/pandas licences as above | Crew policy comparison on CAL01 (`crew_policies.json`) and held-out synthetic fires SYN006-009 (`crew_policies_synthetic.json`), matched seeds 0-9; CVaR did not beat Adaptive on CAL01 or Greedy on synthetic; negative results kept | Assistant | 22 Dec 2026 |
| AI model | Claude Opus 5.6 | Anthropic | Proprietary; terms TODO: confirm | PS1 code, experiments and documents | Praneeth | 22-23 Dec 2026 |
| Dataset | PS1 "The Blackout" organizer data: sensor and weather packets, checkpoints, scenarios, land and crew tables, CAL01 truth | Hackathon organizers | TODO: confirm | All PS1 training, scoring and replay. Not committed | Praneeth | 22 Dec 2026 |
| Library | ortools 9.15.6755 | PyPI | Apache-2.0 | Mission 01 crew planning (`app/crew/`); not used by the PS1 crew planner | TODO: confirm | TODO: confirm |
| Model | ResNet18 U-Net (M7), 67 input layers | `app/ps1/neural_spread/` | Our own code, trained from scratch; no pretrained weights | Trained and scored on synthetic fires only; not connected to the demo | Chaitanya | TODO: confirm |
| Dataset | MODIS MOD13Q1 v061 vegetation index | Microsoft Planetary Computer, `modis-13Q1-061` | See `docs/COMPUTER_VISION_PLAN.md` | Nilgiris vegetation check (`docs/vision/modis_nilgiris_check.json`); not connected to the demo | Niranjan | 23 Dec 2026 |
| Library | zarr 3.4.2, numcodecs 0.17.1, safetensors 0.8.0 | PyPI | TODO: confirm | Optional, only for `app/vision/`; not needed for the demo | Niranjan | 23 Dec 2026 |
| Library | PyYAML 6.0.5 | PyPI | MIT | Reads the U-Net settings file in `app/vision/` | Sai Reddy | 23 Dec 2026 |

Libraries installed but not used yet are listed in [`../reference/DEPENDENCIES.md`](../reference/DEPENDENCIES.md); add each here when first used.
