# OOTY HACKS 2026: Resource Bank

Team prep for the two missions. Checked on 19 Dec 2026 against the event website, the Unstop page, HackHere's mail and each resource's own page. Anything marked **(check)** I couldn't confirm on its own page, so look at it before relying on it.

## 0. Read this first: the flags

| Flag | What it means for us |
|---|---|
| **Rule: build at the venue** | Download data, weights and environments now. Write no project code before 1:30 PM. |
| **Rule: disclose everything** | Fill the disclosure log (section C7) as we go, not at the end. |
| **Ultralytics YOLO (v5/v8/11) is AGPL-3.0** | Fine for a hackathon demo, but say so in the disclosure. MegaDetector has MIT and Apache variants if we want to stay clean. |
| **MegaDetector v6:** only `MDV6-mit-yolov9-c/e` (MIT) and `MDV6-apa-rtdetr-c/e` (Apache-2.0) avoid AGPL | Use `MDV6-mit-yolov9-c` by default. |
| **BirdNET 2.4 and older weights are CC BY-NC-SA 4.0** | Non-commercial is fine for a hackathon. BirdNET 3.0 weights are Apache-2.0. Code is MIT. |
| **Research-only data:** SSW60, iNatSounds, Idaho Camera Traps | OK for a hackathon, not for a product. Mention it if the judges ask about deployment. |
| **Huge downloads:** WildfireSpreadTS 48.4 GB, SSW60 31 GB | Don't pull these on venue wifi. Use Next Day Wildfire Spread (1.58 GB) instead. |
| **Compute:** our laptop GPUs are around 8 GB VRAM | Fine for inference with everything here. Fine-tuning: YOLO nano/small, U-Net, linear heads on embeddings. Prithvi-EO-2.0-300M fine-tuning is too heavy, so use the published fine-tuned checkpoint. |

---

# PART A: Mission 01, The Fireline

Forest fire safety, risk prediction, resilience. Keywords from the brief: predictive AI, physics-based simulation, terrain modelling, multi-agent and autonomous decision-making, decision support, resource optimisation.

## A1. Datasets

| Dataset | Modality and size | License | Best use | Source |
|---|---|---|---|---|
| UCI Forest Fires | Tabular, 517 rows: weather, FWI indices (FFMC, DMC, DC, ISI), burned area | CC BY 4.0 (check) | Instant risk-model baseline, SHAP demo | archive.ics.uci.edu/dataset/162/forest+fires |
| Next Day Wildfire Spread | 18,545 samples, 64x64 km at 1 km: elevation, wind dir and speed, min/max temp, humidity, precipitation, drought index, vegetation, population, ERC, previous fire mask. Target: next-day fire mask. 1.58 GB as zarr on HF | Paper names no license; sources are open (check Kaggle page) | Spread prediction (U-Net / ConvLSTM), ML vs physics comparison | huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread ; kaggle.com/fantineh/next-day-wildfire-spread |
| WildfireSpreadTS (NeurIPS 2023) | 607 US fires, 2018 to 2021, daily multi-modal time series (active fire, fuel, topography, weather). 13,607 images, **48.4 GB** | CC BY 4.0 | High-end spread model. Too big for venue wifi | zenodo.org/records/8006177 |
| D-Fire | 21,527 images, fire and smoke boxes, YOLO format | (check) | Smoke and fire detection from watchtower or phone cameras | gaiasd.github.io/DFireDataset |
| NASA FIRMS (MODIS/VIIRS) | Active fire points, CSV/SHP, near real time plus archive | NASA open data | Real fire history for Tamil Nadu and the Nilgiris, India-specific risk map | firms.modaps.eosdis.nasa.gov/download/ |
| Prithvi BurnScars (via HLS) | Six-band HLS satellite imagery, burned-area labels | Apache-2.0 model | Burn-scar segmentation with a ready checkpoint | huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars |
| Copernicus DEM GLO-30 / SRTM | 30 m elevation rasters | Free, attribution (check) | Slope and aspect for the spread simulation | Copernicus / OpenTopography (check) |
| ERA5 reanalysis | Hourly wind, temperature, humidity | Copernicus licence, free account (check) | Real wind fields for the simulation | Copernicus Climate Data Store (check) |
| ESA WorldCover 10 m | Land-cover classes, use as fuel map | CC BY 4.0 (check) | Fuel type per cell | ESA WorldCover (check) |

## A2. Models, algorithms and libraries

| Domain | Fast 24-hour baseline | High-scoring upgrade |
|---|---|---|
| Fire risk prediction (tabular, spatio-temporal) | LightGBM or XGBoost on weather, FWI and terrain features, SHAP for explanations | Next Day Wildfire Spread U-Net (`segmentation-models-pytorch`) or ConvLSTM, calibrated probabilities |
| Burn scar / satellite | Threshold on NBR (NIR vs SWIR) index | `Prithvi-EO-2.0-300M-BurnScars` via `pip install terratorch` (inference only on our GPUs) |
| Physics-based spread simulation | Cellular automaton on a grid: spread probability from fuel, slope (Rothermel-style factor) and wind vector, in NumPy | `simfire` (MITRE, Python, has an RL harness: github.com/mitrefireline/simharness) or `pyretechnics` (Rothermel fire behaviour) or `pyrothermel` (Behave bindings) |
| Terrain modelling | `rasterio` + NumPy gradient for slope and aspect, `rioxarray` | `richdem` or `pysheds` for flow and ridges, `whitebox` (check install) |
| Multi-agent and autonomous decisions | Greedy or rule-based crew dispatch on the simulation | `PettingZoo` multi-agent env + `Stable-Baselines3` PPO, or `simfire` + simharness |
| Resource optimisation | Google `ortools` (vehicle routing for crews and water tankers, coverage problem for watchtowers), `PuLP` | Simulation-in-the-loop optimisation: score each plan by running the spread sim |
| Smoke detection (vision) | `ultralytics` YOLO nano fine-tuned on D-Fire (AGPL, disclose) | RT-DETR (Apache) fine-tune |
| Decision support | Streamlit + `pydeck` / `folium` map | deck.gl or kepler.gl with time-slider playback, what-if panel |

---

# PART B: Mission 02, Echoes of the Wild

Biodiversity and wildlife patterns from camera traps and sound. Keywords from the brief: multimodal AI, computer vision, acoustic analysis, self-supervised learning, open-set recognition, explainable AI.

## B1. Datasets

| Dataset | Modality and size | License | Best use | Source |
|---|---|---|---|---|
| LILA BC camera traps (Caltech Camera Traps 243k, ENA24 ~10k, Missouri ~25k, Snapshot Serengeti ~7.1M, Snapshot Kruger 10k, WCS ~1.4M) | Camera-trap images, many with boxes | CDLA-Permissive for most (Idaho has separate terms) | Detection and species tests. Grab a small set (ENA24, Missouri, Kruger) | source.coop/agentmorris/lila-wildlife (LILA BC) |
| iWildCam (FGVC) | Camera-trap images, species labels across locations | (check) | Domain-shift and new-location tests | iWildCam on GitHub/Kaggle (check) |
| ESC-50 | 2,000 x 5 s clips, 50 classes incl. animals | CC BY-NC (check) | Small, fast audio classifier baseline | github.com/karolpiczak/ESC-50 |
| iNatSounds | ~230k recordings, 5,500+ species, ~1.2k hours | Research use | Audio pretraining, open-set tests | github.com/visipedia/inat_sounds |
| Xeno-canto | Bird recordings with API, per-recording CC licences (many NC) | Mixed CC, check each | Indian and Western Ghats bird calls | xeno-canto.org (check) |
| BirdCLEF (Kaggle) | Soundscapes and labelled bird calls | Competition rules (check) | Soundscape detection | Kaggle (check) |
| SSW60 | 60 bird species: 31,821 images, 3,861 audio, 5,400 videos. **31 GB** | Research use only | The only true image + audio + video set. Use for a multimodal fusion story if downloaded beforehand | github.com/visipedia/ssw60 |
| GBIF occurrences | Species occurrence points | Per dataset CC0 / CC BY / CC BY-NC | Species range prior for "is this plausible in the Nilgiris?" | gbif.org (check) |

## B2. Models, algorithms and libraries

| Domain | Fast 24-hour baseline | High-scoring upgrade |
|---|---|---|
| Wildlife detection | MegaDetector `MDV6-mit-yolov9-c` (MIT) via `pip install PytorchWildlife` | `MDV6-apa-rtdetr-e` (Apache) for accuracy |
| Species classification (images) | SpeciesNet: `pip install speciesnet`, 2,000+ labels, `--country IND` filter, runs on CPU. Apache-2.0 | BioCLIP 2 (MIT, ViT-L/14, trained on 214M images): zero-shot with species names via `open_clip` (`hf-hub:imageomics/bioclip-2`), plus a few-shot linear head |
| Bioacoustics | BirdNET (`pip install birdnet_analyzer`, 11,709 species; 3.0 weights Apache, 2.4 CC BY-NC-SA) | Perch 2.0 (Google DeepMind, 14,597 species, 1536-d embeddings, 32 kHz, 5 s windows; Kaggle `google/bird-vocalization-classifier/perch_v2`, licence check) + linear probe; `opensoundscape` for training loops |
| General audio | Mel spectrogram (`librosa` / `torchaudio`) + small CNN | `laion-clap` zero-shot audio by text; BEATs or AVES embeddings (check) |
| Multimodal fusion | Late fusion: combine image and audio class probabilities per site and time | Shared embedding space (BioCLIP text side + CLAP text side), cross-modal agreement score |
| Self-supervised learning | Frozen DINOv2 (Apache-2.0) image embeddings + kNN | SimCLR/DINO-style fine-tune on unlabelled local camera-trap images |
| Open-set / OOD | Max softmax probability or energy score threshold, "unknown species" output | kNN distance on embeddings, Mahalanobis, `pytorch-ood` (check licence); cluster unknowns for review |
| Explainable AI | `grad-cam` (pytorch-grad-cam, MIT) on images and spectrograms; detector boxes + top-3 scores | `captum` (BSD) integrated gradients; BioCLIP text-concept attribution ("striped", "antlers") |

---

# PART C: Shared tools and execution

## C1. MCP servers

| Server | Use | Install |
|---|---|---|
| Hugging Face MCP (official) | Search models and datasets, use Spaces as tools | huggingface.co/docs/hub/hf-mcp-server |
| Context7 | Up-to-date library docs in the coding agent | Context7 MCP (check) |
| GitHub MCP | Repo, issues, PRs from the agent | GitHub MCP server (check) |
| gis-mcp | Shapely, PyProj, GeoPandas, Rasterio operations for the fire map | `pip install gis-mcp` |
| gdal-mcp | Raster and vector reads, reprojection | `pip install gdal-mcp` |
| Filesystem / Fetch / Playwright MCP | Local data, web fetch, UI testing | Reference servers (check) |
| Jupyter MCP | Let the agent run notebook cells | jupyter-mcp-server (check) |

An agentic decision-support demo: an LLM agent that calls our own tools (`get_risk(area)`, `simulate_spread(cell, hours, wind)`, `plan_crews(n)`) through a small MCP or function-calling layer. That ticks "autonomous decision-making" in a way judges can see.

## C2. AI coding and local models (for weak wifi)

| Need | Tool |
|---|---|
| Coding agents | Claude Code, GitHub Copilot, Cursor, Aider, Continue |
| Local LLM runtime | Ollama |
| Local coding model (8 GB VRAM) | `qwen2.5-coder:7b` |
| Local vision model | `gemma3` or `llava` / `llama3.2-vision` via Ollama (check size per GPU) |
| Agent frameworks | LangGraph, smolagents, or plain function calling |

## C3. Demo and UI stack

| Need | Fast | Polished |
|---|---|---|
| App shell | Streamlit or Gradio | FastAPI backend + React (Vite) |
| 2D maps | `folium`, `pydeck`, Leafmap | deck.gl, kepler.gl |
| 3D terrain | pydeck TerrainLayer | CesiumJS |
| Simulation playback | Matplotlib animation to GIF/MP4 | deck.gl time slider |
| Spectrogram viewer | `librosa.display` + Plotly | wavesurfer.js with spectrogram plugin |
| XAI dashboard | Grad-CAM overlays + SHAP plots in Streamlit | Side-by-side image, audio and explanation panel |

## C4. Anticipated problem statements and blueprints

### Mission 01, The Fireline

| # | Problem statement | Core challenge | Architecture (data, model, UI) | Differentiator |
|---|---|---|---|---|
| F1 | Predict daily fire risk across a forest region | Spatio-temporal features, class imbalance | FIRMS + weather + DEM grid, LightGBM, risk heatmap | SHAP reason per cell ("dry + steep + wind") |
| F2 | Simulate how a fire will spread in the next 6 to 24 hours | Physics plus data | DEM + fuel + wind, cellular automaton, compared against a U-Net on Next Day Wildfire Spread; playback map | Hybrid: ML corrects the physics sim, with an error map |
| F3 | Place limited crews and water to protect villages and roads | Optimisation under uncertainty | Sim outputs, OR-Tools routing or coverage, map with plan | Plans scored by running the sim many times (Monte Carlo) |
| F4 | Autonomous drone or agent team to scout and contain fires | Multi-agent decisions | simfire / grid env, PettingZoo + PPO or rule agents, live playback | Show agents vs no agents: area saved |
| F5 | Early smoke detection from tower or phone cameras | Small smoke, false alarms (fog in Ooty) | D-Fire, YOLO nano, alert panel | Fog vs smoke false-alarm handling, calibrated thresholds |

### Mission 02, Echoes of the Wild

| # | Problem statement | Core challenge | Architecture | Differentiator |
|---|---|---|---|---|
| W1 | Identify species from camera-trap images | Empty frames, night IR, rare species | MegaDetector, then SpeciesNet/BioCLIP 2 on crops, results table | Crop-then-classify, India filter, confidence per box |
| W2 | Identify species from field audio | Noise, overlapping calls | BirdNET/Perch 2.0 embeddings + linear head, spectrogram UI | Detections plotted over time per site |
| W3 | Fuse camera and audio evidence per site | Time alignment, different labels | Per-site, per-hour late fusion of both streams, biodiversity index | Agreement score: "seen and heard" |
| W4 | Flag unknown or rare species | Open-set recognition | Embeddings + energy or kNN threshold, "unknown" queue, clustering | Unknowns grouped for a ranger to label, active learning loop |
| W5 | Explain each prediction to a ranger | XAI for images and audio | Grad-CAM on image and spectrogram, BioCLIP concept words | One-click "why" panel per detection |

## C5. Rule-safe prep before 1:30 PM

Allowed now (tools, data, weights):

- [ ] One conda or venv per mission with: `torch torchvision torchaudio lightgbm xgboost shap scikit-learn rasterio rioxarray xarray zarr geopandas folium pydeck streamlit gradio fastapi uvicorn ortools segmentation-models-pytorch` and `PytorchWildlife speciesnet birdnet_analyzer open_clip_torch opensoundscape librosa grad-cam captum laion-clap`
- [ ] Cache weights: MegaDetector MDV6-mit-yolov9-c, SpeciesNet, BioCLIP 2, BirdNET, Perch 2.0 (or its ONNX copy), DINOv2 ViT-S/14, CLAP
- [ ] Download small data: UCI Forest Fires, Next Day Wildfire Spread (1.58 GB), D-Fire, ESC-50, a small LILA set (ENA24 or Missouri), FIRMS CSV for Tamil Nadu
- [ ] `ollama pull qwen2.5-coder:7b` and one vision model
- [ ] Offline docs: library docs saved locally
- [ ] Empty repo, `.gitignore`, README skeleton, this disclosure log

Not allowed: project code, models trained for the problem, or a ready-made app. Keep to environments, data and weights.

## C6. Hour-12 twist playbook

| Likely twist | How we absorb it |
|---|---|
| Wind or weather shifts mid-simulation | Simulation takes wind as a live parameter; re-run from the current state |
| Noisy or drifted data (sensor noise, night images, rain audio) | Augmentation switch, confidence recalibration, show before and after metrics |
| New, unseen species injected | Open-set threshold already outputs "unknown"; add a few-shot class from 5 examples with BioCLIP or Perch embeddings |
| Explainability audit | Grad-CAM and SHAP panels already wired |
| Latency or edge limit | Switch to compact models (MDV6-c, YOLO nano), ONNX export |
| New region (for example the Nilgiris) | Region-agnostic pipeline: swap the DEM, FIRMS and species filter |

Architecture rule: every stage is a swappable function behind one FastAPI endpoint each (`/detect`, `/classify`, `/risk`, `/simulate`, `/plan`), so a twist changes one module, not the app.

## C7. Attribution and disclosure log

Pre-filled with everything this bank recommends. At the venue, delete the rows we don't use, fill "Added by" and "Time" when someone starts using an item, and add anything new. Submit this table with the project.

| # | Type | Name and version | Source | Licence | What we use it for | Mission | Added by | Time |
|---|---|---|---|---|---|---|---|---|
| 1 | Dataset | UCI Forest Fires | archive.ics.uci.edu/dataset/162/forest+fires | CC BY 4.0 (check) | Fire risk baseline | 01 | | |
| 2 | Dataset | Next Day Wildfire Spread (zarr copy) | huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread | Not stated, open sources (check) | Next-day spread model | 01 | | |
| 3 | Dataset | WildfireSpreadTS v1.0 | zenodo.org/records/8006177 | CC BY 4.0 | Spread time series (only if pre-downloaded) | 01 | | |
| 4 | Dataset | D-Fire | gaiasd.github.io/DFireDataset | (check) | Smoke and fire detection | 01 | | |
| 5 | Dataset | NASA FIRMS active fires (MODIS/VIIRS) | firms.modaps.eosdis.nasa.gov/download/ | NASA open data | Real fire history, India map | 01 | | |
| 6 | Dataset | Copernicus DEM GLO-30 or SRTM | Copernicus / OpenTopography | Free, attribution (check) | Slope and aspect | 01 | | |
| 7 | Dataset | ERA5 reanalysis | Copernicus Climate Data Store | Copernicus licence (check) | Wind and weather | 01 | | |
| 8 | Dataset | ESA WorldCover 10 m | ESA WorldCover | CC BY 4.0 (check) | Fuel map | 01 | | |
| 9 | Model | Prithvi-EO-2.0-300M-BurnScars | huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars | Apache-2.0 | Burn-scar segmentation | 01 | | |
| 10 | Library | simfire + simharness (MITRE) | pypi.org/project/simfire ; github.com/mitrefireline/simharness | (check) | Fire spread sim, RL env | 01 | | |
| 11 | Library | pyretechnics / pyrothermel | pypi.org/project/pyretechnics ; pypi.org/project/pyrothermel | (check) | Rothermel fire behaviour | 01 | | |
| 12 | Library | Google OR-Tools | pip install ortools | Apache-2.0 | Crew and tanker routing | 01 | | |
| 13 | Library | PettingZoo + Stable-Baselines3 | pip install pettingzoo stable-baselines3 | MIT | Multi-agent RL | 01 | | |
| 14 | Library | LightGBM / XGBoost + SHAP | pip install lightgbm xgboost shap | MIT / Apache-2.0 / MIT | Risk model and explanations | 01 | | |
| 15 | Library | segmentation-models-pytorch | pip install segmentation-models-pytorch | MIT | U-Net for spread | 01 | | |
| 16 | Library | rasterio, rioxarray, xarray, geopandas | pip | BSD-type (check) | Terrain and raster handling | 01 | | |
| 17 | Model / library | Ultralytics YOLO nano | pip install ultralytics | AGPL-3.0 | Smoke detector fine-tune | 01 | | |
| 18 | Dataset | LILA BC camera traps (ENA24, Missouri, Snapshot Kruger) | lila.science / source.coop/agentmorris/lila-wildlife | CDLA-Permissive | Detection and species tests | 02 | | |
| 19 | Dataset | ESC-50 | github.com/karolpiczak/ESC-50 | CC BY-NC (check) | Audio baseline | 02 | | |
| 20 | Dataset | iNatSounds | github.com/visipedia/inat_sounds | Research use | Audio species, open-set tests | 02 | | |
| 21 | Dataset | SSW60 | github.com/visipedia/ssw60 | Research use only | Image + audio + video fusion (only if pre-downloaded) | 02 | | |
| 22 | Dataset | Xeno-canto recordings | xeno-canto.org | Per recording CC (check each) | Indian bird calls | 02 | | |
| 23 | Model | MegaDetector MDV6-mit-yolov9-c (via PytorchWildlife) | pypi.org/project/PytorchWildlife | MIT | Animal, person, vehicle boxes | 02 | | |
| 24 | Model | SpeciesNet | github.com/google/cameratrapai | Apache-2.0 | Species from camera traps, India filter | 02 | | |
| 25 | Model | BioCLIP 2 | huggingface.co/imageomics/bioclip-2 | MIT | Zero-shot species, concept words | 02 | | |
| 26 | Model | BirdNET (2.4 or 3.0) | pypi.org/project/birdnet-analyzer | 3.0 Apache-2.0; 2.4 CC BY-NC-SA 4.0; code MIT | Bird calls | 02 | | |
| 27 | Model | Perch 2.0 | kaggle.com/models/google/bird-vocalization-classifier (perch_v2) | (check) | Audio embeddings, few-shot | 02 | | |
| 28 | Model | DINOv2 ViT-S/14 | Meta DINOv2 | Apache-2.0 | Self-supervised image embeddings | 02 | | |
| 29 | Model | LAION CLAP | pip install laion-clap | (check) | Zero-shot audio by text | 02 | | |
| 30 | Library | opensoundscape, librosa, torchaudio | pip | MIT / ISC / BSD (check) | Spectrograms, audio training | 02 | | |
| 31 | Library | pytorch-grad-cam, Captum | pip install grad-cam captum | MIT / BSD | Explanations | 02 | | |
| 32 | Library | open_clip | pip install open_clip_torch | MIT | Loading BioCLIP 2 | 02 | | |
| 33 | Library | Streamlit / Gradio / FastAPI / pydeck / folium | pip | Apache-2.0 / Apache-2.0 / MIT / Apache-2.0 / MIT | Demo app and maps | Both | | |
| 34 | AI tool | Claude Code / GitHub Copilot / Cursor | vendor sites | Commercial terms | Coding help | Both | | |
| 35 | AI tool | Ollama + qwen2.5-coder:7b | ollama.com | Ollama MIT; model licence (check) | Offline coding help | Both | | |
| 36 | AI tool | Hugging Face MCP, gis-mcp, gdal-mcp | huggingface.co/docs/hub/hf-mcp-server ; pypi gis-mcp ; pypi gdal-mcp | (check) | Agent tools | Both | | |
| 37 | | | | | | | | |
| 38 | | | | | | | | |
| 39 | | | | | | | | |

## D. What to do in the first 30 minutes after the mission is revealed

1. Read the problem statement twice. Underline the evaluation criteria and the submission format.
2. Pick the matching problem blueprint (F1 to F5 or W1 to W5) and cut it to what fits in 10 hours.
3. Split the team: one on data, one on model, one on the UI and API, one on the pitch, the disclosure log and the hour-12 slot.
4. Get the dumbest end-to-end version working by hour 4 (data in, prediction out, shown on screen). Improve only after that.
5. Freeze features at hour 18. Use the rest for the demo, the slides and the disclosure log.

*End of document.*
