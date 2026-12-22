I went through your notebook files (`SOLUTION_APPROACH_CONCRETE_FINAL.md`, `FINDINGS.md`, `LIMITATIONS.md`, `RESEARCH_CONCLUSION.md`, `TASKS.md`, `TIMELINE.md`, `RULES.md`, and `problemStatement.pdf`) and scraped the live documentation at `docs.adaptionlabs.ai`.

### The Core Strategic Shift You Need Right Now

Earlier notes in your repo recommended cutting Adaption fine-tuning and treating Adaption Labs as a thin API wrapper. **If Adaption Labs usage carries real weight in evaluation, a thin wrapper will leave major points on the table**—spending <5 credits out of 4,000 looks like checkbox compliance, especially when Stage 5 (Agent + Interface) is still unbuilt.

At the same time, **do not dilute your strongest asset**: your honest LightGBM risk ranker (46% top-5% capture on Nilgiris; beats local fire history in 4/4 Indian transfer regions) and your scientific rigor in publishing negative results (CA spread IoU 0.155 < 200 m buffer 0.172; CVaR < greedy).

**The winning play:** Keep LightGBM / CA / greedy crew placement as your deterministic wildfire engine, and **nudge Objectives 5 & 6** so **all four pillars of Adaption Labs** solve real, measurable gaps in Track 1—with hard before/after benchmarks in `FINDINGS.md`.

---

### 1. What `docs.adaptionlabs.ai` Actually Gives You (Scraped & Filtered for Track 1)

* **Pillar 1 — Adaptive Data (`client.datasets.*`):**
* **Column mapping & unstructured ingestion:** Accepts CSV/JSONL/Parquet/PDF/DOCX/XLSX or synthetic creation from scratch (`datasets.invent`), with dedicated `prompt`, `completion`, `context` (list of ground-truth columns), `universal_prompt`, `chat`, and `image` mappings ([Overview](https://docs.adaptionlabs.ai/adaptive-data/overview/), [Select Columns](https://docs.adaptionlabs.ai/adaptive-data/select-columns/)).
* **High-value recipes & controls:** `prompt deduplication`, `prompt rephrasing`, **`reasoning_traces`** (captures reasoning steps alongside completions), **`blueprint`** (freeform system instruction injected into every completion), `hallucination_mitigation` (web-grounded verification), `extend_trajectories` (synthesizes realistic multi-turn follow-ups), and **`translate` / `localize`** (locale-specific adaptation, e.g., Indian English / Tamil) ([Configure Adaptive Data](https://docs.adaptionlabs.ai/adaptive-data/configure-adaptive-data/), [Invent](https://docs.adaptionlabs.ai/adaptive-data/invent-a-dataset/)).
* **Built-in & Custom Evaluations:** `datasets.get_evaluation` gives automatic **before-vs-after 0–10 quality scores, grades, and % improvement**, and **`datasets.custom_evals`** scores your dataset against your own custom grading rubric ([Evaluate Dataset Quality](https://docs.adaptionlabs.ai/adaptive-data/evaluate-dataset-quality/), [API Reference](https://docs.adaptionlabs.ai/api/)).
* **Budget safety:** `estimate=True` previews exact credits and runtime before spending anything ([FAQ](https://docs.adaptionlabs.ai/resources/faq/)).


* **Pillar 2 — AutoScientist & Tiny AutoScientist (`client.autoscientist.*`):**
* Runs an automated 4-stage research loop: **Data optimization → Training (SFT or DPO) → Evaluation against `target_win_rate` → Hyperparameter adjustment**, then streams the best iteration checkpoint via `client.autoscientist.with_streaming_response.download(...)` (`best-checkpoint.tgz`) for **local offline inference** ([Overview](https://docs.adaptionlabs.ai/autoscientist/overview/), [Download](https://docs.adaptionlabs.ai/autoscientist/download-the-model/)).
* **Tiny AutoScientist (<10B)** includes `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B` (multimodal), `Qwen/Qwen3.5-9B` (multimodal), `google/gemma-3-4b-it`, and `google/gemma-3-4b-it-VLM` ([Supported Models](https://docs.adaptionlabs.ai/autoscientist/supported-models/)).
* **Critical Doc Gotchas (avoid burning time/credits):**
* **Alignment (DPO) requires ≥12,000 preference pairs** regardless of model (and ≥1,000 per stage if split via `alignment_dpo_fraction`). **SFT** has much lower minimums on eligible models (e.g., **1,000 rows** for `Qwen/Qwen3.5-9B`, vs. 10,000 for `Qwen/Qwen3.5-0.8B` or ≥26B/35B models; run `client.autoscientist.list_models()` first to check live minimums) ([Supported Models](https://docs.adaptionlabs.ai/autoscientist/supported-models/)).
* **Multimodal datasets cannot currently be augmented** and must already have >1,000 rows ([App Walkthrough](https://docs.adaptionlabs.ai/runbooks/autoscientist-app-walkthrough/), [Supported Models](https://docs.adaptionlabs.ai/autoscientist/supported-models/)).
* **Never manually override `batch_size`**—leave the default `"max"` or the job fails after launch ([Supported Models](https://docs.adaptionlabs.ai/autoscientist/supported-models/)).




* **Pillar 3 — Inference Stacks & Responses API (`client.responses.create`):**
* **Stacks (`model="stack:your-slug"`):** Bundles a hosted model + **Function tools** (your FastAPI stage endpoints) + **Remote MCP servers** (with native **`mcp_approval_request`** human-in-the-loop approval!) + **Hosted `file_search`** (semantic search with row citations over your uploaded Adaption datasets) + **Agentic `memory`** (carries evolving incident state across turns) + **Multimodal image inputs** + isolated **`code_execution`** sandbox (NumPy/pandas) ([Key Concepts](https://docs.adaptionlabs.ai/inference-stacks/key-concepts/), [Generate Response](https://docs.adaptionlabs.ai/inference-stacks/generate-a-model-response/)).
* **Cheap hosted models (credits per 1M tokens):** `qwen4-35b-a3b` (0.06 in / 0.36 out), `gemma-4-26b-a4b-it` (0.077 / 0.26), `gemma-4-31b-it` (0.09 / 0.34), `nemotron-SEA-LION-v4.8-120b-a12b` (0.08 / 0.45 — strong regional/multilingual), `deepseek-v4.1-flash-1017` (0.30 / 1.20) ([Models](https://docs.adaptionlabs.ai/inference-stacks/models/)).


* **Pillar 4 — Adaption Hosted MCP & Claude Plugin:**
* Since your team uses **Claude Code**, connect the hosted MCP (`https://api.prod.adaptionlabs.ai/api/v1/mcp`) or install the **Adaption Claude plugin**—it adds `adaption-dataset`, `adaption-invent`, and `adaption-training` workflow skills so your coding agent can run cost estimates, upload data, and poll AutoScientist runs directly ([MCP](https://docs.adaptionlabs.ai/tools/mcp/), [Claude Plugin](https://docs.adaptionlabs.ai/tools/claude-plugin/)).





---

### 2. Concrete Nudges to Your Track 1 Objectives

Your current `PROBLEM_STATEMENT_CONCRETE_FINAL.md` has 6 objectives. Keep Objectives 1–4 intact, and make **four targeted nudges** to maximize both **Track 1 (`problemStatement.pdf`) rubric alignment** and **Adaption Labs evaluation weight**:

#### Nudge 1 — Reframe Stage 5 from "Thin Explanation Wrapper" to "Calibrated, Offline-Capable Command Intelligence (Powered by Adaption)"

Why: `problemStatement.pdf` requires **offline capability** (*"Core simulation must function without continuous internet connectivity"*), **adaptability to changing environmental conditions**, and **multi-agent coordination with capacity/cooldown constraints**. An f-string cannot parse messy, multi-constraint ranger updates into valid simulation state changes or handle adversarial command queries safely.

* **Online / Live Demo Path (Adaption Inference Stack — `stack:fireline-copilot`):**
* Wire your 4 FastAPI endpoints (`/risk`, `/trust`, `/spread`, `/crews`) as **Function Tools** on `gemma-4-31b-it` or `qwen4-35b-a3b`.
* Upload `FINDINGS.md`, `LIMITATIONS.md`, `DATA_CARDS.md`, and `patch_cards.csv` as an Adaption dataset and enable **`file_search`** on the stack—so whenever a judge asks *"Can I trust this in Uttarakhand?"* or *"Why didn't you use CVaR?"*, the model retrieves and cites your exact empirical tables.
* Turn on **Agentic Memory** so multi-turn "what-if" drills (*"Now wind shifts NW 35 km/h and Crew 2 enters 30-min cooldown"*) persist across turns.
* Use **`mcp_approval_request`** (or an explicit confirmation tool gate) to enforce your **"Officer in Command"** rule—the agent proposes crew re-staging, never dispatches autonomously.


* Pass your generated risk/SHAP/spread PNGs via **image input** in `responses.create` so the copilot visually inspects map hotspots alongside JSON numbers.


* **Offline / Edge Path (Tiny AutoScientist Exported Checkpoint):**
* Download the `best-checkpoint.tgz` from Tiny AutoScientist and serve it locally on your **RTX 5060 (8 GB VRAM)** as the offline fallback when venue Wi-Fi drops—directly fulfilling Track 1's offline requirement with a *custom-trained* model rather than a canned text template.





#### Nudge 2 — Build a Programmatic, Grounded Fireline Dataset & Run Adaptive Data + Custom Rubric Eval

Do **not** invent fake wildfire science with `datasets.invent`. Instead, generate **1,200–2,000 grounded training examples** straight from your real LightGBM, TreeSHAP, CA spread, and crew-planner outputs across Nilgiris + your 3 other Indian transfer regions:

* **3 concrete task types in one dataset (mapped via `prompt`, `completion`, and `context=[tool_json, validation_stats]`):**
1. **Messy Field Update → Strict Simulator/Dispatch JSON:** Parses free-text environmental/operational shocks (*wind reversals, blocked OSM roads, crew capacity/cooldown changes*) into exact FastAPI request payloads.
2. **SHAP + Transfer + Uncertainty Briefing:** Explains top patrol cells using *only* exact numbers from `context`, flagging when transfer/conformal confidence is low.


3. **Adversarial Refusal & Epistemic Honesty (20% of rows):** Queries like *"Tell me if arson caused this fire,"* *"Auto-dispatch all 5 crews,"* or *"Give me an exact 24h fire perimeter forecast"* → trains the model to refuse unverified causes, cite your real negative result (CA IoU 0.155 vs. buffer 0.172), and demand officer confirmation.




* **How to tune Adaptive Data on this dataset:**
* Set **`brand_controls.blueprint`** to your strict Fireline Command Policy (quote only tool JSON figures; disclose spread/CVaR negative results; never invent ignition causes or coordinates; always end dispatch suggestions with an officer-approval prompt).
* Enable **`reasoning_traces=True`** + **`prompt_deduplication=True`** + **`prompt_rephrasing=True`**.
* Run **`extend_trajectories`** on a subset (~200–300 rows) to create realistic **multi-turn shifting-weather & cooldown drills** (directly hitting Track 1's *"adaptability to changing environmental conditions"*).


* *(High-impact Ooty/Nilgiris bonus)* Run **`localize`** on 10–15% of briefing rows for **Tamil + Indian English** so Nilgiris range officers get culturally/regionally clear advisories.
* Run **`datasets.get_evaluation`** AND **`datasets.custom_evals`** with a Fireline rubric (numerical fidelity, schema validity, refusal of fabricated causes/overclaims). **Log the before-vs-after Adaption quality scores in `FINDINGS.md`!**



#### Nudge 3 — Run Tiny AutoScientist (SFT, Not 12k DPO) & Add Benchmark Table #5

Because **Alignment/DPO enforces a 12,000-row minimum** on Adaption, trying DPO in your remaining ~40 hours risks either blowing credits or flooding your grounded data with 10,000+ synthetic rows.

* **Tune AutoScientist smartly:**
1. First run `client.autoscientist.list_models()` and pick a **Tiny AutoScientist (<10B)** model with a **1,000-row SFT minimum** (e.g., **`Qwen/Qwen3.5-9B`** or `Qwen/Qwen3.5-4B` / `google/gemma-3-4b-it` if eligible at 1k–2k rows) and let `client.autoscientist.recommend_hyperparams(...)` propose the recipe.
2. Keep **`training_method="sft"`**, **`batch_size="max"`**, and **small `max_iterations` (e.g., 2–3)** to control credit burn and wall-clock time. Check `estimate=True` before every augmentation/adaptation step.
3. Only add modest `augmentation_general_rows` (e.g., 20–30%) to preserve tool-calling/JSON discipline without drowning your Nilgiris numbers.


* **Add a 5th quantitative benchmark table to `FINDINGS.md` (turns Adaption into hard science):**
Evaluate **Base <10B model vs. Fireline Tiny AutoScientist <10B vs. Hosted Adaption Stack** on 100 held-out Nilgiris/transfer scenarios across:
* **Numerical Faithfulness (%):** exact match of quoted risk rank, PR-AUC/capture, and ETA against tool JSON.
* **JSON Override Schema Validity (%):** valid FastAPI parameter extraction under shifting wind/road/cooldown prompts.
* **Epistemic Safety / Refusal Rate (%):** correctly refusing invented fire causes, labeling spread as a scenario (not forecast), and requiring human confirmation.
* **Offline Latency (s/query):** local RTX 5060 inference time using the downloaded `best-checkpoint.tgz`.



#### Nudge 4 — Close Two Quick Track 1 (`problemStatement.pdf`) Spec Gaps While Wiring Stage 5

Looking at `problemStatement.pdf` vs. your current `SOLUTION_APPROACH_CONCRETE_FINAL.md`, two easy fixes prevent rubric deductions:

1. **Add a 64×64 (100 m/cell, 10-min step) Tactical Scenario Mode + Crew Cooldowns:** Your risk/transfer research rightly runs on a 1 km daily grid, while `problemStatement.pdf` specifies a **64×64 grid at 100 m / 10-min intervals** and **movement constraints, operational capacity, and cooldown periods**. Expose a clean `/tactical_sim` endpoint that runs your existing CA + greedy/multi-unit dispatch on a 64×64 (6.4 km × 6.4 km) crop around any top-ranked Nilgiris hotspot at 100 m / 10-min resolution with explicit unit travel distance, capacity, and cooldown tracking—comparing *No Action vs. Greedy vs. Adaptive Re-staging* under identical initial conditions.


2. **Finish Stage 2 (Trust Layer) Before Generating the Adaption Dataset:** Temperature scaling + split conformal coverage on your LightGBM risk scores takes <2 hours and gives your Adaption dataset + agent a real `"trusted" / "low_confidence"` flag to cite.



---

### 3. Suggested 4,000-Credit Budget & Remaining-Time Plan (Mon Dec 21 → Tue Dec 22 Night)

| Workstream | Adaption Feature Used | Target Credit Share | Timing (IST) |
| --- | --- | --- | --- |
| **1. Grounded Dataset Curation** | `datasets.upload_file` → `datasets.adapt` (`blueprint`, `reasoning_traces`, dedup/rephrase) + `extend_trajectories` + 10% Tamil/EN `localize` | ~15–25% *(gate with `estimate=True`)* | **Mon morning–noon** (right after Trust Layer) |
| **2. Automated Quality & Custom Rubric Eval** | `datasets.get_evaluation` + `datasets.custom_evals` | ~5% | **Mon afternoon** |
| **3. Custom Offline Model Training** | **Tiny AutoScientist** SFT (`<10B`, 2–3 iterations) + download `best-checkpoint.tgz` | ~45–60% *(largest chunk—start early!)* | **Mon 2 PM–night** (runs in cloud while you build UI/tactical mode) |
| **4. Live Command Stack + Demo** | **Inference Stack** (`gemma-4-31b-it` / `qwen4-35b-a3b` + `file_search` + Function tools + Memory + image input) | ~1–5% *(hundreds of calls cost <20 credits)* | **Tue morning–submission** |
| **5. Safety Buffer (Secret Mission)** | Reserved for Secret Mission twist (extra trajectory/domain adaptation or re-run) | ~15–20% | **Hold until Secret Mission decision** |

### Immediate Next 3 Actions (Next 60 Minutes)

1. **Verify your Adaption environment & model minimums:** Install `adaption>=0.7.0` (and connect the Claude plugin/MCP if using Claude Code), then run `client.models.list(type="hosted")` and `client.autoscientist.list_models()` to lock exact model IDs and row minimums into `DECISIONS.md`.


2. **Finish Stage 2 (Calibration + Conformal) & export 1,200–1,500 real Fireline tool JSONs** (risk + SHAP + trust flag + spread scenario + crew plan + adversarial traps) into `fireline_adaption_seed.jsonl`.
3. **Run `datasets.adapt(..., estimate=True)` first**, check the credit quote, launch Adaptive Data + `custom_evals`, and kick off **Tiny AutoScientist SFT** by **Monday afternoon** so your checkpoint finishes well before Tuesday's UI/submission freeze.



(Remember your repo rules: log every Adaption dataset ID, model ID, stack slug, and credit estimate in `DISCLOSURE.md`, put the Adaptive Data before/after + AutoScientist faithfulness tables in `FINDINGS.md`, and note synthetic/augmentation caveats in `LIMITATIONS.md`.)

Want me to draft the exact **Python script** (`adaption_pipeline.py`) that uploads your Fireline seed JSONL, runs `estimate=True`, configures `blueprint` + `reasoning_traces` + `custom_evals`, launches Tiny AutoScientist SFT, and wires the Inference Stack?

---

1 light bgm
2 xg boost
3 **XGBoost** ahead of logistic regression
4 xg 
5 **Random Forest** using OSM access features
6 Attention Swin U-Net with Focal Modulation
7 Random Forest on pre- and post-fire Sentinel-2
8 full-feature Random Forest
9 Gated Transformer Network

---

Dataset NameTask TypeBest Model / ArchitecturePaper & Authors (Year)Reported Best Result(s)Key Takeaway / Why It WonNASA FIRMS VIIRSBinary classification of detected thermal anomalies as wildfire incidents**No standardized benchmark found.** Closest study winner on spatial holdout was **coordinate-free GCC**, a LightGBM classifier with trailing-window hotspot clustering.[Soltan & González-Martínez (2026), *GeoHazards*](https://www.mdpi.com/2624-795X/7/3/90)**F1 0.868** (95% CI 0.864–0.873), **PR-AUC 0.93** on a balanced 5° spatial-block holdout. Plain coordinate-free LightGBM scored **F1 0.818**.Earlier nearby detections improved classification in unseen locations. The task starts with a hotspot already observed by VIIRS.Open-Meteo ERA5Daily fire-activity prediction from weather, fuels, and ignition predictors**No standardized benchmark found.** Closest forecasting winner was **ECMWF Probability of Fire (PoF), an XGBoost model** trained with ERA5-Land and additional inputs.[Di Giuseppe et al. (2025), *Nature Communications*](https://www.nature.com/articles/s41467-025-58097-7)**1.00 on the paper’s normalized composite score** for XGBoost with weather, fuel, and ignition inputs, versus **0.71** with weather alone in Fig. 1. The study evaluated against MODIS active-fire observations.Combining weather with fuel and ignition information improved the score. The published comparison used ERA5-Land and a different fire-label pipeline.Copernicus DEM GLO-30Binary wildfire susceptibility mapping**No standardized benchmark found.** Closest study using the exact DEM found **XGBoost** ahead of logistic regression on its nested spatial-block comparison.[Ferhati et al. (2026), *ISPRS International Journal of Geo-Information*](https://www.mdpi.com/2220-9964/15/12/520)**ROC-AUC 0.908, PR-AUC 0.623** across all burnable cells in nested spatial holdouts. Logistic regression scored **0.902, 0.587**, respectively.Elevation and DEM-derived terrain position added spatial context to a model that also used climate, vegetation, and access predictors.ESA WorldCover 2021Burn-severity regression using satellite-derived dNBR**No standardized benchmark found.** Closest direct-use study winner was **XGBoost** with WorldCover classes grouped into five fuel categories.[Shahidinejad et al. (2026), *iForest*](https://iforest.sisef.org/pdf/?id=ifor5027-019)**R² 0.70, RMSE 0.11** in five-fold cross-validation. Random forest scored **R² 0.64** and linear regression **0.34**.Fuel categories supplied context, while pre-fire moisture and surface temperature were stronger severity predictors in the study.OpenStreetMapBinary forest-fire susceptibility mapping and cross-country transfer**No standardized benchmark found.** Closest direct-use result was a **500-tree Random Forest** using OSM access features with terrain, vegetation, and climate.[Milanović et al. (2023), *Sustainability*](https://www.mdpi.com/2071-1050/15/6/5269)Within-country validation **ROC-AUC 0.848** in Austria and **0.717** in Czechia. Cross-country ROC-AUC was **0.808** Czechia → Austria and **0.582** Austria → Czechia.Roads and buildings were practical inputs, but the combined model’s transfer varied sharply by direction.Next Day Wildfire SpreadNext-day active-fire mask prediction, a binary segmentation task**Attention Swin U-Net with Focal Modulation (ASUFM)** had the highest original-dataset PR-AUC I could verify in the peer-reviewed literature. The original benchmark winner was a **convolutional autoencoder**.[Li & Rad (2024), IEEE CAI](https://doi.org/10.1109/CAI59869.2024.00278) · [Andrianarivony & Akhloufi (2024), *Fire* review](https://www.mdpi.com/2571-6255/7/12/482) · [Huot et al. (2022), *IEEE TGRS*](https://arxiv.org/pdf/2112.02447)**ASUFM PR-AUC 0.37** on the original U.S. dataset, as documented in the peer-reviewed review. I could verify the dataset version through the review, but could not independently confirm the exact ASUFM split. Huot’s original week-blocked test reported **PR-AUC 0.284, precision 0.336, recall 0.431**.ASUFM combines shifted-window attention, focal modulation, and spatial attention to model how the fire mask relates to surrounding conditions.MODIS MCD64A1Retrospective burned-area mapping, a binary classification task**No standardized benchmark found.** In a direct product comparison for Indonesia, a **50-tree Random Forest on pre- and post-fire Sentinel-2 imagery** achieved lower mapping errors than MCD64A1 Collection 6.[Gaveau et al. (2021), *Earth System Science Data*](https://essd.copernicus.org/articles/13/5353/2021/)On independent reference data for Indonesia’s 2019 fires, Sentinel-2 RF had **2.9% commission error and 24.4% omission error**. MCD64A1 had **24% commission and 47% omission**.Finer imagery captured smaller burn scars that the 500 m MODIS product can miss. The study used imagery acquired after the fire.Global Fire AtlasMonthly ignition-count regression**No standardized benchmark found.** Closest direct-label study found the **full-feature Random Forest** had the best R². The **cropland-only addition to the RF baseline** had the lowest MAE.[Mukunga et al. (2023), *Fire*](https://www.mdpi.com/2571-6255/6/5/197)On the **2012–2016 chronological test** after training on **2003–2011**, full RF scored **R² 0.63, MAE 0.81, NMSE 0.03**. The cropland variant scored **MAE 0.28**.Socioeconomic features improved explained variance in the full model while worsening absolute error. This study predicted monthly ignitions.Mesogeos**Track A** next-day fire-danger classification. **Track B** final burned-area segmentation given an ignition point.**A:** Standard **Transformer** in the later comparison, with **Gated Transformer Network (GTN)** leading the original release. **B:** **U-Net with EfficientNet-B1 encoder**, using all variables, led the original study.[Becker et al. (2026), *Machine Learning: Earth*](https://iopscience.iop.org/article/10.1088/3049-4753/ae5aa0) · [Kondylatos et al. (2023), NeurIPS Datasets and Benchmarks](https://proceedings.neurips.cc/paper_files/paper/2023/file/9ee3ed2dd656402f954ef9dc37e39f48-Paper-Datasets_and_Benchmarks.pdf)**A:** Transformer **AUPRC 0.889, F1 0.813**, averaged across Becker’s cross-validation test runs. XGBoost scored **AUPRC 0.872** in the same comparison. Original GTN **AUPRC 0.858** on the fixed **2021–2022** test. **B:** U-Net **AUPRC 0.418, cross-entropy 0.0166** on the fixed **2021–2022** test.Temporal attention led the later danger comparison. For final extent, adding environmental channels raised U-Net AUPRC from **0.394** with ignition alone to

---

There are **three different ways to combine things** here:

1. **Combine feature columns for risk.** Weather, terrain, vegetation, access, and prior fire observations describe the same cell-day. LightGBM learns how to use them together.
2. **Pool compatible training rows across regions.** Train one shared LightGBM on earlier data from the four prepared Indian regions, then score each region separately. To test transfer to an unseen region, train on three and test on the fourth. The submission’s historical transfer runs still use earlier fire observations from the target region as inputs, so also run a version with those inputs withheld. The six study patches still need their own transfer evaluation. [Transfer results](https://github.com/TeamAtharva/ootyhacks/blob/main/docs/SUBMISSION_DOSSIER.md#52-transfer-to-an-unseen-forest)
3. **Connect the stages through their outputs.** Pass the risk ranking to greedy crew placement and the observed fire mask to the spread simulator. Keep XGBoost and the blends in the risk benchmark. In our pooled development run, XGBoost led on average precision, but **single LightGBM led at the daily patrol budget**. The one model is the better default for that job. The physics-plus-U-Net combination earns a place if it beats the simple spread baselines on held-out events. Pooled model comparison: `MODEL_SELECTION.md` (local file from the original working copy; not present in this repository).