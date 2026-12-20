# Solution Approach (Concrete, Final): Mission 01 "The Fireline"

Team 0TY141. Written 20 Dec 2026. This is a technical design proposal for [`PROBLEM_STATEMENT_CONCRETE_FINAL.md`](PROBLEM_STATEMENT_CONCRETE_FINAL.md), not a claim that every planned stage is implemented. Current measured scope and results are summarized in [`../../PROJECT_OVERVIEW.md`](../../PROJECT_OVERVIEW.md). Working title: **Fireline Copilot**.

## Claim

We measure how far fire risk and spread models transfer to an unseen forest, flag where they cannot be trusted, and place crews so the plan stays good when the forecast is wrong. The three parts feed each other: the trust flag from Stage 2 changes the plan in Stage 4.

## Flow

```
INPUT
  6 forest patches (about 100 km box each), one is Nilgiris
  Static:  terrain (GLO-30), land cover (WorldCover), roads/settlements/water (OSM)
  Dynamic: weather (Open-Meteo), fire danger indices (FWI, computed by us)
  Labels:  fire detections (FIRMS VIIRS 375 m), burned area (MCD64A1), NDWS

STAGE 1  RISK   where will fire start?
  LightGBM classifier + SHAP
  Leave-one-biome-out split, never random
  Add 10/25/100% of local labels, plot recovery curve
  -> ignition probability per cell, transfer gap per patch

STAGE 2  TRUST  can we believe it here?
  Temperature scaling, then split conformal prediction
  -> calibrated probability, prediction set with stated error rate
  -> "untrusted" flag where calibration or coverage fails

STAGE 3  SPREAD where will an active fire go in 6 to 24 h?
  Rothermel-style cellular automaton (wind, slope, fuel), Monte Carlo wind ensemble
  U-Net residual: logit(p) = logit(p_CA) + f(x)
  Check on NDWS and a FIRMS replay
  -> spread probability map and scenario samples

STAGE 4  DISPATCH where do crews wait?
  Two-stage CVaR mixed-integer program, OR-Tools
  Build plan on CA scenarios, score on U-Net and FIRMS replay
  If Stage 2 says "untrusted", widen the scenario set
  -> crew positions and routes

STAGE 5  AGENT + MAP
  Tool-calling agent calls Stages 1 to 4 and explains the numbers it got
  FastAPI (one endpoint per stage) + Streamlit/pydeck map
  -> plan an officer can read

OUTPUT
  Transfer-gap table, label curve, coverage table, loss vs baselines
```

## Data

| Source | Use | Note |
| --- | --- | --- |
| NASA FIRMS VIIRS 375 m | Ignition labels | Type 0, not low confidence. Includes crop and clearing burns. Key `FIRMS_MAP_KEY` in `.env`. |
| Open-Meteo archive | Daily weather | Default model. The `era5_land` model returned null wind, rain and ET0, so it is not used. |
| FWI | Fire danger | Computed by us in `app/data/fwi.py`. |
| Copernicus GLO-30 | Elevation, slope, aspect | |
| ESA WorldCover 2021 v200 | Fuel and land class | |
| OpenStreetMap (Geofabrik) | Roads, settlements, water | Completeness differs by country. |
| Global Fire Atlas | Fit spread speed per land class | |
| NDWS (Kaggle) | U-Net pretraining | US data, temperate and boreal bias, no tropical forest. Stated next to every spread result. |
| MCD64A1 | Spread labels (500 m, noisy) | Needs Earthdata login, `TODO: confirm`. |

### Patches

| Patch | Biome | Box (S, N, W, E) | CRS | FIRMS country |
| --- | --- | --- | --- | --- |
| nilgiris | Mountain tropical moist deciduous | 11.10, 12.00, 76.00, 77.20 | EPSG:32643 | India |
| kutai | Tropical evergreen, Borneo | -0.08, 0.82, 116.82, 117.72 | EPSG:32650 | Indonesia |
| simlipal | Tropical deciduous, Odisha | 21.38, 22.28, 85.85, 86.82 | EPSG:32645 | India |
| blue_mountains | Temperate, NSW | -34.07, -33.17, 149.92, 151.00 | EPSG:32756 | Australia |
| wood_buffalo | Boreal conifer, Alberta/NWT | 58.93, 59.83, -113.87, -112.10 | EPSG:32612 | Canada |
| kumaon | Himalayan foothills, Uttarakhand | 29.15, 30.05, 79.18, 80.22 | EPSG:32644 | India |

Biome labels are our choice: one 100 km box stands in for one biome. Code in `app/data/patches.py`.

FIRMS cell-days 2012 to 2025: nilgiris 6,680; kutai 16,711; simlipal 15,585; blue_mountains 17,124; wood_buffalo 20,190; kumaon 39,535. All pass the data gate (500, `TODO: confirm`). Years are episodic: Wood Buffalo had 13,269 in 2023, Blue Mountains 11,254 in 2019, so a calendar-year split fails for both. Blue Mountains uses fire year 1 Jul to 30 Jun.

### Unified grid

One `xarray.Dataset` per patch. Dims: `y, x` at 100 m, `yc, xc` at 1 km, `time` daily. Statics: `dem, slope, aspect, worldcover, dist_road_km, dist_settlement_km, dist_water_km`. Dailies: `weather, ffmc, dmc, dc, isi, bui, fwi`. Labels: `fire_day, burn_date`. File format NetCDF or Zarr, `TODO: confirm`. Data folder set by `FIRELINE_DATA`.

## Stage details

### Stage 1: risk

- Model: LightGBM with SHAP. Baselines: FWI-threshold logistic regression, climatology (in-biome only).
- Negatives sampled 20:1 with weights (`TODO: confirm`), with a per-patch cap.
- Biome name, latitude and longitude are never features.
- Ablation: FWI, then add terrain, then land cover, then OSM. Run with and without per-patch FWI standardisation.
- Metrics: PR-AUC, Brier score, expected calibration error.

### Splits

| Split | Train | Validate | Test |
| --- | --- | --- | --- |
| In-biome | 2012-2020 | 2021-2022 | 2023-2025, pooled |
| Leave-one-biome-out (6 folds) | Five patches | Pooled over training patches, never per patch | Held-out patch, all years and 2023-2025 |
| Nilgiris only | Nilgiris | Nilgiris | Nilgiris |

Transfer gap is in-biome minus leave-one-biome-out. Test years are never used for scalers or conformal quantiles. CA calibration is refit per fold on training patches only.

### Stage 2: trust

- Temperature scaling on the validation set, then split conformal on a held-out calibration set.
- Target coverage 90%. Report observed coverage per held-out patch.
- Exchangeability breaks on a new biome, so under-coverage there is expected. It is a result to report, not a bug.
- The flag also fires for inputs outside the training range (shift flag).
- Reference: arXiv:2603.22331 (abstract only, read in full before citing).

### Stage 3: spread

- **Physics (CA).** NumPy cellular automaton. Slope factor `tan^2(theta)`, wind power law, base rate per WorldCover class fitted to Global Fire Atlas. Fit error reported per class. Wind ensemble gives Monte Carlo scenarios.
- **Residual U-Net.** Pretrained on NDWS. Channels: elevation, wind speed and direction, min and max temperature, humidity, precipitation, previous fire mask, `p_CA`. Dropped: PDSI, ERC, population, NDVI. 64x64 tiles fit 8 GB VRAM. Train on Kaggle or the RTX 5060.
- **Open checks.** NDWS humidity (specific?) and temperature (Kelvin?) against Open-Meteo relative humidity and degrees C, `TODO: confirm`. Tolerance window for MCD64A1 labels, `TODO: confirm`. Prior clamp `[1e-4, 1-1e-4]` before the logit.
- **Baselines.** Persistence, CA alone, U-Net alone. Fallback if the U-Net does not help: report CA alone.
- **Label-efficiency curve.** 10%, 25%, 100% of NDWS.
- **Unit tests.** No wind gives isotropic spread. Upslope is faster. Non-burnable cells never burn. A crew cell blocks spread.

### Stage 4: dispatch

- Two-stage stochastic program. First stage: crew positions. Second stage: loss per scenario. Objective: CVaR (Rockafellar-Uryasev, linear) over K = 30 to 50 CA scenarios, solved in OR-Tools CP-SAT.
- The plan is then re-scored in the nonlinear simulator and on the U-Net and FIRMS replay, so the in-sample and out-of-sample gap is visible.
- Baselines: do nothing, greedy nearest, static hotspot.
- Metrics: expected loss, CVaR, value of the stochastic solution, tail loss.
- Sensitivity: plus or minus 20% on CA parameters.
- When the trust flag is raised, add worst-case scenarios.
- Crew numbers and speeds are assumed (no data), stated in every result.

### Stage 5: agent and interface

- Planned FastAPI endpoints `/risk`, `/simulate`, `/plan`, `/agent`. See [`../../PROJECT_OVERVIEW.md`](../../PROJECT_OVERVIEW.md) for the current implementation distinction.
- Tool-calling agent. It reports only numbers a tool returned. LLM model ID `TODO: confirm`. Key `OPENROUTER_API_KEY` in `.env`.
- Streamlit with pydeck map.
- "Multi-agent" here means an LLM orchestrator with tool agents (risk, spread, crew). It does not mean multi-agent reinforcement learning ([DECISIONS.md](../rules/DECISIONS.md)).

## What is new, and what is not

| # | Novelty | How we show it |
| --- | --- | --- |
| N1 | Physics-residual spread, `logit(p) = logit(p_CA) + f(x)` | Label-efficiency curve on NDWS |
| N2 | Temperature scaling plus split conformal as an "untrusted" flag under biome shift | ECE and coverage per held-out patch |
| N3 | CVaR two-stage MIP over K spread scenarios | VSS and tail loss against baselines |
| N4 | Optimise on CA scenarios, score on U-Net and FIRMS replay | In-sample vs out-of-sample gap |
| N5 | Rothermel-style slope and wind terms with base rate per WorldCover class | Fit error per class |

Not new: the LLM agent, SHAP, the word "multi-agent". The prior-work survey ([PRIOR_WORK.md](../../research/PRIOR_WORK.md)) found no single work that combines measured cross-biome transfer, an untrusted flag and robust crew placement. This is from abstracts only.

## Build order

1. Venv, fetch, OSM, grid, FWI test.
2. Data gate and unit check.
3. Labels and risk model, baselines first.
4. CA and its calibration.
5. Residual U-Net (Kaggle or RTX 5060).
6. CVaR placement and the N4 evaluation.
7. One evaluation script that produces every table.
8. API, agent, UI.

Freeze rule: finish the baseline of each stage before upgrading it. Cut rule: if datasets for all six patches are not done by Sunday 20 Dec noon, drop to four patches.

### Module map

| Module | Status |
| --- | --- |
| `app/config.py`, `app/data/{fetch,osm,grid,fwi,patches,firms_check,fetch_patches}.py` | Built |
| `tests/test_fwi.py`, `tests/test_patches.py` | Built |
| `app/data/dataset.py`, `app/data/labels.py`, `app/data/fetch_extra.py` | To do |
| `app/risk/model.py`, `app/eval/lobo.py` | To do |
| `app/spread/{ca,calibrate,unet}.py` | To do |
| `app/crew/cvar.py` | To do |
| `app/agent/`, `app/api/`, `ui/`, `app/eval/` | To do |

## Time plan

Hour 0 is 4 AM Sunday 20 Dec. Submission Tuesday night, about hour 64 to 68, exact time `TODO: confirm`. Day-by-day schedule in [TIMELINE.md](../planning/TIMELINE.md).

| Hours | Person A (data and ML) | Person B (CA, optimiser, UI) |
| --- | --- | --- |
| 0-4 | FIRMS check, fetch | CA core and tests |
| 4-12 | xarray datasets | CA calibration |
| 12-20 | LightGBM leave-one-biome-out | CVaR |
| 20-32 | NDWS pretrain, MCD64A1, U-Net folds | N4 evaluation harness |
| 32-40 | Calibration, conformal, transfer tables | Agent and Streamlit |
| 40-48 | Freeze | Demo, backup, submission |

## Risks and limitations

- One box per biome is one sample of that biome. Findings do not generalise to all of a biome.
- FIRMS includes crop and land-clearing fires (Odisha, Borneo), so labels are not all wildfires.
- Peat and crown fires are not in the CA.
- Reanalysis weather at 9 to 25 km hides mountain wind.
- OSM completeness differs between countries.
- Season windows are a modelling choice.
- Conformal exchangeability breaks on a held-out biome. We test and report it.
- Dispatch scored on the same scenario family it was built on would be unfair. A separate simulator and replay are needed.
- Crew numbers and speeds are assumed.
- The 0.997 vs 0.62 figure (arXiv:2511.11680) is unverified.
- Papers cited are abstract-only until read in full: arXiv 2603.22331, 2609.34602, 2606.11676, 2605.04510.

Also record observations in [FINDINGS.md](../../research/FINDINGS.md) and weaknesses in [LIMITATIONS.md](../../research/LIMITATIONS.md). Tools, datasets and libraries are listed in [DISCLOSURE.md](DISCLOSURE.md) and [DEPENDENCIES.md](../reference/DEPENDENCIES.md).
