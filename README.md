<div align="center">

# 🔥 Fireline / PS1 "The Blackout" — Team 0TY141

### A wildfire decision aid that keeps working when the data breaks

**OOTY Hacks, Mission 01 "The Fireline" · PS1 "The Blackout"**

![Python 3.13](https://img.shields.io/badge/python-3.13-blue) ![Runs offline](https://img.shields.io/badge/core%20forecast-offline-success) ![Licence AGPL-3.0](https://img.shields.io/badge/licence-AGPL--3.0-lightgrey)

</div>

It is night. The drone feed cuts out, a ground sensor repeats itself, the satellite pass is late, and the wind has turned. You have six crews.

Fireline answers three questions on one laptop: **what is burning now**, **what may catch fire in the next 30 and 60 minutes**, and **where each crew could go**. It suggests; a person decides.

**Runs offline on CPU with one command.** No internet and no GPU are needed for the core forecast.

**Advisory decision support, not an operational fire forecast.** Crew and top-risk outputs are advice only — nothing on the page dispatches anyone.

![Fire map: burning cells, the 60-minute spread and crew routes on 3D terrain](docs/screenshots/fire-map.png)

*The example fire 7 hours in. Orange is burning, grey is burnt, purple could catch within 60 minutes, blue lines are suggested crew routes. It is a simulated scenario.*

## ⚡ Quick start — 60 seconds

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.\start_ui.bat
```

Open the address it prints (normally `http://127.0.0.1:8000/`). Choose **Watch the example**, or **Use my own files** to upload your own. The demo needs the organizer's PS1 data in `data/ps1/`; that data is not in this repository.

For strict verification (exit 2 if any checkpoint falls back to physics):

```powershell
python run_demo.py --data data/ps1 --out "$env:TEMP\readme_demo_check" --require-trained --no-open --no-api
```

The manual stages behind that command are:

```powershell
python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1
python -m uvicorn app.api.main:app --port 8000
```

**What opens:** `/` is one page with **Fire map / Use my own files / How it works** (plus the Satellite section); `/photo` holds the separate photo and thermal checks. `/satellite` redirects to the Satellite section on `/`.

**What `out/` contains:** `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, `run_info.json`, `trace.json`, `analysis.json` and the self-contained `map.html`.

## 🖥 Take the tour

| Screen | What you get |
|---|---|
| **Fire map** | Headline estimates, 3D or flat map, every cell clickable, top-20 risk list, crew plan, and the six-step explanation |
| **Use my own files** | Upload sensor, weather, terrain and crew files; see how each was read, progress, then results |
| **How it works** | The forecast steps, model evidence, damaged-sensor tests, crew comparison, and limits |

![Upload screen: run finished, with a table of which files were read and as what](docs/screenshots/upload-run.png)

![How it works: six steps, showing how many readings were hidden, removed and kept](docs/screenshots/how-it-works.png)

## 🧠 What actually runs today

| Model (architecture) | Status | Honest note |
|---|---|---|
| Physics prior / fallback (`app/ps1/prior.py`, `stages.py`) | **In demo** | Probability clipping `np.clip(scale * P[k], 0, 1)`; no 5 m/h lower bound. Labelled fallback if learned models fail. |
| Tabular blend + 30% CNN re-ranking (`app/ps1/models.py`, `forecast.py`) | **In demo** | LightGBM 0.5 + MLP 0.3 + ExtraTrees 0.2; CNN influences ordering only. |
| Heuristic adaptive crew planner (`app/ps1/tactical.py`) | **In demo (advisory only)** | Straight-line travel, capacity, cooldown and a 36-minute window; replans each checkpoint. No dispatch. |
| M5 SegFormer-B0 thermal picture reader | **Experimental, separate `/photo` check only — NOT in the PS1 forecast** | FLAME 3 external evidence only. Fresh 4-fold grouped capture-time CV: seed0 F1 `.814 ± .028`, false fire 0/90; seed1 `.807 ± .031`, 1/90; combined `.811 ± .028`, 1/90 (1.1%), 8/8 fold-seed runs pass the unchanged limits (F1 ≥ .70, gain ≥ .05, false fire ≤ 5%). One Oregon burn; no real PS1 thermal images. `m5.onnx` is local/git-ignored, so `/v1/thermal` returns 503 on machines without `data/vision/flame3/runs_gate/m5.onnx`. |
| M7 ResNet18 U-Net | **Experimental, synthetic-only, registry `skip`, not in replay** | Best bounded result OneCycleLR + EMA `.114469 / .207577` spread PR-AUC at 30/60 min vs refitted blend `.104449 / .200047`; failed the +0.020 gate. No edge timing benchmark was run. |
| M3 ASUFM attention Swin U-Net | **Not in demo, registry `skip`** | Reimplemented from the paper / Apache-2.0 repo; external NDWS only, 2-seed mean `.348049 / .256569` PR-AUC all/spread — below SFSU `.3508/.2551`, compact U-Net `.3601/.2660` and R5 `.3736/.2834`. No official weights obtainable. |
| M4 eitanlebras U-Net | **Not in demo, registry `skip`** | Original weights unavailable; SFSU U-Net is the proxy. Eval-frozen v2 blend of 0.3 proxy + 0.7 R5 reaches `.3775 / .2870` on external NDWS. This is not M4 and not PS1 evidence. |
| FirePFN | **Not run, registry `skip`** | Public weights, but tabular rows, Linux + CUDA/Triton, no adapter; never scored. |
| Wildfire-FM | **Retired for PS1, registry `skip`** | Zero-shot and one bounded synthetic transfer fine-tune; every CAL01 mixing weight made new-fire scores worse. |
| Satellite / CV (#18) | **Separate external evidence only** | NDWS/MODIS results; R5 U-Net `.3736/.2834`. Never feeds the PS1 forecast or crew plan. |
| Mission 01 "The Fireline" | **Separate track** | Four regions and six patches, documented below. Its numbers are not PS1 numbers. |

The multi-model detector/router in `app/ps1/mm/` is an experiment: `replay.py` does not call it and no live routing happens. `app/ps1/replay.py` is the only supported PS1 command path.

## Architecture at a glance

```mermaid
flowchart TD
    A[Organizer packets<br/>thermal · weather · terrain · crews] --> B[Adapt and clean<br/>available_step <= cutoff]
    B --> C[State reconstruction<br/>64×64 cells, 100 m, 10-min steps]
    C --> D[Physics spread prior]
    D --> E[Blend 0.5 / 0.3 / 0.2<br/>+ 30% CNN rank influence]
    E --> F[Constraints and calibration<br/>no impossible answers]
    C -. models fail to load .-> F
    F --> G[Four probability maps<br/>CSV + JSON + offline map + API]
    G --> H[Heuristic crew planner<br/>advisory only]
```

| Stage | Code |
|---|---|
| Read and clean, with cutoff guard | `app/ps1/adapt.py`, `clean.py`, `formats.py` |
| State, physics and features | `app/ps1/replay.py`, `features.py`, `stages.py`, `prior.py` |
| Forecast, constraints and fallbacks | `app/ps1/models.py`, `forecast.py` |
| Crews | `app/ps1/tactical.py` |
| API and website | `app/api/`, `app/ui/` |

Step-by-step flow: [docs/demo/DEMO_FLOW.md](docs/demo/DEMO_FLOW.md). Deeper history: [docs/ARCHITECTURE_PROGRESS.md](docs/ARCHITECTURE_PROGRESS.md) and [docs/ARCHITECTURE_HISTORY.md](docs/ARCHITECTURE_HISTORY.md). Component audits: [app/api/ARCHITECTURE.md](app/api/ARCHITECTURE.md), [app/ui/ARCHITECTURE.md](app/ui/ARCHITECTURE.md).

`app/ps1/formats.py` can read heat-map PNG/JPG/BMP images (brighter = hotter, with a warning), and `/photo` reads camera pictures and thermal files separately. The PS1 forecast still does **not** use satellite imagery or camera-photo detections.

## 📊 Key results

PR-AUC ranks cells that really burn above the rest; higher is better. **CAL01 is one fire that was also used for tuning; treat these numbers as optimistic.**

Saved model, leave-one-checkpoint-out mean on CAL01:

| New-fire score counted on | Multiply by (1 − affected_now) | 30 min | 60 min |
|---|---|---:|---:|
| Cells truly not affected yet | no | 0.525 | 0.665 |
| Cells truly not affected yet | yes (default) | 0.365 | 0.521 |
| All burnable cells | no | 0.132 | 0.236 |
| All burnable cells | yes (default) | **0.257** | **0.411** |

Burning now **0.454**, affected now **0.957**. The organizer's scoring mask and metric are `TODO: confirm`, so no single row above is "the" official score.

**Four held-out synthetic fires made by our own simulator — synthetic only, not real-fire evidence:**

| Model | Burning now | Affected now | New 30 min | New 60 min |
|---|---:|---:|---:|---:|
| Trained blend | **.339** | **.695** | **.093** | **.189** |
| Physics only | .068 | .641 | .017 | .036 |
| Positive-cell share (no skill) | .028 | .069 | .010 | .022 |

On CAL01 new fire the trained model is slightly **behind** physics (.257 vs .279 at 30 min; .411 vs .417 at 60 min), while it is better on burning now (.454 vs .383) and affected now (.957 vs .936). The crew planner leads on CAL01 but loses to a simple greedy rule on held-out synthetic fires; CVaR loses to greedy. Sources: [damaged_sensors.json](docs/ps1_blackout/outputs/damaged_sensors.json), [synthetic_scores.json](docs/ps1_blackout/synthetic_scores.json), [crew_policies.json](docs/ps1_blackout/outputs/crew_policies.json), [FINDINGS.md](human-facing/research/FINDINGS.md).

## 🌍 Mission 01 — a separate track

Open-data work on Nilgiris, Uttarakhand, Central India and Mizoram, plus a newer six-patch evaluation (Nilgiris, Kutai, Simlipal, Blue Mountains, Wood Buffalo, Kumaon). Its numbers are not PS1 numbers. Headlines: six-patch Nilgiris top-5% new-fire capture 46.2976% (fire-history baseline 28.5%, FWI-only 5.8%); spread simulation loses to a 200 m buffer; CVaR crew placement loses to greedy in all four regions. See [FINDINGS.md](human-facing/research/FINDINGS.md) and [LIMITATIONS.md](human-facing/research/LIMITATIONS.md).

## 📚 Datasets

PS1 organizer packet (not committed): `thermal_packets`, `weather_packets`, `terrain`, `sensor_sources`, `checkpoints`, `scenario_catalog`, `calibration_truth`, `core_reference/{historical_transitions, resources, terrain, weather}`.

Mission 01 / vision (raw and processed data stay outside Git under `data/` or `FIRELINE_DATA`; `git ls-files data` is empty): NASA FIRMS VIIRS S-NPP, Open-Meteo historical weather, Copernicus DEM GLO-30, ESA WorldCover 2021 v200, OpenStreetMap/Geofabrik, MODIS MCD64A1 v6.1, Global Fire Atlas v20260408, Next Day Wildfire Spread (NDWS), SFSU and R5 NDWS U-Net weights, MODIS MOD13Q1 NDVI/EVI, FLAME 3 thermal subset, and the D-Fire model. Details: [docs/DATASET_INFO.md](docs/DATASET_INFO.md) and [DISCLOSURE.md](human-facing/hackathon/submission/DISCLOSURE.md).

## ✅ Verification

Pinned `.venv` (Python 3.13.12, torch 2.11.0+cpu, installed from the pinned `requirements.txt`):

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m pytest --collect-only -q | Select-Object -Last 3
.\.venv\Scripts\python.exe run_demo.py --data data/ps1 --out "$env:TEMP\readme_demo_check" --require-trained --no-open --no-api
```

Exact results from the current checkout:

- Full suite: `445 passed, 4 skipped, 9 warnings in 303.65s (0:05:03)`
- Collection: `449 tests collected in 4.36s`
- Strict demo: all **15 checkpoints `trained_blend`**, `Model used: trained_blend (15 checkpoints)`, map written, exit 0.

Where each major number comes from: [docs/ps1_blackout/README.md](docs/ps1_blackout/README.md), [docs/vision/README.md](docs/vision/README.md), [docs/COMPUTER_VISION_PLAN.md](docs/COMPUTER_VISION_PLAN.md), [docs/team/AUDIT.md](docs/team/AUDIT.md), [docs/team/ISSUE_STATUS.md](docs/team/ISSUE_STATUS.md), [FINDINGS.md](human-facing/research/FINDINGS.md), [LIMITATIONS.md](human-facing/research/LIMITATIONS.md).

## 🚫 What we do NOT claim

- One real fire with truth, CAL01, was also used for tuning — real-fire scores are optimistic.
- Blind truth is unavailable; BLIND01/02 are organizer scenarios with no truth, and no blind scores are inferred.
- Synthetic scores are not real-fire evidence.
- Mission 01 four-region, six-patch and PS1 are three separate tracks.
- External NDWS / FLAME 3 / D-Fire results are not PS1 evidence.
- Scoring metric, scoring mask and ignition-cell rule are `TODO: confirm`.
- Crew and top-risk outputs are advisory only; there is no dispatch endpoint.
- Raw data and external weights are not committed to this repository.

## 🗂 Navigation

Start at [docs/README.md](docs/README.md). Status and working notes: [docs/team/ONBOARDING.md](docs/team/ONBOARDING.md), [docs/team/AUDIT.md](docs/team/AUDIT.md), [docs/team/TODO.md](docs/team/TODO.md), [docs/team/ISSUE_STATUS.md](docs/team/ISSUE_STATUS.md), [docs/team/ROADMAP.md](docs/team/ROADMAP.md).

Licence: [AGPL-3.0-only](LICENSE). Anyone who offers this over a network must also offer its source. Third-party parts keep their own licences.
