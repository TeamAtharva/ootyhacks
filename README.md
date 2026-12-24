<div align="center">

# 🔥 Fireline

### A wildfire decision aid that keeps working when the data breaks

**Team 0TY141 · OOTY Hacks, Mission 01 "The Fireline" · PS1 "The Blackout"**

![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![Runs offline](https://img.shields.io/badge/core%20forecast-offline-success) ![Licence AGPL-3.0](https://img.shields.io/badge/licence-AGPL--3.0-lightgrey)

</div>

It is night. The drone feed keeps cutting out, a ground sensor repeats itself, the satellite pass is late and the wind has turned. You have six crews.

Fireline answers three questions on one laptop:

| What is burning now? | What catches in the next 30 and 60 minutes? | Where should each crew go? |
|:---:|:---:|:---:|

It suggests. A person decides.

![Fire map: burning cells, the 60-minute spread and crew routes on 3D terrain](docs/screenshots/fire-map.png)

*The example fire 7 hours in. Orange is burning, grey is burnt, purple could catch within 60 minutes, blue lines are suggested crew routes. It is a simulated scenario.*

> Decision support built and tested on limited and simulated data. It is **not** an operational firefighting system.

## ⚡ Run it

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.\start_ui.bat
```

Open the address it prints (normally http://127.0.0.1:8000/). Choose **Watch the example**, or **Use my own files** to upload your own.

The demo needs the organizer's PS1 data in `data/ps1/`. That data is not part of this repository.

## 🖥 Take the tour

| Screen | What you get |
|---|---|
| **Fire map** | Four headline estimates, 3D or flat map, every cell clickable, top-20 risk list, crew plan |
| **Use my own files** | Upload sensor, weather, terrain and crew files and see how each one was read |
| **How it works** | The forecast in six steps, models, damaged-sensor tests, crew comparison, limits |

### Your own files, with every assumption shown

![Upload screen: run finished, with a table of which files were read and as what](docs/screenshots/upload-run.png)

### No black box

![How it works: six steps, showing how many readings were hidden, removed and kept](docs/screenshots/how-it-works.png)

## 🧠 Under the hood

```mermaid
flowchart TD
    A[Messy input<br/>thermal · weather · terrain · crews] --> B[Clean<br/>nothing from the future]
    B --> C[Current state<br/>64×64 cells, 100 m each]
    C --> D[Physics spread model]
    D --> E[ML ensemble<br/>LightGBM 50 · MLP 30 · ExtraTrees 20]
    E --> F[Calibration + U-Net re-ranking]
    F --> G[Safety guard<br/>no impossible answers]
    C -. fire unlike anything seen .-> T[Sensor tracker] --> G
    D -. models fail to load .-> G
    G --> H[Four probability maps]
    H --> I[Crew planner<br/>rule based]
```

- **No leakage.** Readings are filtered on when they *arrived*, not only when they were observed.
- **Physics plus learning.** The physics result is one of the ensemble's inputs.
- **Small models on purpose.** There was one fire with known answers.
- **Fails safely.** A fallback answer is labelled as a fallback.

| Stage | Code |
|---|---|
| Read and clean | `app/ps1/adapt.py`, `clean.py`, `formats.py` |
| State and physics | `app/ps1/replay.py`, `features.py` |
| Forecast | `app/ps1/models.py`, `forecast.py` |
| Crews | `app/ps1/tactical.py` |
| API and website | `app/api/`, `app/ui/` |

Step-by-step diagram: [docs/demo/DEMO_FLOW.md](docs/demo/DEMO_FLOW.md).

## 📊 Measured results

PR-AUC (precision-recall area under the curve) scores how well the cells that really burn are ranked above the rest. Higher is better.

**Calibration fire CAL01** — one fire, **also used for tuning**, so treat these as optimistic.

| Data | Model | Burning now | Affected | New in 30 min | New in 60 min |
|---|---|---:|---:|---:|---:|
| Undamaged | Trained | **.454** | **.957** | .257 | .411 |
| Undamaged | Physics only | .383 | .936 | **.279** | **.417** |
| Heavy damage added | Trained | **.402** | **.944** | .233 | **.409** |
| Heavy damage added | Physics only | .343 | .937 | **.239** | .391 |

**Four synthetic fires** — made by our own simulator, so not evidence about real fires.

| Model | Burning now | Affected | New in 30 min | New in 60 min |
|---|---:|---:|---:|---:|
| Trained | **.339** | **.695** | **.093** | **.189** |
| Physics only | .068 | .641 | .017 | .036 |
| Base rate | .028 | .069 | .010 | .022 |

Sources: [damaged_sensors.json](docs/ps1_blackout/outputs/damaged_sensors.json), [synthetic_scores.json](docs/ps1_blackout/synthetic_scores.json).

## 🔎 What it does not do

- Physics alone beats the trained model on some new-fire scores, shown above.
- The crew planner leads on CAL01 but loses to a simple greedy rule on synthetic fires.
- Totals on uploaded fires unlike the training data can be far too high.
- Crew travel is a straight line, not a road route.
- A picture is read as a heat map only if its name says thermal or heat.
- The organizer's scoring metric is `TODO: confirm`.

## 🌍 Mission 01: regional fire risk

Separate work on open data for the Nilgiris, Uttarakhand, Central India and Mizoram: daily risk, spread simulation and crew planning. Its numbers are not PS1 numbers. See [docs/SUBMISSION_DOSSIER.md](docs/SUBMISSION_DOSSIER.md).

## 🗂 Repository map

```text
app/            code: data, risk, spread, crew, ps1, vision, api, ui
tests/          automated tests
docs/           submission documents, results and figures
  demo/         video script and flow diagram
  screenshots/  pictures used in this page
  team/         status, roadmap, onboarding and working notes
eval/           evaluation harness
human-facing/   research notes, planning and disclosure
run_demo.py     one command: forecast, map, local server
```

Start reading at [docs/README.md](docs/README.md). Tests: `.venv\Scripts\python -m pytest`.

## 📚 Data

NASA FIRMS, Open-Meteo, Copernicus DEM GLO-30, ESA WorldCover, OpenStreetMap, MODIS MCD64A1, Global Fire Atlas and the organizer's PS1 packets. Tools, models and licences: [DISCLOSURE.md](human-facing/hackathon/submission/DISCLOSURE.md).

## 📄 Licence

[AGPL-3.0-only](LICENSE). Anyone who offers this over a network must also offer its source.
