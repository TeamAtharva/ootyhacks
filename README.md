# Fireline / PS1 "The Blackout"

Team 0TY141's repository for OOTY HACKS Mission 01 "The Fireline" and PS1 "The Blackout". It is a research prototype and decision-support system, not an operational fire forecast.

This private repository combines the runnable submission code with the team's research, planning, event context, reference materials and experiment outputs. Keep it private unless the team has reviewed the internal materials and confirmed redistribution permissions for every included attachment and dataset.

## PS1 "The Blackout" (current focus)

A wildfire is spreading and the sensors watching it are unreliable: readings arrive late, repeat, conflict or go missing. At each checkpoint the system answers three questions:

1. Which cells are burning now, and which have already been affected?
2. Which cells will catch fire in the next 30 and 60 minutes?
3. Where should the limited crews go?

It runs offline, without a GPU. It gives advice only and never dispatches anyone.

### Run it

Do the [setup](#setup) once, put the organizer files in `data/ps1/` (ignored by git), then run:

```powershell
python run_demo.py --data data/ps1
```

On Windows you can double-click `start_ui.bat` instead; it also does the setup the first time.

This runs the replay, starts the local API and opens **one page, `http://127.0.0.1:8000/`**, with three tabs: Fire, Run your files, Satellite. Keep the window open while you use it. If the port is taken, the next free one is used and printed. If the replay fails, it can show an earlier map, clearly labelled as such.

To check that every checkpoint used the trained model, without opening a browser or starting the API:

```powershell
python run_demo.py --data data/ps1 --require-trained --no-api --no-open
```

This returns exit code 2 if any checkpoint fell back to physics. Details are in `out/run_info.json`.

The stages can also be run one at a time:

```powershell
python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1
python -m uvicorn app.api.main:app
```

**Input:** tables of sensor readings, weather, land and crews as `.csv`, `.tsv` or `.json`. The replay does not read images. For the judges: *"Our system takes drone, satellite and ground sensor readings as CSV. Reading images directly is future work."*

**Output in `out/`:** `forecasts.csv`, `crew_plan.csv`, `top_risk.csv` (top 20 cells per checkpoint), `run_info.json`, `trace.json` (what each agent decided) and `map.html`, one offline page: the fire in 3D, every agent's decision, how the models were built and scored, and what we do not claim. With the API running, `http://127.0.0.1:8000/` is the whole interface: the fire, uploading your own files, and the satellite model. The result API also serves `GET /v1/top-risk/{scenario}/{cutoff}` and a bounded `POST /v1/runs` upload-and-run flow (`GET /`, `/v1/runs/{run_id}`, `/results`, `/map`), with no dispatch endpoint.

### How it works

| Step | What it does | Code |
|---|---|---|
| Clean | Removes repeats, fixes units, uses only readings that had arrived by the checkpoint | `app/ps1/adapt.py`, `app/ps1/clean.py` |
| M1 physics | Estimates spread from wind, slope and fuel | `app/ps1/replay.py`, `app/ps1/features.py` |
| M2 trained blend | LightGBM, ExtraTrees and a neural net; a small CNN also helps rank new fires | `app/ps1/models.py`, `app/ps1/forecast.py` |
| M6 crew planner | Rules, not a trained model: travel time, capacity and rest time | `app/ps1/tactical.py` |

If the saved weights are missing or fail, M1 takes over and every affected row is labelled `physics_fallback`.

**Not part of the demo:** no unfinished model is required — M1, M2 and M6 run the full demo. The image reader (M5) writes `fraction` but is not connected. A trained version was tested on 109 real thermal pictures (FLAME 3, not PS1): best F1 .782 on the second attempt, but false fire in 3 of 27 no-fire pictures (limit 5%), so it stays off ([`m5_gate_eval.json`](docs/vision/m5_gate_eval.json)). M7 (ResNet18 U-Net) remains experimental (`skip`), tested only on synthetic fires; its committed expanded run and three-run follow-up are in `docs/ps1_blackout/neural_spread/RESULTS.md`. Bounded research follow-ups (validation-selected checkpoints, OneCycleLR + EMA, weighted loss, full-grid training) also failed the +0.020 gate; the best M7 result was OneCycleLR + EMA at 0.114469 / 0.207577 spread PR-AUC at 30 / 60 min versus blend 0.104449 / 0.200047. All synthetic-only. ASUFM (M3), eitanlebras U-Net (M4) and FirePFN were never run. Wildfire-FM was tested and rejected (`skip`: w0 .520/.650, w.1 .444/.608, w.5 .268/.414, w1 .128/.216 on the older CAL01 blend). A separate page at `http://127.0.0.1:8000/photo` checks an ordinary photo for fire and smoke (D-Fire model, AGPL-3.0) and a thermal temperature file for heat (fixed 80 C rule); neither feeds the forecast or crew plan. PS1 does not use satellite images; an isolated `app/vision/` experiment evaluates external NDWS/MODIS evidence (not PS1/CAL01 results) and can be tried on a `.tfrecord` or GeoTIFF file in the Satellite tab at `http://127.0.0.1:8000/` (the old `/satellite` link redirects there); it is not used by the PS1 forecast or crew plan — see [`docs/COMPUTER_VISION_PLAN.md`](docs/COMPUTER_VISION_PLAN.md) and [`docs/vision/README.md`](docs/vision/README.md).

The pinned `.venv` test suite gave **287 passed, 2 skipped, 8 warnings in 142.32s (0:02:22)**, and plain collection gives **289 tests collected in 4.40s** (`pytest.ini`). Full model-status tables and evidence boundaries are in [`AUDIT.md`](AUDIT.md#model-decisions-for-the-submission-team-status-tables-reconciled-with-this-checkout).

### Results

Scores are PR-AUC: higher is better, and the lowest useful score is the share of positive cells.

**One real fire (CAL01), each checkpoint predicted by a model that did not train on it. We also used this fire for tuning, so expect lower scores on a new fire.** All burnable cells:

| Sensor damage | Model | Burning now | Affected now | New fire, 30 min | New fire, 60 min |
|---|---|---|---|---|---|
| None added | Trained | .454 | .957 | .257 | .411 |
| None added | Physics | .383 | .936 | .279 | .417 |
| Heavy | Trained | .402 | .944 | .233 | .409 |
| Heavy | Physics | .343 | .937 | .239 | .391 |

Source: [`damaged_sensors.json`](docs/ps1_blackout/outputs/damaged_sensors.json). Heavy means half the readings lost, 30% repeated and 25% replaced with random values.

**Four held-out synthetic fires (made by our own simulator, not real-fire evidence):**

| Model | Burning now | Affected now | New fire, 30 min | New fire, 60 min |
|---|---|---|---|---|
| Trained | .339 | .695 | .093 | .189 |
| Physics | .068 | .641 | .017 | .036 |
| Share of positive cells | .028 | .069 | .010 | .022 |

Source: [`synthetic_scores.json`](docs/ps1_blackout/synthetic_scores.json).

**Crew planning, treated cells that the fire newly reached within the next 60 minutes (higher is better):**

| Test | Forecast | Adaptive (ours) | Random | Nearest | Greedy |
|---|---|---|---|---|---|
| CAL01, 1,693 cells | Physics | 125 | 44.4 | 27 | 21 |
| Synthetic, 1,273 cells | Physics | 30 | 22.6 | 40 | 52 |
| Synthetic, 1,273 cells | Trained | 16 | 34.3 | 32 | 56 |

Sources: [`crew_policies.json`](docs/ps1_blackout/outputs/crew_policies.json), [`crew_policies_synthetic.json`](docs/ps1_blackout/outputs/crew_policies_synthetic.json).

### Known limits

- There is only one real fire with known answers. We cannot score the blind scenarios.
- On CAL01, the trained model is better at finding current fire, but physics is slightly better at new fires when readings are undamaged.
- Adaptive crew planning wins on CAL01 but loses to Greedy on synthetic fires, so we do not claim it is the best policy.
- The crew rules are our own assumptions. Travel is a straight line, not a road route.
- The organizer scoring metric is `TODO: confirm`.

More detail: [docs/ps1_blackout/README.md](docs/ps1_blackout/README.md) (all PS1 results, including earlier experiments), [AUDIT.md](AUDIT.md) (what is and is not built), [DISCLOSURE.md](human-facing/hackathon/submission/DISCLOSURE.md) (every tool, dataset and model), [ISSUE_STATUS.md](ISSUE_STATUS.md), [ONBOARDING.md](ONBOARDING.md).

## Mission 01 "The Fireline" prototype

Risk ranking, spread simulation and crew-placement evaluation over four Indian regions (`nilgiris`, `uttarakhand`, `central`, `mizoram`) plus a six-patch patch-aware evaluation (`nilgiris`, `kutai`, `simlipal`, `blue_mountains`, `wood_buffalo`, `kumaon`).

In the recorded evaluation, the spread simulator and CVaR crew planner did **not** beat simple baselines; use the greedy crew plan for demonstrations and label spread outputs as scenarios.

Mission 01 documentation:
- [Submission dossier](docs/SUBMISSION_DOSSIER.md)
- [Problem statement](docs/PROBLEM_STATEMENT_CONCRETE_FINAL.md)
- [Solution approach](docs/SOLUTION_APPROACH_CONCRETE_FINAL.md)
- [Pipeline and datasets](docs/PIPELINE_DIAGRAM.md)
- [Dataset and analysis summary](docs/DATASET_INFO.md)
- [Research conclusion](RESEARCH_CONCLUSION.md)

## Setup

Use Python 3.12 and install the pinned dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `FIRMS_MAP_KEY` in `.env` before downloading fire observations. Raw and processed data are git-ignored and stored under repo `data/` when it exists (default; `FIRELINE_DATA` overrides), otherwise `~/fireline-data`.

## Run (Mission 01)

```powershell
python -m app.data.fetch
python -m app.data
python -m app.risk.model
python -m app.spread.evaluate
python -m app.spread.correct
python -m app.risk.transfer
python -m app.crew.evaluate 300
python -m pytest
```

Select a region with `FIRELINE_REGION`: `nilgiris` (default), `uttarakhand`, `central`, or `mizoram`. Some commands require their input data to have been downloaded and processed first.

Six-patch risk evaluation:

```powershell
python -m app.data.dataset nilgiris
python -m app.risk.evaluate nilgiris
python -m app.risk.transfer
```

## Repository layout

- `app/`: runnable code (`data/`, `risk/`, `spread/`, `crew/`, `ps1/`, `api/`, `ui/`, `vision/`)
- `eval/`: test cases for checking written explanations
- `tests/`: pytest suite (Mission 01 and PS1 fixtures; tests that need organizer data or a missing optional package are skipped)
- `docs/`: submission-facing documentation, figures, PS1 reports and experiments
- `human-facing/`: internal project, event, research, planning, attachments and experiment materials
- `ONBOARDING.md`: single cross-verified reference for humans and agents

## Documentation navigation

- [ONBOARDING.md](ONBOARDING.md) — issue registry, repository map, contracts, commands, evidence rules
- [ISSUE_STATUS.md](ISSUE_STATUS.md) — per-issue status and PS1 known problems
- [ISSUE_WORKFLOW.md](ISSUE_WORKFLOW.md) — dependency diagrams and continuation workflow
- [ROADMAP.md](ROADMAP.md) — remaining priorities
- [SUMMARYOFWORK.TXT](SUMMARYOFWORK.TXT) — team summary
- [docs/README.md](docs/README.md) — submission-facing documentation index
- [docs/ARCHITECTURE_HISTORY.md](docs/ARCHITECTURE_HISTORY.md) — commit-linked architecture history
- [human-facing/README.md](human-facing/README.md) — research, event and project notes
- [human-facing/research/catalogs/DATASETS.md](human-facing/research/catalogs/DATASETS.md) — canonical dataset catalog
- [human-facing/research/catalogs/RESEARCH_REFERENCES.md](human-facing/research/catalogs/RESEARCH_REFERENCES.md) — canonical research reference catalog

## Data and claims

Inputs include NASA FIRMS, Open-Meteo historical weather, Copernicus DEM GLO-30, ESA WorldCover, OpenStreetMap, MODIS MCD64A1, Global Fire Atlas and the organizer PS1 packet dataset. Raw and processed source datasets remain outside the repository; selected reference attachments and experiment results are retained under `human-facing/research/` and `docs/`. Check each source's terms and attribution requirements before redistribution, and do not describe planned interfaces or models as implemented.

## Licence

AGPL-3.0-only, see [LICENSE](LICENSE). Anyone who uses this system over a network must be offered its source code.
Third-party parts keep their own licences.
