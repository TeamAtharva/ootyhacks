# Fireline

Fireline is a research prototype for wildfire risk ranking, spread simulation, and crew-placement evaluation. It is decision-support research, not an operational fire forecast.

This private repository combines the runnable submission code with the team's research, planning, event context, reference materials, and experiment outputs. Keep it private unless the team has reviewed the internal materials and confirmed redistribution permissions for every included attachment and dataset.

## Status

In the recorded local evaluation, the spread simulator and CVaR crew planner did not beat simple baselines; use the greedy crew plan for demonstrations and label spread outputs as scenarios.

## Documentation

Submission and implementation:

- [Submission dossier](docs/SUBMISSION_DOSSIER.md): summary, results, plan and limits in one place
- [Problem statement](docs/PROBLEM_STATEMENT_CONCRETE_FINAL.md)
- [Solution approach](docs/SOLUTION_APPROACH_CONCRETE_FINAL.md)
- [Pipeline and datasets](docs/PIPELINE_DIAGRAM.md)
- [Dataset and analysis summary](docs/DATASET_INFO.md)

Team research and planning:

- [Current issue status](ISSUE_STATUS.md)
- [Issue workflow](ISSUE_WORKFLOW.md): Mermaid dependency map showing parallel workstreams and integration order
- [Research conclusion](RESEARCH_CONCLUSION.md)
- [Roadmap](ROADMAP.md)
- [Research, event, and project notes](human-facing/README.md)

## Setup

Use Python 3.12 and install the pinned dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `FIRMS_MAP_KEY` in `.env` before downloading fire observations. Raw and processed data are stored outside this repository under `~/fireline-data` by default; `FIRELINE_DATA` can override that location.

## Run

```powershell
python -m app.data.fetch
python -m app.data
python -m app.risk.model
python -m app.spread.evaluate
python -m app.spread.correct
python -m app.risk.transfer
python -m app.crew.evaluate 300
python -m pytest tests
```

### PS1 "The Blackout"

Put the organizer CSVs in `data/ps1/` (ignored by git), then:

```powershell
python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1
```

This needs no internet and no GPU. It writes the forecasts, the crew plan and a map. Status and limits: [ISSUE_STATUS.md](ISSUE_STATUS.md).

### Mission 01 regions

Select a region with `FIRELINE_REGION`: `nilgiris` (default), `uttarakhand`, `central`, or `mizoram`. Some commands require their input data to have been downloaded and processed first.

## Repository layout

- `app/`, `tests/`: runnable application and tests
- `docs/`: submission-facing documentation and figures
- `human-facing/`: internal project, event, research, planning, attachments, and experiment materials

## Data and claims

Inputs include NASA FIRMS, Open-Meteo historical weather, Copernicus DEM GLO-30, ESA WorldCover, and OpenStreetMap. Raw and processed source datasets remain outside the repository; selected reference attachments and experiment results are retained under `human-facing/research/`. Check each source's terms and attribution requirements before redistribution, and do not describe planned interfaces or models as implemented.
