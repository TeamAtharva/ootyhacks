# Fireline

Fireline is a research prototype for wildfire risk ranking, spread simulation, and crew-placement evaluation. It is decision-support research, not an operational fire forecast.

## Status

In the recorded local evaluation, the spread simulator and CVaR crew planner did not beat simple baselines; use the greedy crew plan for demonstrations and label spread outputs as scenarios.

## Documentation

- [Submission dossier](docs/SUBMISSION_DOSSIER.md): summary, results, plan and limits in one place
- [Problem statement](docs/PROBLEM_STATEMENT_CONCRETE_FINAL.md)
- [Solution approach](docs/SOLUTION_APPROACH_CONCRETE_FINAL.md)
- [Pipeline and datasets](docs/PIPELINE_DIAGRAM.md)
- [Dataset and analysis summary](docs/DATASET_INFO.md)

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

Select a region with `FIRELINE_REGION`: `nilgiris` (default), `uttarakhand`, `central`, or `mizoram`. Some commands require their input data to have been downloaded and processed first.

## Data and claims

Inputs include NASA FIRMS, Open-Meteo historical weather, Copernicus DEM GLO-30, ESA WorldCover, and OpenStreetMap. Check each source's terms and attribution requirements before redistribution. Raw datasets and experiment artifacts are not included here; do not describe planned interfaces or models as implemented.
