# Fireline / PS1 "The Blackout"

Team 0TY141's repository for OOTY HACKS Mission 01 "The Fireline" and PS1 "The Blackout". It is a research prototype and decision-support system, not an operational fire forecast.

This private repository combines the runnable submission code with the team's research, planning, event context, reference materials and experiment outputs. Keep it private unless the team has reviewed the internal materials and confirmed redistribution permissions for every included attachment and dataset.

## PS1 "The Blackout" (current focus)

Put the organizer CSVs in `data/ps1/` (ignored by git). Run this to verify the trained replay and build `out/map.html` without opening a browser or starting the API:

```powershell
python run_demo.py --data data/ps1 --require-trained --no-api --no-open
```

Strict mode returns exit code 2 if any checkpoint falls back. The replay still writes diagnostics to `out/run_info.json`. For the interactive demo, run `python run_demo.py --data data/ps1`. It opens the map and starts the local read-only API. On replay failure in interactive mode, it can show a clearly labeled earlier map. You can also run the stages separately:

```powershell
python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1
python -m uvicorn app.api.main:app
```

This needs no internet and no GPU. It writes `forecasts.csv`, `crew_plan.csv` and `run_info.json`; the map is one offline HTML file; the API is read-only. If saved weights are missing or fail, the run falls back to a physics model and labels every row `physics_fallback`.

**Read first:** [SUMMARYOFWORK.TXT](SUMMARYOFWORK.TXT) (plain-language team summary), [ONBOARDING.md](ONBOARDING.md) (single reference for humans and agents), [docs/ps1_blackout/README.md](docs/ps1_blackout/README.md) (PS1 reports, caveats, results).

**PS1 scores in one place:**
- Experiment record, blend v2 + 30% augmented CNN (counted only on cells truly unaffected yet): PR-AUC burning `.448`, 30 min `.554`, 60 min `.696`; naive `.177 / .166 / .259`; blend v2 `.450 / .522 / .666`.
- Saved model used by `replay.py` (`train.py --check`): burning `.454`, affected `.957`; new-fire `.525 / .665` with `given_unaffected=True` on truly unaffected cells, `.365 / .521` default on truly unaffected cells, `.257 / .411` default on all burnable cells, `.132 / .236` on all burnable cells without the `(1 - affected_now)` factor.
- **All real-fire scores come from one calibration fire (CAL01) that was also used for tuning.** Expect lower scores on unseen data; blind truth is unavailable.

**Known gaps:** unseen-fire score measured on synthetic fires only (22 Dec), see docs/ps1_blackout/README.md; router (`app/ps1/mm/`) not used by replay; M5 image input passes cleaning but is not wired into replay or scored; organizer scoring metric still `TODO: confirm`. Status: [ISSUE_STATUS.md](ISSUE_STATUS.md), priorities: [ROADMAP.md](ROADMAP.md).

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

- `app/`: runnable code (`data/`, `risk/`, `spread/`, `crew/`, `ps1/`, `api/`, `ui/`)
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
