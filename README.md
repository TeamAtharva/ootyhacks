# ooty_hacks

Team 0TY141, Mission 01 "The Fireline": forest fire risk prediction, spread simulation and crew planning.

- Submission dossier (start here): [`hackathon/SUBMISSION_DOSSIER.md`](hackathon/SUBMISSION_DOSSIER.md)
- Dataset and analysis summary (with figures): [`research/DATASET_INFO.md`](research/DATASET_INFO.md)
- Problem statement: [`hackathon/PROBLEM_STATEMENT_CONCRETE_FINAL.md`](hackathon/PROBLEM_STATEMENT_CONCRETE_FINAL.md)
- Solution approach: [`hackathon/SOLUTION_APPROACH_CONCRETE_FINAL.md`](hackathon/SOLUTION_APPROACH_CONCRETE_FINAL.md)
- Docs: [`hackathon/`](hackathon/)
- Research: [`research/`](research/)
- Tools, datasets and models used: [`hackathon/DISCLOSURE.md`](hackathon/DISCLOSURE.md)

## Run it
Python 3.12 and the packages in [`hackathon/DEPENDENCIES.md`](hackathon/DEPENDENCIES.md). No API keys are needed for these steps. Data goes to `~/fireline-data` (change with `FIRELINE_DATA`), about 2 GB for one region.

```bash
python -m app.data.fetch       # download
python -m app.data             # grid and daily feature table
python -m app.risk.model       # train and score the risk model
python -m app.spread.evaluate  # score the spread simulator
python -m app.spread.correct   # learned correction, with and without physics
python -m app.risk.transfer    # leave one region out (needs other regions built)
python -m app.crew.evaluate 300  # score crew plans with 300 sampled fires
python -m pytest tests
```
Choose a region with `FIRELINE_REGION` = `nilgiris` (default), `uttarakhand`, `central` or `mizoram`.

Current results and weaknesses: [`research/FINDINGS.md`](research/FINDINGS.md), [`research/LIMITATIONS.md`](research/LIMITATIONS.md).
