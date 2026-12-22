# Tasks

## Done
- [x] Private GitHub repo, docs and config
- [x] Narrowed problem statement (`PROBLEM_STATEMENT_CONCRETE_FINAL.md`)
- [x] Downloaders for all sources, Fire Weather Index, spread simulator, tests

## Now
- [ ] Data for all four regions
- [x] Read-only profile of five patches: `research/profile_data.py`, results in `research/results/` (20 Dec)
- [x] Fetched Nilgiris DEM, WorldCover, OSM, weather (Nov-Apr, 2012-2025) into `data/raw/patches/nilgiris/` via `app.data.fetch_patches` (20 Dec). Next: re-run profile with 6 patches; labels still missing
- [x] Nilgiris data and feature table
- [x] Risk model: Nilgiris scores
- [x] Spread simulator: scores on test events (does not beat baselines yet)
- [x] Transfer test on four Indian regions
- [x] Crew planner scored (greedy beats the CVaR optimiser)
- [ ] Team: choose between the four-region and six-biome plans, and one problem statement
- [x] Learned correction on the simulator output (did not help)
- [ ] Confirm end time, Round 1 time, Adaption credits (Sai, Praneeth)

## Cross-biome expansion (20 Dec)
- [x] Literature and repository survey written to `research/PRIOR_WORK.md` (abstracts only)
- [ ] Read in full: arXiv:2603.22331, 2609.34602, 2606.11676, 2605.04510; record the licence of any repo before reusing code
- [x] Choose six patches and write `app/data/patches.py` with tests
- [x] Check FIRMS availability per patch (`app/data/firms_check.py`, `research/results/firms_patch_counts.csv`)
- [ ] Confirm with organisers that submission is Tuesday night 22 Dec (earlier plan was 24 h)
- [x] DEM and WorldCover clips for the five transfer patches (`app/data/fetch_patches.py`)
- [ ] OSM roads and weather for the five transfer patches (running in the background; check `~/fireline-data/raw/patches/*/`)
- [ ] Write `app/data/dataset.py` (unified xarray Dataset) and a shape/unit test
- [ ] Write `app/eval/lobo.py` and run the LightGBM leave-one-biome-out folds
- [x] MCD64A1 access checked 20 Dec: works with no login through the Planetary Computer (`research/fetch_burned_area.py`); full 2012-2016 fetch done (60 months); FIRMS day-level match 16.1% vs 5.9% chance, `research/burned_area_check.py` (20 Dec). Atlas ignitions.csv done from a plain zip download (46 events; speed median 0.72 km/day, simulator fit 5 m/h is probably too slow)
- [ ] U-Net leave-one-biome-out fine-tuning on Kaggle

## Next
- [ ] Neural correction on Next Day Wildfire Spread (Praneeth, GPU)
- [ ] Calibration and reliability diagram
- [ ] API, agent, map
- [ ] Data cards, findings, limitations, disclosure
- [ ] Demo practice
- [x] Pipeline diagram, dataset list and storage plan, Parquet check: `hackathon/PIPELINE_DIAGRAM.md` (20 Dec)
- [x] Problem statement elaborated (`PROBLEM_STATEMENT_CONCRETE_FINAL.md`, 20 Dec)
