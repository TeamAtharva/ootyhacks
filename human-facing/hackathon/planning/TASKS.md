# Tasks

## Done
- [x] Organized the 22 Dec 2026 PS1 datasets, app scripts, model/dataset spreadsheets, pipeline notes and supplied hackathon/research archive into purpose-based repository locations
- [x] Private GitHub repo, docs and config
- [x] Organized human-facing documents into archive, research and purpose-based hackathon folders; corrected repository-relative paths and preserved the original brainstorming notes as an archive (20 Dec)
- [x] Narrowed problem statement (`PROBLEM_STATEMENT_CONCRETE_FINAL.md`)
- [x] Downloaders for all sources, Fire Weather Index, spread simulator, tests
- [x] Component architecture records: `app/data/ARCHITECTURE.md`, `app/risk/ARCHITECTURE.md`, `app/spread/ARCHITECTURE.md`, `app/crew/ARCHITECTURE.md`, `app/ps1/ARCHITECTURE.md`, `docs/ps1_blackout/m1_cellular_automaton/ARCHITECTURE.md`, `docs/ps1_blackout/m2_ml_blend/ARCHITECTURE.md`
- [x] Architecture history: `docs/ARCHITECTURE_HISTORY.md` and `docs/README.md` (submission-facing index)
- [x] Canonical catalogs: `human-facing/research/catalogs/{README,DATASETS,RESEARCH_REFERENCES}.md`
- [x] PS1 docs updated: `docs/ps1_blackout/README.md` (caveats, status notes)

## Now
- [ ] Data for all four regions
- [x] Read-only profile of five patches: `../../research/profile_data.py`, results in `../../research/results/` (20 Dec)
- [x] Fetched Nilgiris DEM, WorldCover, OSM, weather (Nov-Apr, 2012-2025) into `data/raw/patches/nilgiris/` via `app.data.fetch_patches` (20 Dec). Next: re-run profile with 6 patches; labels still missing
- [x] Nilgiris data and feature table
- [x] Risk model: Nilgiris scores
- [x] Spread simulator: scores on test events (does not beat baselines yet)
- [x] Transfer test on four Indian regions
- [x] Crew planner scored (greedy beats the CVaR optimiser)
- [ ] Team: choose between the four-region and six-biome plans, and one problem statement
- [x] Learned correction on the simulator output (did not help)
- [ ] Build a grounded JSONL seed from tool outputs and add calibration/adversarial cases
- [ ] If time remains, run Tiny AutoScientist SFT and benchmark base vs adapted vs hosted stack on held-out prompts

## Cross-biome expansion (20 Dec)
- [x] Literature and repository survey written to `../../research/PRIOR_WORK.md` (abstracts only)
- [ ] Read in full: arXiv:2603.22331, 2609.34602, 2606.11676, 2605.04510; record the licence of any repo before reusing code
- [x] Choose six patches and write `app/data/patches.py` with tests
- [x] Check FIRMS availability per patch (`app/data/firms_check.py`, `../../research/results/firms_patch_counts.csv`)
- [x] DEM and WorldCover clips for the five transfer patches (`app/data/fetch_patches.py`)
- [ ] OSM roads and weather for the five transfer patches (running in the background; check `~/fireline-data/raw/patches/*/`)
- [ ] Write `app/data/dataset.py` (unified xarray Dataset) and a shape/unit test
- [ ] Write `app/eval/lobo.py` and run the LightGBM leave-one-biome-out folds
- [x] MCD64A1 access checked 20 Dec: works with no login through the Planetary Computer (`../../research/fetch_burned_area.py`); full 2012-2016 fetch and FIRMS match still to verify
- [ ] U-Net leave-one-biome-out fine-tuning on Kaggle

## Next
- [ ] Neural correction on Next Day Wildfire Spread (Praneeth, GPU)
- [ ] Calibration and reliability diagram
- [ ] API, agent, map
- [ ] Data cards, findings, limitations, disclosure
- [ ] Demo practice
- [x] Consolidated project and data-pipeline references: `../../PROJECT_OVERVIEW.md` and `../../DATA_AND_PIPELINE.md` (20 Dec)
- [x] Problem statement elaborated (`PROBLEM_STATEMENT_CONCRETE_FINAL.md`, 20 Dec)

## GitHub implementation issues

- [#1 Existing AdaptionAI tailoring issue](https://github.com/TeamAtharva/ootyhacks/issues/1)
- [#2 Tactical 64x64 mode](https://github.com/TeamAtharva/ootyhacks/issues/2)
- [#3 Crew capacity, travel, cooldown and re-staging](https://github.com/TeamAtharva/ootyhacks/issues/3)
- [#4 Leave-one-biome-out risk evaluation](https://github.com/TeamAtharva/ootyhacks/issues/4)
- [#5 Unified six-patch dataset](https://github.com/TeamAtharva/ootyhacks/issues/5)
- [#6 Risk calibration and conformal trust](https://github.com/TeamAtharva/ootyhacks/issues/6)
- [#7 NDWS spread benchmark](https://github.com/TeamAtharva/ootyhacks/issues/7)
- [#8 Grounded AdaptionAI dataset and rubric](https://github.com/TeamAtharva/ootyhacks/issues/8)
- [#9 Streamlit/pydeck interface](https://github.com/TeamAtharva/ootyhacks/issues/9)
- [#10 Tiny AutoScientist benchmark](https://github.com/TeamAtharva/ootyhacks/issues/10)
- [#11 FastAPI tools and officer confirmation](https://github.com/TeamAtharva/ootyhacks/issues/11)
