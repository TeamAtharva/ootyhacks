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
- [x] Keep the PS1 mission distinct from the beyond-mission six-patch extension; track the latter through #19/#20
- [x] Learned correction on the simulator output (did not help)
- [ ] Build provider-neutral grounded explanation cases and a fidelity rubric from verified outputs ([#23](https://github.com/TeamAtharva/ootyhacks/issues/23))
- [ ] Tiny AutoScientist SFT remains deferred; the old provider-specific benchmark (#10) is closed pending a concrete platform/evidence case

## Cross-biome expansion (20 Dec)
- [x] Literature and repository survey written to `../../research/PRIOR_WORK.md` (abstracts only)
- [ ] Read in full: arXiv:2603.22331, 2609.34602, 2606.11676, 2605.04510; record the licence of any repo before reusing code
- [x] Choose six patches and write `app/data/patches.py` with tests
- [x] Check FIRMS availability per patch (`app/data/firms_check.py`, `../../research/results/firms_patch_counts.csv`)
- [x] DEM and WorldCover clips for the five transfer patches (`app/data/fetch_patches.py`)
- [ ] OSM roads and weather for the five transfer patches (running in the background; check `~/fireline-data/raw/patches/*/`)
- [ ] Build `app/data/unified.py` and schema/coverage tests ([#19](https://github.com/TeamAtharva/ootyhacks/issues/19))
- [ ] Build matched held-out patch evaluation and baselines ([#20](https://github.com/TeamAtharva/ootyhacks/issues/20))
- [x] MCD64A1 access checked 20 Dec: works with no login through the Planetary Computer (`../../research/fetch_burned_area.py`); 2012-2016 fetched (60 months); 16.1% of FIRMS detections match a burn date within 8 days, 5.9% by chance
- [ ] Assess imagery/CV evidence only after source, latency, license, and coverage checks ([#18](https://github.com/TeamAtharva/ootyhacks/issues/18))

## Next
- [ ] Held-out calibration, uncertainty, and reliability evidence ([#21](https://github.com/TeamAtharva/ootyhacks/issues/21))
- [ ] Typed offline stage API ([#22](https://github.com/TeamAtharva/ootyhacks/issues/22))
- [ ] Transparent 2D map and model evidence panel ([#17](https://github.com/TeamAtharva/ootyhacks/issues/17))
- [ ] Data cards, findings, limitations, disclosure
- [ ] Demo practice
- [x] Consolidated project and data-pipeline references: `../../PROJECT_OVERVIEW.md` and `../../DATA_AND_PIPELINE.md` (20 Dec)
- [x] Problem statement elaborated (`PROBLEM_STATEMENT_CONCRETE_FINAL.md`, 20 Dec)

## Current GitHub issue workflow

The secret mission's minimum deliverable is tracked by [#13](https://github.com/TeamAtharva/ootyhacks/issues/13), [#14](https://github.com/TeamAtharva/ootyhacks/issues/14), [#2](https://github.com/TeamAtharva/ootyhacks/issues/2), and [#15](https://github.com/TeamAtharva/ootyhacks/issues/15), with [#12](https://github.com/TeamAtharva/ootyhacks/issues/12) as the parent. Issue #13 is CPU-only and does not require the work-laptop teammate to use a local GPU.

Beyond-PS1 extensions are intentional, not mission blockers: [#19](https://github.com/TeamAtharva/ootyhacks/issues/19) multi-biome data, [#20](https://github.com/TeamAtharva/ootyhacks/issues/20) cross-biome evaluation, [#21](https://github.com/TeamAtharva/ootyhacks/issues/21) calibrated trust, [#22](https://github.com/TeamAtharva/ootyhacks/issues/22) typed APIs, [#23](https://github.com/TeamAtharva/ootyhacks/issues/23) grounded explanation evaluation, [#18](https://github.com/TeamAtharva/ootyhacks/issues/18) satellite/CV evidence, and [#17](https://github.com/TeamAtharva/ootyhacks/issues/17) transparent map UI. The team considers this extra work a project edge, not wasted effort; see [ISSUE_WORKFLOW.md](../../../ISSUE_WORKFLOW.md) for boundaries and dependencies.

The earlier #4/#5/#6/#8/#11 scopes were replaced with tailored new issues #20/#19/#21/#23/#22. #9 is expanded by #17, #7 remains closed because NDWS is poorly matched to the tactical task, #3 is consolidated into #2, and provider-specific/model-router issues remain closed.

PS1 tasks per member: [ONBOARDING.md section 4](../../../ONBOARDING.md#4-ps1-implementation-plan-who-builds-what). Current state: [ISSUE_STATUS.md](../../../ISSUE_STATUS.md).
