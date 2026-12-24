# Tasks

- [x] Fireline dashboard: Fire map and How it works destinations, opt-in example playback, empty state, upload processing summary, architecture names, and removal of crew approvals, repeated disclaimers and holistic limitations; verified with unit/API tests and browser walkthrough on the example and a real uploaded run.
- [x] How it works: removed Satellite & photos from its navigation and section content so the page has no upload controls; satellite/photo block parked hidden until Praneeth's upload/navigation changes.
- [x] How it works enhancement: added hero overview and at-a-glance facts, sticky section switcher with section-aware scrolling, design-system section headings, card layouts for evidence and bench charts, six-stage counter, damage-level cards and measured heavy-damage headline; verified in live browser and UI tests.

## Done

- [x] [#14 forecast checks](../../../docs/ps1_blackout/README.md) — weight manifest with version warning, damaged-sensor scores, source trust, local wind, calibration and Wildfire-FM measured. None kept; shipped weights unchanged.
- [x] [#25 M7 experiment](../../../docs/ps1_blackout/neural_spread/RESULTS.md) — 10 training, 4 calibration and 8 test fires, width-44 control, persistence and distance, paired sensor damage, per-fire and training-seed summaries, one separate CAL01 check and output path tests. Keep M7 outside replay. Independent terrain and calibration under outages remain open.
- [x] Organized the 22 Dec 2026 PS1 datasets, app scripts, model/dataset spreadsheets, pipeline notes and supplied hackathon/research archive into purpose-based repository locations
- [x] Private GitHub repo, docs and config
- [x] Organized human-facing documents into archive, research and purpose-based hackathon folders; corrected repository-relative paths and preserved the original brainstorming notes as an archive (20 Dec)
- [x] Narrowed problem statement (`PROBLEM_STATEMENT_CONCRETE_FINAL.md`)
- [x] Downloaders for all sources, Fire Weather Index, spread simulator, tests
- [x] Component architecture records: `app/data/ARCHITECTURE.md`, `app/risk/ARCHITECTURE.md`, `app/spread/ARCHITECTURE.md`, `app/crew/ARCHITECTURE.md`, `app/ps1/ARCHITECTURE.md`, `docs/ps1_blackout/m1_cellular_automaton/ARCHITECTURE.md`, `docs/ps1_blackout/m2_ml_blend/ARCHITECTURE.md`
- [x] Architecture history: `docs/ARCHITECTURE_HISTORY.md` and `docs/README.md` (submission-facing index)
- [x] Canonical catalogs: `human-facing/research/catalogs/{README,DATASETS,RESEARCH_REFERENCES}.md`
- [x] PS1 docs updated: `docs/ps1_blackout/README.md` (caveats, status notes)
- [x] PS1 saved-weight pipeline implemented (commits `126985a`-`c68f4e5`): `app/ps1/replay.py` one-command offline replay, `app/ps1/weights/` (tabular + CNN), input `adapt.py`, `features.py`, `models.py`, `train.py`, `forecast.py`, stateful `tactical.py` with cooldown; tests under `tests/test_ps1_*.py`
- [x] PS1 FastAPI (`app/api/main.py`, upload page in `app/api/runs.py`) and offline HTML map (`app/ui/build_map.py`)
- [x] PS1 multi-model detector/registry/router/M5 image reader added as an experiment (`app/ps1/mm/`), not used by replay
- [x] Six-patch risk evaluation and transfer outputs (`app/data/dataset.py`, `app/risk/evaluate.py`, `app/risk/transfer.py`, `results/risk_nilgiris.json`, `risk_transfer.json`) — 22 Dec
- [x] Stricter burned-area check (`human-facing/research/burned_area_check.py`, 16.1% vs 5.9% shuffled locations)
- [x] Organizer answers recorded (`docs/ps1_blackout/ORGANIZER_QUESTIONS.md`): deadline 24 Dec, no fixed format, own crew logic allowed, core offline; metric still TODO
- [x] Team summary (`SUMMARYOFWORK.TXT`) and component architecture records for API/UI/mm
- [x] Mission 01 trust layer (#21) code + real per-patch report: `app/risk/trust.py` with validation-only prior-shift + Platt/logit calibration, reliability/ECE/Brier vs no-skill, split-conformal sets/interval at 0.90/0.95, robust feature-distance OOD and low-support/`untrusted` flags, trusted/untrusted coverage for both calibrators, CLI report (multi-patch default `trust_report.json`, single-patch `trust_{patch}.json`), `tests/test_risk_trust.py` (**16 passed** on synthetic fixtures); downloaded 56 FIRMS VIIRS-SNPP country files (2012-2025; 2011 HTTP 404), built all six processed tables under git-ignored `data/processed_patches`, and ran `python -m app.risk.trust` / `nilgiris`. `results/trust_report.json` is `status: partial`, `real_data_measured: true`: nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data` (no validation calibration-fit positives); `results/trust_nilgiris.json` `measured`. Real coverage shortfalls, 0.0 fire-class inclusion and blue_mountains 100% low-support/untrusted reported honestly; plus labelled non-evidence synthetic selftest — 22 Dec
- [x] Maintained `ONBOARDING.md`, `ISSUE_STATUS.md`, `ISSUE_WORKFLOW.md`, `ROADMAP.md` as current references
- [x] PS1 crew policies (#2) re-scored on CAL01 with physics-only and saved-model forecasts (`crew_policies.json`) and on held-out synthetic fires SYN006-009 (`crew_policies_synthetic.json`); added uncertainty-aware CVaR policy (200 sampled Bernoulli futures, alpha 0.9, risk weight 0.5), matched-seed evaluation, `evaluate_synthetic_fires` CLI, 15 tactical tests; CVaR loses to Adaptive on CAL01, Greedy leads on synthetic fires (negative results kept) - 22 Dec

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
- [ ] OSM roads and weather for the five transfer patches (data download status: check `~/fireline-data/raw/patches/*/`; team reports all six patches downloaded on Praneeth's machine per `KAGGLE_DATASETS.txt`, not in this checkout)
- [x] Build patch-aware six-patch tables: `app/data/dataset.py` (planned name was `app/data/unified.py`) and `tests/test_dataset.py` ([#19](https://github.com/TeamAtharva/ootyhacks/issues/19)) — 22 Dec
- [x] Build matched held-out patch evaluation and baselines: `app/risk/evaluate.py` and `app/risk/transfer.py` ([#20](https://github.com/TeamAtharva/ootyhacks/issues/20)) — 22 Dec; results mixed
- [x] MCD64A1 access checked 20 Dec: works with no login through the Planetary Computer (`../../research/fetch_burned_area.py`); 2012-2016 fetched (60 months); 16.1% of FIRMS detections match a burn date within 8 days, 5.9% by chance; older month-shuffle 15.8%/0.4% retired
- [ ] Assess imagery/CV evidence only after source, latency, license, and coverage checks ([#18](https://github.com/TeamAtharva/ootyhacks/issues/18)) — M5 image readings pass cleaning; not wired into replay; trained version failed its false-fire rule on 23 Dec (18 of 27 no-fire pictures; second attempt 3 of 27, limit 5%)

## Next
- [x] Calibration, uncertainty, conformal and trust code ([#21](https://github.com/TeamAtharva/ootyhacks/issues/21)) — `app/risk/trust.py` implemented and fixture-tested (`tests/test_risk_trust.py`, **16 passed**)
- [x] Held-out real-data calibration/conformal/OOD evidence for [#21](https://github.com/TeamAtharva/ootyhacks/issues/21) — 5 of 6 patches measured (nilgiris, kutai, simlipal, blue_mountains, kumaon) as separate per-patch measurements; wood_buffalo `insufficient_data` (no validation calibration-fit positives); FIRMS 2012-2025 downloaded and six-patch tables built outside Git; `results/trust_report.json` `partial`, `trust_nilgiris.json` `measured`
- [ ] Follow-up #21 modelling improvements: rare-event fire-class coverage (currently 0.0 at 0.90/0.95), exchangeability/coverage shortfalls, Platt fallback for few-positive patches, and a validation strategy for Wood Buffalo
- [x] Typed offline stage API ([#22](https://github.com/TeamAtharva/ootyhacks/issues/22)) — FastAPI in `app/api/main.py`, tested
- [x] Transparent 2D map and model evidence panel ([#17](https://github.com/TeamAtharva/ootyhacks/issues/17)) — offline HTML map in `app/ui/build_map.py`, tested
- [x] Unseen synthetic-fire score measured 22 Dec (`docs/ps1_blackout/synthetic_scores.json`)
- [ ] Decide whether to connect `app/ps1/mm/` router to replay or remove it from the pitch
- [x] Re-score crew planner on CAL01 and held-out synthetic fires (#2) — `docs/ps1_blackout/outputs/crew_policies.json` and `crew_policies_synthetic.json`: CAL01 Adaptive 125/1,693 (~7%) physics-only, 219 (~13%) saved-model in-sample; CVaR 120.8/210.6 loses to Adaptive; synthetic SYN006-009 (1,273 truth cells) Greedy leads 52/56, Adaptive 30/16, CVaR 27.9/16.1 (negative results kept). Remaining: second real fire
- [x] Fix M5 image unit handling and test one image through detector and cleaning
- [ ] Clean-install test on another machine (done on this computer only in the pinned `.venv`: `.\.venv\Scripts\python.exe -m pytest tests -q` gave **232 passed, 8 warnings in 769.64s (12:49)** and plain collection **232 tests collected in 4.08s**; earlier 129 was a historical clean-install count)
- [x] Ranked top-risk list (`top_risk.csv`, `GET /v1/top-risk/...`, map panel; `b2b91ea`, `ac0a593`) and bounded upload/run interface with one launch command (`POST /v1/runs`, `run_demo.py`, `ac0a593`) — 23 Dec
- [x] Grounded briefing cases (#23, `50fd6f4`): 100 held-out cases, 20 per category, reference self-check only; no candidate explainer scored
- [x] Data cards, findings, limitations, disclosure updated through 22 Dec
- [ ] Demo practice and final offline rehearsal (a fresh clone ran `run_demo.py` on 23 Dec with no GPU and outside connections blocked for the program, on the same computer: all 15 checkpoints `trained_blend`, API answering after 51 s, map drawn with no internet; Sai reports a strict CPU run on the presentation laptop with Wi-Fi off on 23 Dec: all 15 checkpoints `trained_blend`, map opened locally; three runs in a row and the backup video are still to do)
- [x] Consolidated project and data-pipeline references: `../../PROJECT_OVERVIEW.md` and `../../DATA_AND_PIPELINE.md` (20 Dec)
- [x] Problem statement elaborated (`PROBLEM_STATEMENT_CONCRETE_FINAL.md`, 20 Dec)

## Current GitHub issue workflow

The secret mission's minimum deliverable is tracked by [#13](https://github.com/TeamAtharva/ootyhacks/issues/13), [#14](https://github.com/TeamAtharva/ootyhacks/issues/14), [#2](https://github.com/TeamAtharva/ootyhacks/issues/2), and [#15](https://github.com/TeamAtharva/ootyhacks/issues/15), with [#12](https://github.com/TeamAtharva/ootyhacks/issues/12) as the parent. Issue #13 is CPU-only and does not require the work-laptop teammate to use a local GPU.

Beyond-PS1 extensions are intentional, not mission blockers: [#19](https://github.com/TeamAtharva/ootyhacks/issues/19) multi-biome data, [#20](https://github.com/TeamAtharva/ootyhacks/issues/20) cross-biome evaluation, [#21](https://github.com/TeamAtharva/ootyhacks/issues/21) calibrated trust, [#22](https://github.com/TeamAtharva/ootyhacks/issues/22) typed APIs, [#23](https://github.com/TeamAtharva/ootyhacks/issues/23) grounded explanation evaluation, [#18](https://github.com/TeamAtharva/ootyhacks/issues/18) satellite/CV evidence, and [#17](https://github.com/TeamAtharva/ootyhacks/issues/17) transparent map UI. The team considers this extra work a project edge, not wasted effort; see [ISSUE_WORKFLOW.md](../../../docs/team/ISSUE_WORKFLOW.md) for boundaries and dependencies.

The earlier #4/#5/#6/#8/#11 scopes were replaced with tailored new issues #20/#19/#21/#23/#22. #9 is expanded by #17, #7 remains closed because NDWS is poorly matched to the tactical task, #3 is consolidated into #2, and provider-specific/model-router issues remain closed.

PS1 tasks per member: [ONBOARDING.md section 4](../../../docs/team/ONBOARDING.md#4-ps1-implementation-plan-who-builds-what). Current state: [ISSUE_STATUS.md](../../../docs/team/ISSUE_STATUS.md).
