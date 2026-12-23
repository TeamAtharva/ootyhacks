# Issue Status

**Snapshot:** 23 December 2026 (current HEAD `8991418`; reconciled after `b2b91ea`, `ac0a593`, `5e194e7`, `4cff2a2`, `188ebc8` and `50fd6f4`). GitHub issue state on 23 Dec: **closed as completed #2, #12, #14, #15, #22**; already closed #1, #3–#11, #13, #16, #23, #24. **Open:** #17 (UI, #26 active), #18 (satellite/CV, partial), #19, #20, #21, #25 (M7 follow-up, Chaitanya), #26 (active UI polish). Prior docs snapshot `3f2b558`.
**Full reference:** [ONBOARDING.md](ONBOARDING.md) has ownership, contracts, commands and evidence separation. [ISSUE_WORKFLOW.md](ISSUE_WORKFLOW.md) has the dependency map. [ROADMAP.md](ROADMAP.md) has remaining priorities.

## Core PS1 delivery

| Issue | Status | What works | What is missing / caveat |
|---|---|---|---|
| [#12 - Core and extension roadmap](https://github.com/TeamAtharva/ootyhacks/issues/12) | Closed 23 Dec (parent roadmap) | Context and work split | Superseded by per-issue status and current docs |
| [#13 - CPU-only packet snapshots](https://github.com/TeamAtharva/ootyhacks/issues/13) | Implemented & fixture-tested | `clean.load_snapshot`/`build_snapshot`, `adapt.py`: late packets excluded; renamed columns/units/sensors, missing optional tables and smaller grids handled with warnings; unknown units reported | New sensor names map to the 4 trained source slots; grids >64x64 rejected |
| [#14 - State reconstruction and forecasts](https://github.com/TeamAtharva/ootyhacks/issues/14) | Implemented; closed 23 Dec; CAL01 and synthetic unseen-fire scores measured separately | Saved weights in `app/ps1/weights/` (Blend + CNN), `train.py`, `forecast.predict_snapshot`, `apply_constraints`, `forecast_eval.py` | One real fire, tuned on it. Synthetic scores are not real-fire evidence. `source_trust.py`, `wind.py` and probability calibration were measured on 23 Dec and left out: none met the keep rule ([numbers](docs/ps1_blackout/README.md)). On CAL01 the left-out model does not beat physics at 30 minutes on all burnable cells |
| [#2 - Tactical simulation and crew policies](https://github.com/TeamAtharva/ootyhacks/issues/2) | Implemented & evaluated; closed 23 Dec; CAL01 and held-out synthetic fires (synthetic only); G11 controlled-fire simulation added | `tactical.py`: position carry-over, `cooldown_min`, capacity, 36-min arrival window; compares No Action/Random/Nearest/Greedy/Adaptive plus uncertainty-aware CVaR (200 sampled Bernoulli futures, alpha 0.9, risk weight 0.5); `evaluate_policies` 10-seed summary with treated cells, units used, straight-line travel distance, reach; `evaluate_synthetic_fires` + `--synthetic 4` (SYN006-009) with controlled-fire counterfactual. `synthetic.simulate_fire(treated=..., return_trace=...)` Option A blocks ignition in treated cells after treatment time (identical output when untreated) and returns burned cells/area (1 ha/cell) + containment time. CAL01 physics-only: Adaptive 125/1,693 (~7%, 268 treated, 6 units, 57.8 km), CVaR 120.8 (108-129); saved-model (in-sample): Adaptive 219 (~13%), CVaR 210.6 (199-221). `Adaptive+Stage` 132 physics / 219 saved; `Adaptive+Urgency` 97/165 (negative). Synthetic-only (1,273 truth cells): physics Greedy 52, Nearest 40, Adaptive 30, CVaR 27.9 (23-33), Random 22.6; saved-model Greedy 56, Random 34.3, Nearest 32, Adaptive 16, CVaR 16.1 (8-21); Adaptive 24 unit-fire deployments, 883/958 cells treated, 183.5/194.2 km travel. Controlled-fire synthetic baseline No Action 2,468 cells/2,468 ha: CVaR lowest burned among standard (1,937.9 physics / 1,940.7 saved vs Adaptive 1,950/1,989), Adaptive+Stage 1,824/1,834, Adaptive+Urgency 2,017/1,918; 3/4 fires still burning at 720 min so aggregate containment time null (SYN006 contained 10 min) | CVaR is a negative result vs Adaptive on CAL01 reach and does not beat Greedy on synthetic reach; Greedy leads on synthetic unseen reach, while controlled burned is mixed (CVaR lower burned, Adaptive+Stage best). CAL01 burned cells/area/containment are explicitly unavailable (only five snapshots, no counterfactual). Controlled-fire burned/area/containment is a one-pass best-case synthetic counterfactual (baseline plans, Option A, natural burn-out; straight-line travel only; containment horizon-limited). CAL01 saved-model scores are in-sample/optimistic; no second real fire. Crew logic is our assumption, allowed by organizers; advice only |
| [#15 - Offline replay and packaging](https://github.com/TeamAtharva/ootyhacks/issues/15) | Implemented & fixture-tested; closed 23 Dec | `python app/ps1/replay.py --data data/ps1 --out out` → `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, `run_info.json` (plus `cells.csv` if remapped); visible `physics_fallback`; reads checkpoints/scenarios from input; `.venv` suite **221 passed, 8 warnings**, CI in `.github/workflows/tests.yml` | Clean install in a new environment on the same computer: all 15 checkpoints `trained_blend`. Another computer: not verified. One command: `python run_demo.py --data data/ps1` |
| [#22 - Typed offline stage APIs](https://github.com/TeamAtharva/ootyhacks/issues/22) | Implemented & tested; closed 23 Dec | FastAPI in `app/api/main.py` over replay output including `GET /v1/top-risk/...`, plus bounded upload/run (`POST /v1/runs`, `GET /v1/runs/{run_id}`, `/results`, `/map`) in `app/api/runs.py`; `GET /` serves the upload page; provenance on every answer; no dispatch endpoint | Trust endpoint not served (`/v1/stages` reports unavailable); `app/risk/trust.py` (#21) is not wired into the PS1 API |
| [#17 - Transparent 2D map UI](https://github.com/TeamAtharva/ootyhacks/issues/17) | Implemented & tested; UI polish in #26 | `app/ui/build_map.py` → one self-contained offline `map.html` with a top-risk panel and, in served mode, an upload/run panel; labelled as not an operational forecast; no external URLs | The map shows three saved satellite test tiles (#18) as separate evidence, and `/satellite` runs the model on an uploaded file; there is no satellite layer over the PS1 grid |

### [#25 — M7 neural spread](https://github.com/TeamAtharva/ootyhacks/issues/25)

Experimental only. The [three-run comparison](docs/ps1_blackout/neural_spread/RESULTS.md) used 30 new synthetic test fires, 25 with spread positives. Raw M7 trailed the refitted blend by 0.009555 / 0.021839 PR-AUC at 30 / 60 minutes. Wins were 12/25 and 7/25. Neither horizon met the [predeclared rule](docs/ps1_blackout/neural_spread/FOLLOWUP.md). Validation-only calibration improved standard M7 reliability but did not justify deployment. CAL01 remains one tuned scenario. Registry status stays `skip` with no change to replay or shared weights.

## Beyond-PS1 extensions (optional, not PS1 release gates)

| Issue | Status | Current state |
|---|---|---|
| [#19 - Multi-biome data foundation](https://github.com/TeamAtharva/ootyhacks/issues/19) | Partially implemented | `app/data/dataset.py` builds patch-aware 1 km tables for 6 patches under `FIRELINE_DATA/processed_patches/`; `tests/test_dataset.py` (requires `rasterio`) |
| [#20 - Cross-biome transfer evaluation](https://github.com/TeamAtharva/ootyhacks/issues/20) | Implemented & evaluated | `app/risk/evaluate.py` and `transfer.py` produced current `risk_nilgiris.json` and `risk_transfer.json` (6-patch LOBO). Mixed results; see `FINDINGS.md` |
| [#21 - Calibration and conformal trust](https://github.com/TeamAtharva/ootyhacks/issues/21) | Implemented & measured on 5 of 6 patches; Wood Buffalo insufficient | `app/risk/trust.py`: validation-only `prior_shift` + Platt/logit calibration (no isotonic default), reliability/ECE/Brier vs no-skill, split-conformal binary sets + absolute-residual intervals at target 0.90/0.95, robust feature-distance OOD and low-support/`untrusted` flags, trusted/untrusted coverage for both calibrators, report CLI (default `trust_report.json` multi-patch / `trust_{patch}.json` single patch). `tests/test_risk_trust.py` **16 passed** on synthetic fixtures. Real data: 56 FIRMS VIIRS-SNPP country files downloaded (2012-2025; 2011 HTTP 404), six-patch tables built under git-ignored `data/`, `human-facing/research/results/trust_report.json` is `status: partial`, `real_data_measured: true`; measured nilgiris, kutai, simlipal, blue_mountains, kumaon; wood_buffalo `insufficient_data` (no validation calibration-fit positives). Per-patch results are not cross-biome validation: conformal coverage missed 0.90/0.95 on nilgiris (0.8844/0.9454), kutai (0.8718/0.9362), blue_mountains (0.7954/0.8958), and 0.90 on kumaon (0.8995); simlipal met both (0.9575/0.9790); fire-class inclusion 0.0 everywhere at these targets; blue_mountains 100% low-support/untrusted; Platt Brier skill negative on kutai (-0.0123) and blue_mountains (-0.7222). `trust_nilgiris.json` single-patch report is `measured` |
| [#23 - Grounded explanation evaluation](https://github.com/TeamAtharva/ootyhacks/issues/23) | Closed; partial implementation | `eval/grounded/`: 100 held-out cases, 20 in each of five categories, structured answers only. The reference run is a self-check; no candidate explainer has been scored |
| [#18 - Satellite/CV evidence fusion](https://github.com/TeamAtharva/ootyhacks/issues/18) | Open, partial (PS1 integration future work) | `app/vision/` scores external NDWS (US 1 km next-day) and checks MODIS 250 m 16-day vegetation context (`docs/vision/`; 28 tests); external evidence only, not PS1/CAL01 evidence and not used by the PS1 forecast or crew plan. The demo map shows three saved tiles in a separate section (`docs/vision/demo_tiles.json`). See `docs/COMPUTER_VISION_PLAN.md` and `docs/vision/README.md`. `app/ps1/mm/m5_image.py`: M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored |
| [#26 - Judge-ready demo page](https://github.com/TeamAtharva/ootyhacks/issues/26) | Open, active | UI polish (`188ebc8`): home screen, progress, result tabs and map detail on the served demo page; 15 new UI/API tests. Does not change the PS1 replay or its evidence |
| [#29 - NEEDFORHELP_CHANGEINPIPELINE](https://github.com/TeamAtharva/ootyhacks/issues/29) | Open, waiting for Niranjan | Asks whether to drop the unused `app/ps1/mm/` router from the pitch, connect it, or connect only its input check. No pipeline or pitch change on this point until it is answered. |

**Open beyond-PS1 work:** #19 (multi-biome data), #20 (cross-biome transfer), #21 (trust; measured on 5 of 6 patches, not wired to the PS1 API), #25 (M7 follow-up complete; kept experimental with registry `skip`; synthetic only, no replay connection) and #26 (UI polish). #17 remains open for the UI; #18 remains open for satellite/CV evidence; #23 is closed with a partial implementation.

## Closed history and replacements

| Closed issue(s) | Current disposition |
|---|---|
| [#5](https://github.com/TeamAtharva/ootyhacks/issues/5) | Tailored successor: [#19](https://github.com/TeamAtharva/ootyhacks/issues/19). |
| [#4](https://github.com/TeamAtharva/ootyhacks/issues/4) | Tailored successor: [#20](https://github.com/TeamAtharva/ootyhacks/issues/20). |
| [#6](https://github.com/TeamAtharva/ootyhacks/issues/6) | Tailored successor: [#21](https://github.com/TeamAtharva/ootyhacks/issues/21). |
| [#11](https://github.com/TeamAtharva/ootyhacks/issues/11) | Tailored successor: [#22](https://github.com/TeamAtharva/ootyhacks/issues/22). |
| [#9](https://github.com/TeamAtharva/ootyhacks/issues/9) | Expanded by [#17](https://github.com/TeamAtharva/ootyhacks/issues/17); old UI ticket remains closed to avoid duplicate ownership. |
| [#7](https://github.com/TeamAtharva/ootyhacks/issues/7) | Remains closed: NDWS is US-only/next-day and poorly matched to the tactical task; [#18](https://github.com/TeamAtharva/ootyhacks/issues/18) investigates a better-fitted imagery path. |
| [#3](https://github.com/TeamAtharva/ootyhacks/issues/3) | Consolidated into [#2](https://github.com/TeamAtharva/ootyhacks/issues/2). |
| [#8](https://github.com/TeamAtharva/ootyhacks/issues/8) | Tailored provider-neutral successor: [#23](https://github.com/TeamAtharva/ootyhacks/issues/23); AdaptionAI-specific dataset/training requirements were removed. |
| [#1](https://github.com/TeamAtharva/ootyhacks/issues/1), [#10](https://github.com/TeamAtharva/ootyhacks/issues/10), [#16](https://github.com/TeamAtharva/ootyhacks/issues/16) | Remain closed: platform-specific strategy/SFT and the unimplemented multi-model router lack confirmed terms or held-out evidence for a current task. |

## PS1 status (23 December 2026)

**The supported chain runs offline from one command (per team verification):**

```powershell
python run_demo.py --data data/ps1
```

The core command `python app/ps1/replay.py --data data/ps1 --out out` writes `forecasts.csv`, `crew_plan.csv`, `top_risk.csv` (20 cells per checkpoint), `run_info.json` (plus `cells.csv` if remapped).

- **Saved model used by replay:** CAL01 leave-one-cutoff-out PR-AUC: `burning_now` 0.454, `affected_now` 0.957. New-fire scores depend on the scoring mask: `.525/.665` (30/60 min) on truly unaffected cells with `given_unaffected=True`, `.365/.521` default on truly unaffected cells, `.257/.411` default on all burnable cells, `.132/.236` on all burnable cells without the `(1 - affected)` factor.
- **Experiment record (not saved model):** blend v2 + 30% augmented CNN `.448/.554/.696`; blend v2 `.450/.522/.666`; naive `.177/.166/.259`. Seed noise about ±.01 (3-seed mean ~.546/.691).
- **Organizer answers (22 Dec):** deadline **24 December 2026**; no fixed input/output format; use provided datasets; own crew logic allowed; core simulation offline. **Still `TODO: confirm`:** scoring metric and whether the known ignition cell may be used for blind scenarios. Details: `docs/ps1_blackout/ORGANIZER_QUESTIONS.md`.

### Known problems to fix or disclose

| Problem | State |
|---|---|
| All real-fire scores come from CAL01, which was also used for tuning | Open. No other real truth supplied |
| New-fire scores change a lot with the scoring mask | `TODO: confirm` metric with organizers |
| Unseen synthetic-fire scores | Measured 22 Dec (`docs/ps1_blackout/synthetic_scores.json`); synthetic only |
| Router/replay separation | `app/ps1/mm/` is not used by `replay.py`; its M2 plugin looks up `blind_predictions_v3.csv` |
| M5 image input | **Partial**: M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files, is not connected to the demo. A trained version was tested on 109 real thermal pictures (FLAME 3, not PS1): best F1 .769, but false fire in 18 of 27 no-fire pictures, so it stays off ([`m5_eval.json`](docs/vision/m5_eval.json)). Optional; no unfinished model is required for submission (M1/M2/M6 run the demo; see `AUDIT.md`) |
| Crew score | CAL01 re-score (`docs/ps1_blackout/outputs/crew_policies.json`): Adaptive 125/1,693 (~7%) physics-only and 219 (~13%) saved-model; CVaR 120.8 and 210.6, losing to Adaptive; outputs add treated cells/units/travel and mark CAL01 burned/containment unavailable. Held-out synthetic fires SYN006-009 (`crew_policies_synthetic.json`, 1,273 truth cells, synthetic only): Greedy leads reach (52 physics / 56 saved model), Adaptive 30/16, CVaR 27.9/16.1; controlled-fire re-simulation baseline 2,468 cells/2,468 ha, CVaR burns 1,937.9/1,940.7 vs Adaptive 1,950/1,989, Adaptive+Stage 1,824/1,834; aggregate containment time null because 3/4 fires still burning at 720 min (SYN006 contained 10 min); units/reach/travel reported. `Adaptive+Stage` 132/219 CAL01, `Adaptive+Urgency` 97/165 negative. Saved-model CAL01 crew score is in-sample/optimistic; still no second real fire |
| `source_trust.py`, `wind.py` | Implemented, measured, left out of the model (switches off by default) |
| Tests | Pinned `.venv` on 23 Dec: `.\.venv\Scripts\python.exe -m pytest tests -q` gave **221 passed, 8 warnings in 134.00s (0:02:13)**; `.\.venv\Scripts\python.exe -m pytest --collect-only -q \| Select-Object -Last 3` gave **221 tests collected in 2.70s** (`pytest.ini`). `tests/test_ps1_tactical.py` **17 passed**. Earlier 101/129/194 counts are historical. |
| Fresh clone | Verified on this computer: a fresh clone ran `run_demo.py` on 23 Dec with no GPU and outside connections blocked for the program, on the same computer: all 15 checkpoints `trained_blend`, API answering after 51 s, map drawn with no internet. Sai reports a strict CPU run on the presentation laptop with Wi-Fi off on 23 Dec: all 15 checkpoints `trained_blend`, map opened locally. Clean install on another computer: not verified |
| Blind predicted totals | 5-35% above CAL01-implied level; no blind truth |
| Old `app/ps1/results*.md`, `PS1_FULL_REPORT.md` | Pre-22-Dec v1 records; prefer `docs/ps1_blackout/reports/` |
| `docs/ps1_blackout/requirements.txt` vs root `requirements.txt` | The three pins that matter to the saved weights now agree: scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.6. Root is canonical |

## Guardrails

- Keep PS1 blind replay and regional research claims separate.
- Preserve a CPU path; #13 specifically requires no local GPU.
- Keep raw data and organizer archives outside Git; record licences, provenance, coverage and missingness.
- Treat all outputs as decision support/scenarios, not operational dispatch or guaranteed forecasts.
- Never quote a PS1 score without "one calibration fire, also used for tuning".
- No unfinished model is required: M1, M2 and M6 run the full demo; M5/M7/M3/M4/FirePFN are not connected (`skip`) and Wildfire-FM was tested and rejected. Do not claim real-fire M7 validation or PS1 satellite-image fusion; `app/vision/` is isolated external evidence.
