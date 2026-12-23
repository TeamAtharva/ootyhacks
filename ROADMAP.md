# Roadmap

**Current state:** [ISSUE_STATUS.md](ISSUE_STATUS.md). **Full reference, contracts and run commands:** [ONBOARDING.md](ONBOARDING.md). **Dependency map:** [ISSUE_WORKFLOW.md](ISSUE_WORKFLOW.md). **Team summary:** [SUMMARYOFWORK.TXT](SUMMARYOFWORK.TXT).

Snapshot: 23 December 2026 (HEAD `8991418`; #15/#17/#22/#23/#26 issue state, #2 crew update, #21 trust update). GitHub issues closed as completed on 23 Dec: #2, #12, #14, #15, #22; already closed #1, #3–#11, #13, #16, #23, #24. Open: #17, #18, #19, #20, #21, #25, #26. Earlier docs snapshot through `3f2b558`.

## Minimum deliverable (PS1 "The Blackout" offline replay)

The supported path is implemented:

```powershell
python run_demo.py --data data/ps1
```

One command runs the replay, builds the offline map (with top-risk panel) and starts the local API. The core command `python app/ps1/replay.py --data data/ps1 --out out` writes `forecasts.csv`, `crew_plan.csv`, `top_risk.csv` (20 cells per checkpoint), `run_info.json` (plus `cells.csv` if remapped); `POST /v1/runs` accepts bounded uploads for a background replay. Remaining risks before submission:

1. **Verify the full test suite and a clean offline run** in a fresh environment with all packages from `requirements.txt`; in the pinned `.venv` on 23 Dec, `.\.venv\Scripts\python.exe -m pytest tests -q` gave **221 passed, 8 warnings in 134.00s (0:02:13)** and plain collection gave **221 tests collected in 2.70s** (`pytest.ini`). Fresh-clone offline run: a fresh clone ran `run_demo.py` on 23 Dec with no GPU and outside connections blocked for the program, on the same computer: all 15 checkpoints `trained_blend`, API answering after 51 s, map drawn with no internet.
2. **Confirm the scoring metric and whether the known ignition cell may be used for blind scenarios** with the organizers. Deadline is answered: **24 December 2026**. See `docs/ps1_blackout/ORGANIZER_QUESTIONS.md`.
3. **M5 image input:** unit fix done (M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored). Optional only; no real fire images to prove it works.
4. **Decide the role of `app/ps1/mm/` router**: wire it into `replay.py`, or stop presenting it as live. Its `m2_blend_cnn` plugin currently looks up stored rows in `blind_predictions_v3.csv`.
5. **Rehearse the offline demo** (`python run_demo.py --data data/ps1`, three clean runs and the backup video) and keep all scores labelled with the CAL01 caveat. Top-risk output (`b2b91ea`), upload/run UI and one launch command (`ac0a593`), and CI (`.github/workflows/tests.yml`) are implemented.

## Next evidence work (in the order recorded in `SUMMARYOFWORK.TXT`)

1. **Unseen-fire evidence** - the synthetic score is measured on synthetic fires only (22 Dec), see docs/ps1_blackout/README.md. Still missing: truth from a second real fire.
2. **Crew re-score and improvement** - re-scored on CAL01 (`docs/ps1_blackout/outputs/crew_policies.json`) and on held-out synthetic fires SYN006-009 (`crew_policies_synthetic.json`, synthetic only, 1,273 truth cells), now with treated cells, units used, straight-line travel, and a one-pass controlled-fire counterfactual (`synthetic.simulate_fire` Option A: treated cells cannot ignite after treatment) reporting burned cells/area, saved cells, containment time and reach. CAL01 Adaptive reaches 125/1,693 (~7%) physics-only and 219 (~13%) saved-model (in-sample); CVaR reaches 120.8/210.6 and loses to Adaptive. On synthetic fires Greedy leads reach (52 physics / 56 saved-model), Adaptive reaches 30/16 and CVaR 27.9/16.1; keep these negative reach results. Reach is limited first by budget (CAL01 Adaptive treats 268 distinct cells = 15.8% of truth with ~47% hit precision). Controlled-fire synthetic baseline No Action burns 2,468 cells/2,468 ha; CVaR burns 1,937.9/1,940.7 vs Adaptive 1,950/1,989, `Adaptive+Stage` 1,824/1,834; 3/4 fires still burning at 720 min so aggregate containment time is null (SYN006 contained 10 min). `Adaptive+Stage` raises CAL01 reach 132 physics (+7) and ties saved 219; `Adaptive+Urgency` loses on CAL01 (97/165) and is mixed synthetic (reach 23/25, burned 2,017/1,918), both kept. CAL01 burned/containment are explicitly unavailable (five snapshots only, no counterfactual model). Remaining: truth from a second real fire.
3. **Connect router or remove it from the pitch** — see item 4 above.
4. **Clean-install test** on another machine; not done yet. The same computer is covered: pinned `.venv` `.\.venv\Scripts\python.exe -m pytest tests -q` gave **221 passed, 8 warnings in 134.00s (0:02:13)**; earlier 99/129 counts are historical.
5. **Get the bonus mission text** (not held, per `SUMMARYOFWORK.TXT`) and check its requirements.
6. **Test more damaged inputs** through the adapter/replay (renamed columns, units, missing files, smaller grids are covered by fixtures; more corruption scenarios remain). The saved-model pipeline is now scored with lost, repeated and random readings at two levels (`docs/ps1_blackout/outputs/damaged_sensors.json`, CAL01 only, one damage seed).

Explicitly not planned unless the team decides otherwise: more M2/physics tuning on CAL01 (would fit noise), M1 tuning (plateau), more pretrained models (scale mismatch, no way to prove a gain).

**Model stance for the submission:** no unfinished model is required. M1, M2 and M6 run the full demo. M5, M7 (#25), M3, M4 and FirePFN are not connected; Wildfire-FM was tested and rejected. See the team model-status tables in [`AUDIT.md`](AUDIT.md#model-decisions-for-the-submission-team-status-tables-reconciled-with-this-checkout).

## Mission 01 extensions status

- **#21 Calibrated trust & uncertainty** (`app/risk/trust.py`): **implemented; real per-patch measurement on 5 of 6 patches (`trust_report.json` `status: partial`)**. Validation-only prior-shift + Platt/logit calibration, reliability/ECE/Brier vs no-skill, split-conformal sets/intervals at 0.90/0.95, robust feature-distance OOD and low-support/`untrusted` flags, and trusted/untrusted coverage for both calibrators; `tests/test_risk_trust.py` **16 passed**. FIRMS 2012-2025 files were downloaded (2011 files unavailable, HTTP 404) and all six processed tables built under git-ignored `data/`. Measured nilgiris, kutai, simlipal, blue_mountains, kumaon; wood_buffalo is `insufficient_data` (no validation calibration-fit positives). Real results show conformal coverage shortfalls on nilgiris/kutai/blue_mountains and at 0.90 on kumaon (simlipal met), fire-class inclusion 0.0 everywhere at these targets, blue_mountains 100% low-support/untrusted, and negative Platt Brier skill on kutai/blue_mountains. **Next:** improve rare-event coverage/support (e.g., class-conditional conformal), consider pooled/cross-fitted validation for Wood Buffalo, and keep one-patch results separate from cross-biome validation. Synthetic selftest block remains labelled non-evidence.
- **#18 Satellite/CV evidence fusion**: PS1 demo still does not use satellite images; M5 writes `fraction`, so image readings pass cleaning, but `replay.py` takes no image files. Isolated `app/vision/` evaluates external NDWS/MODIS (28 tests), not used by the PS1 forecast or crew plan and never PS1/CAL01 evidence. PS1 fusion is future work; see `docs/COMPUTER_VISION_PLAN.md` and `docs/vision/README.md`.
- **#23 Grounded explanation evaluation** (`eval/grounded/`, `50fd6f4`): partial; 100 held-out cases (20 per category), reference self-check only; no candidate explainer scored.
- **#19 Multi-biome data foundation**: partially implemented (`app/data/dataset.py`); no `app/data/unified.py`.
- **#20 Cross-biome transfer evaluation**: implemented and evaluated on six patches; results are mixed and low-power for Blue Mountains/Wood Buffalo.
- **#22 Typed offline stage APIs**: implemented as an API over replay output, with an upload-and-run page; trust endpoint not served/wired to #21.
- **#17 Transparent 2D map UI**: implemented as offline HTML map; three saved satellite tiles (#18) appear in a separate section.

## Evidence and safety gates

- Keep PS1 CAL01 evidence separate from Mission 01 regional/extension results.
- Keep the earlier four-region risk results separate from the newer six-patch LOBO results (`risk_nilgiris.json`, `risk_transfer.json`).
- Quote saved-model PS1 scores with their counting mask; do not mix them with the experiment blend+CNN scores.
- Never quote a PS1 score without "one calibration fire, also used for tuning".
- Freeze splits before evaluation; do not use future packets, target labels, or held-out patches in training/calibration.
- Report source coverage, missing labels, sample sizes, uncertainty, and negative results.
- Do not display invented model weights or explanations. Mark unrun/unvalidated models.
- Keep raw data and organizer archives outside Git. All crew/UI outputs are advisory scenarios, not real-world dispatch.
