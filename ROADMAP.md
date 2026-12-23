# Roadmap

**Current state:** [ISSUE_STATUS.md](ISSUE_STATUS.md). **Full reference, contracts and run commands:** [ONBOARDING.md](ONBOARDING.md). **Dependency map:** [ISSUE_WORKFLOW.md](ISSUE_WORKFLOW.md). **Team summary:** [SUMMARYOFWORK.TXT](SUMMARYOFWORK.TXT).

Snapshot: 22 December 2026 (#2 crew update and #21 trust update; earlier docs snapshot through `3f2b558`).

## Minimum deliverable (PS1 "The Blackout" offline replay)

The supported path is implemented:

```powershell
python app/ps1/replay.py --data data/ps1 --out out
```

It reads any organizer-style folder through the adapter, predicts with saved weights (`app/ps1/weights/`), falls back to physics with a visible label, applies output constraints, and writes forecasts, crew plan and run info. Remaining risks before submission:

1. **Verify the full test suite and a clean offline run** in a fresh environment with all packages from `requirements.txt`; in this environment after installing `lightgbm`/`torch`/`rasterio`/`pyarrow`/`ortools`/`fastapi`, full `python -m pytest tests -q -p no:cacheprovider` gave **99 passed** (76.42s, 4 warnings). Superseded on 23 Dec: in a clean install of `requirements.txt` on Windows on 23 Dec, plain `python -m pytest` gave **129 passed** (GitHub Actions skips one of these, which needs organizer data). Fresh-clone offline run: a fresh clone ran `run_demo.py` on 23 Dec with no GPU and outside connections blocked for the program, on the same computer: all 15 checkpoints `trained_blend`, API answering after 51 s, map drawn with no internet.
2. **Confirm the scoring metric and whether the known ignition cell may be used for blind scenarios** with the organizers. Deadline is answered: **24 December 2026**. See `docs/ps1_blackout/ORGANIZER_QUESTIONS.md`.
3. **M5 image input:** unit fix done (M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored). Wire it into `replay.py` only if image input will be shown.
4. **Decide the role of `app/ps1/mm/` router**: wire it into `replay.py`, or stop presenting it as live. Its `m2_blend_cnn` plugin currently looks up stored rows in `blind_predictions_v3.csv`.
5. **Rehearse the offline demo** (`replay.py` → `app/ui/build_map.py` → `app/api/main.py`) and keep all scores labelled with the CAL01 caveat.

## Next evidence work (in the order recorded in `SUMMARYOFWORK.TXT`)

1. **Unseen-fire evidence** - the synthetic score is measured on synthetic fires only (22 Dec), see docs/ps1_blackout/README.md. Still missing: truth from a second real fire.
2. **Crew re-score and improvement** - re-scored on CAL01 (`docs/ps1_blackout/outputs/crew_policies.json`) and on held-out synthetic fires SYN006-009 (`crew_policies_synthetic.json`, synthetic only, 1,273 truth cells), now with treated cells, units used, straight-line travel, and a one-pass controlled-fire counterfactual (`synthetic.simulate_fire` Option A: treated cells cannot ignite after treatment) reporting burned cells/area, saved cells, containment time and reach. CAL01 Adaptive reaches 125/1,693 (~7%) physics-only and 219 (~13%) saved-model (in-sample); CVaR reaches 120.8/210.6 and loses to Adaptive. On synthetic fires Greedy leads reach (52 physics / 56 saved-model), Adaptive reaches 30/16 and CVaR 27.9/16.1; keep these negative reach results. Reach is limited first by budget (CAL01 Adaptive treats 268 distinct cells = 15.8% of truth with ~47% hit precision). Controlled-fire synthetic baseline No Action burns 2,468 cells/2,468 ha; CVaR burns 1,937.9/1,940.7 vs Adaptive 1,950/1,989, `Adaptive+Stage` 1,824/1,834; 3/4 fires still burning at 720 min so aggregate containment time is null (SYN006 contained 10 min). `Adaptive+Stage` raises CAL01 reach 132 physics (+7) and ties saved 219; `Adaptive+Urgency` loses on CAL01 (97/165) and is mixed synthetic (reach 23/25, burned 2,017/1,918), both kept. CAL01 burned/containment are explicitly unavailable (five snapshots only, no counterfactual model). Remaining: truth from a second real fire.
3. **Connect router or remove it from the pitch** — see item 4 above.
4. **Clean-install test** on another machine; not done yet. The same computer is covered: in a clean install of `requirements.txt` on Windows on 23 Dec, plain `python -m pytest` gave **129 passed** (GitHub Actions skips one of these, which needs organizer data).
5. **Get the bonus mission text** (not held, per `SUMMARYOFWORK.TXT`) and check its requirements.
6. **Test more damaged inputs** through the adapter/replay (renamed columns, units, missing files, smaller grids are covered by fixtures; more corruption scenarios remain). The saved-model pipeline is now scored with lost, repeated and random readings at two levels (`docs/ps1_blackout/outputs/damaged_sensors.json`, CAL01 only, one damage seed).

Explicitly not planned unless the team decides otherwise: more M2/physics tuning on CAL01 (would fit noise), M1 tuning (plateau), more pretrained models (scale mismatch, no way to prove a gain).

## Mission 01 extensions status

- **#21 Calibrated trust & uncertainty** (`app/risk/trust.py`): **implemented; real per-patch measurement on 5 of 6 patches (`trust_report.json` `status: partial`)**. Validation-only prior-shift + Platt/logit calibration, reliability/ECE/Brier vs no-skill, split-conformal sets/intervals at 0.90/0.95, robust feature-distance OOD and low-support/`untrusted` flags, and trusted/untrusted coverage for both calibrators; `tests/test_risk_trust.py` **16 passed**. FIRMS 2012-2025 files were downloaded (2011 files unavailable, HTTP 404) and all six processed tables built under git-ignored `data/`. Measured nilgiris, kutai, simlipal, blue_mountains, kumaon; wood_buffalo is `insufficient_data` (no validation calibration-fit positives). Real results show conformal coverage shortfalls on nilgiris/kutai/blue_mountains and at 0.90 on kumaon (simlipal met), fire-class inclusion 0.0 everywhere at these targets, blue_mountains 100% low-support/untrusted, and negative Platt Brier skill on kutai/blue_mountains. **Next:** improve rare-event coverage/support (e.g., class-conditional conformal), consider pooled/cross-fitted validation for Wood Buffalo, and keep one-patch results separate from cross-biome validation. Synthetic selftest block remains labelled non-evidence.
- **#18 Satellite/CV evidence fusion**: partial; M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored.
- **#23 Grounded explanation evaluation** (`eval/grounded/`): not built.
- **#19 Multi-biome data foundation**: partially implemented (`app/data/dataset.py`); no `app/data/unified.py`.
- **#20 Cross-biome transfer evaluation**: implemented and evaluated on six patches; results are mixed and low-power for Blue Mountains/Wood Buffalo.
- **#22 Typed offline stage APIs**: implemented as an API over replay output, with an upload-and-run page; trust endpoint not served/wired to #21.
- **#17 Transparent 2D map UI**: implemented as offline HTML map; no imagery layer until #18.

## Evidence and safety gates

- Keep PS1 CAL01 evidence separate from Mission 01 regional/extension results.
- Keep the earlier four-region risk results separate from the newer six-patch LOBO results (`risk_nilgiris.json`, `risk_transfer.json`).
- Quote saved-model PS1 scores with their counting mask; do not mix them with the experiment blend+CNN scores.
- Never quote a PS1 score without "one calibration fire, also used for tuning".
- Freeze splits before evaluation; do not use future packets, target labels, or held-out patches in training/calibration.
- Report source coverage, missing labels, sample sizes, uncertainty, and negative results.
- Do not display invented model weights or explanations. Mark unrun/unvalidated models.
- Keep raw data and organizer archives outside Git. All crew/UI outputs are advisory scenarios, not real-world dispatch.
