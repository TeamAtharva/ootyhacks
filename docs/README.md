# Fireline documentation index

This directory is the **submission-facing documentation set** for the repository. It covers the Mission 01 "The Fireline" prototype and the PS1 "The Blackout" work. Internal planning, event material, dataset source inventories and received-file snapshots live under [`../human-facing/`](../human-facing/README.md).

Status snapshot: 23 December 2026 (HEAD `8991418`; includes #15/#17/#22/#23/#26 issue state, #21 trust, M7 expanded synthetic evidence, isolated #18 vision work, and the 232-test pinned `.venv`). Several documents were written at different points in the project. Read the scope and date note below before combining numbers from different files.

## Scope and date note

- **Mission 01 risk/spread/crew prototype** (`DATASET_INFO.md`, `SUBMISSION_DOSSIER.md`, `PROBLEM_STATEMENT_CONCRETE_FINAL.md`, `SOLUTION_APPROACH_CONCRETE_FINAL.md`, `PIPELINE_DIAGRAM.md`): results measured on four Indian regions (`nilgiris`, `uttarakhand`, `central`, `mizoram`) or six inventoried patches. They are **not** the PS1 Blackout scores.
- **Read-only verification (23 Dec 2026):** the committed six-patch result files and the retained four-region-era spread/correction/crew files were checked against the values quoted in [`FINDINGS.md`](../human-facing/research/FINDINGS.md#read-only-verification-23-dec-2026) and match them. No Mission 01 pipeline command was re-run. Focused tests printed 35 passed (3 warnings); the full pinned-`.venv` suite printed 232 passed (8 warnings) after the R5/GPU commits.
- **Mission 01 trust layer** code exists in `app/risk/trust.py` (#21: validation-only prior-shift + Platt/logit calibration, split-conformal sets/intervals, OOD/low-support flags, trusted/untrusted breakdown for both calibrators) and is fixture-tested (`tests/test_risk_trust.py`, 16 passed). Real per-patch measurement ran on 5 of 6 patches: `human-facing/research/results/trust_report.json` is `status: partial`, `real_data_measured: true` (nilgiris, kutai, simlipal, blue_mountains, kumaon measured; wood_buffalo `insufficient_data` due to no validation calibration-fit positives), and `trust_nilgiris.json` is `measured`. These are separate per-patch measurements, not cross-biome validation; conformal coverage missed targets on most patches and fire-class inclusion was 0.0 at these targets; synthetic selftest is labelled non-evidence. Older Mission 01 docs that say "planned, not built" predate this update. Mission 01 agent/UI remain planned. PS1 has its own cross-fitted isotonic calibration inside `app/ps1/pipeline.py` and `app/ps1/train.py`; that is a different system and does not implement or use the Mission 01 trust layer.
- **PS1 "The Blackout"** lives in [`ps1_blackout/README.md`](ps1_blackout/README.md). One launch command is `python run_demo.py --data data/ps1`; the core command is `python app/ps1/replay.py --data data/ps1 --out out` (saved weights, offline, CPU), writing `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, `run_info.json`. The local API adds `GET /v1/top-risk/...` and bounded `POST /v1/runs` upload/run; the offline map has top-risk and upload/run panels. Latest results and evidence: [`ps1_blackout/reports/`](ps1_blackout/reports/results.md), [`ps1_blackout/m1_cellular_automaton/RESULTS.md`](ps1_blackout/m1_cellular_automaton/RESULTS.md), [`ps1_blackout/m2_ml_blend/RESULTS.md`](ps1_blackout/m2_ml_blend/RESULTS.md), [`ps1_blackout/synthetic_scores.json`](ps1_blackout/synthetic_scores.json) (synthetic fires only), and [`ps1_blackout/outputs/crew_policies.json`](ps1_blackout/outputs/crew_policies.json) (CAL01, 10 seeds) and [`ps1_blackout/outputs/crew_policies_synthetic.json`](ps1_blackout/outputs/crew_policies_synthetic.json) (held-out synthetic fires SYN006-009, synthetic-only). Its summary is [`../SUMMARYOFWORK.TXT`](team/SUMMARYOFWORK.TXT). Older copies of PS1 notes remain under `app/ps1/` for history and are explicitly marked stale there.
- **Two Mission 01 risk evaluations exist.** The earlier four-region pipeline (`app/risk/model.py`, `app/config.py`) was followed on 22 Dec by a six-patch patch-aware pipeline (`app/data/dataset.py` → `app/risk/evaluate.py` → `risk_{patch}.json`; `app/risk/transfer.py` → `risk_transfer.json`). The current JSON result files come from the six-patch pipeline; the four-region numbers are retained only in older documents.
- **#18 isolated vision evidence:** PS1 still does not use satellite images. `app/vision/` and `docs/vision/` evaluate external NDWS (US 1 km next-day) and MODIS (250 m 16-day vegetation context) with their own tests; the satellite model also runs on uploaded files at `/satellite`; they are not used by the PS1 forecast or crew plan and are never PS1/CAL01 evidence. PS1 fusion is future work; see [`COMPUTER_VISION_PLAN.md`](COMPUTER_VISION_PLAN.md) and [`vision/README.md`](vision/README.md). Model decisions are in [`../AUDIT.md`](team/AUDIT.md#model-decisions-for-the-submission-team-status-tables-reconciled-with-this-checkout).
- **Organizer answers (22 Dec 2026):** deadline **24 December 2026**; no fixed input or output format; use the provided datasets; own crew logic is allowed; core simulation must run offline; judging areas were listed. Still `TODO: confirm`: the scoring metric and whether the known ignition cell may be used for blind scenarios. See [`ps1_blackout/ORGANIZER_QUESTIONS.md`](ps1_blackout/ORGANIZER_QUESTIONS.md).
- Items marked `TODO: confirm` are unverified and must not be presented as facts. Licences throughout remain `TODO: confirm` unless stated otherwise.

## Canonical documents

| Document | Purpose |
|---|---|
| [`SUBMISSION_DOSSIER.md`](SUBMISSION_DOSSIER.md) | Reviewer-facing summary of Mission 01, results and limits (20 Dec snapshot; see status note for 22 Dec results) |
| [`PROBLEM_STATEMENT_CONCRETE_FINAL.md`](PROBLEM_STATEMENT_CONCRETE_FINAL.md) | Mission 01 working problem statement and research questions |
| [`SOLUTION_APPROACH_CONCRETE_FINAL.md`](SOLUTION_APPROACH_CONCRETE_FINAL.md) | Stage-by-stage implemented vs planned solution |
| [`PIPELINE_DIAGRAM.md`](PIPELINE_DIAGRAM.md) | Target pipeline, data inventory and Parquet notes |
| [`DATASET_INFO.md`](DATASET_INFO.md) | Dataset report, figures and summaries |
| [`FINAL_ARCHITECTURE.md`](FINAL_ARCHITECTURE.md) | Earlier proposed PS1 multi-model/router architecture (kept for history; not the implemented design) |
| [`ARCHITECTURE_PROGRESS.md`](ARCHITECTURE_PROGRESS.md) | Current architecture diagram with the status and issues of every block (source: `ARCHITECTURE_PROGRESS.mmd`) |
| [`ps1_blackout/README.md`](ps1_blackout/README.md) | Current PS1 index, results, caveats and backups |
| [M7 #25](ps1_blackout/neural_spread/CHAITYANYASOLVING.md) | [Protocol](ps1_blackout/neural_spread/ARCHITECTURE.md), [results](ps1_blackout/neural_spread/RESULTS.md) and [expanded metrics](ps1_blackout/outputs/neural_spread_expanded.json). Bounded research follow-ups (best OneCycleLR + EMA 0.114469 / 0.207577 spread PR-AUC, still below the +0.020 gate) are in `neural_spread/{IMPROVEMENT,SCHEDULE_EMA,LOSS_WEIGHTING,FULL_GRID}.md` and `outputs/neural_spread_*.json`. Isolated synthetic-only experiment outside replay. |
| [`ps1_blackout/FINAL_WORKFLOW_PLAN.md`](ps1_blackout/FINAL_WORKFLOW_PLAN.md) | PS1 planning record with run statuses |
| [`ps1_blackout/ORGANIZER_QUESTIONS.md`](ps1_blackout/ORGANIZER_QUESTIONS.md) | Questions sent and the answers received on 22 Dec |
| [`ps1_blackout/PS1_PIPELINE_MAP.txt`](ps1_blackout/PS1_PIPELINE_MAP.txt) | Plain-text PS1 pipeline map |
| [`archived/README.md`](archived/README.md) | Earlier abandoned/superseded PS1 design drafts |
| [`ARCHITECTURE_HISTORY.md`](ARCHITECTURE_HISTORY.md) | Commit-linked history of architecture variants and their status |

Root-level entry points: [`../ONBOARDING.md`](team/ONBOARDING.md) (single reference for humans/agents), [`../SUMMARYOFWORK.TXT`](team/SUMMARYOFWORK.TXT) (team summary), [`../ISSUE_STATUS.md`](team/ISSUE_STATUS.md), [`../ISSUE_WORKFLOW.md`](team/ISSUE_WORKFLOW.md), [`../ROADMAP.md`](team/ROADMAP.md).

## Component architecture records

- [`../app/data/ARCHITECTURE.md`](../app/data/ARCHITECTURE.md)
- [`../app/risk/ARCHITECTURE.md`](../app/risk/ARCHITECTURE.md)
- [`../app/spread/ARCHITECTURE.md`](../app/spread/ARCHITECTURE.md)
- [`../app/crew/ARCHITECTURE.md`](../app/crew/ARCHITECTURE.md)
- [`../app/ps1/ARCHITECTURE.md`](../app/ps1/ARCHITECTURE.md)
- [`../app/ps1/mm/ARCHITECTURE.md`](../app/ps1/mm/ARCHITECTURE.md)
- [`../app/api/ARCHITECTURE.md`](../app/api/ARCHITECTURE.md)
- [`../app/ui/ARCHITECTURE.md`](../app/ui/ARCHITECTURE.md)
- [`ps1_blackout/m1_cellular_automaton/ARCHITECTURE.md`](ps1_blackout/m1_cellular_automaton/ARCHITECTURE.md)
- [`ps1_blackout/m2_ml_blend/ARCHITECTURE.md`](ps1_blackout/m2_ml_blend/ARCHITECTURE.md)

## Internal catalogs and evidence

- [Dataset catalog](../human-facing/research/catalogs/DATASETS.md)
- [Research reference catalog](../human-facing/research/catalogs/RESEARCH_REFERENCES.md)
- [Measured observations](../human-facing/research/FINDINGS.md) and [limitations](../human-facing/research/LIMITATIONS.md)
- [Disclosure log](../human-facing/hackathon/submission/DISCLOSURE.md) and [planning tasks](../human-facing/hackathon/planning/TASKS.md)

## Known duplicate and archived material

- **Figures:** `docs/figures/` is the submission-facing set. Eight figures there are byte-identical to the generated copies in `human-facing/research/results/figures/`; `landcover_bars.png` in `docs/figures/` is also identical to the older `human-facing/research/results/landcover_bars.png`. `docs/figures/05_nilgiris_map_burned_area.png` and `docs/figures/fire_calendar.png` are newer/different versions and are canonical. The research copies are retained because `human-facing/research/make_dataset_report.py` and `profile_data.py` write there.
- **PS1 backup:** `docs/ps1_blackout/pipeline/`, `m1_cellular_automaton/` and `m2_ml_blend/` are retained experiment/backup copies; the runnable PS1 entry point is `app/ps1/replay.py`. The backup scripts' docstrings were updated to post-reorganisation paths; `m1_gpu.py` and `improve.py` still rely on running from `app/ps1` with `PYTHONPATH` set. See each `ARCHITECTURE.md`.
- **Archived snapshots:** `human-facing/archive/received_20261222/` and `human-facing/research/received_20261222/` preserve unique received items only; duplicated older versions were removed on 22 Dec. `human-facing/archive/praneeth_laptop_20261222/` is a 49-file snapshot of laptop-only files added by Praneeth on 22 Dec; its README says it is older, unmaintained and not to be quoted. They are not canonical when a newer version exists in `docs/` or `human-facing/hackathon/`.
- **Local dataset checkout:** `data/` is git-ignored and present locally in this worktree (`git ls-files data` is empty): `data/ps1/` holds the organizer CSVs plus `core_reference`, and `data/vision/` holds external NDWS zarr archives, SFSU U-Net reference files and MODIS MOD13Q1 GeoTIFFs. It is not part of any commit; populate it locally before running PS1 or dataset scripts.
- **Attachments:** source spreadsheets, PDFs and reference DOCX files are in `human-facing/research/attachments/`; `human-facing/hackathon/inputs/` holds a second copy of `Fireline_Datasets.xlsx` because it was delivered as hackathon input. Their catalog records the duplicated hash.
