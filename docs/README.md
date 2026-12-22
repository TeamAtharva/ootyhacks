# Fireline documentation index

This directory is the **submission-facing documentation set** for the repository. It covers the Mission 01 "The Fireline" prototype and the newer PS1 "The Blackout" work. Internal planning, event material, dataset source inventories and received-file snapshots live under [`../human-facing/`](../human-facing/README.md).

Status snapshot: 22 December 2026. Several documents were written at different points in the project. Read the scope and date note below before combining numbers from different files.

## Scope and date note

- **Mission 01 risk/spread/crew prototype** (`DATASET_INFO.md`, `SUBMISSION_DOSSIER.md`, `PROBLEM_STATEMENT_CONCRETE_FINAL.md`, `SOLUTION_APPROACH_CONCRETE_FINAL.md`, `PIPELINE_DIAGRAM.md`): results measured on four Indian regions (`nilgiris`, `uttarakhand`, `central`, `mizoram`) or six inventoried patches. They are **not** the PS1 Blackout scores.
- **Trust layer and agent/UI** in that prototype remain planned, not built. The words "calibration" and "conformal" in those documents refer to Mission 01 Stage 2. PS1 has its own cross-fitted isotonic calibration inside `app/ps1/pipeline.py`; that does not implement the Mission 01 trust layer.
- **PS1 "The Blackout"** lives in [`ps1_blackout/`](ps1_blackout/README.md). Its latest results are in [`ps1_blackout/reports/`](ps1_blackout/reports/results.md), [`ps1_blackout/m1_cellular_automaton/RESULTS.md`](ps1_blackout/m1_cellular_automaton/RESULTS.md) and [`ps1_blackout/m2_ml_blend/RESULTS.md`](ps1_blackout/m2_ml_blend/RESULTS.md). Older copies of PS1 notes remain under `app/ps1/` for history and are explicitly marked stale there.
- **Six-patch inventory vs four-region results.** `app/config.py` defines four regions; `app/data/patches.py` defines six cross-biome patches. The four-region transfer table is measured. The six-patch profile and FIRMS inventory are a separate screening dataset, not a six-biome transfer benchmark.
- Items marked `TODO: confirm` (official metric, output format, licences, crew action rules, deadlines) are unverified and must not be presented as facts.

## Canonical documents

| Document | Purpose |
|---|---|
| [`SUBMISSION_DOSSIER.md`](SUBMISSION_DOSSIER.md) | Reviewer-facing summary of Mission 01, results and limits (20 Dec snapshot) |
| [`PROBLEM_STATEMENT_CONCRETE_FINAL.md`](PROBLEM_STATEMENT_CONCRETE_FINAL.md) | Mission 01 working problem statement and research questions |
| [`SOLUTION_APPROACH_CONCRETE_FINAL.md`](SOLUTION_APPROACH_CONCRETE_FINAL.md) | Stage-by-stage implemented vs planned solution |
| [`PIPELINE_DIAGRAM.md`](PIPELINE_DIAGRAM.md) | Target pipeline, data inventory and Parquet notes |
| [`DATASET_INFO.md`](DATASET_INFO.md) | Dataset report, figures and summaries |
| [`FINAL_ARCHITECTURE.md`](FINAL_ARCHITECTURE.md) | Earlier proposed PS1 multi-model/router architecture (kept for history; not the implemented design) |
| [`ps1_blackout/README.md`](ps1_blackout/README.md) | Current PS1 index, results, caveats and backups |
| [`ARCHITECTURE_HISTORY.md`](ARCHITECTURE_HISTORY.md) | Commit-linked history of architecture variants and their status |

## Component architecture records

- [`../app/data/ARCHITECTURE.md`](../app/data/ARCHITECTURE.md)
- [`../app/risk/ARCHITECTURE.md`](../app/risk/ARCHITECTURE.md)
- [`../app/spread/ARCHITECTURE.md`](../app/spread/ARCHITECTURE.md)
- [`../app/crew/ARCHITECTURE.md`](../app/crew/ARCHITECTURE.md)
- [`../app/ps1/ARCHITECTURE.md`](../app/ps1/ARCHITECTURE.md)
- [`ps1_blackout/m1_cellular_automaton/ARCHITECTURE.md`](ps1_blackout/m1_cellular_automaton/ARCHITECTURE.md)
- [`ps1_blackout/m2_ml_blend/ARCHITECTURE.md`](ps1_blackout/m2_ml_blend/ARCHITECTURE.md)

## Internal catalogs and evidence

- [Dataset catalog](../human-facing/research/catalogs/DATASETS.md)
- [Research reference catalog](../human-facing/research/catalogs/RESEARCH_REFERENCES.md)
- [Measured observations](../human-facing/research/FINDINGS.md) and [limitations](../human-facing/research/LIMITATIONS.md)
- [Disclosure log](../human-facing/hackathon/submission/DISCLOSURE.md) and [planning tasks](../human-facing/hackathon/planning/TASKS.md)

## Known duplicate and archived material

- **Figures:** `docs/figures/` is the submission-facing set. Eight figures there are byte-identical to the generated copies in `human-facing/research/results/figures/`; `landcover_bars.png` in `docs/figures/` is also identical to the older `human-facing/research/results/landcover_bars.png`. `docs/figures/05_nilgiris_map_burned_area.png` and `docs/figures/fire_calendar.png` are newer/different versions and are canonical. The research copies are retained because `human-facing/research/make_dataset_report.py` and `profile_data.py` write there.
- **PS1 backup:** `docs/ps1_blackout/pipeline/` and `docs/ps1_blackout/m1_cellular_automaton/`, `m2_ml_blend/` are working backup copies; the runnable PS1 entry points remain in `app/ps1/`. Some backup `m2` scripts still assume the pre-reorganisation `../../m2` layout.
- **Archived snapshots:** `human-facing/archive/received_20261222/` and `human-facing/research/received_20261222/` preserve files received on 22 Dec. They are not canonical when a newer version exists in `docs/` or `human-facing/hackathon/`.
- **Attachments:** source spreadsheets, PDFs and reference DOCX files are in `human-facing/research/attachments/`; `human-facing/hackathon/inputs/` holds a second copy of `Fireline_Datasets.xlsx` because it was delivered as hackathon input. Their catalog records the duplicated hash.
