# Research catalogs

Canonical reference inventories derived from spreadsheets, PDFs, received archives and code inspection. These catalogs are the single source of truth for dataset and research provenance. They supersede scattered spreadsheet rows and duplicate markdown tables.

## Files

| File | Purpose |
|---|---|
| [`DATASETS.md`](DATASETS.md) | All fire, weather, terrain, land-cover, OSM, benchmark and PS1 datasets with source, format, licence status, and implementation status |
| [`RESEARCH_REFERENCES.md`](RESEARCH_REFERENCES.md) | Papers, models, repos and benchmarks with claims, verification status and how (or whether) they are adapted |

## Source material

These catalogs consolidate and de-duplicate:

- `human-facing/research/attachments/Wildfire_Datasets_Master.xlsx` (28 rows)
- `human-facing/hackathon/inputs/Fireline_Datasets.xlsx` (22 + starter pack)
- `docs/ps1_blackout/Fireline_Benchmark_Model_Downloads.xlsx` (17 benchmark rows)
- `human-facing/research/attachments/Model_Download_Checklist.xlsx` (13 items)
- `human-facing/research/attachments/Wildfire_Model_Choices_v3.xlsx` (8 model rows)
- `human-facing/hackathon/reference/OOTY_HACKS_Resource_Bank.md` (Parts A, B, C1-C7)
- `human-facing/research/attachments/problemStatement.pdf` and `PS1_THE_BLACKOUT_Participant_Release.pdf`
- `human-facing/research/attachments/Fireline_Ignition_Causes_100.docx`
- `human-facing/hackathon/inputs/Fireline_Datasets_1.xlsx` (22 Dec handover update)
- `human-facing/hackathon/reference/PS2_THE_GHOST_POPULATION_Participant_Mission.pdf` (22 Dec handover extra)
- `data/` local checkout (git-ignored; see `human-facing/research/catalogs/DATASETS.md` section G)
- `human-facing/research/PRIOR_WORK.md`, `MODEL_COMBINATION.md`, `ARCHITECTURE_OVERHAUL.md`
- Code inspection of `app/data/`, `app/risk/`, `app/spread/`, `app/crew/`, `app/ps1/`, `docs/ps1_blackout/`

## Conventions

- Licences marked `TODO: confirm` have not been verified on the source page. Do not assume they are correct.
- "Abstract only" means the paper's abstract was read; the full text was not verified.
- "Not run" / "Not built" means the model or experiment exists in the literature or spreadsheet but has no code or outputs in this repository.
- Items present in multiple sources are listed once with all references.
- Raw and processed data live outside Git under `FIRELINE_DATA`; this catalog records what the code *can* fetch and what has been *measured*, not what is committed.

## Maintenance

When adding a new dataset, model or paper:
1. Add an entry to the appropriate catalog with source, claim, verification status and adaptation notes.
2. Update `human-facing/hackathon/submission/DISCLOSURE.md` if it is first use in the project.
3. Record observations in `human-facing/research/FINDINGS.md` and weaknesses in `human-facing/research/LIMITATIONS.md`.
4. Never invent a licence, deadline, score or rule; write `TODO: confirm`.

## Cross-references

- Implemented pipelines: `app/data/ARCHITECTURE.md`, `app/risk/ARCHITECTURE.md`, `app/spread/ARCHITECTURE.md`, `app/crew/ARCHITECTURE.md`, `app/ps1/ARCHITECTURE.md`
- PS1 experiments: `docs/ps1_blackout/m1_cellular_automaton/ARCHITECTURE.md`, `docs/ps1_blackout/m2_ml_blend/ARCHITECTURE.md`
- Submission documents: `docs/SUBMISSION_DOSSIER.md`, `docs/PROBLEM_STATEMENT_CONCRETE_FINAL.md`, `docs/SOLUTION_APPROACH_CONCRETE_FINAL.md`
