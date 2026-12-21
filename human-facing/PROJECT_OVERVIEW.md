# Fireline Copilot — project overview

Team 0TY141's working project for Mission 01, “The Fireline.” The attached [`problemStatement.pdf`](research/attachments/problemStatement.pdf) defines the official problem scope for this few-day hackathon.

## Purpose

Measure whether wildfire ignition-risk models transfer to forests with limited local labels, show when their predictions are unreliable, simulate short-horizon spread, and help position a fixed crew budget. The intended system is decision support, not an operational fire forecast.

## Current evidence (20 Dec 2026)

These are measured results in [research/FINDINGS.md](research/FINDINGS.md), not target claims:

- The Nilgiris risk model reaches PR-AUC 0.0163 on 2023–2025 test data, against a fire-history baseline of 0.0015 and a 0.0003 event base rate. Recent-fire features contribute substantially, so this is not a clean new-ignition forecast.
- The four-region Indian transfer experiment reports transferred models outperforming the local fire-history baseline in all four evaluated regions. The model still uses each test region's own fire-history features.
- The spread cellular automaton scores IoU 0.155 at 400 m, below persistence (0.167) and a 200 m buffer (0.172).
- The CVaR crew optimizer does not beat the greedy plan on the reported fresh-fire evaluation. Greedy is the supported demonstration baseline until that changes.
- Learned spread correction also fails to beat the buffer baseline.

Keep these negative results visible. The detailed tables, methods, and caveats are in [research/FINDINGS.md](research/FINDINGS.md) and [research/LIMITATIONS.md](research/LIMITATIONS.md).

## System shape

| Stage | Responsibility | Current code area / interface |
|---|---|---|
| Data | Fetch, grid, features, fire-weather indices | `app/data/` |
| Risk | Cell-level ignition ranking and evaluation | `app/risk/` |
| Spread | Cellular-automaton simulation and correction | `app/spread/` |
| Crew | Crew-placement evaluation | `app/crew/` |
| Interface / agent | Planned decision-support interface; do not present as implemented without verification | Planned in the solution document |

The detailed working problem and technical design are retained in [hackathon/submission/PROBLEM_STATEMENT_CONCRETE_FINAL.md](hackathon/submission/PROBLEM_STATEMENT_CONCRETE_FINAL.md) and [hackathon/submission/SOLUTION_APPROACH_CONCRETE_FINAL.md](hackathon/submission/SOLUTION_APPROACH_CONCRETE_FINAL.md). Data sources, storage, and the canonical pipeline summary are in [DATA_AND_PIPELINE.md](DATA_AND_PIPELINE.md).

## Scope and version reconciliation

The documents contain drafts from different points in the project. The most recent *implemented* evidence and current `app/config.py` use four regions: Nilgiris, Uttarakhand, Central India, and Mizoram. The six-patch list in `app/data/patches.py` and in the solution design is a separate broader patch set; it is not the scope of the reported four-region transfer table. Keep the two scopes distinct unless the team confirms a change.

Likewise, the early month-level profile was only a screening analysis. The later risk and spread results use gridded FIRMS detections. Do not repeat the older claim that only month-level labels exist as the current data state. Dataset provenance and known gaps remain in [research/DATA_CARDS.md](research/DATA_CARDS.md).

## Run and project references

See the [human-facing README](README.md) for the current run commands and setup references. Project decisions and event requirements are in [hackathon/rules/DECISIONS.md](hackathon/rules/DECISIONS.md) and [hackathon/rules/RULES.md](hackathon/rules/RULES.md); the current work schedule is in [hackathon/planning/TIMELINE.md](hackathon/planning/TIMELINE.md). Do not treat unconfirmed event details as facts.

## Open confirmations

- Official judging rubric and secret-mission details, if separate from the problem statement.
- Whether the active evaluation scope should remain the implemented four Indian regions or expand to the six-patch design.
- Data-source licensing/attribution items marked `TODO: confirm` in the data cards and disclosure log.
- Consistent evaluation and label definitions across risk, spread, and transfer experiments.
