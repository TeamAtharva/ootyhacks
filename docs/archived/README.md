# Archived Architecture & Design Documents

Historical design documents, superseded proposals, and early drafts preserved for context. These are **not** the current implementation.

## Contents

| File | Original Date | Status | Superseded By |
|------|---------------|--------|---------------|
| `wildfire_pipeline_router_9models.md` | ~21 Dec 2026 | Abandoned | `../FINAL_ARCHITECTURE.md` (which documents both this and the replacement) |
| `wildfire_pipeline_ps1_trustfirst.md` | ~21 Dec 2026 | Superseded (more detailed) | `../FINAL_ARCHITECTURE.md`, `../ps1_blackout/` implementation |

## Notes

- The "router + 9 SOTA models" design (`wildfire_pipeline_router_9models.md`) was abandoned because PS1 input type is known (thermal/weather/terrain tables), model compression was unnecessary (LightGBM + CA runs on CPU), and the task is state reconstruction + short-horizon forecast, not next-day risk.
- The PS1 trust-first pipeline (`wildfire_pipeline_ps1_trustfirst.md`) was the detailed plan that became the implemented `app/ps1/` code and `docs/ps1_blackout/` experiments. `../FINAL_ARCHITECTURE.md` captures the high-level architecture; this file has more step-by-step detail.
- See `../ARCHITECTURE_HISTORY.md` for the full commit-linked history.
