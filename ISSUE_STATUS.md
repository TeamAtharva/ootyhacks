# Issue status

Snapshot: 22 December 2026. The original issue set was reviewed against the current PS1 architecture. Useful beyond-PS1 work was rewritten as new, tailored issues rather than reopening stale descriptions. See [issue workflow](ISSUE_WORKFLOW.md) for ownership, interfaces, dependencies, and the dataset-scope screenshot.

## Core PS1 delivery

| Issue | Status | Scope |
|---|---|---|
| [#12 - Core and extension roadmap](https://github.com/TeamAtharva/ootyhacks/issues/12) | Open | Parent context and current work split. |
| [#13 - CPU-only packet snapshots](https://github.com/TeamAtharva/ootyhacks/issues/13) | Open | Cutoff-safe packet ingestion; no local GPU required. |
| [#14 - State reconstruction and forecasts](https://github.com/TeamAtharva/ootyhacks/issues/14) | Open | PS1 state estimates and CAL01 30/60-minute forecast evaluation. |
| [#2 - Tactical simulation and crew policies](https://github.com/TeamAtharva/ootyhacks/issues/2) | Open | Constrained unit simulation and policy comparisons; absorbs #3. |
| [#15 - Offline replay and packaging](https://github.com/TeamAtharva/ootyhacks/issues/15) | Open | Offline CLI, integration checks, and ten blind checkpoints. |

These four implementation tracks can start with fixtures. #13 -> #14 -> #2 is the main handoff; #15 integrates all three and can begin with fixture-based setup in parallel.

## Beyond-PS1 value-add work

These intentionally exceed the secret mission's minimum and are not release gates for PS1. The team's stance is that the extra work gives the project an edge and is not wasted effort; the issues target transfer, reliability, stronger evidence, and a more transparent demo.

| Issue | Status | Scope |
|---|---|---|
| [#19 - Multi-biome data foundation](https://github.com/TeamAtharva/ootyhacks/issues/19) | Open | Nilgiris plus verified, geographically distinct forest/biome patches; addresses the South-India-only question in the team screenshot. |
| [#20 - Cross-biome transfer evaluation](https://github.com/TeamAtharva/ootyhacks/issues/20) | Open | Held-out patch evaluation and matched baselines; depends on #19's data contract. |
| [#21 - Prediction trust and calibration](https://github.com/TeamAtharva/ootyhacks/issues/21) | Open | Validation-only calibration, held-out coverage, uncertainty, and low-support behavior. |
| [#22 - Typed offline stage APIs](https://github.com/TeamAtharva/ootyhacks/issues/22) | Open | Separate API boundary for available stage outputs and future clients. |
| [#23 - Grounded explanation evaluation](https://github.com/TeamAtharva/ootyhacks/issues/23) | Open | Provider-neutral evaluation cases for provenance, numeric faithfulness, uncertainty, and unsupported claims; no model training/GPU. |
| [#18 - Satellite/CV evidence fusion](https://github.com/TeamAtharva/ootyhacks/issues/18) | Open | Feasibility-gated imagery evidence; no unsupported real-time claim or unvalidated fusion. |
| [#17 - Transparent 2D map UI](https://github.com/TeamAtharva/ootyhacks/issues/17) | Open | Model evidence, provenance, actual individual performance, and only validated weights. |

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

## Guardrails

- Keep PS1 blind replay and regional research claims separate.
- Preserve a CPU path; #13 specifically requires no local GPU.
- Keep raw data and organizer archives outside Git; record licenses, provenance, coverage, and missingness.
- Treat all outputs as decision support/scenarios, not operational dispatch or guaranteed forecasts.
