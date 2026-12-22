# Roadmap: PS1 plus beyond-mission extensions

The offline PS1 scenario remains the minimum deliverable. The team's stance is that going beyond PS1's requirements gives the project an edge and is not wasted effort; scoped extensions target generalization, trust, and demo quality without blocking the mission. See [issue workflow](ISSUE_WORKFLOW.md) for the Mermaid handoff map and [issue status](ISSUE_STATUS.md) for live states.

## Core PS1

The core pipeline reconstructs fire state from late/conflicting packets on a 64x64 grid (100 m cells, 10-minute steps), forecasts new growth at 30 and 60 minutes, and evaluates constrained response units. Enforce `available_step <= cutoff_step` at every checkpoint, keep replay offline and CPU-capable, and do not claim official scoring/output compliance before confirmation.

Core issues: [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) packet snapshots (CPU-only), [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) state/forecasts, [#2](https://github.com/TeamAtharva/ootyhacks/issues/2) tactical/crew policies, and [#15](https://github.com/TeamAtharva/ootyhacks/issues/15) offline replay.

## Beyond-PS1 extensions

Going beyond the task is worthwhile when it yields measurable, honest evidence. These tracks are optional to PS1 completion and can start with fixtures:

1. **Dataset breadth:** [#19](https://github.com/TeamAtharva/ootyhacks/issues/19) creates a shared dataset from Nilgiris and verified distinct patches. Do not restrict the work to South India alone; verify actual biome/forest type and data support. The screenshot motivating this scope is retained at `docs/figures/biome-data-scope.png`.
2. **Transfer evidence:** [#20](https://github.com/TeamAtharva/ootyhacks/issues/20) uses fixed leave-one-patch-out folds and matched baselines; it depends on #19's data contract.
3. **Trust:** [#21](https://github.com/TeamAtharva/ootyhacks/issues/21) evaluates validation-only calibration, held-out coverage, uncertainty, and low-support behavior.
4. **Integration and experience:** [#22](https://github.com/TeamAtharva/ootyhacks/issues/22) exposes typed offline stage APIs. [#23](https://github.com/TeamAtharva/ootyhacks/issues/23) adds provider-neutral grounded explanation tests; [#17](https://github.com/TeamAtharva/ootyhacks/issues/17) uses the APIs for a transparent map and model evidence panel. All can start with fixtures.
5. **Independent imagery evidence:** [#18](https://github.com/TeamAtharva/ootyhacks/issues/18) evaluates satellite/vision data and fusion only after documenting latency, revisit, coverage, license, and held-out value. Avoid calling the data real-time without evidence.

## Evidence and safety gates

- Keep PS1 CAL01 evidence separate from regional transfer and extension results.
- Freeze splits before evaluation; do not use future packets, target labels, or held-out patches in training/calibration.
- Report source coverage, missing labels, sample sizes, uncertainty, and negative results.
- Do not display invented model weights or explanations. Mark candidate models that are unrun or lack independent validation.
- Keep raw data and organizer archives outside Git. All crew/UI outputs are advisory scenarios, not real-world dispatch.
