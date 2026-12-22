# Issue Status

**Snapshot**: 22 December 2026.

**This file is now a minimal stub.** The consolidated, cross-verified issue registry lives in **[ONBOARDING.md](ONBOARDING.md#3-live-issue-registry-cross-verified)**.

### Quick Links

- **Core PS1 delivery**: [#12](https://github.com/TeamAtharva/ootyhacks/issues/12), [#13](https://github.com/TeamAtharva/ootyhacks/issues/13), [#14](https://github.com/TeamAtharva/ootyhacks/issues/14), [#2](https://github.com/TeamAtharva/ootyhacks/issues/2), [#15](https://github.com/TeamAtharva/ootyhacks/issues/15)
- **Beyond-PS1**: [#19](https://github.com/TeamAtharva/ootyhacks/issues/19), [#20](https://github.com/TeamAtharva/ootyhacks/issues/20), [#21](https://github.com/TeamAtharva/ootyhacks/issues/21), [#22](https://github.com/TeamAtharva/ootyhacks/issues/22), [#23](https://github.com/TeamAtharva/ootyhacks/issues/23), [#18](https://github.com/TeamAtharva/ootyhacks/issues/18), [#17](https://github.com/TeamAtharva/ootyhacks/issues/17)
- **Closed → Replaced**: #5→#19, #4→#20, #6→#21, #11→#22, #8→#23, #9→#17, #7→#18, #3→#2, #1/#10/#16 remain closed

See **ONBOARDING.md** for ownership, handoff contracts, dependency order, and guardrails.

## PS1 plan and first tasks (22 December 2026)

**Status: not started.** Placeholder files exist and raise `NotImplementedError`. Update this table when a task starts or finishes. Task details are in [ONBOARDING.md section 4](ONBOARDING.md#4-ps1-implementation-plan-who-builds-what).

| Member | Tools | Issue | Start now | Then | Status |
|---|---|---|---|---|---|
| Praneeth | Claude, GPU | #14 | P1: bring local-only code into the repo | P2 save weights, P3 predict any snapshot, P4 remove impossible values, P5 grid edge fix | Not started |
| Chaitanya | Claude, GPU | #14 | C1: spread rule from `historical_transitions.csv` | C2 and C3 synthetic fires, C4 and C5 unseen-fire scores, C6 local wind | Not started |
| Sai | Claude, no GPU | #13, #2 | S1: `load_snapshot` | S2 unit checks, S3 source trust, S4 and S5 crew planner | Not started |
| Niranjan | OpenRouter API, GPU | #15 | N1: one working `requirements.txt` | N2 and N3 replay command, N4 offline tests | Not started |

### Known problems

| Problem | Fixed by |
|---|---|
| No saved weights, so the best model cannot run on new input | P2, P3 |
| Checkpoints and scenarios are fixed in the code | S1, N2 |
| Fire predicted on rock, 30 min above 60 min, burning above affected | P4 |
| Fire wraps around the grid edge | P5 |
| All scores come from one fire, also used for tuning | C1 to C5 |
| Crew planner ignores `cooldown_min` and uncertainty | S4, S5 |
| Metric, output format, crew meaning and deadline unknown | `TODO: confirm` with organizers |
