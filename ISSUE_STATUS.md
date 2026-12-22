# Issue Status

**Snapshot**: 22 December 2026.

**This file is now a minimal stub.** The consolidated, cross-verified issue registry lives in **[ONBOARDING.md](ONBOARDING.md#3-live-issue-registry-cross-verified)**.

### Quick Links

- **Core PS1 delivery**: [#12](https://github.com/TeamAtharva/ootyhacks/issues/12), [#13](https://github.com/TeamAtharva/ootyhacks/issues/13), [#14](https://github.com/TeamAtharva/ootyhacks/issues/14), [#2](https://github.com/TeamAtharva/ootyhacks/issues/2), [#15](https://github.com/TeamAtharva/ootyhacks/issues/15)
- **Beyond-PS1**: [#19](https://github.com/TeamAtharva/ootyhacks/issues/19), [#20](https://github.com/TeamAtharva/ootyhacks/issues/20), [#21](https://github.com/TeamAtharva/ootyhacks/issues/21), [#22](https://github.com/TeamAtharva/ootyhacks/issues/22), [#23](https://github.com/TeamAtharva/ootyhacks/issues/23), [#18](https://github.com/TeamAtharva/ootyhacks/issues/18), [#17](https://github.com/TeamAtharva/ootyhacks/issues/17)
- **Closed → Replaced**: #5→#19, #4→#20, #6→#21, #11→#22, #8→#23, #9→#17, #7→#18, #3→#2, #1/#10/#16 remain closed

See **ONBOARDING.md** for ownership, handoff contracts, dependency order, and guardrails.

## PS1 status (22 December 2026)

**Status: the chain runs end to end, offline, from one command.** Run commands are in [ONBOARDING.md section 5](ONBOARDING.md#5-run-commands-verified-against-code).

| Issue | What works | What is missing |
|---|---|---|
| #13 input | `clean.load_snapshot` cleans readings and never uses late packets. `source_trust.py` gives an agreement score per source | The score is not used to weight readings |
| #14 forecast | Trained weights are saved in `app/ps1/weights/`. Any scenario or checkpoint can be predicted. Impossible values are removed. Synthetic fires and scoring | Trained on one real fire (CAL01). `wind.py` is not used by the model, because no test shows it helps |
| #2 crews | Units keep their position, capacity and cooldown between checkpoints. Compared with random and nearest-first | CVaR is left out: it needs sampled fire scenarios |
| #15 replay | `replay.py` writes forecasts, crew plan and which model ran. Falls back to physics visibly | Clean install on another laptop |
| #22 API | Read-only endpoints over the replay output | Trust endpoint, needs #21 |
| #17 map | One offline HTML page | Satellite imagery, needs #18 |

### Not built, on purpose

| Issue | Reason |
|---|---|
| #18 satellite imagery | Needs new data and training. PS1 supplies no imagery |
| #19 multi-biome data, #20 transfer, #21 trust across regions | Need new multi-region datasets. PS1 has one terrain map |
| #23 briefing evaluation | Needs #20 and #21 first |

### Known problems

| Problem | State |
|---|---|
| All real-fire scores come from CAL01, also used for tuning | Open. No other real truth is supplied |
| New-fire scores change a lot with the scoring mask, see [results](docs/ps1_blackout/README.md) | `TODO: confirm` metric with organizers |
| Output format, crew meaning and deadline | Answered 22 December: no fixed format, our own crew logic is allowed, deadline 24 December ([answers](docs/ps1_blackout/ORGANIZER_QUESTIONS.md)) |
