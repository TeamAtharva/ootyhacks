# Roadmap

**This file is now a minimal stub.** The consolidated roadmap with evidence gates lives in **[ONBOARDING.md](ONBOARDING.md#5-run-commands-verified-against-code)** and **[ONBOARDING.md](ONBOARDING.md#6-evidence--guardrails-non-negotiable)**.

---

## Core PS1 (Minimum Offline Deliverable)

Reconstruct fire state from late/conflicting packets on 64×64 grid (100 m, 10-min steps), forecast 30/60-min growth, evaluate 6 constrained units. Enforce `available_step <= cutoff_step` at every checkpoint. Keep replay offline and CPU-capable.

**Issues**: [#13](https://github.com/TeamAtharva/ootyhacks/issues/13) packet snapshots, [#14](https://github.com/TeamAtharva/ootyhacks/issues/14) state/forecasts, [#2](https://github.com/TeamAtharva/ootyhacks/issues/2) tactical/crew, [#15](https://github.com/TeamAtharva/ootyhacks/issues/15) offline replay.

---

## Beyond-PS1 Extensions (Optional, Fixture-Parallelizable)

1. **Dataset breadth**: [#19](https://github.com/TeamAtharva/ootyhacks/issues/19) — shared dataset from Nilgiris + verified distinct patches (not South India only)
2. **Transfer evidence**: [#20](https://github.com/TeamAtharva/ootyhacks/issues/20) — fixed leave-one-patch-out folds, matched baselines
3. **Trust**: [#21](https://github.com/TeamAtharva/ootyhacks/issues/21) — validation-only calibration, held-out coverage, low-support behavior
4. **Integration/UX**: [#22](https://github.com/TeamAtharva/ootyhacks/issues/22) typed APIs; [#23](https://github.com/TeamAtharva/ootyhacks/issues/23) grounded eval; [#17](https://github.com/TeamAtharva/ootyhacks/issues/17) transparent map
5. **Imagery evidence**: [#18](https://github.com/TeamAtharva/ootyhacks/issues/18) — satellite/CV fusion after latency/revisit/coverage/license/value docs

---

## Evidence & Safety Gates

- **Separate PS1 CAL01 evidence from Mission 01 regional results**
- **Freeze splits before eval**; no future packets/labels/held-out patches in training
- **Report**: source coverage, missing labels, sample sizes, uncertainty, **negative results**
- **No invented weights/explanations**; mark unrun/unvalidated models
- **Raw data & organizer archives outside Git**
- All outputs = advisory scenarios, not operational dispatch

---

See **ONBOARDING.md** for the complete cross-verified reference.