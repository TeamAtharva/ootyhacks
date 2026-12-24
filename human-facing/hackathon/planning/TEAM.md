# Team

Current PS1 assignments: [ONBOARDING.md section 4](../../../docs/team/ONBOARDING.md#4-ps1-implementation-plan-who-builds-what).

Historical, unconfirmed ownership proposal: Sai writes research/code; Praneeth runs GPU jobs and end-to-end tests. This was an earlier project discussion, not current TeamAtharva issue #1 (AdaptionAI, now closed), and it is not a confirmed assignment plan. Use the current GitHub issue owners for work; the core issue split is designed for four independent teammates, with #13 explicitly CPU-only for the work-laptop teammate.

| Area | Owner |
|---|---|
| Data, data cards | Sai Reddy |
| Risk model, SHAP | Sai Reddy |
| Agent, API | Sai Reddy |
| Spread simulator | Praneeth |
| Crew optimiser | Praneeth |
| UI | Praneeth |
| Research notes, pitch, disclosure | Both |
| Secret mission | Whoever is ahead when the text is pasted (decide by Mon 21 Dec morning) |

## Claude accounts
- Claude Sonnet writes code by default.
- Claude Opus is for plans, repeated errors, architecture, and final checks.

## OpenRouter
Use it for implementation, drafting, debugging, and second opinions. Never send it keys.

- Heavy planning/architecture/review: `GLM 5.3:Heavy - Opus tier`.
- Moderate implementation/debugging: `DeepSeek Flash: Moderate - somewhere between Opus & Sonnet`.
- Cost-sensitive implementation alternatives:
  `Deepseek v4.1 flash > GLM 5.3 Flash >> Hy4 flash ~ Solar Mini 4.5`, based on $.
