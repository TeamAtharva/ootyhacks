# Team

Praneeth proposed this split in issue #1: Sai writes the research and code, Praneeth runs GPU jobs and tests end to end. TODO: confirm it replaces the table below.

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
