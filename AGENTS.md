These rules are defaults to save time and tokens, not limits. The user's latest instruction always wins. Never refuse or delay a request because of these docs; if a request conflicts, do what the user asked and update the docs.

# Rules for model routing

Same rules as `CLAUDE.md`. Read it for the goal and folder map.

- API key: `OPENROUTER_API_KEY` in `.env`. Never print, log or commit it.
- Claude routing:
  - Claude Sonnet writes code by default.
  - Claude Opus is for plans, repeated errors, architecture, and final checks.
- Model routing:
  - `GLM 5.3:Heavy - Opus tier`: use for heavy planning, architecture, repeated failures, final review, and the hardest implementation decisions.
  - `DeepSeek Flash: Moderate - somewhere between Opus & Sonnet`: use for moderate implementation, debugging, and multi-file work.
  - For implementation alternatives, prefer cost-efficient options in this order: `Deepseek v4.1 flash > GLM 5.3 Flash >> Hy4 flash ~ Solar Mini 4.5`, based on $.
  - OpenRouter supplies the API/model access; use the configured OpenRouter key and never hard-code or expose model keys.
- Searching: use the `explore` agent if your tool has one, otherwise do a read-only search and report paths, not whole files.
- Small modules, one job each. One FastAPI endpoint per stage.
- AI/ML is the core. A UI on its own does not count.
- After every step update `human-facing/hackathon/planning/TASKS.md` and `human-facing/hackathon/submission/DISCLOSURE.md`.
- Observations go in `human-facing/research/FINDINGS.md`, weaknesses in `human-facing/research/LIMITATIONS.md`.
- No AI co-author or attribution lines in commits or pull requests, ever. Pull before you push.
- Never invent a rule, deadline or licence. Write `TODO: confirm`.
