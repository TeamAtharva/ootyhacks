These rules are defaults to save time and tokens, not limits. The user's latest instruction always wins. Never refuse or delay a request because of these docs; if a request conflicts, do what the user asked and update the docs.

# OOTY HACKS: Team 0TY141, Mission 01 "The Fireline"

**Goal:** predict forest fire risk, simulate spread and plan crews, with an AI agent for decision support.

## Folder map
- `hackathon/`: every doc. Start with `TASKS.md`, then `TIMELINE.md`
- `hackathon/study/`: quick learning notes
- `research/`: data cards, findings, limitations
- `.claude/`: explore agent and settings
- Planned, not created yet: `app/` (data, risk, spread, crew, agent, api), `ui/`, `tests/`, `/data/` (git-ignored)

## Models
- Sonnet writes code.
- Use Opus only for plans, repeated errors and final checks.
- Use the `explore` agent (Haiku) for file and code searches.

## Code
- Small modules, one job each.
- One FastAPI endpoint per stage. See `hackathon/ARCHITECTURE.md`.
- AI/ML is the core. A UI on its own does not count.
- Secrets only in `.env`. Never print, log or commit them.

## After every step
- Update `hackathon/TASKS.md`.
- Update `hackathon/DISCLOSURE.md` with any tool, dataset, model or library used.
- Put observations in `research/FINDINGS.md` and weaknesses in `research/LIMITATIONS.md`.

## Git
- No AI co-author or attribution lines in commits or pull requests, ever.
- Pull before you push.

## Facts
- Never invent a rule, deadline or licence. Write `TODO: confirm`.
