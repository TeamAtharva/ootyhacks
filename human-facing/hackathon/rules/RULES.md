# Rules

These are defaults, not limits. The latest instruction from the team wins.

## Event
- Team 0TY141 (odd) takes Problem Statement 1, Mission 01 "The Fireline".
- Strictly AI/ML.
- This is a few-day hackathon.
- The main project must be built inside the build window.
- Secret mission: optional, bonus points, extends our existing system. Release time after the change: TODO: confirm.
- Prepare the Git repo and research data as a reproducible submission package.
- Top 40 go to a live Round 2.
- All tools, datasets and models used must be disclosed.
- Code plus a pretty UI alone is not enough.

## Judged on
- Problem statement alignment
- Data clarity and research
- Innovation and technical complexity
- Key observations
- Unique insights
- Acknowledged weaknesses
- Secret mission

## How we work
- Claude Sonnet writes code by default.
- Claude Opus is for plans, repeated errors, architecture, and final checks.
- Use `GLM 5.3:Heavy - Opus tier` for heavy planning, architecture, repeated failures, and final review.
- Use `DeepSeek Flash: Moderate - somewhere between Opus & Sonnet` for moderate implementation and debugging.
- For cost-sensitive implementation alternatives: `Deepseek v4.1 flash > GLM 5.3 Flash >> Hy4 flash ~ Solar Mini 4.5`, based on $.
- Use the `explore` agent for searches.
- Small modules.
- One FastAPI endpoint per stage.
- Secrets only in `.env`.
- Update `TASKS.md` and `DISCLOSURE.md` after every step.
- No AI co-author or attribution lines in commits or pull requests.
- AI use is still disclosed in `DISCLOSURE.md`.
- Never invent a rule, deadline or licence. Write `TODO: confirm`.

## Unconfirmed
- The Resource Bank says "build at the venue". TODO: confirm.
- The Resource Bank says "no project code before 1:30 PM". Our build window starts at 4:00 PM. TODO: confirm.
- A pre-pivot proposal in issue #1 mentioned using 4,000 Adaption Labs credits. That issue is closed and the platform requirement is unconfirmed; do not budget or claim credits without organizer confirmation.
