# Fireline team databank

This is the private internal knowledge base for Team 0TY141's Fireline project. The submission code lives in the separate `TeamAtharva/ootyhacks` repository. Do not copy internal planning, debate, or research attachments into the submission repository without an explicit review.

## Start here

- `ISSUE_STATUS.md`: latest source issue state and reconciled decisions.
- `RESEARCH_CONCLUSION.md`: measured evidence and confidence boundaries.
- `ROADMAP.md`: next actions and evidence gates.

Older project documents are retained under `human-facing/`. They may contain historical plans or unconfirmed dates; prefer newer issue updates and measured findings over old proposals.

## Folder map

- `human-facing/`: project, event, and research documents.
- `human-facing/hackathon/planning/`: task, team, timeline, and risk notes.
- `human-facing/hackathon/rules/`: event rules and recorded decisions.
- `human-facing/hackathon/submission/`: draft problem, solution, checklist, and disclosure.
- `human-facing/hackathon/reference/`: dependency and resource notes.
- `human-facing/research/`: data cards, findings, limitations, study notes, attachments, and experiment outputs.
- `.claude/`: inherited team search-agent settings and instructions.

The runnable `app/` and `tests/` are maintained in the submission repository; planned API, agent, and UI components are not to be described as implemented without checking that repository.

## Documentation and process

- Keep `human-facing/hackathon/planning/TASKS.md` and `human-facing/hackathon/submission/DISCLOSURE.md` current when project work changes.
- Put measured observations in `human-facing/research/FINDINGS.md` and weaknesses in `human-facing/research/LIMITATIONS.md`.
- Never invent a rule, deadline, dataset licence, or model result. Use `TODO: confirm` where evidence is missing.
- Keep secrets in local `.env` files; never print, log, or commit them.
- Do not publish this databank. Confirm source terms and attribution before redistributing data or attachments.

## Git

- Pull before pushing.
- Do not add AI co-author or attribution lines to commits or pull requests.
