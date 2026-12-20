# Fireline project guidance

This private repository contains both the runnable Fireline submission code and the team's internal knowledge base. Review internal planning, debate, research attachments, and source terms before making the repository public or redistributing its contents.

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

The runnable `app/` and `tests/` are maintained at the repository root; planned API, agent, and UI components are not to be described as implemented without checking the code.

## Documentation and process

- Keep `human-facing/hackathon/planning/TASKS.md` and `human-facing/hackathon/submission/DISCLOSURE.md` current when project work changes.
- Put measured observations in `human-facing/research/FINDINGS.md` and weaknesses in `human-facing/research/LIMITATIONS.md`.
- Never invent a rule, deadline, dataset licence, or model result. Use `TODO: confirm` where evidence is missing.
- Keep secrets in local `.env` files; never print, log, or commit them.
- Keep this repository private unless the team has reviewed its internal materials and confirmed source terms and attribution for any redistribution.

## Git

- Pull before pushing.
- Do not add AI co-author or attribution lines to commits or pull requests.
