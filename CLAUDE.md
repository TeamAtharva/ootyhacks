# Fireline project guidance

This private repository contains both the runnable Fireline submission code and the team's internal knowledge base. Review internal planning, debate, research attachments, and source terms before making the repository public or redistributing its contents.

## Start here

- `docs/team/ONBOARDING.md`: single cross-verified reference (two tracks, issue registry, implementation plan, run commands, evidence guardrails).
- `docs/team/SUMMARYOFWORK.TXT`: team-facing summary of PS1 work, results, known problems and remaining items.
- `docs/team/ISSUE_STATUS.md`: concise per-issue status and PS1 known problems.
- `docs/team/ISSUE_WORKFLOW.md`: dependency diagrams and continuation workflow.
- `docs/team/ROADMAP.md`: remaining priorities and evidence gates.
- `docs/README.md`: submission-facing documentation index; `docs/ARCHITECTURE_HISTORY.md`: commit-linked architecture history.
- `docs/team/RESEARCH_CONCLUSION.md`: measured evidence and confidence boundaries (20 Dec snapshot; newer six-patch results are in `human-facing/research/FINDINGS.md`).

Older project documents are retained under `human-facing/` and `docs/archived/`. They may contain historical plans or unconfirmed dates; prefer `docs/team/ONBOARDING.md`, newer issue updates and measured findings over old proposals. The supported PS1 command is `app/ps1/replay.py`; `app/ps1/predict.py` and `app/ps1/mm/` are experiment records.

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
