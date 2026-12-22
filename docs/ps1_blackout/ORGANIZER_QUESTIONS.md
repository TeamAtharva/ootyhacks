# Organizer questions and answers

## Answers received (22 December 2026)

- Deadline: 24 December.
- There is no fixed input or output format. The system must handle varied data.
- Use the provided datasets.
- We may use our own operational (crew) logic.
- The core simulation must run offline.
- Judging areas: Data Processing & Predictive Accuracy; Simulation Performance & Reliability; Resource Management & Optimisation; Adaptability, Robustness & Bonus Mission Implementation; Technical Implementation & Innovation.
- Not answered: the scoring metric, and whether the known ignition cell may be used for blind scenarios (`TODO: confirm`).

## Questions we drafted

Subject: Team 0TY141, PS1 "The Blackout": four clarifications before submission

Hello organizers,

Team 0TY141 is working on PS1 "The Blackout". We need four answers so that our output is in the format you score.

1. Scoring metric. How are the per-cell predictions scored: PR-AUC, ROC-AUC, Brier score, log-loss, F1 at a threshold, or something else? Is it computed per cutoff and then averaged, or pooled? Are the already-burning or unburnable cells excluded?

2. Output file format. What exact file do you expect (CSV, JSON or other), with which column names and which key (scenario_id, cutoff_step, cell_id)? We currently write: scenario_id, cutoff_step, cell_id, bel_burning_now, bel_affected_now, p_new_affected_3, p_new_affected_6, as probabilities in 0-1. Is that correct, and are all 4096 cells at every cutoff required?

3. Crew unit action semantics. For each unit in resources.csv, what does one dispatch do? Our assumption: the unit travels from start_cell at speed_m_per_min, then treats capacity_cells cells nearest its target within a 60-minute horizon, with one dispatch per unit. Is this right? How is the crew plan scored (cells saved, spread reduced, response time)?

4. Deadline. Is the submission deadline 22 December or 24 December, and at what time and time zone?

A related question: may a model use the known initial ignition cell from the scenario catalog for the blind scenarios? We currently do.

Thank you,
Team 0TY141
