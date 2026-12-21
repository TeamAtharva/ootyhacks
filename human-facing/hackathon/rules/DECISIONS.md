# Decisions

| Time (19 Dec) | Decision | Why | Status |
|---|---|---|---|
| 19:50 | All docs in `hackathon/`, research in `research/` | One place to look | Decided |
| 19:50 | No AI attribution in commits; AI use listed in `DISCLOSURE.md` | Team preference, event disclosure rule | Decided |
| 19:50 | LightGBM + SHAP for risk | Fast to train, explainable | Proposed |
| 19:50 | Own cellular automaton for spread | Small, explainable, easy to change | Proposed |
| 19:50 | OR-Tools for crews | Ready-made routing | Proposed |
| 19:50 | Streamlit + pydeck UI | Fastest route to a map | Proposed |
| 19 Dec night | One problem: Nilgiris risk -> spread -> dispatch -> agent, five core datasets | Too many datasets and keywords; one chain covers every keyword in one region | Proposed |
| 19 Dec night | Spread = vectorised Rothermel-style CA run as a Monte Carlo ensemble on GPU (torch) | Uses the 5060 8 GB; gives uncertainty on a physics base | Proposed |
| 19 Dec night | Optional learned correction: small U-Net on Next Day Wildfire Spread (Kaggle), stacked on the CA output | ML + physics hybrid and an ablation; dropped if time runs short | Proposed |
| 19 Dec night | Multi-agent = LLM orchestrator plus tool agents (risk, spread, crew); no MARL | MARL training is the highest-risk item for 24 h | Proposed |
| 19 Dec night | Crew optimiser scored against do-nothing and greedy baselines | Gives a hectares and settlements saved number | Proposed |
| 20 Dec | Add five biome patches (Kutai, Simlipal, Blue Mountains, Wood Buffalo, Kumaon) beside the Nilgiris and validate with leave-one-biome-out | Measures cross-biome transfer; FIRMS has data for every patch (see the archived working scope in `../../PROJECT_OVERVIEW.md`) | Proposed |
| 20 Dec | Validation and conformal calibration pooled across training patches; Blue Mountains uses a July to June fire year | Wood Buffalo has 1 cell-day in 2021 to 2022; Blue Mountains peaks in December | Proposed |
| 20 Dec | Problem statement widened from the Nilgiris alone to any forest biome; Nilgiris stays the primary demo region | Team does not want the project confined to one region (user request) | Proposed |
| 20 Dec | Problem statement merged: chain (risk, spread, dispatch) plus a trust question (transfer gap, when not to trust, safe crew placement). Replaces the 'any biome' wording | Earlier statement was the default pipeline and not distinctive (user concern) | Proposed |
| 20 Dec | Treat the attached [problem statement](../../research/attachments/problemStatement.pdf) as the official technical scope | It defines the required simulation, predictive, multi-agent, optimisation, interface, and offline constraints | Accepted |
| 20 Dec | Final working problem statement and solution were summarized in the then-current mission summary; that framing is now consolidated in `../../PROJECT_OVERVIEW.md` | Data check showed Nilgiris has few labelled cells and NDWS has no geo data, so transfer and trust were the strongest measurable claims at that point | Accepted |

| 20 Dec | Narrow to one question: risk today, 24 h spread, crew waiting positions | Team was overwhelmed by scope | Decided |
| 20 Dec | A pipeline of models, not stacking | Each stage answers a different question | Decided |
| 20 Dec | Transfer test on four Indian regions instead of five world biomes | Same code and fire files; India has no boreal forest | Decided |
| 20 Dec | Sources: FIRMS, Open-Meteo, GLO-30, WorldCover, OSM, NDWS | All open, no keys needed | Decided |

| 20 Dec | Demo uses the greedy crew plan; CVaR optimiser is reported as a comparison | Greedy scored better on fresh and real fires | Proposed |
| 21 Dec | Keep model combinations stage-specific and reproduce them on matched splits | A single ensemble or hybrid should not hide stage-level failures | Proposed |
| 21 Dec | Use Adaption Labs for the command/data/training implementation, subject to measured benchmarks | Credits are available; compare live hosted and adapted results before promotion | Proposed |
| 21 Dec | Keep Claude Sonnet/Opus routing and add OpenRouter model routing | Claude is used for code and heavy review; OpenRouter provides the cost/complexity alternatives requested by the team | Decided |

## Open
- Adaption model IDs and live stack/model identifiers
- Exact bounding box
