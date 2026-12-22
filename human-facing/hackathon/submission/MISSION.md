# Mission 01: The Fireline

## Brief
Forest fire safety, risk prediction, environmental resilience.

**Keywords:** predictive AI, physics-based simulation, terrain modelling, multi-agent and autonomous decision-making, decision support, resource optimisation.

**Official problem statement:** attached as `human-facing/research/attachments/problemStatement.pdf`; exact text not pasted here (`TODO: confirm`).

**Our statement:** [`PROBLEM_STATEMENT_CONCRETE_FINAL.md`](PROBLEM_STATEMENT_CONCRETE_FINAL.md).

## Keyword coverage
| Keyword | Where we cover it |
|---|---|
| Predictive AI | Risk model |
| Physics-based simulation | Spread simulator |
| Terrain modelling | Slope and aspect from elevation data |
| Multi-agent / autonomous decisions | Agent calling our stages |
| Decision support | Map UI with reasons for each call |
| Resource optimisation | Crew optimiser |

## What judges want
- Clear alignment with the problem statement
- Clear data and real research
- Innovation and technical depth, not just code and a UI
- Key observations and unique insights
- Honest weaknesses
- The secret mission, if we attempt it

## Problem and solution

Final text lives in two files only:

- Problem: [`PROBLEM_STATEMENT_CONCRETE_FINAL.md`](PROBLEM_STATEMENT_CONCRETE_FINAL.md)
- Solution: [`SOLUTION_APPROACH_CONCRETE_FINAL.md`](SOLUTION_APPROACH_CONCRETE_FINAL.md)

## Core data (only these feed the main pipeline)
| Role | Dataset |
|---|---|
| Fire labels | NASA FIRMS VIIRS 375 m |
| Weather | Open-Meteo archive, default model (daily, compute FWI ourselves) |
| Terrain | Copernicus GLO-30 DEM (slope, aspect) |
| Fuel proxy | ESA WorldCover 10 m |
| Roads, settlements, water | OSM India Southern Zone |
| Optional, spread calibration | Global Fire Atlas, Next Day Wildfire Spread (Kaggle GPU) |

Everything else in `Fireline_Datasets.xlsx` is out of scope unless a stage needs it.

## Target region
Primary: Nilgiris, Tamil Nadu. Box in `app/config.py`: 11.1 to 12.0 N, 76.0 to 77.2 E (the earlier candidate 11.1-11.7 N, 76.2-77.0 E was never used).
Transfer patches (about 100 km each): Kutai (Borneo), Simlipal (Odisha), Blue Mountains (NSW), Wood Buffalo (Alberta), Kumaon (Uttarakhand). Boxes are in `app/data/patches.py`.
