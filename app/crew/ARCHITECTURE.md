# `app/crew` architecture: crew placement scenarios and evaluation

## Scope and status

Implemented: a CVaR mixed-integer crew placement optimiser, travel/damage helper functions, and an evaluation script comparing the optimiser with greedy placement, fixed hotspots, random placement and no crews.

Important: the evaluated **greedy** plan is implemented inside `app/crew/evaluate.py` (`cover_best`). The PS1 crew planning is separate code in `app/ps1/crew.py` (older greedy heuristic) and `app/ps1/tactical.py` (current stateful planner with cooldown and position carry-over, used by `app/ps1/replay.py`). See [`../ps1/ARCHITECTURE.md`](../ps1/ARCHITECTURE.md).

## Flow

- **`plan.py`**
  - Assumed constants: road speed 25 km/h, foot speed 3 km/h, straight-line detour factor 1.4, response limit 45 minutes, asset weights (built-up = 20 forest hectares), planning spread rate 60 m/h, window 40 cells.
  - `minutes()` estimates road travel plus walking from the nearest road.
  - `damage()` simulates short (1 h early) and late (6 h) fires with the CA and returns weighted-hectare damage per start cell.
  - `optimise()` solves a Rockafellar-Uryasev linearised mix of mean and CVaR damage with OR-Tools SCIP and a 20 s limit.
  - `distinct()`, `losses()`, `cvar()` are helpers for candidate merging, loss calculation and tail scoring.
- **`evaluate.py`**
  1. Loads the current region's test feature rows, parks/risk model, fine grid and training hotspots.
  2. Picks up to 60 test fire days; builds 5-crew plans for each day.
  3. Compares optimised placement, greedy placement over today's risk map, fixed past hotspots, random and no crews.
  4. Scores in-sample scenarios (optimiser saw them), fresh simulated scenarios (new seeds) and real FIRMS fire reach within 45 minutes.
  5. Writes `human-facing/research/results/crew_{region}_{scenarios_per_day}.json`.

## Inputs and outputs

| Item | Location / format |
|---|---|
| Input | `$FIRELINE_DATA/processed/{region}/fine.npz`, `cells.parquet`, `risk_model.pkl`; yearly `days` tables; weather |
| Output | `human-facing/research/results/crew_{region}_{N}.json` (N scenarios/day) |
| Metrics | Real fire cells within 45 min; mean simulated damage; worst-10% simulated damage (CVaR) |

## Commands

```powershell
# Default 60 scenarios/day; optional argument sets scenarios per day
python -m app.crew.evaluate
python -m app.crew.evaluate 300
```

Requires `ortools`, `lightgbm`, processed data and the risk model.

## Evidence

From `human-facing/research/FINDINGS.md` and `docs/SUBMISSION_DOSSIER.md`, Nilgiris, 5 crews, 60 fire days, 2023-2025:

| Plan | Real fires within reach | Mean damage | Worst 10% damage |
|---|---|---|---|
| Greedy on today's risk map | 47% | 94.0 | 286.5 |
| CVaR optimiser, 60 sampled fires | 41% | 107.2 | 287.4 |
| CVaR optimiser, 150 sampled fires | 41% | 104.3 | 288.6 |
| CVaR optimiser, 300 sampled fires | 34% | 103.9 | 286.6 |
| Fixed past hotspots | 39% | 113.2 | 299.4 |
| Random | 10% | 136.6 | 305.5 |
| No crews | 0% | 150.5 | 309.6 |

The optimiser's apparent advantage on its own samples shrank as sample count rose (75.6 vs 96.3 at 60 samples to 94.5 vs 95.4 at 300), indicating overfitting to sampled scenarios. Greedy is the retained demonstration plan.

## Verification

- `python -m compileall -q app` passed.
- `tests/test_crew.py` checks optimiser selection, road+walk travel time and candidate merging. It could not be run in this environment because `ortools` and `pytest` are not installed.
- Solver optimality gap was not recorded in the retained evaluation; only a 20 s limit is known.

## Limitations

- Travel speed, detour factor, response time, asset weights and fire behaviour are assumptions; no real dispatch outcomes exist.
- Evaluation uses straight-line distance × 1.4, not OSM routing.
- Crew actions/suppression are not simulated; damage reflects arrival timing only.
- Real-fire reach uses FIRMS active detections, not confirmed fire perimeters.
- The PS1 crew planner has its own assumed action semantics (`TODO: confirm`) and is not this package.

## History

Crew code arrived in `dc63a1e` (2026-12-20); negative-result evidence and decisions were recorded in `8f39e11`, `85b5e47` (`MODEL_COMBINATION.md`) and later docs. The PS1 greedy crew planner arrived in `b1fae33` (2026-12-22). See `docs/ARCHITECTURE_HISTORY.md`.
