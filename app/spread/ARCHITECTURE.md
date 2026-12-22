# `app/spread` architecture: cellular-automaton scenario and learned correction

## Scope and status

Implemented: a vectorised stochastic cellular-automaton spread simulator on the 100 m grid, a satellite-event evaluation against persistence and buffer baselines, and a LightGBM learned residual/correction experiment.

Not built: the neural correction (U-Net on NDWS or local data), conformal spread bounds, and any operational forecasting API.

## Flow

- **`ca.py`**: `fuel_rate()` maps WorldCover classes to relative fuel rates. `simulate()` spreads fire from a boolean start mask over half-hour steps. Neighbour ignition probability uses fuel, wind speed/direction, slope and moisture; each Monte Carlo run perturbs wind speed, wind direction and rate. Returns the fraction of runs in which each cell burned. It ignores spotting, crown fire and full Rothermel equations.
- **`evaluate.py`**: finds paired fire events from FIRMS detections (day t mask to day t+1 mask), fits a base rate and probability threshold on training events (20), scores 40 test events at 2023-2025, and compares IoU at 400 m against persistence and the best-grown buffer. Writes `human-facing/research/results/spread_{region}.json`.
- **`correct.py`**: builds 400 m pixel features around each event (distance, burning near, fuel, terrain, wind, FWI, plus CA outputs at two rates), trains LightGBM with and without physics features, selects a threshold on training+validation events, and scores test IoU/PR-AUC. Writes `human-facing/research/results/spread_correction_{region}.json`.

## Inputs and outputs

| Item | Location / format |
|---|---|
| Input | `$FIRELINE_DATA/processed/{region}/fine.npz`, `cells.parquet`, FIRMS raw CSVs used by `load_fires()` |
| Spread evaluation | `human-facing/research/results/spread_{region}.json` |
| Correction experiment | `human-facing/research/results/spread_correction_{region}.json` |
| Metrics | IoU at 400 m against persistence and circular buffer; PR-AUC for correction experiments |

## Commands

```powershell
python -m app.spread.evaluate
python -m app.spread.correct
```

Requires processed fine-grid data for the selected `FIRELINE_REGION` under `FIRELINE_DATA`.

## Evidence

From `human-facing/research/FINDINGS.md` and `docs/SUBMISSION_DOSSIER.md` (Nilgiris, 40 test events from 2023-2025):

| Method | IoU at 400 m |
|---|---|
| Cellular automaton | 0.155 |
| Persistence (same as today) | 0.167 |
| Today's area grown by 200 m | 0.172 |
| Learned correction without physics | 0.113 |
| Learned correction with simulator output | 0.106 |

The simulator beat the buffer on only 15% of events; both learned corrections lost to the buffer. This is a retained negative result.

## Verification

- `python -m compileall -q app` passed.
- `tests/test_spread.py` checks physical sanity: wind pushes fire downwind, fire runs uphill, and a firebreak stops spread. Full pytest could not run here (`pytest`/`lightgbm`/data absent).
- Running `python -m app.spread.correct` additionally requires `lightgbm` and processed data.

## Limitations

- Sparse one-day FIRMS detections are a weak spread target; fitted spread rate chose the lowest candidate (5 m/h).
- Simplified physics/rules, no spotting/crown fire; weather is coarse reanalysis.
- 100 m simulation grid; evaluation pooled to 400 m.
- NDWS is only planned and not downloaded/processed; no neural residual exists.
- All scores are one-region, small-sample event counts; display as scenarios, not forecasts.
- `docs/PIPELINE_DIAGRAM.md` and `docs/SOLUTION_APPROACH_CONCRETE_FINAL.md` contain planned stages that are not in this package.

## History

CA/evaluate/correct code was added in `dc63a1e` (2026-12-20); negative results and docs followed in `8f39e11` and `9ea4c8f`. The PS1 cellular-automaton work (`app/ps1/prior.py`, `docs/ps1_blackout/m1_cellular_automaton/`) is a separate 64x64 problem and code path. See `docs/ARCHITECTURE_HISTORY.md`.
