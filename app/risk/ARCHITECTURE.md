# `app/risk` architecture: rare-fire risk ranking and regional transfer

## Scope and status

Implemented: LightGBM risk-ranking ablation on 1 km cell-day tables, isotonic calibration of each ladder model on validation years, rare-event metrics, and a leave-one-region-out transfer experiment over four Indian regions.

Not built: the Stage 2 trust layer (temperature scaling/prior correction, conformal sets, untrusted flag), the five/six-biome training, and any API.

## Flow

- **`metrics.py`**: `caught_in_top(y, score, day, share=0.05)` computes the share of fire cell-days caught in each day's top-ranked cells; `score()` returns PR-AUC, ROC-AUC, top-5% capture and base rate, with optional Brier score.
- **`model.py`**:
  1. Loads yearly feature tables from `DATA/processed/{region}/days`.
  2. Trains the feature ladder in `LADDER`: weather+FWI → terrain → land cover → roads/villages → past seasons → fires in last 3 days.
  3. Time split is in `app/config.py`: train 2012-2020, validation 2021-2022, test 2023-2025. Training/validation rows are sampled (`sampled=True`), while test rows are full table rows.
  4. Fits isotonic calibration on validation predictions, scores test predictions with `score()`, and computes mean absolute TreeSHAP contributions on a test sample.
  5. Writes `OUT/risk_model.pkl` and `human-facing/research/results/risk_{region}.json`.
- **`transfer.py`**: for each region with a 2023 test table, trains a model on that region's own past, separately on all other available regions' past, and compares both plus a fire-history baseline on the held-out region's test years. Writes `human-facing/research/results/risk_transfer.json`.

## Inputs and outputs

| Item | Location / format |
|---|---|
| Input | `$FIRELINE_DATA/processed/{region}/days/{year}.parquet` from `app/data/features.py` |
| Trained model | `$FIRELINE_DATA/processed/{region}/risk_model.pkl` (`model`, `calibrator`, `features`) |
| Per-region ablation | `human-facing/research/results/risk_{region}.json` |
| Transfer table | `human-facing/research/results/risk_transfer.json` |
| Metrics | PR-AUC, ROC-AUC, daily top-5% fire-cell capture, base rate, Brier (where calibrated probabilities passed) |

The transfer model still uses the held-out region's own fire-history features as inputs; only the training/validation rows come from other regions.

## Commands

```powershell
# Requires processed features for the selected region under FIRELINE_DATA
python -m app.risk.model
# Optional: compare own-region vs other-regions-only on whichever regions have tables
python -m app.risk.transfer
```

Environment: `FIRELINE_REGION` (default `nilgiris`), `FIRELINE_DATA`.

## Evidence

Retained results in `human-facing/research/FINDINGS.md` and `docs/SUBMISSION_DOSSIER.md`:

- Nilgiris test years 2023-2025 (4,837,824 wildland cell-days, 1,409 fires): recent-fire features raise top-5% capture from 32% to 46% and PR-AUC to 0.0163; FWI alone captures 6%. Much of the final score follows active fire history rather than predicting new ignitions.
- Four-region transfer: other-regions-only training beats local fire-history baseline on top-5% capture in all four regions (Nilgiris 36% vs 28%, Uttarakhand 20% vs 10%, Central 25% vs 14%, Mizoram 20% vs 18%). These are four Indian regions, not a six-biome leave-one-biome-out test.

## Verification

- `python -m compileall -q app` passed in this audit.
- Running `python -m app.risk.model` or importing the module needs `lightgbm` and processed Parquet data; both are absent in this environment. Tests under `tests/` do not directly test model training; `tests/test_features.py` covers `caught_in_top`.

## Limitations

- Very low precision: 0.0163 PR-AUC against a 0.0003 base rate. Use for patrol ranking, not alarms.
- Weather is day-of reanalysis, so live scores would be lower; FWI uses daily extremes.
- Labels are FIRMS overpass detections, not verified ignition or full burned area.
- Validation/test years 2021-2022 have sparse/episodic fire in some patches.
- Transfer to non-Indian biomes is untested.
- The isotonic calibrator here belongs to the risk model; the proposed trust layer/conformal coverage is not implemented.
- Licences and attribution remain `TODO: confirm` where noted in `DISCLOSURE.md`/data cards.

## History

Core risk code was populated in `dc63a1e` (2026-12-20), findings/docs in `8f39e11`, `85b5e47`, `1f88beb`; architecture proposals in `bd7aa62`; PS1 pivoted to a separate task and does not replace this risk pipeline. See `docs/ARCHITECTURE_HISTORY.md`.
