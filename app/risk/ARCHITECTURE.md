# `app/risk` architecture: rare-fire risk ranking and cross-region transfer

## Scope and status

Implemented:
- `metrics.py` — rare-event metrics: PR-AUC, ROC-AUC, daily top-5% capture with random tie-breaking, Brier score, day-level bootstrap helpers used by `evaluate.py`.
- `model.py` — LightGBM risk-ranking ablation ladder on 1 km cell-day tables from the four-region pipeline (`app/config.py` regions), isotonic calibration on validation years, TreeSHAP mean absolute contributions.
- `tables.py` — loaders for the six-patch daily tables produced by `app/data/dataset.py` (negatives sampled 30:1, lagged weather option, train/val/test splits).
- `evaluate.py` — patch-level evaluation on the six-patch tables: baselines, ablation ladder, ignition split, day-bootstrap 95% CIs, calibration (prior-shift vs isotonic on validation), SHAP; writes `risk_{patch}.json`.
- `transfer.py` — six-patch leave-one-biome-out (LOBO) transfer with few-shot shares (0/10/25/100% of own days) and optional own-history features; writes `risk_transfer.json`.

Not built: Mission 01 Stage 2 trust layer (temperature/prior-shift calibration as a deployed stage with conformal sets and an "untrusted" flag), API/agent/UI for Mission 01, and a live deployment path.

## Two evaluation pipelines (do not mix them)

| | Four-region pipeline (earlier) | Six-patch pipeline (newer, current result files) |
|---|---|---|
| Entry point | `python -m app.risk.model` (`model.py`) | `python -m app.risk.evaluate <patch>` (`evaluate.py`) |
| Input tables | `FIRELINE_DATA/processed/{region}/days/{year}.parquet` (`app/data/features.py`) | `FIRELINE_DATA/processed_patches/{patch}/days/{year}.parquet` (`app/data/dataset.py`) |
| Regions | `nilgiris`, `uttarakhand`, `central`, `mizoram` (`app/config.py`) | `nilgiris`, `kutai`, `simlipal`, `blue_mountains`, `wood_buffalo`, `kumaon` (`app/data/patches.py`) |
| Weather | Same-day plus FWI; season `SEASON_MONTHS` Jan-May | `same_day` and `lag_1_day`; patch-specific seasons, first month dropped as warm-up |
| Output file | `human-facing/research/results/risk_{region}.json` | `human-facing/research/results/risk_{patch}.json` |
| Transfer | Old `transfer.py`: train on other regions only (4 regions) | New `transfer.py`: leave-one-biome-out over 6 patches, no `recent_near`, no `place_km`, no `doy`, lag-1 weather, few-shot 0/10/25/100% of own days, with/without own `hist_rate` |
| Status of result file | The older JSON was **overwritten** by the newer six-patch `risk_nilgiris.json` / `risk_transfer.json` in `7381a17` | Current JSON files contain these six-patch results |

Because the old JSON files were overwritten, the earlier four-region numbers remain only in older documentation snapshots; they cannot be regenerated from the current `transfer.py` without restoring the old script. Treat them as an earlier run, not a second current benchmark.

## Flow

### `metrics.py`
- `top_hits(y, score, day, share=0.05, seed=7)` — per-day hits and fire counts, with random tie-breaking so a coarse score (e.g., FWI) gets no help from row order.
- `caught_in_top(y, score, day, share=0.05)` — share of fire cells in each day's top-ranked share.
- `score(y, p, day, probability=None)` — PR-AUC, ROC-AUC, top-5% capture, base rate, optional Brier.

### `evaluate.py` (six-patch)
1. `splits(patch)` loads train 2012-2020 (sampled), validation 2021-2022 (sampled and full), test 2023-2025 (all rows) from `dataset.OUT`.
2. Baselines: fire history only, FWI only, persistence (fire within 3x3 cells in last 3 days).
3. Ladder: weather+FWI → +terrain → +land cover+roads → +past seasons → +last 3 days (recent nearby fires).
4. Each model scored with `day_bootstrap` (top-5% and PR-AUC 95% CI resampling days; 200 bootstrap samples for capture, 100 for PR-AUC on all positives + 10% of negatives reweighted).
5. Calibration: prior-shift calibration and isotonic on validation, reliability bins, ECE, Brier skill. Writes model pickle only for `lag=0`.
6. Ignition split: fires with no nearby fire in the last 3 days, ignition-only model vs full model vs baselines.
7. SHAP mean absolute contributions on a 20,000-row test sample.

### `model.py` (four-region)
1. Loads `DATA/processed/{region}/days` for the selected `FIRELINE_REGION`.
2. Trains the ladder in `LADDER` (weather+FWI, +terrain, +land cover, +roads/villages, +past seasons, +fires in last 3 days).
3. Time split: train 2012-2020, validation 2021-2022, test 2023-2025.
4. Fits isotonic calibration on validation predictions, scores test with `score()`, computes TreeSHAP contributions on a test sample.
5. Writes `OUT/risk_model.pkl` and `human-facing/research/results/risk_{region}.json`.

### `transfer.py` (six-patch LOBO)
- For each held-out patch: trains on the other five (`COLS` = weather without `doy`, terrain, cover, `road_km`), validates on their 2021-2022 rows, and tests on the held-out patch's 2023-2025 rows with lag-1 weather.
- Rows: FWI baseline, own fire history baseline, transfer at 0/10/25/100% of own days added to training, each with and without the held-out patch's own `hist_rate`, plus "own patch only".
- Writes `human-facing/research/results/risk_transfer.json` (resumable: skips patches already present in the file).

## Inputs and outputs

| Item | Location / format |
|---|---|
| Four-region input | `$FIRELINE_DATA/processed/{region}/days/{year}.parquet` |
| Six-patch input | `$FIRELINE_DATA/processed_patches/{patch}/days/{year}.parquet` |
| Trained model | `$FIRELINE_DATA/processed/{region}/risk_model.pkl` (`model`, `calibrator`, `features` in four-region pipeline) |
| Per-region ablation | `human-facing/research/results/risk_{region}.json` |
| Six-patch per-patch result | `human-facing/research/results/risk_{patch}.json` |
| Transfer table | `human-facing/research/results/risk_transfer.json` |
| Metrics | PR-AUC, ROC-AUC, daily top-5% capture, base rate, 95% day-bootstrap CIs, ECE, Brier, Brier skill |

## Commands

```powershell
# Four-region pipeline (requires FIRELINE_DATA/processed for selected region)
python -m app.risk.model
# Six-patch evaluation (requires FIRELINE_DATA/processed_patches; build with app.data.dataset)
python -m app.risk.evaluate nilgiris
python -m app.risk.transfer
# Tests
python -m pytest tests/test_features.py tests/test_dataset.py -q
```

Environment: `FIRELINE_REGION` (default `nilgiris`), `FIRELINE_DATA`. Current result files require the six-patch raw data and `rasterio`/`lightgbm` to regenerate.

## Evidence

### Current six-patch Nilgiris result (`risk_nilgiris.json`, same-day weather)
4,837,824 wildland cell-days, **1,391** fire cell-days, 454 test days. Final ladder step (+last 3 days): top-5% capture **46.3%**, PR-AUC **0.01579**, ROC-AUC **0.8923**. Fire-history-only baseline: 28.5% / 0.00146; FWI-only: 5.8% / 0.00093; persistence: 29.7% / 0.01748.

With lag-1 weather: 4,805,856 rows, 1,391 fires, final step top-5% **46.2%**, PR-AUC **0.01745**, ROC-AUC **0.8884**; calibration Brier 0.000288, Brier skill 0.0037.

### Current six-patch LOBO transfer (top-5% capture, lag-1 weather)

| Held-out patch | Fire cell-days | Own patch only | Other five, 0% own days (+ no own history) | Other five + own history | Own fire history only |
|---|---|---|---|---|---|
| nilgiris | 1,391 | 23.5% | 3.9% | 5.9% | 28.4% |
| kutai | 1,383 | 33.7% | 4.7% | 13.6% | 35.8% |
| simlipal | 2,618 | 9.1% | 8.9% | 11.1% | 12.2% |
| blue_mountains | 215 | 10.2% | 9.8% | 14.4% | 0.0% |
| wood_buffalo | 12,564 | 3.5% | 5.1% | 2.7% | 2.9% |
| kumaon | 7,311 | 9.8% | 5.8% | 6.7% | 8.7% |

The six-patch LOBO result is mixed, not a uniform win: zero-shot transfer does not beat own history on Nilgiris, Kutai or Kumaon; few-shot and own-history rows vary strongly by patch. Blue Mountains has only 215 fire cell-days and Wood Buffalo's labels are episodic; treat those as low-power.

### Earlier four-region result (historical, from earlier JSON before `7381a17`)
Nilgiris 4,837,824 wildland cell-days, 1,409 fires; recent-fire features raised top-5% capture from 32% to 46% and PR-AUC to 0.0163 (FWI 0.0005, fire history 0.0015). Earlier four-region other-regions-only training beat local fire history on top-5% capture (Nilgiris 36% vs 28%, Uttarakhand 20% vs 10%, Central 25% vs 14%, Mizoram 20% vs 18%). These numbers are retained only in older docs; current JSON files no longer contain them.

## Verification

- `python -m compileall -q app` passed in this audit.
- `python -m pytest tests/test_features.py tests/test_dataset.py -q` failed at collection in this environment because `rasterio` is not installed (both test modules import `app.data.grid`/`app.data.dataset`).
- `python -m app.risk.model` / `evaluate.py` / `transfer.py` need `lightgbm`, `rasterio` (data build), processed Parquet data and raw files; not available in this environment.
- `metrics.top_hits`/`caught_in_top` logic was inspected; the current `tests/test_features.py` test could not be run due to the rasterio import in the same file.

## Limitations

- Rare events: final Nilgiris PR-AUC 0.0158 against a base rate ~0.0003 (about 0.029%); most flagged cells will not burn. Use for patrol ranking, not alarms.
- Results depend heavily on recent-fire features: removing the last-3-days features drops top-5% capture from 46% to 26% and PR-AUC from 0.0158 to 0.0039. This is partly fire persistence, not new-ignition prediction.
- Weather is reanalysis, not forecast; FWI uses daily extremes; labels are FIRMS overpass detections; land cover is a 2021 snapshot.
- Six-patch LOBO has large heterogeneity and low event counts in Blue Mountains; not a claim of global transfer.
- The four-region and six-patch pipelines are separate code paths and must not be conflated.
- Licence/attribution fields remain `TODO: confirm` where noted in `DISCLOSURE.md`/data cards.

## History

Core risk code was populated in `dc63a1e` (2026-12-20); findings/docs in `8f39e11`, `85b5e47`, `1f88beb`; architecture proposals in `bd7aa62`. The six-patch dataset builder, `evaluate.py`, `tables.py`, updated `metrics.py`/`transfer.py` and regenerated result JSONs arrived in `7381a17` (2026-12-22). PS1 pivoted to a separate task and does not replace this risk pipeline. See `docs/ARCHITECTURE_HISTORY.md`.
