# `app/risk` architecture: rare-fire risk ranking and cross-region transfer

## Scope and status

Implemented:
- `metrics.py` — rare-event metrics: PR-AUC, ROC-AUC, daily top-5% capture with random tie-breaking, Brier score, day-level bootstrap helpers used by `evaluate.py`.
- `model.py` — LightGBM risk-ranking ablation ladder on 1 km cell-day tables from the four-region pipeline (`app/config.py` regions), isotonic calibration on validation years, TreeSHAP mean absolute contributions.
- `tables.py` — loaders for the six-patch daily tables produced by `app/data/dataset.py` (negatives sampled 30:1, lagged weather option, train/val/test splits).
- `evaluate.py` — patch-level evaluation on the six-patch tables: baselines, ablation ladder, ignition split, day-bootstrap 95% CIs, calibration (prior-shift vs isotonic on validation), SHAP; writes `risk_{patch}.json`.
- `transfer.py` — six-patch leave-one-biome-out (LOBO) transfer with few-shot shares (0/10/25/100% of own days) and optional own-history features; writes `risk_transfer.json`.
- `trust.py` — Mission 01 Stage 2 trust layer (#21): validation-only prior-shift and Platt/logit calibration (no isotonic default), reliability/ECE/Brier with no-skill baselines, split-conformal binary prediction sets and absolute-residual probability intervals at stated target coverage, robust feature-distance OOD detection, low-support/`untrusted` flags, trusted/untrusted breakdown for both calibrators, and a report CLI. Synthetic-fixture tests pass; real six-patch measurement is still blocked because `FIRELINE_DATA/processed_patches` and the expected FIRMS country files are absent (all six patches recorded as explicit `insufficient_data` in `human-facing/research/results/trust_report.json`; single-patch `trust_nilgiris.json` generated separately). `lightgbm`, `rasterio` and `pyarrow` are installed in this checkout.

Not built: Mission 01 API/agent/UI and a live deployment path. The Stage 2 trust code exists in `app/risk/trust.py`, but no real-data calibration/coverage has been measured yet; `app/ps1/` calibration is a different system and is not used here.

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

### `trust.py` (Mission 01 Stage 2, #21)
- `prior_shift(p_raw, train_rate)` — same 1:30 negative-sampling correction formula as `evaluate.py`; kept local so `trust.py` imports without `lightgbm`/`rasterio`/`pyarrow`.
- `fit_platt(...)` / `PlattCalibrator` — smooth logit/Platt scaling fitted on validation rows only; one-class fits raise `InsufficientDataError`.
- `calibration_report(...)` — equal-frequency reliability bins, ECE, Brier, constant-rate no-skill Brier (train rate and test rate), Brier skill.
- `fit_split_conformal_sets(...)` / `SplitConformalSets` — split-conformal binary prediction sets using score `1 - p(true class)`; reports target coverage, realised coverage, shortfall, set size, empty/both-class rates and fire-class inclusion.
- `fit_split_conformal_interval(...)` / `SplitConformalInterval` — split-conformal absolute-residual interval on the binary outcome; reports realised coverage, shortfall, fire-class inclusion and mean width.
- `FeatureSupportDetector` — robust median/IQR scaled Euclidean distance fitted on training features; rows above the training 0.99 quantile are flagged OOD.
- `TrustLayer` — fits calibration + conformal on a validation fit split and a separate validation conformal split, never accepts test labels in `fit`/`predict`; combines OOD with low-support (fewer than `min_positives=30` fit/conformal positives, or `group_support=False`) into `untrusted`. `evaluate` reports `coverage_by_trust[coverage]` with `prior_shift` and `platt` sub-dicts, each containing `trusted`/`untrusted` (`n`, `coverage`, `fire_class_inclusion`; empty subsets give `n=0` and `None` metrics); the existing top-level `trusted`/`untrusted` keys remain Platt aliases for compatibility.
- `split_validation_days(...)` — deterministic day-level half/half split of validation years so Platt fitting and conformal quantiles use different days.
- `run_patch(...)` / `build_report(...)` / `python -m app.risk.trust` — evaluates on `processed_patches` when present; missing tables/dependencies become explicit `insufficient_data` entries. `run_patch` uses the final ladder columns from `evaluate.py`, trains the patch model as in `evaluate.py`, defaults to lag-1 weather, and reports test years only for scoring. Default output is `trust_report.json` for all/multiple patches and `trust_{patch}.json` for one patch; `--out` overrides both. Reports also include `build_prerequisites` (raw patch inputs, expected FIRMS dir, exact missing FIRMS files).
- `make_synthetic_fixture(...)` / `synthetic_selftest()` — deterministic synthetic data used by tests and the clearly labelled selftest block in the report. Synthetic numbers are not real fire evidence.

## Inputs and outputs

| Item | Location / format |
|---|---|
| Four-region input | `$FIRELINE_DATA/processed/{region}/days/{year}.parquet` |
| Six-patch input | `$FIRELINE_DATA/processed_patches/{patch}/days/{year}.parquet` |
| Trained model | `$FIRELINE_DATA/processed/{region}/risk_model.pkl` (`model`, `calibrator`, `features` in four-region pipeline) |
| Per-region ablation | `human-facing/research/results/risk_{region}.json` |
| Six-patch per-patch result | `human-facing/research/results/risk_{patch}.json` |
| Transfer table | `human-facing/research/results/risk_transfer.json` |
| Trust report (#21) | `human-facing/research/results/trust_report.json` (all/multi-patch default), `human-facing/research/results/trust_nilgiris.json` (single Nilgiris patch) |
| Metrics | PR-AUC, ROC-AUC, daily top-5% capture, base rate, 95% day-bootstrap CIs, ECE, Brier, Brier skill; trust report adds reliability bins, conformal coverage/shortfall/fire-class inclusion, set size/interval width, OOD and untrusted rates, and trusted/untrusted breakdown for both `prior_shift` and `platt` |

## Commands

```powershell
# Four-region pipeline (requires FIRELINE_DATA/processed for selected region)
python -m app.risk.model
# Six-patch evaluation (requires FIRELINE_DATA/processed_patches; build with app.data.dataset)
python -m app.risk.evaluate nilgiris
python -m app.risk.transfer
# Mission 01 trust/conformal report (requires processed_patches + FIRMS country files for real data)
python -m app.risk.trust                 # all six patches -> human-facing/research/results/trust_report.json
python -m app.risk.trust nilgiris        # single patch -> human-facing/research/results/trust_nilgiris.json
python -m app.risk.trust nilgiris --out custom.json
# Tests
python -m pytest tests/test_risk_trust.py -q
python -m pytest tests/test_features.py tests/test_dataset.py -q   # needs rasterio (installed here)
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

### Mission 01 trust layer (#21) status (22 Dec 2026)

Implemented and fixture-tested, **not measured on real six-patch data in this checkout**:

- `python -m pytest tests/test_risk_trust.py -q` → **16 passed** on synthetic fixtures (no raw data), including both-method trusted/untrusted coverage and empty-subset cases, CLI default naming, and exact missing-input reporting.
- `python -m app.risk.trust` wrote `human-facing/research/results/trust_report.json` (all six patches) with `status: "not_run_insufficient_data"` and `real_data_measured: false`; `python -m app.risk.trust nilgiris` wrote `human-facing/research/results/trust_nilgiris.json` for the single primary patch. All six patches have explicit `insufficient_data` entries.
- Blocker after installing `lightgbm`/`rasterio`/`pyarrow` here: `FIRELINE_DATA/processed_patches/{patch}/days` is absent (default `~/fireline-data/processed_patches`). The six raw patch folders exist under the git-ignored repo `data/raw/patches/` with 14 weather files each, but the builder expects FIRMS country files under `FIRELINE_DATA/raw/firms_country/viirs-snpp_{year}_{country}.csv` (60 files for 2011-2025 across India, Indonesia, Australia, Canada); **60/60 are missing under the expected directory**. The repo `data/raw/firms/` has only 5 India files for 2012-2016; they were not renamed, copied or mapped. The report lists the exact missing files in `build_prerequisites.firms.missing_files`.
- The report includes a `synthetic_fixture_selftest` block explicitly labelled `evidence: "synthetic_fixture_not_real_data"` and a warning. For the deterministic synthetic fixture (4,000 train / 4,000 validation-fit / 4,000 validation-conformal / 6,000 test rows): Platt ECE 0.00510, Brier skill 0.0525 vs prior-shift ECE 0.00596, Brier skill 0.0493; conformal binary set coverage at target 0.90 was 0.8957 (shortfall 0.0043, meeting target `false`) and at target 0.95 was 0.9525 (`true`), with fire-class inclusion 0.0 at both targets because the 2% synthetic base rate is below alpha; the far OOD probe was flagged (`distance 5.97 > threshold 1.45`). **These are synthetic mechanics checks, not real wildfire results.**
- No real calibration, conformal, OOD or low-support numbers are reported for Nilgiris or any other patch; pre-existing `risk_nilgiris.json` / `risk_transfer.json` numbers above are unchanged.

### Earlier four-region result (historical, from earlier JSON before `7381a17`)
Nilgiris 4,837,824 wildland cell-days, 1,409 fires; recent-fire features raised top-5% capture from 32% to 46% and PR-AUC to 0.0163 (FWI 0.0005, fire history 0.0015). Earlier four-region other-regions-only training beat local fire history on top-5% capture (Nilgiris 36% vs 28%, Uttarakhand 20% vs 10%, Central 25% vs 14%, Mizoram 20% vs 18%). These numbers are retained only in older docs; current JSON files no longer contain them.

## Verification

- `python -m compileall -q app/risk` passed (22 Dec 2026, #21).
- `python -m pytest tests/test_risk_trust.py -q` → **16 passed** (22 Dec 2026, #21).
- `python -m pytest tests/test_risk_trust.py tests/test_fwi.py tests/test_patches.py -q` → **22 passed**.
- `python -m pytest tests/test_features.py tests/test_dataset.py -q` → **7 passed** after installing `rasterio`/`pyarrow` from `requirements.txt`.
- `python -m pytest tests -q` → collection interrupted by `test_crew.py` (`ModuleNotFoundError: No module named 'ortools'`); `test_api` also needs `fastapi` (not installed here). `torch`, `lightgbm`, `rasterio`, `pyarrow` are installed here.
- `python -m app.risk.model` / `evaluate.py` / `transfer.py` / `trust.py` real-data mode still need processed Parquet data and raw FIRMS country files; those are absent here. `trust.py` synthetic tests and `python -m app.risk.trust` report generation do run here.

## Limitations

- Rare events: final Nilgiris PR-AUC 0.0158 against a base rate ~0.0003 (about 0.029%); most flagged cells will not burn. Use for patrol ranking, not alarms.
- Results depend heavily on recent-fire features: removing the last-3-days features drops top-5% capture from 46% to 26% and PR-AUC from 0.0158 to 0.0039. This is partly fire persistence, not new-ignition prediction.
- Weather is reanalysis, not forecast; FWI uses daily extremes; labels are FIRMS overpass detections; land cover is a 2021 snapshot.
- Six-patch LOBO has large heterogeneity and low event counts in Blue Mountains; not a claim of global transfer.
- The four-region and six-patch pipelines are separate code paths and must not be conflated.
- Trust layer (#21) real-data calibration/conformal coverage is **unmeasured** here; only synthetic fixtures were exercised. Do not quote synthetic selftest numbers as fire results.
- Split conformal gives marginal coverage under exchangeable data, not conditional coverage across shifted biomes or seasons. At rare base rates (below `alpha`), marginal coverage can be satisfied by the majority class while fire-class inclusion is near zero; `trust.py` reports fire-class inclusion separately and does not claim it is covered.
- `FeatureSupportDetector` flags distance from training feature distribution (robust median/IQR scaled distance above the 0.99 training quantile); it is a heuristic support flag, not a guarantee. Low support is flagged when fit/conformal positives are below `min_positives` or when `group_support=False`.
- Validation years were also used for LightGBM early stopping in `run_patch`, so calibration/conformal is validation-only relative to test years (2023-2025) but not a fully independent third split.
- Licence/attribution fields remain `TODO: confirm` where noted in `DISCLOSURE.md`/data cards.

## History

Core risk code was populated in `dc63a1e` (2026-12-20); findings/docs in `8f39e11`, `85b5e47`, `1f88beb`; architecture proposals in `bd7aa62`. The six-patch dataset builder, `evaluate.py`, `tables.py`, updated `metrics.py`/`transfer.py` and regenerated result JSONs arrived in `7381a17` (2026-12-22). Mission 01 Stage 2 trust layer `app/risk/trust.py`, its synthetic-fixture tests and blocked real-data report were added on 2026-12-22 for #21; a later 2026-12-22 follow-up added both-method trusted/untrusted breakdown, explicit `trust_report.json` multi-patch naming and missing-FIRMS build prerequisites. PS1 pivoted to a separate task and does not replace this risk pipeline. See `docs/ARCHITECTURE_HISTORY.md`.
