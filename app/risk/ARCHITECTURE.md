# `app/risk` architecture: rare-fire risk ranking and cross-region transfer

## Scope and status

Implemented:
- `metrics.py` — rare-event metrics: PR-AUC, ROC-AUC, daily top-5% capture with random tie-breaking, Brier score, day-level bootstrap helpers used by `evaluate.py`.
- `model.py` — LightGBM risk-ranking ablation ladder on 1 km cell-day tables from the four-region pipeline (`app/config.py` regions), isotonic calibration on validation years, TreeSHAP mean absolute contributions.
- `tables.py` — loaders for the six-patch daily tables produced by `app/data/dataset.py` (negatives sampled 30:1, lagged weather option, train/val/test splits).
- `evaluate.py` — patch-level evaluation on the six-patch tables: baselines, ablation ladder, ignition split, day-bootstrap 95% CIs, calibration (prior-shift vs isotonic on validation), SHAP; writes `risk_{patch}.json`.
- `transfer.py` — six-patch leave-one-biome-out (LOBO) transfer with few-shot shares (0/10/25/100% of own days) and optional own-history features; writes `risk_transfer.json`.
- `trust.py` — Mission 01 Stage 2 trust layer (#21): validation-only prior-shift and Platt/logit calibration (no isotonic default), reliability/ECE/Brier with no-skill baselines, split-conformal binary prediction sets and absolute-residual probability intervals at stated target coverage, robust feature-distance OOD detection, low-support/`untrusted` flags, trusted/untrusted breakdown for both calibrators, and a report CLI. Synthetic-fixture tests pass; real six-patch data was built and measured for **five of six patches** (nilgiris, kutai, simlipal, blue_mountains, kumaon; `human-facing/research/results/trust_report.json`, `status: "partial"`). Wood Buffalo is explicit `insufficient_data` because its validation calibration-fit split has no fire cell-days. `lightgbm`, `rasterio` and `pyarrow` are installed in this checkout.

Not built: Mission 01 API/agent/UI and a live deployment path. Real trust metrics exist for five individual patches (not cross-biome validation); `app/ps1/` calibration is a different system and is not used here.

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

**Measured on real six-patch data for five patches; Wood Buffalo is insufficient.** `python -m pytest tests/test_risk_trust.py -q` → **16 passed** on synthetic fixtures (no raw data). `python -m app.risk.trust` wrote `human-facing/research/results/trust_report.json` (`status: "partial"`, `real_data_measured: true`); single-patch `python -m app.risk.trust nilgiris` wrote `trust_nilgiris.json` (`status: "measured"`).

Data/build notes (kept outside Git): downloaded 56 FIRMS VIIRS-SNPP country files for 2012-2025 (India, Indonesia, Australia, Canada) into `~/fireline-data/raw/firms_country/`; the four 2011 URLs returned HTTP 404 from NASA and are recorded as missing in `build_prerequisites.firms.missing_files` (builder skips them). Built all six patches with `python -m app.data.dataset <patch>` under `~/fireline-data/processed_patches/` (14 yearly Parquet files each). Raw/processed data were not committed.

Per-patch real results (train 2012-2020, validation 2021-2022 day-split 50/50 fit/conformal, test 2023-2025 only; lag-1 weather; **one patch at a time, not cross-biome validation**):

| Patch | Test fire cell-days | ECE (prior-shift / Platt) | Brier skill (prior-shift / Platt) | Set coverage 0.90 / 0.95 (shortfall) | Mean set size 0.90 / 0.95 | Interval width prior-shift 0.90 / 0.95 | Fire-class incl. | OOD / low-support / untrusted |
|---|---:|---:|---:|---|---:|---|---:|---|
| nilgiris | 1,391 | 0.000033 / 0.000115 | 0.0080 / 0.0076 | 0.8844 (0.0156) / 0.9454 (0.0046) | 0.884 / 0.946 | 0.000685 / 0.001136 | 0.0 / 0.0 | 1.03% / 0% / 1.03% |
| kutai | 1,383 | 0.000185 / 0.000167 | 0.0086 / -0.0123 | 0.8718 (0.0282) / 0.9362 (0.0138) | 0.872 / 0.936 | 0.001069 / 0.001807 | 0.0 / 0.0 | 0.63% / 0% / 0.63% |
| simlipal | 2,618 | 0.000216 / 0.000131 | 0.0126 / 0.0133 | 0.9575 (0.0, meets) / 0.9790 (0.0, meets) | 0.958 / 0.980 | 0.005243 / 0.008881 | 0.0 / 0.0 | 0.95% / 0% / 0.95% |
| blue_mountains | 215 | 0.000044 / 0.000145 | 0.0176 / -0.7222 | 0.7954 (0.1046) / 0.8958 (0.0542) | 0.795 / 0.896 | 0.000103 / 0.000185 | 0.0 / 0.0 | 0.14% / 100% / 100% |
| kumaon | 7,311 | 0.000186 / 0.001479 | 0.0134 / 0.0024 | 0.8995 (0.0005) / 0.9532 (0.0, meets) | 0.900 / 0.954 | 0.004349 / 0.007642 | 0.0 / 0.0 | 0.34% / 0% / 0.34% |
| wood_buffalo | — | — | — | — | — | — | — | **insufficient_data** (validation calibration-fit split has no fire cell-days) |

Platt interval widths were smaller than prior-shift widths (e.g., nilgiris 0.000209/0.000466 vs 0.000685/0.001136 at 0.90/0.95; kutai 0.000151/0.000350; simlipal 0.005916/0.010068; blue_mountains 0.0000135/0.0000429; kumaon 0.008747/0.015733). `coverage_by_trust` reports both methods; on these patches coverage values were identical between `prior_shift` and `platt` (monotone score transform), with trusted/untrusted splits reported separately in the JSON. Blue Mountains has 23 fit positives (<30), so all rows are flagged low-support/untrusted (trusted subset n=0 in `coverage_by_trust`). Marginal conformal coverage falls short of 0.90/0.95 on nilgiris, kutai, blue_mountains and at 0.90 on kumaon, and fire-class inclusion is 0.0 everywhere because the rare-event base rate is below alpha. Pre-existing `risk_nilgiris.json` / `risk_transfer.json` numbers above are unchanged and are separate from the trust report.

The report also includes a `synthetic_fixture_selftest` block explicitly labelled `evidence: "synthetic_fixture_not_real_data"`; those synthetic numbers are mechanics checks, **not** real wildfire results and must not be quoted as such.

### Earlier four-region result (historical, from earlier JSON before `7381a17`)
Nilgiris 4,837,824 wildland cell-days, 1,409 fires; recent-fire features raised top-5% capture from 32% to 46% and PR-AUC to 0.0163 (FWI 0.0005, fire history 0.0015). Earlier four-region other-regions-only training beat local fire history on top-5% capture (Nilgiris 36% vs 28%, Uttarakhand 20% vs 10%, Central 25% vs 14%, Mizoram 20% vs 18%). These numbers are retained only in older docs; current JSON files no longer contain them.

## Verification

- `python -m compileall -q app/risk` passed (22 Dec 2026, #21).
- `python -m pytest tests/test_risk_trust.py -q` → **16 passed** (22 Dec 2026, #21).
- `python -m pytest tests/test_risk_trust.py tests/test_fwi.py tests/test_patches.py -q` → **22 passed**.
- `python -m pytest tests/test_features.py tests/test_dataset.py -q` → **7 passed** after installing `rasterio`/`pyarrow` from `requirements.txt`.
- `python -m pytest tests -q` → collection interrupted by `test_crew.py` (`ModuleNotFoundError: No module named 'ortools'`); `test_api` also needs `fastapi` (not installed here). `torch`, `lightgbm`, `rasterio`, `pyarrow` are installed here.
- `python -m app.risk.trust` ran on real data built under `~/fireline-data` for five patches (Wood Buffalo insufficient_data); `python -m app.risk.trust nilgiris` wrote `trust_nilgiris.json`. `python -m app.risk.model` / `evaluate.py` / `transfer.py` real-data mode still need the same processed tables (now present under `~/fireline-data/processed_patches`, outside Git).

## Limitations

- Rare events: final Nilgiris PR-AUC 0.0158 against a base rate ~0.0003 (about 0.029%); most flagged cells will not burn. Use for patrol ranking, not alarms.
- Results depend heavily on recent-fire features: removing the last-3-days features drops top-5% capture from 46% to 26% and PR-AUC from 0.0158 to 0.0039. This is partly fire persistence, not new-ignition prediction.
- Weather is reanalysis, not forecast; FWI uses daily extremes; labels are FIRMS overpass detections; land cover is a 2021 snapshot.
- Six-patch LOBO has large heterogeneity and low event counts in Blue Mountains; not a claim of global transfer.
- The four-region and six-patch pipelines are separate code paths and must not be conflated.
- Trust layer (#21) real six-patch measurement covers five individual patches; Wood Buffalo is `insufficient_data` (no validation positives for Platt). These are separate per-patch measurements, not cross-biome validation. Do not quote synthetic selftest numbers as fire results.
- On real held-out years, conformal marginal coverage fell short of target at 0.90/0.95 on nilgiris (0.884/0.945), kutai (0.872/0.936), blue_mountains (0.795/0.896), and at 0.90 on kumaon (0.8995); simlipal exceeded targets (0.958/0.979). Fire-class inclusion was 0.0 everywhere at these targets because rare-event base rates are below alpha. Platt Brier skill was negative on kutai (-0.0123) and blue_mountains (-0.7222).
- Split conformal gives marginal coverage under exchangeable data, not conditional coverage across shifted biomes or seasons. At rare base rates (below `alpha`), marginal coverage can be satisfied by the majority class while fire-class inclusion is near zero; `trust.py` reports fire-class inclusion separately and does not claim it is covered.
- `FeatureSupportDetector` flags distance from training feature distribution (robust median/IQR scaled distance above the 0.99 training quantile); it is a heuristic support flag, not a guarantee. Low support is flagged when fit/conformal positives are below `min_positives` or when `group_support=False`.
- Validation years were also used for LightGBM early stopping in `run_patch`, so calibration/conformal is validation-only relative to test years (2023-2025) but not a fully independent third split.
- Licence/attribution fields remain `TODO: confirm` where noted in `DISCLOSURE.md`/data cards.

## History

Core risk code was populated in `dc63a1e` (2026-12-20); findings/docs in `8f39e11`, `85b5e47`, `1f88beb`; architecture proposals in `bd7aa62`. The six-patch dataset builder, `evaluate.py`, `tables.py`, updated `metrics.py`/`transfer.py` and regenerated result JSONs arrived in `7381a17` (2026-12-22). Mission 01 Stage 2 trust layer `app/risk/trust.py`, its synthetic-fixture tests and blocked real-data report were added on 2026-12-22 for #21; a later 2026-12-22 follow-up added both-method trusted/untrusted breakdown, explicit `trust_report.json` multi-patch naming and missing-FIRMS build prerequisites. FIRMS 2012-2025 country files were then downloaded and the six-patch tables built outside Git; `python -m app.risk.trust` measured five patches (nilgiris, kutai, simlipal, blue_mountains, kumaon) with Wood Buffalo `insufficient_data`, updating `trust_report.json` to `status: "partial"`. PS1 pivoted to a separate task and does not replace this risk pipeline. See `docs/ARCHITECTURE_HISTORY.md`.
