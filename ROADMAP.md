# Roadmap

Priorities are ordered to reduce uncertainty before adding model complexity. Recheck the live issues and event deadline before scheduling; the dates in the older planning notes may be stale.

## 1. Reproduce the latest CPU handoff

Run the workflow requested in [issue #4](https://github.com/Saireddy21072007/ooty_hacks/issues/4) on the six datasets and post the scores or blockers to that thread.

- Use the issue-linked `fireline-ml-handoff` checkout and point `FIRELINE_DATA` at the `raw` and `processed` directories; provide `--ndws-dir` if needed.
- Record environment, dataset/split counts, commands, metrics, and any missing files or format mismatches.
- Reconcile the handoff commit with the migrated `ootyhacks` code before copying or promoting its newer modules.
- Compare risk LightGBM, XGBoost, and fixed blends on identical time and region folds; compare spread persistence, distance, matched-input U-Net, and neighborhood LightGBM. Keep test sets untouched.

**Exit condition:** reproducible results and a clear statement of which reported pilots are independently confirmed. Do not select TerraMind/Perceiver or a neural architecture until it wins a fair, matched comparison.

## 2. Close the reference-data gap

Complete [issue #2](https://github.com/Saireddy21072007/ooty_hacks/issues/2) with a Nilgiris pilot for MODIS MCD64A1 and Global Fire Atlas.

- Report spatial/date match tolerances, quality flags, coverage and event counts, download method, sizes, one example map, limitations, and a recommendation.
- Treat Global Fire Atlas as derived from MCD64A1, not as independent confirmation.
- Keep bulky raw data outside Git; confirm data terms and attribution before redistribution.

**Exit condition:** the team can decide whether either source provides usable independent spread/calibration evidence.

## 3. Implement and evaluate the six-patch expansion

Carry forward the final scope request in [issue #1](https://github.com/Saireddy21072007/ooty_hacks/issues/1): Nilgiris remains the primary hilly testbed, with representative tropical evergreen, tropical deciduous, temperate, boreal/conifer, and mountainous patches.

- Verify active-fire availability, named forest/biome, exact bounding box, and FIRMS counts for each patch.
- Align FIRMS, GLO-30 terrain, daily Open-Meteo weather/FWI, WorldCover, and OSM roads/settlements to one documented grid and units.
- Resolve missing seasonal coverage and sparse/episodic labels before training.
- Use biome-stratified training and leave-one-biome-out validation for risk and spread; publish per-biome counts and uncertainty, not only pooled scores.

**Exit condition:** complete input coverage and a reproducible split; otherwise narrow claims rather than calling a partial run cross-biome validation.

## 4. Promote only demonstrated improvements

- Keep the calibrated risk-ranking baseline and disclose its dependence on recent fire detections.
- Prefer greedy crew placement until an optimizer beats it on held-out scenarios and real-event reach/damage metrics.
- Keep spread outputs explicitly scenario-based until an independent evaluation beats simple persistence/buffer baselines.
- Consider uncertainty calibration, physics residuals, or additional model families only after their data gates and matched baselines pass.

## Coordination / release gate

The older project notes contain a research/code versus compute/execution handoff, but the latest owner availability is not reconfirmed. Assign each run in the issue thread, record exact commands and outputs, and update the status page only when evidence arrives. GitHub currently reports both destination repositories as **private**; the public-submission repo would need an explicit visibility change before judges can access it. Keep this databank private.
