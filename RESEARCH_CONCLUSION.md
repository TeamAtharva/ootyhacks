# Research conclusion

Snapshot: 20 December 2026. This page condenses the measured local results and the later CPU-pilot evidence reported in issue #4. Detailed methods, tables, caveats, data provenance, and result files remain in [research/FINDINGS.md](human-facing/research/FINDINGS.md), [research/LIMITATIONS.md](human-facing/research/LIMITATIONS.md), and [research/DATA_CARDS.md](human-facing/research/DATA_CARDS.md).

## What the evidence supports

- **Risk ranking is the strongest local result, but it is not a new-ignition forecast.** The Nilgiris LightGBM reached PR-AUC 0.0163 on the 2023–2025 test period against a 0.0003 event base rate. Recent-fire features raised the share of detections in the daily top 5% to 46%; removing that signal reduced it to 32%. Treat it as patrol prioritization and disclose its dependence on active-fire history.
- **Indian-region transfer is promising but bounded.** Models trained on other Indian regions beat each region's fire-history baseline in the four reported tests. The test-region fire-history features remain inputs, and the result does not establish transfer to other biomes.
- **Local spread and dispatch are not validated advantages.** The CA IoU (0.155) is below persistence (0.167) and a 200 m buffer (0.172). Learned local corrections also lose to the buffer. At five crews, the reported 300-sample CVaR plan had higher mean damage than greedy (103.9 vs 94.0) and lower real-fire reach (34% vs 47%). Label spread as a scenario; use greedy for the current crew demonstration.
- **Issue #4 reports a newer CPU-pilot direction, not a result yet reproduced in this checkout.** It recommends LightGBM + TreeSHAP for risk and neighborhood LightGBM for spread. The issue reports 46% top-5% detection capture for the risk pilot (28% fire-history-only; 32% without recent detections), 44 ms p95 scoring across 10,656 cells, and spread validation AP 0.159 for neighborhood LightGBM versus 0.143 for distance-only and 0.121 for a compact U-Net. Those are reported validation pilots: the issue says the risk pilot had only 303 positive cell-days and did not score the 2023–2025 risk test or NDWS test labels. Reproduce the handoff before presenting these as the project's canonical results.

## Decision

Keep the current LightGBM risk model as the reference baseline while reproducing #4's comparison; do not promote a challenger on a single small validation pilot. Evaluate spread candidates on matched inputs and independent events, separating expansion beyond the previous fire mask from persistence. Keep crew optimization experimental until it beats greedy on out-of-sample scenarios and real-event evaluation.

The six-patch request is a proposed expansion, not evidence that cross-biome performance has been measured. Before claiming generalization, complete the shared data grid and biome-stratified/leave-one-biome-out evaluation, report weak-label and seasonal-coverage limits, and keep Nilgiris as the primary hilly testbed.

## Model-combination decision

The system should chain stages, pool regional training only with care, and avoid unsupported ensembles:

- **Do combine data columns** in the daily risk table: weather/FWI, terrain, land cover, roads/villages, and recent fire history.
- **Do combine regional rows** for a transfer baseline, while reporting per-region and local-history comparisons.
- **Do chain stages**: risk informs crew placement and the observed fire mask informs spread scenarios.
- **Do not ship an ensemble by default.** Tested LightGBM/XGBoost blends improved average precision in a pilot but did not improve patrol recall enough to justify doubling inference cost.
- **Do not promote a physics/ML spread hybrid until measured fairly.** The automaton-plus-LightGBM correction scored 0.106 IoU and was below persistence and the 200 m buffer.

The full comparison and decision table are in [research/MODEL_COMBINATION.md](human-facing/research/MODEL_COMBINATION.md).

## Confidence boundaries

FIRMS is an overpass sample, weather inputs are historical reanalysis, and the recorded risk task predicts detections rather than verified ignition. Results use different datasets, label definitions, and metrics; do not combine them into a single leaderboard. The exact event deadline, rubric, and permission/licensing details remain unconfirmed in the source documents.
