# Data and pipeline

Canonical summary of the Fireline data path and storage conventions. Executable code paths such as `app/config.py` are at the repository root. Dataset-specific provenance, dates, licenses, and caveats are maintained in [research/DATA_CARDS.md](research/DATA_CARDS.md); measured outcomes are in [research/FINDINGS.md](research/FINDINGS.md).

## Active regions and broader patch list

The currently configured application regions are `nilgiris`, `uttarakhand`, `central`, and `mizoram` in `app/config.py`. They are the four regions used in the reported Indian transfer results. `app/data/patches.py` separately defines six broader biome patches (Nilgiris, Kutai, Simlipal, Blue Mountains, Wood Buffalo, and Kumaon) for cross-biome experiments. Do not mix the six-patch inventory with the four-region evaluation results.

For a Kaggle or team-machine handoff, use [research/KAGGLE_DATASETS.txt](research/KAGGLE_DATASETS.txt), which lists FIRMS, weather, DEM, WorldCover, OSM, NDWS, MODIS, Fire Atlas, and the six exact patch boxes. Downloaded data belongs under `FIRELINE_DATA`, outside Git. Source licences remain to be confirmed where marked.

## Data flow

1. Fetch public terrain, land-cover, OpenStreetMap, weather, and FIRMS inputs.
2. Build common spatial grids and features; derive the Fire Weather Index in the project code.
3. Train and evaluate ignition-risk models with time-separated data and region holdouts.
4. Simulate spread and compare with persistence and buffer baselines.
5. Evaluate crew-placement strategies against greedy, fixed-hotspot, random, and no-crew baselines.
6. Store measured outputs under `research/results/`; do not present planned agent/API/UI stages as implemented without checking the code.

The detailed implementation and experiment descriptions remain in [hackathon/submission/SOLUTION_APPROACH_CONCRETE_FINAL.md](hackathon/submission/SOLUTION_APPROACH_CONCRETE_FINAL.md). The obsolete mission summary, stage-only architecture page, and duplicate pipeline diagram were removed after their useful framing and measured storage results were consolidated here and in [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

## Storage

- Raw datasets default to `~/fireline-data`, configurable with `FIRELINE_DATA`, as implemented in `app/config.py`; they are outside the repository.
- Small, human-readable evaluation tables remain CSV in `research/results/`.
- GeoTIFF is the appropriate current format for raster inputs.
- Parquet is the proposed format for larger processed tabular data. A recorded test compressed 141,516 weather rows from 9.8 MB of CSV to 1.4 MB with Zstandard; OSM JSON examples also shrank. A synthetic 5-million-row test read much faster from Parquet than CSV, but projected full-table sizes are estimates, not measurements.
- Keep generated/raw data out of Git as configured in the repository-root `.gitignore`. Preserve the exact data-generation and environment details in the data cards and disclosure log.

## Data and validation cautions

- FIRMS detections are satellite overpass observations, not complete fire perimeters; missed small/cloud-obscured fires and non-wildfire burns affect labels.
- Weather is coarse reanalysis rather than a live forecast; the current model/evaluation gap should be stated.
- The four-region transfer experiment is within India; it does not establish global biome transfer.
- The current spread simulator and CVaR optimizer lose to simple baselines in the reported evaluations. They are experimental, not validated operational tools.
- The Parquet benchmark includes synthetic data and approximate projections; do not describe the projected sizes as measured production results.
