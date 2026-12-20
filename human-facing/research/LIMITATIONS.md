# Limitations

| Weakness | Evidence | Impact | Mitigation | Next step |
|---|---|---|---|---|
| CVaR crew optimiser does not beat greedy | 104 vs 94 mean damage at 300 samples | The added complexity is not justified yet | Use the greedy plan | Optimise on the whole risk map; log solver gap |
| Crew travel model is simplified | Straight-line distance times 1.4, fixed speeds | Reach figures are indicative only | State the assumptions | Route on the OSM road graph |
| Precision is very low | PR-AUC 0.016 against a 0.0003 base rate | Most flagged cells will not burn | Use it to rank patrol areas, not to raise alarms | Report precision at the crew budget |
| Spread simulator loses to a simple buffer | IoU 0.155 vs 0.172 | Spread maps are not yet trustworthy | Show as scenarios, not forecasts | Test the neural correction on Next Day Wildfire Spread; local correction did not help |
| Weather is reanalysis, not forecast | Day-of ERA5 used as input | Live scores would be lower | State it | Re-score with archived forecasts |
| Weather is coarse | One value per 0.25 degrees | Valley winds are missed | Perturb wind in simulation | Terrain downscaling |
| FWI from daily extremes | The standard uses noon readings | Index reads high | Used only as a relative feature | Use hourly noon values |
| FIRMS sees heat at overpass time only | Cloud, smoke and small fires are missed | Labels are incomplete | Say so | Cross-check with MCD64A1 burned area |
| Land cover is one snapshot (2021) | Used for all years | Fuel changes are ignored | State it | Seasonal greenness |
| All four test regions are in India | Transfer tested across four Indian forests only | No claim beyond India | State it | Add a region outside India |
| Region boxes and forest labels are our own choice | No official ecoregion boundaries used | "Forest type" is approximate | State it | Use an ecoregion map |
| Calendar-year split fails for episodic patches | Wood Buffalo has 1 cell-day in 2021 to 2022; Blue Mountains 221 | Validation and test scores for those patches have wide error bars | Pool validation across patches; fire year for Blue Mountains; report low-power | Check after labels are built |
| FIRMS detections include non-forest burning | Kumaon and Simlipal peak in March to May | Labels may reflect crop-residue fires | Mask by WorldCover forest classes | TODO: confirm share |
| No NDWS location or biome metadata (TODO: confirm) | NDWS samples are US-only 64 x 64 tiles | U-Net cannot be validated leave-one-biome-out on NDWS | Use NDWS for pretraining only; fine-tune per patch on MCD64A1 | Check MCD64A1 access |
| Profile is month-level only | `profile_data.py` uses monthly cell-day counts, no fire coordinates | Says which months and weather matter, not which cells burn | Treat as a screen, not a model score | Raw FIRMS points (needs key) |
| Weather misses fire months in Kutai | Weather Jun to Nov, fires all year; 68% covered | Fires outside those months have no weather features | Refetch weather for all months or drop Kutai | Refetch Open-Meteo |
| Profile rasters are decimated | Max 1500 px per side; slope from decimated DEM | Slope is smoothed, so low | Use for patch comparison only | Full-resolution slope in the dataset step |
| Nilgiris not profiled | No Nilgiris DEM, cover, OSM or weather on disk | Cannot say which patch is most like Nilgiris | None yet | Fetch Nilgiris, rerun profile |
| Parquet benchmark is partly synthetic | 5M-row table of random numbers; 84M-row projection is arithmetic, not measured | Real tables may compress better or worse; timings vary about 20% | Treat sizes at 84M rows as estimates | Re-measure on the first real cell-day table |
