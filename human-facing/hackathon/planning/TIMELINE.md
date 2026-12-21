# Timeline

This is a few-day hackathon. Use this plan by priority.

| Phase | Work | Done when |
|---|---|---|
| 1 | Data for four regions | Raw files downloaded, feature tables built |
| 2 | Risk model | Test-year scores against both baselines |
| 3 | Spread simulator | Scored on test-year fire events |
| 4 | Transfer test | Leave-one-region-out table |
| 5 | Crew planner | Scored on scenarios it was not optimised on |
| 6 | Neural correction and calibration | Ablation table and reliability diagram |
| 7 | API, agent, map | Demo runs end to end |
| 8 | Data cards, findings, limitations, disclosure | Round 1 package |
| 9 | Demo practice and backup video | Ready to present |

Keep the repo submittable after every phase.

TODO: confirm which plan the team follows. The upstream plan above has four regions; the alternative below assumes six biome patches.

## Alternative priority plan, six-patch scope

Done before this plan: setup, docs, data pipeline, FIRMS check, DEM and WorldCover for six patches.

| Phase | Work | Done when |
|---|---|---|
| 1 | Finish OSM and weather downloads, build `app/data/dataset.py`, FWI and features | Data loaded for all patches |
| 2 | LightGBM risk model, SHAP, time split, in-biome and leave-one-biome-out folds | Risk model and LOBO table |
| 3 | CA calibration, NDWS comparison, conformal calibration | Spread and calibrated-risk results |
| 4 | U-Net folds, crew optimiser, baselines, FastAPI endpoints | Crew planning and endpoints |
| 5 | Agent, map interface, secret-mission work if directed | Demo runs end to end |
| 6 | Data cards, findings, limitations, disclosure, README, fresh-clone test | Submission package ready |

- Cut rule: if the U-Net folds are not working, report the CA alone and say so.
- If a stage runs over by 2 hours, ship the simple version and move on.
- Rest in turns. Do not work through every night.
