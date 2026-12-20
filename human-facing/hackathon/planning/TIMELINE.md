# Timeline

The organisers changed the timings: more than 48 hours from 4:00 PM, 19 Dec. Exact end, Round 1 time and secret mission time: TODO: confirm. So this plan is by order, not by clock.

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

TODO: confirm which plan the team follows. The upstream plan above has four regions; the plan below assumes six biome patches and a Tuesday night submission.

## Alternative clock plan, six-patch scope (hour 0 = 4:00 PM, 19 Dec; submit Tuesday night, 22 Dec)

Submission time: TODO: confirm. The plan below ends at 6 PM Tuesday and keeps the last hours as a buffer.
Done before this plan: setup, docs, data pipeline, FIRMS check, DEM and WorldCover for six patches.

| Day | Clock | Work | Done when |
|---|---|---|---|
| Sun 20 Dec | 4 AM-12 PM | Finish OSM and weather downloads, build `app/data/dataset.py` (shared grid per patch), FWI, features | **Data loaded for all patches (Sun noon)** |
| Sun 20 Dec | 12 PM-10 PM | LightGBM risk model, SHAP, time split, in-biome and leave-one-biome-out folds. CA core in parallel | **Risk model + LOBO table (Sun 10 PM)** |
| Mon 21 Dec | 12 AM-8 AM | Rest in turns. Read the secret mission text, decide go or no-go (30 min) | Decision in [`../rules/DECISIONS.md`](../rules/DECISIONS.md) |
| Mon 21 Dec | 8 AM-4 PM | CA calibration on Global Fire Atlas, NDWS pretrain on Kaggle, conformal calibration | **Spread simulator + calibrated risk (Mon 4 PM)** |
| Mon 21 Dec | 4 PM-midnight | U-Net folds, CVaR crew optimiser, baselines, FastAPI endpoints, tag `pre-final` | **Crew planning + endpoints (Mon midnight)** |
| Tue 22 Dec | 8 AM-2 PM | Agent, Streamlit map, secret mission if go, fix weak spots | **Demo runs end to end (Tue 2 PM)** |
| Tue 22 Dec | 2 PM-6 PM | Data cards, findings, limitations, disclosure, README, fresh-clone test | **Submission package (Tue 6 PM)** |
| Tue 22 Dec | 6 PM-night | Submit on the portal, save the confirmation screenshot, final push | Portal confirmation saved |

- Submission time is unconfirmed. If it is earlier than Tuesday night, submit what we have then.
- Cut rule at Mon 4 PM: if the U-Net folds are not working, report the CA alone and say so.
- If a stage runs over by 2 hours, ship the simple version and move on.
- Rest in turns. Do not work through every night.
