# What all you need to improve

Team 0TY141. Audit date: 22 Dec 2026. Covers Fireline (Mission 01), The Blackout (PS1), the code, the repo and the submission.

Labels: **[Tested]** means it was run or measured in this audit. **[Read]** means it was seen in code or docs. **[Idea]** means it is not proven yet.

> **Status update (22 December 2026, after commits `126985a`–`3f2b558`):** this file is the original audit snapshot and is kept unchanged below. Many items were fixed after it was written.
>
> | Audit item | Current status |
> |---|---|
> | Saved model weights (`app/ps1/weights/`) | **Fixed**: `train.py` saves and loads `tabular.joblib` + `cnn.pt`; `forecast.py` runs them on CPU |
> | Replay/checkpoints read from input, renamed scenario, moved checkpoints | **Fixed for the supported path**: `app/ps1/replay.py` reads scenarios/cutoffs from `checkpoints.csv` and `scenario_catalog.csv`; tests in `tests/test_ps1_replay.py` cover renamed scenario, moved checkpoints, missing tables and smaller grids |
> | Free fixes: rock = 0, 60 min ≥ 30 min, affected ≥ burning | **Fixed**: `forecast.apply_constraints` |
> | Edge wrap (`np.roll`) and double `(1 - affected)` discount | **Fixed in the saved-model path**: `stages.neighbour`, `prior.py`, `forecast.predict_snapshot` multiplies once |
> | Unknown units and grid sizes | **Partly fixed**: unknown units are reported and dropped; grids up to 64x64 are accepted; larger grids are still refused |
> | Crew cooldown and position carry-over | **Fixed**: `app/ps1/tactical.py`; CVaR/uncertainty scenarios are not used |
> | Synthetic fires and held-out evaluation | **Built and measured** (synthetic only, 22 Dec): see `docs/ps1_blackout/README.md` |
> | Local wind / source reliability | **Built, not used**: `wind.py`, `source_trust.py` are not consumed by the forecast model |
> | Router / `mm/` as a live path | **Still open**: `replay.py` does not use `mm/`; `mm/plugins.py::m2_blend_cnn` is a stored-CSV lookup |
> | M5 image input | **Unit fixed**: M5 writes `fraction`, so image readings pass cleaning; `replay.py` takes no image files and no image input is scored |
> | `predict.py` cached mode / hardcoded cutoffs / blind-only filter | **Still true for `predict.py`**, which is now explicitly an experiment record; use `replay.py` |
> | Clean-install test on another machine | **Not verified in this audit** (team reports a fresh-copy offline run) |
> | Test suite | **Partial in the audit environment**: 22 passed, 1 skipped; `torch`, `lightgbm`, `rasterio`, `ortools`, `fastapi` were missing |
> | Organizer questions | **Answered 22 Dec** for deadline (24 Dec), no fixed format, own crew logic allowed, offline core; scoring metric and ignition-cell rule still `TODO: confirm` |
> | Documentation and submission packaging | Updated in the 22 Dec documentation audit: see `ONBOARDING.md`, `ISSUE_STATUS.md`, `ROADMAP.md`, `docs/README.md` |
>
> The original audit text follows for history and for items still open.

## 1. The verdict

**The direction is right. The delivery is not ready.**

Your modelling is solid and your score is well above the naive baseline. But the best model does not exist as something that can run. It is a saved table of answers for two scenarios. If the organizers test your repo on their own input, they will not get your best model, and in one case they will get old answers with no warning.

Fix that before training anything new. No extra model will help until it is fixed.

## 2. What happens if the judges run our repo on their input

Four altered inputs were run through `python predict.py --data <folder>`. **[Tested]**

| Test | What we did | What came out | Result |
|---|---|---|---|
| A | Kept the scenario names, deleted every thermal reading for the blind scenarios | Exactly the same answers as before, with the banner "full pool" | **Worst failure.** Input is ignored silently |
| B | Renamed BLIND01 to TEST99 | Physics model only, with the fallback banner | Best model never runs |
| C | Gave CAL01 a new name, since we know its truth | Physics model only: new fire at 30 min 0.245, at 60 min 0.405 | We claim 0.547 and 0.698 |
| D | Moved the checkpoints by 4 steps | Still answered for the old checkpoints | Request is ignored |

The scores are PR-AUC (area under the precision-recall curve; higher is better). Test C scored all cells, so it is not exactly comparable with our claimed figures. The gap is still large.

Good news: nothing crashed, and a normal run reproduces our shipped file exactly (40,960 rows, 60 crew dispatches).

### Why it happens **[Read]**

- `app/ps1/mm/plugins.py`: `m2_blend_cnn` ignores the data it receives and looks up `blind_predictions_v3.csv`.
- There are no saved model weights anywhere in the repo.
- `app/ps1/predict.py` line 20 hardcodes the checkpoints, although `checkpoints.csv` already lists them.
- `app/ps1/predict.py` line 25: live mode does not pass on the `--data` folder.
- `app/ps1/predict.py` line 35 expects fixed file names, so the "handles any format" detector is barely used.
- `app/ps1/predict.py` line 45 runs only scenarios marked `blind`.

## 3. What the official statement asks, and where we stand

The Blackout is titled "Mission 01 / 12th-Hour **Bonus** Mission". It says to **adapt your existing Fireline platform**. So it adds to Fireline and does not replace it. We need to show one platform.

| Requirement | Status |
|---|---|
| Rebuild the hidden fire state from missing and conflicting data | Built. Weak on conflicting sensors |
| Detect and manage unreliable sources | Partly. We clean bad rows but do not score each source's reliability |
| Probability per cell, plus new spread at 30 and 60 minutes | Built, but with impossible values (section 4) |
| Optimise containment dynamically, with uncertainty and resource limits | **Weak.** One-shot plan, cooldown ignored, no uncertainty |
| Use only packets that have arrived by that step | Done correctly in `visible()` |
| Run offline | Core runs offline. Not yet proven from a fresh clone |
| Adapt the Fireline platform | **Missing.** The two are separate projects today |

Not stated in the document: scoring metric, output file format, crew scoring and deadline.

## 4. Mistakes in the current predictions

### Free fixes: wrong by definition **[Tested on `blind_predictions_v3.csv`]**

1. **Fire on rock.** 206 rock cells never burn in CAL01. We give them up to 0.987 probability of being affected. Set them to 0.
2. **30-minute spread above 60-minute spread** in 4.7% of rows. This is impossible. Force the 60-minute value to be at least the 30-minute value.
3. **Burning above affected** in 9.6% of rows. This is also impossible. Force affected to be at least burning.

### Code faults **[Read]**

4. **Fire wraps around the map.** `np.roll` in `app/ps1/stages.py` lets fire leave one edge and appear on the opposite edge.
5. **One wind for the whole grid.** We average all stations into one vector, although stations are spread across the map.
6. **Affected is discounted twice.** `predict_blind3.py` multiplies new spread by (1 − affected) after calibration, and `predict.py` line 62 does it again for crews. The first may distort calibration. The second is wrong, because new spread already means "not affected yet".
7. **Unknown units are guessed or dropped.** Any thermal unit other than `pct` is treated as a fraction. Wind rows with an unknown unit are dropped.
8. **Grid size is fixed at 64.** Fine for the official grid, fails on any other.

### Crew planning faults in `crew.py` **[Read]**

9. `cooldown_min` is never used, although it is an official constraint.
10. Each unit gets one dispatch per checkpoint and always restarts from its base. That is not dynamic.
11. Uncertainty is not used, although the statement asks for it.
12. The `0.6` time factor has no source.

## 5. Mistakes in how we worked

- **Everything is tuned and scored on one fire.** CAL01 chose the settings and also graded them. We hold out checkpoints, but they come from the same fire, so our scores are probably optimistic.
- **The blind totals look a lot like CAL01.** All three scenarios start at the same cell, C2015. Either the fires are similar or the model is repeating CAL01. We cannot tell which without truth.
- **We chased models before making one runnable.** Hours went on ASUFM, eitanlebras, Wildfire-FM and FirePFN. None fits a 100 m, 10-minute problem as released.
- **"Multi-model" is overstated.** The registry gives the physics model weight 0 and the saved table weight 1. Say "main model, physics fallback, tested alternatives", because that is true.
- **A crew figure may be mislabelled.** Our notes say "53% of true new-burning cells treated" and also "157 of 1,693", which is about 9%. Those disagree. The 53% may be the share of treated cells that would have burned. Recheck before showing either number.
- **The statement was read too late.** It already settled the arrival-time rule and the link to Fireline, and `checkpoints.csv` already settled the checkpoints.

## 6. What you did right: keep these

- Used PR-AUC, not accuracy. Accuracy would look high even for a useless model here.
- Respected packet arrival time, so there is no peeking at the future.
- Beat the baseline clearly on CAL01:

| Target | Naive | Ours |
|---|---|---|
| Burning now | 0.177 | 0.446 |
| New spread, 30 min | 0.166 | 0.547 |
| New spread, 60 min | 0.259 | 0.698 |

- Tested damaged data. Under heavy damage the scores fall to 0.394 and 0.591 for new spread, still above the undamaged naive baseline.
- Checked random-seed noise (about ±0.01) and dropped changes that did not help.
- Built a fallback that does not crash.
- Wrote limitations down honestly.

## 7. What to do, in order

### Must do: the repo works on unknown input

1. **Train once, save the weights.** Save the ignition model, both LightGBM models, the calibrators, the feature transformer and the CNN.
2. **Make `m2_blend_cnn` run on the tables it receives.** Remove the CSV lookup. Keep a cached result only if it is keyed to a hash of the input files.
3. **Read checkpoints, horizons and scenarios from the input.** Remove the hardcoded list and the blind-only filter.
4. **Apply the three free fixes** in section 4, then the edge wrap and the double discount. Rescore CAL01 after each code change.
5. **Turn tests A to D into automatic tests.** Pass means: A changes the output, B and C run the full model, D uses the new checkpoints. For C, hold CAL01 out or label the score as training data.
6. **Fresh clone test.** Clone, install, disconnect the network, run one command.

### Should do: score higher and prove it

7. **Build many synthetic fires. This is the best idea here. [Idea]** `historical_transitions.csv` has 12,120 rows from 120 scenarios, and we barely use it. A model trained on it scores 0.561 on scenarios it never saw, against 0.197 by chance **[Tested]**. So the spread rule carries across fires. Use it to simulate fires with different terrain, wind and ignition points, add sensor noise, then train on some and test on others. This gives you:
   - a real test on unseen fires
   - the variety you wanted from biomes, at the correct scale
   - an answer to "you only tested on one fire"

   Its limit: synthetic fires share our simulator's assumptions. Keep CAL01 as the reality check.
8. **Use local wind.** Interpolate between stations.
9. **Score source reliability.** Compare each drone and ground sensor with its neighbours, then trust it more or less. This is a named objective.
10. **Fix the crew planner.** Add cooldown, unit position carried between checkpoints, and a comparison under uncertain fire outcomes. Report coverage against greedy, random and no action.
11. **Report calibration.** The task asks for probabilities, so add a Brier score (average squared error of a probability) and a reliability chart.

### Must do: the submission

12. **Send `ORGANIZER_QUESTIONS.md` now.** Remove the checkpoints question if it is there. Deadline (22 or 24 Dec) comes first.
13. **Tell one story.** Fireline predicts where fire will start and stages crews. The Blackout tracks a live fire when sensors fail. Same platform, before and during a fire.
14. **Rewrite the TeamAtharva README.** It describes only Fireline. Put The Blackout, the one run command and the results table near the top.
15. **Update `hackathon/DISCLOSURE.md`.** It has no Blackout, PyTorch or Wildfire-FM entry. All tools must be disclosed.
16. **Fill in `hackathon/SECRET_MISSION.md`.** It still says TODO.
17. **Clean the repo.** Remove the 17 MB and 9.7 MB log files, keep one copy of the PS1 code, and use one `requirements.txt`. The two copies disagree, and the TeamAtharva one lacks torch.
18. **Work through `hackathon/SUBMISSION_CHECKLIST.md`.** Every box is unticked, including judge access to the repo.
19. **Rotate the Kaggle token.**

## 8. Do not do these

- **Do not download WildfireSpreadTS (48 GB) now.** It is daily data at 375 m or coarser. Ours is 10-minute data at 100 m. Item 7 gives variety at the right scale.
- **Do not add another pretrained model.** Wildfire-FM, for example, predicts 12 hours ahead from 16 fixed inputs.
- **Do not keep tuning on CAL01.** Each round makes the score look better and mean less.
- **Do not claim** "beats published models", "works in every biome" or "nine-model ensemble". None is proven.
- **Do not show cached answers as live output.** Test A exposes it in seconds.
- **Do not hide the weak spread result in Fireline.** It lost to a simple circle (0.155 against 0.172). Say so and explain that this is why uncertainty matters.

## 9. Fireline: do not abandon it

It is the main mission. An earlier audit of ours scored it 40/100. Its weak points then were:

- The top-5% capture figure (46%) rises from 32% mainly by adding fires from the last 3 days. Report both, and explain it is partly fire persistence.
- Transfer to new regions was tested on only 4 Indian regions.
- Crew speeds (25 km/h road, 3 km/h foot) need a source or a sensitivity test.
- The calibration stage was not built, although a success criterion depends on it. Build it or remove the promise.
- The agent and interface were not built, and there is still no `ui/`, `app/agent/` or `app/api/` folder in the local repo. You chose no GUI for The Blackout. If that stands for Fireline too, remove them from the docs. A cheap substitute is a script that saves maps for each checkpoint.

## 10. Questions judges will probably ask

| Question | Honest answer today | Better answer after |
|---|---|---|
| Can it run on our data now? | Only the weaker fallback | Yes, full model (items 1 to 5) |
| You tested on one fire? | Yes | Also on unseen synthetic fires (item 7) |
| Which sensor do you trust? | We only clean bad rows | A reliability score per source (item 9) |
| Why do crews ignore cooldown? | A gap | They do not (item 10) |
| How does this connect to Fireline? | Separate code | One platform (item 13) |

## 11. If time is short

- **Deadline tonight:** items 12, 1 to 6, then 14 to 18. Skip all new modelling.
- **Deadline 24 Dec:** the same first, then 7, 10, 9, 11 and 8, in that order.

## 12. Current rating

These are judgement scores, not measurements.

| Area | Score /100 |
|---|---|
| Modelling on CAL01 | 75 |
| Honesty of results | 75 |
| Works on unknown input | 20 |
| Crew planning | 35 |
| Submission readiness | 25 |

Nobody can promise a win or the best score on hidden data. Items 1 to 6 remove the most likely way to lose. Item 7 is the best chance to stand out.

## 13. Not checked

- Git history was not scanned for leaked secrets. Current files had no matches.
- Fireline numbers come from the earlier audit and were not rerun.
- The hidden scoring method is unknown, so the effect of each fix on the final score is unknown.
