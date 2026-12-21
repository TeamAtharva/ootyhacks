# Fireline idea revision: from "router of 9 models" to "one system, two components"

Written 21 Dec 2026. Based on Sai's friend's advice, the spreadsheet Fireline_Benchmark_Model_Downloads.xlsx (checked 21 Dec 2026), and the audit of the repo. Every number below comes from the repo, the notebook or the spreadsheet. Anything I estimated is marked ESTIMATE.

## 1. Verdict in one paragraph

The friend is right on the main point. Do not combine 8-9 models up front. Reuse one published model where a download exists, test it against our LightGBM on the same test tiles, and keep whichever wins. The spreadsheet shows why: of 13 rows, only ONE (ASUFM on NDWS) has a downloadable checkpoint listing plus author code. Most rows are "paper only" or "feature source", so a router over them would route to models nobody can run.

## 2. OLD idea vs NEW idea

```
OLD (router of nine)                          NEW (two components)
--------------------                          --------------------
 unknown input                                 daily weather/fire table
      |                                              |
 [ROUTER: pick by data type]                   [A. RISK: LightGBM]  -> ranked risk map
      |                                              |
 +----+----+----+---- ... x9                  fire mask of today
 |M1  |M2  |M3  |M9                                 |
 +----+----+----+                              [B. SPREAD: winner of
 vote / weight / run both                          ASUFM vs our NDWS LightGBM]
      |                                              |
 4 tasks                                       next-day fire mask
                                                     |
 Problems:                                     [C. CREW PLAN: greedy]
 - paper scores not comparable                       |
 - 5 of 9 rows are inputs, not models          [D. AGENT + UI + labelled fallback]
 - 8 of 13 rows have no weights
 - no ground truth at test time
   to decide which model was right
```

## 3. What each spreadsheet row becomes

Rows are grouped by what they can actually be used for.

```
                +------------------------------------------+
                | A. REAL MODEL CANDIDATES (spread task)   |
                +------------------------------------------+
 NDWS  ASUFM           PR-AUC 0.37, checkpoint listing + code  -> REPRODUCE FIRST
 NDWS  LinU-Mamba      F1 42.22%, paper only                   -> CITE ONLY
 NDWS  Conv autoenc.   PR-AUC 0.284, paper only                -> CITE ONLY (baseline in literature)
 NDWS  our LightGBM    AP 0.241 (all pixels), see section 5    -> THE COMPARISON TARGET

                +------------------------------------------+
                | B. FEATURE SOURCES (feed risk model)     |
                +------------------------------------------+
 FIRMS VIIRS, Open-Meteo ERA5, Copernicus DEM, ESA WorldCover, OpenStreetMap
   -> columns in the risk table. NOT separate models to route to.
   Their paper models (LightGBM, XGBoost, RF) solved other tasks and other regions.

                +------------------------------------------+
                | C. RESERVE FOR VALIDATION / LABELS       |
                +------------------------------------------+
 MODIS MCD64A1            burned-area labels. Use to check spread output (already measured 16.1% vs 5.9% FIRMS vs burned area).
 Global Fire Atlas        ignition counts, monthly. Use as sanity check only.
 Mesogeos                 code only, no checkpoint. Different protocol. Skip unless time is left.
 PS1 The Blackout         host benchmark, 30/60 min, no public score. TODO: confirm if it is in scope for us.
```

Rule from friend, applied: combine datasets only where they serve the same task, and keep some out of training for validation.

## 4. The experiment that decides everything (do this first, 4-6 h)

```
 NDWS test tiles (ONE fixed set)
        |
        +--> ASUFM (author checkpoint)  --> predicted fire mask
        |
        +--> our NDWS LightGBM          --> predicted fire mask
        |
        v
 same metric: average precision (AP) on NEWLY ACTIVE pixels
        |
   +----+-----------------------+
   | ASUFM clearly better?      |
   +----+----------------+------+
        |yes             |no / close
        v                v
  use ASUFM for       keep LightGBM for spread
  spread component    (cheaper, runs on CPU, already trained)
        |
        v
  optional: blend the two ONLY IF their errors differ AND blend wins on a held-out split
```

Warnings from the spreadsheet itself:
- ASUFM: "exact checkpoint training split and binary access unverified". Check that the test tiles were not in its training split. If you cannot verify, say so in the docs.
- Upstream evaluation defaults to extended data and validation, not the original test partition. Force the original test partition or your number is not the published one.
- LinU-Mamba and the original autoencoder have no weights. Do not reproduce them. Cite them.

## 5. Fair-comparison trap: define "newly active pixels" once

From the Kaggle notebook (ooty1-ndws, LightGBM, 6,727,699 test pixels):

| Slice | AP | Top-5% capture |
|---|---|---|
| all pixels | 0.241 | 0.638 |
| outside previous fire | 0.123 | 0.545 |
| far (>3 km) from known fire | 0.0299 | 0.343 |
| previously active | 0.432 | 0.070 |

ASUFM's published 0.37 is on a different protocol (likely all pixels, original benchmark). The fair pair is: our "all pixels" 0.241 vs 0.37 published, AND our "outside previous fire" 0.123 vs ASUFM run on the same slice. Do not compare 0.37 to 0.123. Report both slices for both models. If ASUFM wins on all pixels but both are weak on newly active pixels, say that.

## 6. Where this plugs into the existing repo

```
 app/risk/    LightGBM daily risk          KEEP (headline 46% is mostly continuation, add ignition-only number)
 app/spread/  cellular automaton + correct  LOSES to circle (IoU 0.155 vs 0.172). REPLACE or AUGMENT with winner of section 4
 app/crew/    greedy beats CVaR             KEEP greedy; re-score against the new spread output
 app/api/     NOT BUILT                     BUILD (one endpoint per stage)
 app/agent/   NOT BUILT                     BUILD (thin, with labelled recorded fallback)
 ui/          NOT BUILT                     BUILD (map page)
```

Big caveat to settle early: NDWS is US data at ~1 km and 1-day horizon. Ooty patches are a different place and resolution. A spread model that wins on NDWS may not transfer. Plan: run the chosen model on at least one Indian patch where you have FIRMS next-day detections, and report that number even if it is bad. If you cannot, state in the docs that NDWS-trained spread is not validated for Ooty. That one sentence protects you from a judge's question.

## 7. Where the router idea goes

Demote it. Keep it as a 3-4 h optional layer AFTER the demo works, and only over models you actually have:

```
 models.json
   risk_lightgbm        csv daily table        -> stage A
   spread_<winner>      grid tiles             -> stage B
   (thermal heat map -> threshold mask -> stage B input, only if time)
```

Do not claim "SOTA per dataset". Say "the system picks between trained models; adding one is a JSON entry plus an adapter".

## 8. Time plan (36 h left, ESTIMATE)

```
 Hour  0-2   FIX1 install passes (ortools in requirements)             [blocker for everyone]
 Hour  2-8   Section 4 experiment (ASUFM vs LightGBM, same tiles)      [decides spread]
 Hour  8-18  API + map + agent + labelled fallback                     [demo, biggest loss if missing]
 Hour 18-22  Ignition-only risk number + reliability diagram or drop the word "calibrated"
 Hour 22-28  Wire the winning spread model into crew plan, re-score crew
 Hour 28-32  Doc contradictions fixed, DISCLOSURE.md updated with ASUFM + licence TODO confirm
 Hour 32-36  Cold offline rehearsal from a clean clone, backup video
```

Two agents must not edit the same working tree. Use a branch per task. Push only to TeamAtharva repos, never Saireddy21072007/ooty_hacks.

## 9. What to tell the judges (honest framing)

- "We tested a published model (ASUFM) against our LightGBM on the same tiles and kept the winner."
- "Spread is measured on newly active pixels; here is the weak number as well as the headline."
- "Datasets such as ERA5, DEM, WorldCover and OSM are inputs. We did not treat them as separate models."
- "We did not reproduce LinU-Mamba or Mesogeos models; we cite them."

## 10. Open questions for the team

1. Is ASUFM checkpoint licence compatible with the hackathon rules? TODO: confirm.
2. Does the checkpoint's training split overlap the original NDWS test partition? TODO: confirm.
3. Is PS1 "The Blackout" part of our mission or a different track? TODO: confirm.
4. Do we have FIRMS next-day detections on an Indian patch to test transfer? If not, say so in LIMITATIONS.md.
