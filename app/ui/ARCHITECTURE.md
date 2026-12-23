# `app/ui` architecture: offline PS1 demo page and fire map

## Scope and status

Implemented and tested (issues #17, #22, #26): one HTML template, `app/ui/map.html`, with two modes.

- **Served mode** at `GET /` of `app/api/main.py` (no embedded data): the PS1 home screen, file upload, run progress and the results of that run.
- **Standalone mode** (`build_map.py` embeds one replay run): a single self-contained offline map with tabs, cell detail and model evidence. It opens from disk with no server.

No external assets in either mode: no `http://` or `https://` URLs, CDN, web fonts, external images or extra scripts. There is exactly one `<script>` element.

## Screens

### Served mode (`GET /`)

| Part | Element ids | What it shows |
|---|---|---|
| Permanent labels | sticky `.banner` | "Simulated scenario, not an operational forecast." and "Crew moves are advice only and need a person to approve." (both modes) |
| Title and the three questions | `#hometitle`, `.questions` | "PS1 - The Blackout"; state now, 30/60 min forecast, where to send crews |
| Model status | `#modelstatus`, `#modelstatustable` | The fixed team status table below. No scores |
| File chooser | `#dropzone`, `#files`, `#filelist`, `#filetotals`, `#clearfiles`, `#uploaderror`, `#startrun` | Drag-and-drop or file picker; each chosen file with its size and an OK/problem check; totals against the limits (20 files, 10 MB each, 50 MB total, `.csv/.json/.jsonl/.parquet`, no duplicate names). "Upload and run" stays disabled until every check passes. Server refusals are shown in the same box |
| Run progress | `#runpanel`, `#runid`, `#runstate`, `#runphase`, `#runbar`, `#runbarfill`, `#runprogress`, `#runelapsed`, `#runwarnings`, `#runerror`, `#runfinished` | State badge, phase (waiting, replaying, building the map), progress bar and "Checkpoints n of m", elapsed seconds, warnings, and on failure the error tail in a red box |
| Results | `#results`, `#resultstats`, `#maplink`, `#jsonlink`, `#resulttabs` | Summary tiles (model used, fallback yes/no, checkpoints, warnings, model time summed over checkpoints), a link to open the run's map in a new tab, a link to the results JSON |
| Results tabs | `#rmap`, `#rtop`, `#rplan`, `#revidence`, filter `#resultfilter` | Map (the run's standalone map in `#resultmap`), top-risk cells and crew plan (filtered by scenario/checkpoint or all), model evidence (`#resultmodel`, per-checkpoint model, fallback reason, units sent and seconds in `#resultcheckpoints`, and the caveats) |

Polling: after `POST /v1/runs` returns a `run_id`, the page calls `GET /v1/runs/{run_id}` once per second (`setTimeout`, `cache: "no-store"`) and stops on `succeeded` or `failed`. Three failed status calls in a row stop polling with an error. On `succeeded` it fetches `/v1/runs/{run_id}/results`. Every answer is checked against the current `run_id`, and all result tables and the map frame are cleared when a new upload starts. A failed run shows only its error ("No results from this run are shown"), never results from an earlier run.

### Standalone mode (`build_map.py` output)

| Part | Element ids | What it shows |
|---|---|---|
| Heading | `<h1>The Blackout: fire map</h1>` | Kept exactly: `run_demo.py` finds this heading to label a map from an earlier run |
| Selectors | `#scenario`, `#step`, `#prevstep`, `#nextstep` | Scenario and checkpoint; every tab follows them |
| View summary | `#viewsummary` | Model that ran, fallback used or not, crews sent, replay seconds for the checkpoint |
| Tabs | `#maptabs`: `#tabmap`, `#tabtop`, `#tabplan`, `#tabevidence` | Map, Top-risk cells, Crew plan, Model evidence. Arrow keys move between tabs |
| Map | `#layer`, `#crew`, `#outline`, `#map`, `#ramp`, `#ticks`, `#legend`, `#forecastnote`, `#hover` | 64 x 64 canvas; layer selector (four probabilities, plus sensor readings when supplied); crew routes (square start, dot target, unit label); optional outline of the top-risk cells; colour ramp with ticks 0, 0.25, 0.5, 0.75, 1; a note that the colours are forecast probabilities |
| Cell detail | `#celldetail`, `#topfive` | Click a cell, use the arrow keys on the canvas, or click a top-risk row: the cell is outlined and the panel shows cell id, row/col, `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, sensor reading if supplied, top-risk rank, assigned unit, and which units target or treat it. The selected cell is kept when the checkpoint changes. The first top-risk cell is selected on load |
| Top-risk cells | `#toprisk`, `#toprisknote` | Rank, cell, row/col, four probabilities, model, assigned unit. Rows are clickable and keyboard-selectable |
| Crew plan | `#plan` | Unit, scenario/checkpoint, from -> to, depart and arrive minutes, expected cells, treated cells |
| Model evidence | `#evidence`, `#caveats`, `#statusmap` | Model that ran, fallback reason, weights note, PR-AUC on synthetic fires when `--scores` is given, replay seconds; caveats (CAL01 is one fire also used for tuning; scores are synthetic-only; crew moves are advice); the same model status table; "Where each value comes from" |
| Satellite evidence | `#satellite` | Unchanged from #18: three saved test tiles, labelled as separate evidence not used by the forecast |

### Model status table (both modes, exactly)

| Model | Status |
|---|---|
| M1 physics | in the demo |
| M2 trained blend + 30% CNN | in the demo |
| M6 crew planner | in the demo |
| M5 image reader | not connected |
| M7 ResNet18 U-Net | not connected, synthetic-only experiment |
| M3 ASUFM, M4 eitanlebras U-Net, FirePFN | not used (weights/scale mismatch) |
| Satellite/CV (#18) | future work for PS1; app/vision external evidence only |

## Flow

1. Input: a replay run folder with `forecasts.csv`, `crew_plan.csv`, `run_info.json`, `top_risk.csv` (and `cells.csv` when input cell IDs were remapped).
2. `build_map.collect(run_dir, data_dir=None, scores=None)` builds one view per scenario/cutoff:
   - `model`, `fallback` (first part of the reason only, so no local paths), `seconds` (`elapsed_seconds` from `run_info.json`, 1 decimal, or `None`), `units_sent`;
   - the four probability layers and optional sensor readings (`--data`);
   - `crew`: `unit`, `from`, `to`, `depart` (or `None` if the run has no `depart_min`), `arrive`, `cells`, `treated` (list, mapped back to grid IDs when `cells.csv` exists; `[]` if not recorded);
   - `top_risk` (top 20 rows from `top_risk.csv`) and `top_risk_note` when the file is missing.
   Also `scores` from `--scores` (or `None`), `weights_note`, and `satellite` (saved tiles, or `None`).
3. `build_map.build(...)` JSON-embeds the data in place of `/*DATA*/null`, escaping `<` so the data cannot close the script.
4. The page runs `if (D) initMap(); else initUpload();`. Everything is written with `textContent`, never `innerHTML`.

## Inputs and outputs

| Item | Details |
|---|---|
| Input | `--run <out folder>`; optional `--data <organizer folder>` for readings; optional `--scores <scores.json>` |
| Output | `--html <path>`: one self-contained HTML file (about 1.6 MB for the 15 PS1 checkpoints). Uploaded runs write `<PS1_RUNS_DIR>/<run_id>/out/map.html` |
| Template | `app/ui/map.html` with the placeholder `/*DATA*/null`, served at `GET /` |
| Layout | Readable on a projector (17-18 px base font, sticky table headers, right-aligned tabular numbers) and on phones (single column below 900/1000 px, tables scroll sideways inside their box) |

## Commands

```powershell
python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1 --scores docs/ps1_blackout/synthetic_scores.json
python run_demo.py --data data/ps1 --require-trained          # replay + map + API in one command
python -m pytest tests/test_ui tests/test_api -q
```

## Evidence and verification

- `tests/test_ui/test_map.py`: values come from the run; crew `depart`/`treated`, `seconds` and `units_sent` come from the run, and stay empty when an older run lacks them; remapped cell IDs also remap treated cells; missing top-risk, scores and readings are not invented; the home screen has the title, the three questions and both labels; the model status table equals the team table exactly and holds no scores; the upload screen has the file list, validation, progress bar, phase, elapsed time, result tabs and links; client limits equal the server limits in `app/api/runs.py`; the standalone map has the four tabs, cell detail, top-5 list, layer/crew/outline controls, 0..1 ticks and the forecast note; both modes are offline (no `http://`, `https://`, `<link>`, `@import`, `url(`, web fonts) with one `<script>`; embedded data escapes `<`; `run_demo.py` can still label an earlier map.
- `tests/test_api/test_uploads.py`: the upload -> status -> results -> map flow, including every status field the page reads (see `app/api/ARCHITECTURE.md`).
- Checked on 23 Dec 2026 outside the test suite (scratch scripts, not committed):
  - Headless jsdom run of both modes against a real 15-checkpoint map: 53 checks passed. They covered canvas click, arrow keys, top-risk row click returning to the map, selection kept across checkpoints, tables following the selectors, client validation (type, size, count), server refusal shown, progress 3 of 15 = 20%, polling stopping after success and after failure, no stale results after a failure, and `no-store` on every fetch.
  - Live `uvicorn` run: the 10 organizer CSVs were uploaded, progress went 0 -> 15 checkpoints, then the map phase, then succeeded in 73.5 s with `trained_blend` at every checkpoint. The run map was 1.59 MB with no external URLs.
  - Headless Edge screenshots at 1440 px and inside a 375 px frame: no sideways overflow.

## Limitations and decisions

- The results tab shows the run's standalone map in an iframe, so its banner appears twice there. "Open the map in a new tab" opens it alone.
- The weights sentence in served-mode Model evidence is the same text as `build_map.WEIGHTS_NOTE`, written in the page because the results JSON does not carry it.
- Top-risk lists hold the top 20 cells per checkpoint (what `replay.py` writes). Other cells show "not in the top 20".
- Probabilities are forecasts. Top-risk ranks and crew moves are advice; nothing on the page dispatches anything.
- Fallback reasons are cut to their first part to avoid exposing local paths.
- Light theme only, chosen for projectors. No dark mode.

## History

Added in `a35f8f0` (2026-12-22). Updated for remapped cell IDs in `c68f4e5`. Top-risk panel added for TODO step 3.7 (AUDIT G18), and the upload form and status view for TODO step 4.1, on 23 Dec 2026. Satellite evidence added for #18 in `5e194e7`. Home screen, model status, file list and validation, progress, result tabs, map tabs, cell detail and legend added for #26 on 23 Dec 2026. See `docs/ARCHITECTURE_HISTORY.md`.
