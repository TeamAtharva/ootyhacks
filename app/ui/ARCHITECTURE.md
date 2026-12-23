# `app/ui` architecture: offline HTML map from a PS1 replay run

## Scope and status

Implemented and tested: a script that turns one `app/ps1/replay.py --out` folder into a single self-contained offline HTML page (`map.html`). Issue #17. No external assets or CDN. The same template, served by `app/api/main.py` at `/`, adds a local upload form and run-status view that polls `POST /v1/runs` / `GET /v1/runs/{run_id}` and renders the finished map/results.

## Flow

1. Input: a replay run folder containing `forecasts.csv`, `crew_plan.csv`, `run_info.json`, `top_risk.csv` (plus optional `cells.csv` when input cell IDs were remapped).
2. `build_map.collect(run_dir, data_dir=None, scores=None)`:
   - Reads the run files.
   - If `cells.csv` exists, maps the input's own cell IDs back to the 64x64 grid IDs for drawing.
   - Reads `top_risk.csv` and includes its top 20 rows per view (sorted by rank) as `top_risk`, with `rank`, `cell_id`, `row`, `col`, the four probabilities, `model` and `assigned_unit`. If the file is absent (older run), `top_risk` is `[]` and `top_risk_note` states it is not available; nothing is invented.
   - Optionally reads sensor readings visible at each checkpoint from `--data` (cleaned thermal mean over the last 3 steps per cell).
   - Optionally loads `--scores` JSON written by `forecast_eval.py` and includes `mean_pr_auc`.
   - Builds one view per scenario/cutoff with `model`, shortened `fallback`, the four layers, optional readings, crew markers (`unit`, `from`, `to`, `arrive`, `cells`), and the `top_risk` rows plus `top_risk_note`.
3. `build_map.build(run_dir, html, data_dir=None, scores=None)` JSON-embeds the data into `map.html`, escaping `<` so script content cannot break out. With data embedded, `initMap()` runs and the page opens standalone as before (the upload panel stays hidden).
4. The resulting HTML file is fully offline and shows only what the replay produced; missing readings/scores are shown as unavailable rather than invented.
5. Served mode: the raw template has `const D = /*DATA*/null` (no data), so `initUpload()` hides `#mapmain` and shows `#uploadpanel`. The form submits `multipart/form-data` (`files` field) to `POST /v1/runs`, checks extension/count/size client-side for immediate messages, then polls `GET /v1/runs/{run_id}` every second showing state/progress/warnings/errors. On success it fetches `/v1/runs/{run_id}/results` and shows model used, top-risk table, crew plan table, plus the generated map in an iframe from `/v1/runs/{run_id}/map`. All URLs are relative; no CDN or `http://`/`https://` assets.

## Inputs and outputs

| Item | Details |
|---|---|
| Input | `--run <out folder>`; optional `--data <organizer folder>` for readings; optional `--scores <scores.json>` |
| Output | `--html <path>` (e.g. `out/map.html`) — one self-contained HTML file; for uploaded runs written to `<PS1_RUNS_DIR>/<run_id>/out/map.html` |
| Template | `app/ui/map.html` with placeholder `/*DATA*/null`; also served at `GET /` by the local API for uploads |
| Upload UI | File input (`id="files"`, accept `.csv,.json,.jsonl,.parquet`), submit button, status panel (`#runstate`, `#runprogress`, `#runwarnings`, `#runerror`), results tables (`#resultmodel`, `#resulttoprisk`, `#resultplan`) and `#resultmap` iframe; client-side errors for bad types, >10 MB files and >50 MB total |
| Shown labels | "not an operational forecast", "need a person to approve", "Top risk cells (next 60 min)" panel (rank, cell, row/col, probabilities, model, assigned unit; updated with scenario/checkpoint), weights note: blend 0.5 LightGBM / 0.3 neural net / 0.2 ExtraTrees, then 0.3 CNN, chosen on CAL01 (one fire, also used for tuning). No independently validated weight exists. |

## Commands

```powershell
# After: python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1
# Tests
python -m pytest tests/test_ui/test_map.py -q
```

## Evidence and verification

- `tests/test_ui/test_map.py` checks: values come from the run; top-risk rows and model/assigned unit are included per view and embedded in the generated page; missing `top_risk.csv` gives `[]` with an explicit "not available" note; missing scores/readings are not invented; the page is offline (no `http://` or `https://`) and labelled; embedded data is escaped and does not break the script tag; the upload form/status/results elements and `if (D) initMap(); else initUpload();` switch are present; the raw template has no data and the upload panel hidden initially.
- `tests/test_api/test_uploads.py` exercises the served upload page and the full HTTP flow through FastAPI `TestClient` (good upload -> poll status -> results -> generated map offline labels; bad type/oversize/traversal rejected).
- Not verified here: visual rendering in a real browser or live uvicorn session; TestClient covers the HTTP flow and the generated page content.

## Limitations and decisions

- Only a 64x64 grid view for standard PS1 cell IDs; non-standard cell IDs are mapped back via `cells.csv`.
- An older replay run without `top_risk.csv` shows the top-risk panel as "not available" instead of inventing rows; re-run `replay.py` to populate it. Top-risk ranks are forecast probabilities and advice only.
- No satellite layer over the PS1 grid. A separate section shows three saved US test tiles from `docs/vision/demo_tiles.json` (issue #18); the forecast does not use them.
- No edits to outputs; the prebuilt map is a read-only viewer. The upload form only starts a new isolated local run and never dispatches crews.
- Scores are shown only when a `scores.json` from `app/ps1/forecast_eval.py` is supplied; otherwise `scores` is null.
- Fallback reason is truncated to its first colon-separated part to avoid exposing local paths.
- Prebuilt pages remain single-file and fully offline; the upload/polling code is inactive when data is embedded and needs the local API only in served mode.

## History

Added in `a35f8f0` (2026-12-22); updated for remapped cell IDs in `c68f4e5`; top-risk panel added for TODO step 3.7 (AUDIT G18) on 23 Dec 2026; upload form/status view added for TODO step 4.1 on 23 Dec 2026. See `docs/ARCHITECTURE_HISTORY.md`.
