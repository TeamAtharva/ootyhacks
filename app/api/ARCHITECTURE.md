# `app/api` architecture: read-only offline API over a PS1 replay run

## Scope and status

Implemented and tested: a FastAPI service that serves the files written by `app/ps1/replay.py` (read-only default-run endpoints, issue #22) and a bounded upload/run interface that starts a background replay and builds the offline map for each run (issue #17). It never reads truth and exposes no endpoint that dispatches crews.

## Flow

1. `app/ps1/replay.py --data <folder> --out <folder>` writes `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, `run_info.json` (and optionally `cells.csv`).
2. `create_app(run_dir, runs_dir=None, runner=None, builder=None, max_concurrent=None)` points the default read-only endpoints at `run_dir` (argument, or `PS1_RUN_DIR`, default `out`) and creates a `RunManager` (`app/api/runs.py`) for uploaded runs under `PS1_RUNS_DIR` (default `tempfile.gettempdir()/ps1-runs`).
3. On first request for the default run, `results()` loads the three core files and the optional `top_risk.csv` and caches them. Missing core files return HTTP 503 with instructions; unreadable files return HTTP 500. A missing `top_risk.csv` (older run) leaves the other endpoints working and makes `/v1/top-risk/...` return 503 asking for `replay.py` to be re-run; no rows are invented.
4. Each read-only response includes a `provenance` object with `schema_version`, `scenario_id`, `cutoff_step`, `model` (`trained_blend` or `physics_fallback`), and a shortened `fallback_reason` (only the exception class part, so local paths are not leaked).
5. Upload flow: `POST /v1/runs` parses `multipart/form-data` (field `files`) or JSON `{"files": [{"name", "content_b64"}]}`, validates count/names/extensions/sizes in memory, reserves a concurrency slot, writes each file into a new `<PS1_RUNS_DIR>/<uuid>/input` folder, and returns 202 with a `run_id`. A worker thread runs `replay.py` as a child process with an argv list (never `shell=True`), parses progress lines, then runs `build_map.py` into `<run_dir>/out/map.html`. Failures remove the run folder and keep an error tail in memory. The request never waits for the ~50–90 s replay.

## Endpoints

| Method and path | Response |
|---|---|
| `GET /` | The whole interface on one offline page: Fire, Run your files, Satellite (see `app/ui/ARCHITECTURE.md`). Shows `map.html` from `PS1_RUN_DIR`, or the upload screen when there is none. `/?run=<id>` shows a finished uploaded run; an unknown or unfinished id goes back to `/`. No external assets. `Cache-Control: no-store` |
| `GET /mission`, `GET /satellite` | Old links. Redirect to `/` and `/#satellite` |
| `GET /v1/stages` | Availability of `state`, `forecast`, `crew-plan`, `top-risk`, and `trust` (always `available=false`; the Mission 01 trust layer in `app/risk/trust.py` (#21) is not integrated into this PS1 API). `top-risk` is unavailable on an older run without `top_risk.csv` |
| `GET /v1/checkpoints` | Provenance for every scenario/cutoff in `run_info.json` |
| `GET /v1/state/{scenario_id}/{cutoff_step}` | `provenance` + per-cell `cell_id`, `burning_now`, `affected_now` |
| `GET /v1/forecast/{scenario_id}/{cutoff_step}` | `provenance` + per-cell `cell_id`, `new_affected_3`, `new_affected_6` |
| `GET /v1/crew-plan/{scenario_id}/{cutoff_step}` | `provenance`, `advisory_only: true`, `needs_human_confirmation: true`, and `dispatches` with `unit_id`, `from_cell`, `target_cell`, `depart_min`, `arrive_min`, `expected_cells`, `treated_cells` |
| `GET /v1/top-risk/{scenario_id}/{cutoff_step}` | `provenance`, `advisory_only: true`, `needs_human_confirmation: true`, and `cells` sorted by `rank` with `rank`, `cell_id`, `row`, `col`, `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, `assigned_unit` (read from `top_risk.csv`; 503 with a re-run instruction when the file is missing) |
| `POST /v1/runs` | 202 with `run_id`, `state: queued`, status/result URLs. 400 for empty uploads, bad JSON/base64, duplicate names, path-traversal names, too many files (>20); 415 for unsupported extensions (only `.csv`, `.json`, `.jsonl`, `.parquet`) or content types; 413 for files >10 MB or total >50 MB; 429 when the concurrent-run cap (default 2, `PS1_MAX_CONCURRENT_RUNS`) is reached |
| `GET /v1/runs/{run_id}` | Status: `state` (`queued`/`running`/`succeeded`/`failed`), `phase` (`queued`, `replay`, `map`, `done`, `failed`), `progress` (`done`/`total` checkpoints), `created_at`/`started_at`/`finished_at` (Unix seconds; not-yet values are `null`), `elapsed_seconds` (from upload to now, frozen at the finish), `warnings` from `run_info.json`, `error` tail when failed, output paths and `map_url`/`results_url`/`status_url`, `advisory_only: true`, `needs_human_confirmation: true`. Unknown id 404. `Cache-Control: no-store` |
| `GET /v1/runs/{run_id}/results` | Finished results: `model`/`models` used, `fallback_used`, `warnings`, `map_path`/`map_url`, `outputs`, `top_risk` rows, `crew_plan` rows, `checkpoints` (each with `scenario_id`, `cutoff_step`, `model`, short `fallback_reason`, `units_sent`, `elapsed_seconds` from `run_info.json` or `null`, `warnings`), `advisory_only: true`, `needs_human_confirmation: true`. 404 unknown id; 409 queued/running/failed; 503 missing output files; 500 with the exception class when outputs cannot be parsed. `Cache-Control: no-store` |
| `GET /v1/runs/{run_id}/map` | The generated standalone offline `map.html` for a succeeded run (409 if not finished/failed; 503 if the map file is missing; 404 unknown id). `Cache-Control: no-store` |
| `GET /v1/satellite/examples` | Three saved test tiles in the same shape as an upload answer, labelled as saved output |
| `POST /v1/satellite` | One `.tfrecord` or GeoTIFF `.tif` file, at most 5 MB and 20 tiles; returns the next-day fire probability per tile. Not stored, not used by PS1. Errors 400, 413, 415, 422, 503 |
| `GET /photo` | Page for the two checks below (`app/ui/photo.html`) |
| `POST /v1/photo` | One `.jpg` or `.png`, at most 5 MB; fire and smoke found, score and box. Not stored, not used by PS1. Errors 400, 413, 415, 422, 503 |
| `POST /v1/thermal` | One single-band temperature `.tif`, at most 5 MB; heat found if at least 20 pixels are 80 C or more. Not stored, not used by PS1. Errors 400, 413, 415, 422, 503 |

Unknown scenario/cutoff returns 404 with the available steps or scenarios. Non-integer cutoff returns 422.

## Inputs and outputs

| Item | Location |
|---|---|
| Default input | Replay output directory (`forecasts.csv`, `crew_plan.csv`, `run_info.json`, optional `top_risk.csv`) |
| Upload input | `multipart/form-data` field `files`, or JSON `{"files": [{"name", "content_b64"}]}`; accepted extensions `.csv`, `.json`, `.jsonl`, `.parquet` |
| Environment | `PS1_RUN_DIR` (default `out`); `PS1_RUNS_DIR` (default system temp `ps1-runs`); `PS1_MAX_CONCURRENT_RUNS` (default 2) |
| Outputs | JSON/HTML HTTP responses; uploaded runs write only inside their own new `<PS1_RUNS_DIR>/<run_id>/` folder (removed on failure) |
| Limits | Basename-only filenames (separators, `..`, `:` and absolute paths rejected); max 200 files; 50 MB per file; 100 MB total; default 2 concurrent runs |
| OpenAPI docs | `http://127.0.0.1:8000/docs` when run with uvicorn. The page needs the internet (it loads its scripts from a CDN); the `/v1/...` endpoints and `/` upload page do not |

## Commands

```powershell
# After running app/ps1/replay.py --data data/ps1 --out out
$env:PS1_RUN_DIR = "out"
python -m uvicorn app.api.main:app
# Tests
python -m pytest tests/test_api/test_api.py tests/test_api/test_uploads.py -q
```

## Evidence and verification

- `tests/test_api/test_api.py` covers: every answer reports which model ran; values come from the run; top-risk values match `top_risk.csv` and include provenance; unknown IDs explained; missing core runs and missing `top_risk.csv` are explicit errors (503) and broken files return 500; only `POST /v1/runs` and `POST /v1/satellite` are not GET, and no path mentions dispatch/confirm; `top-risk` availability and trust stage reported unavailable.
- `tests/test_api/test_uploads.py` covers with a fake runner and tiny made-up outputs: good multipart upload -> background run -> status/progress/warnings -> results -> map; JSON base64 upload; bad extension (415); oversized file (413); missing files/bad body (400/415); path-traversal filenames (400); too many files (400); unknown run id (404); concurrency cap (429) and not-ready 409s; failed run error tail plus folder cleanup; missing outputs (503); broken outputs (500 with `JSONDecodeError`); local upload page served at `/`.
- `tests/test_api/test_uploads.py` (#26 additions): status carries every field the page reads (`phase`, `progress`, timestamps, `elapsed_seconds`, `warnings`, `error`, URLs, advisory flags), and the clock stops at the finish; `phase` moves `replay` -> `map` -> `done` while results stay 409 until done; a failed run reports `phase: failed`, the error tail and no URLs; `/`, `POST /v1/runs`, status, results and map are all `no-store`; the served page and the run map carry the new UI and stay offline; results checkpoints carry `elapsed_seconds` and `units_sent`.
- `tests/test_ui/test_map.py` covers the page structure in both modes (home screen, exact model status, file list and validation, progress, tabs, cell detail, legend) and the no-network checks.
- Live check on 23 Dec 2026: `uvicorn app.api.main:app` with the 10 organizer CSVs uploaded through `POST /v1/runs` went `replay` 0 -> 15, then `map`, then `done` in 73.5 s, `trained_blend` at every checkpoint, 300 top-risk rows, 90 crew rows. The map was offline HTML.
- Not verified here: live browser rendering of the upload form and polling loop; the TestClient path covers the same HTTP flow.

## Limitations and decisions

- **No dispatch action:** the only non-GET endpoints are `POST /v1/runs` (bounded file upload and background replay) and `POST /v1/satellite`, `/v1/photo`, `/v1/thermal` (bounded file upload, check only). The crew plan and top-risk list are explicitly `advisory_only` and `needs_human_confirmation`; top-risk ranks forecast probabilities, not confirmed fire locations. There is no endpoint that dispatches crews, confirms a plan or performs real-world actions.
- **Upload format:** `python-multipart` is not in `requirements.txt`, so multipart is parsed with the standard library (and JSON+base64 is also accepted); only `.csv`, `.json`, `.jsonl`, `.parquet` are accepted. `clean.read_tables` currently reads `.csv`/`.tsv`/`.json`, so a JSONL/Parquet-only upload is accepted by the gate but the replay will fail with an error tail.
- **In-memory run registry:** run state lives in the app process; restarting the server forgets `run_id`s (output folders stay under `PS1_RUNS_DIR`). Outputs are not served after a failure because the folder is cleaned up.
- **Older runs:** a run made before `top_risk.csv` existed keeps serving its forecasts and crew plan, but `/v1/top-risk/...` returns 503 and `/v1/stages` reports `top-risk` unavailable until `replay.py` is re-run.
- **Trust stage not built:** `/v1/stages` reports `trust` unavailable; issue #21 is open.
- **Satellite model is separate:** the Satellite screen (`POST /v1/satellite`) predicts the next day at 1 km from Next Day Wildfire Spread files only. It takes no pictures and does not feed the PS1 forecast or crew plan.
- **Cache:** default-run results are cached for the lifetime of the app instance; restart after a new replay if the same `run_dir` is reused. Browser caching is switched off (`no-store`) for the page and every run endpoint, so an old status or map is never shown as current.
- **Provenance:** only the exception class part of the fallback reason is exposed to avoid leaking filesystem paths; failed-run error tails are truncated to 2000 characters and no secrets are logged.
- **Data format:** CSV/JSON written by `replay.py`; schema version `"1.0"`.

## History

Added in `a35f8f0` (2026-12-22) and adjusted in `c68f4e5`; `/v1/top-risk` and `top-risk` stage added for TODO step 3.7 (AUDIT G18) on 23 Dec 2026; bounded upload/background-run interface added for TODO step 4.1 on 23 Dec 2026; run `phase`, timestamps, `elapsed_seconds`, per-checkpoint seconds and `no-store` headers added for the #26 demo page on 23 Dec 2026. See `docs/ARCHITECTURE_HISTORY.md`.
