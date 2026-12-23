# `app/api` architecture: read-only offline API over a PS1 replay run

## Scope and status

Implemented and tested: a FastAPI service that serves the files written by `app/ps1/replay.py`. It never runs a model, never reads truth, and exposes no endpoint that dispatches crews. Issue #22.

## Flow

1. `app/ps1/replay.py --data <folder> --out <folder>` writes `forecasts.csv`, `crew_plan.csv`, `run_info.json` (and optionally `cells.csv`).
2. `create_app(run_dir)` points at that folder (argument, or `PS1_RUN_DIR`, default `out`).
3. On first request, `results()` loads the three files and caches them. Missing files return HTTP 503 with instructions; unreadable files return HTTP 500.
4. Each response includes a `provenance` object with `schema_version`, `scenario_id`, `cutoff_step`, `model` (`trained_blend` or `physics_fallback`), and a shortened `fallback_reason` (only the exception class part, so local paths are not leaked).

## Endpoints

| Method and path | Response |
|---|---|
| `GET /v1/stages` | Availability of `state`, `forecast`, `crew-plan`, and `trust` (always `available=false`; the Mission 01 trust layer in `app/risk/trust.py` (#21) is not integrated into this PS1 API) |
| `GET /v1/checkpoints` | Provenance for every scenario/cutoff in `run_info.json` |
| `GET /v1/state/{scenario_id}/{cutoff_step}` | `provenance` + per-cell `cell_id`, `burning_now`, `affected_now` |
| `GET /v1/forecast/{scenario_id}/{cutoff_step}` | `provenance` + per-cell `cell_id`, `new_affected_3`, `new_affected_6` |
| `GET /v1/crew-plan/{scenario_id}/{cutoff_step}` | `provenance`, `advisory_only: true`, `needs_human_confirmation: true`, and `dispatches` with `unit_id`, `from_cell`, `target_cell`, `depart_min`, `arrive_min`, `expected_cells`, `treated_cells` |

Unknown scenario/cutoff returns 404 with the available steps or scenarios. Non-integer cutoff returns 422.

## Inputs and outputs

| Item | Location |
|---|---|
| Input | Replay output directory (`forecasts.csv`, `crew_plan.csv`, `run_info.json`) |
| Environment | `PS1_RUN_DIR` (default `out`) |
| Output | JSON HTTP responses only; no writes, no model execution, no side effects |
| OpenAPI docs | `http://127.0.0.1:8000/docs` when run with uvicorn. The page needs the internet (it loads its scripts from a CDN); the `/v1/...` endpoints do not |

## Commands

```powershell
# After running app/ps1/replay.py --data data/ps1 --out out
$env:PS1_RUN_DIR = "out"
python -m uvicorn app.api.main:app
# Tests
python -m pytest tests/test_api/test_api.py -q
```

## Evidence and verification

- `tests/test_api/test_api.py` covers: every answer reports which model ran; values come from the run; unknown IDs explained; missing/broken runs are errors not empty answers; no non-GET endpoints exist (`GET` only in OpenAPI paths); trust stage reported unavailable.
- In the audit environment on 22 Dec 2026, the subset including this test file gave **22 passed, 1 skipped** overall; `test_api.py` requires `fastapi` (skipped when absent).
- Not verified here: live uvicorn startup and `docs` page rendering (fastapi/uvicorn are listed in `requirements.txt` but were not installed in the audit environment).

## Limitations and decisions

- **Read-only by design:** no POST/PUT/DELETE and no dispatch action. The crew plan is explicitly `advisory_only` and `needs_human_confirmation`.
- **Trust stage not built:** `/v1/stages` reports `trust` unavailable; issue #21 is open.
- **No satellite imagery:** issue #18 is not built.
- **Cache:** results are cached for the lifetime of the app instance; restart after a new replay if the same `run_dir` is reused.
- **Provenance:** only the exception class part of the fallback reason is exposed to avoid leaking filesystem paths.
- **Data format:** CSV/JSON written by `replay.py`; schema version `"1.0"`.

## History

Added in `a35f8f0` (2026-12-22) and adjusted in `c68f4e5`; tests added in `a35f8f0`. See `docs/ARCHITECTURE_HISTORY.md`.
