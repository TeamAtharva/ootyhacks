# `app/ui` architecture: offline HTML map from a PS1 replay run

## Scope and status

Implemented and tested: a script that turns one `app/ps1/replay.py --out` folder into a single self-contained offline HTML page (`map.html`). Issue #17. No server, no network, no external assets.

## Flow

1. Input: a replay run folder containing `forecasts.csv`, `crew_plan.csv`, `run_info.json` (plus optional `cells.csv` when input cell IDs were remapped).
2. `build_map.collect(run_dir, data_dir=None, scores=None)`:
   - Reads the run files.
   - If `cells.csv` exists, maps the input's own cell IDs back to the 64x64 grid IDs for drawing.
   - Optionally reads sensor readings visible at each checkpoint from `--data` (cleaned thermal mean over the last 3 steps per cell).
   - Optionally loads `--scores` JSON written by `forecast_eval.py` and includes `mean_pr_auc`.
   - Builds one view per scenario/cutoff with `model`, shortened `fallback`, the four layers, optional readings, and crew markers (`unit`, `from`, `to`, `arrive`, `cells`).
3. `build_map.build(run_dir, html, data_dir=None, scores=None)` JSON-embeds the data into `map.html`, escaping `<` so script content cannot break out.
4. The resulting HTML file is fully offline and shows only what the replay produced; missing readings/scores are shown as unavailable rather than invented.

## Inputs and outputs

| Item | Details |
|---|---|
| Input | `--run <out folder>`; optional `--data <organizer folder>` for readings; optional `--scores <scores.json>` |
| Output | `--html <path>` (e.g. `out/map.html`) — one self-contained HTML file |
| Template | `app/ui/map.html` with placeholder `/*DATA*/null` |
| Shown labels | "not an operational forecast", "need a person to approve", weights note: blend 0.5 LightGBM / 0.3 neural net / 0.2 ExtraTrees, then 0.3 CNN, chosen on CAL01 (one fire, also used for tuning). No independently validated weight exists. |

## Commands

```powershell
# After: python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1
# Tests
python -m pytest tests/test_ui/test_map.py -q
```

## Evidence and verification

- `tests/test_ui/test_map.py` checks: values come from the run; missing scores/readings are not invented; the page is offline (no `http://` or `https://`) and labelled; embedded data is escaped and does not break the script tag.
- In the audit environment on 22 Dec 2026, the subset including this test passed (**22 passed, 1 skipped** overall; the UI test does not require GPU/ML packages).
- Not verified here: visual rendering in a browser.

## Limitations and decisions

- Only a 64x64 grid view for standard PS1 cell IDs; non-standard cell IDs are mapped back via `cells.csv`.
- No satellite imagery layer (issue #18 not built).
- No edits to outputs; read-only viewer.
- Scores are shown only when a `scores.json` from `app/ps1/forecast_eval.py` is supplied; otherwise `scores` is null.
- Fallback reason is truncated to its first colon-separated part to avoid exposing local paths.
- The UI is deliberately single-file and offline; there is no live-refresh or server-side component.

## History

Added in `a35f8f0` (2026-12-22); updated for remapped cell IDs in `c68f4e5`; tests added in `a35f8f0`. See `docs/ARCHITECTURE_HISTORY.md`.
