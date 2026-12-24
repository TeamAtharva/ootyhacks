# `app/ui` architecture: offline PS1 page

## Scope and status

One HTML template, `app/ui/map.html`, is the whole interface (issues #17, #22, #26). `GET /` serves it at one address, with three screens behind the tabs in the header:

- **Fire** (`#fire`): one replay run embedded by `build_map.py`. Without a run the tab is called "How it works" and shows only the agents and the measured evidence.
- **Run your files** (`#run`): the three questions, file upload, run progress and results. A finished run opens as `/?run=<id>`, marked "From your files".
- **Satellite** (`#satellite`): the separate satellite model. Saved examples first; one uploaded file runs live.

The same file also opens from disk with no server. Then "Run your files" and the satellite upload are hidden, because they need the server. `/mission` and `/satellite` were separate pages before; they now redirect. `GET /` ignores a `map.html` built before the screens were joined, so build it again after an update.

No external assets in either mode: no URLs to other hosts, CDN, web fonts, external images or extra scripts. There is exactly one `<script>` element.

An "agent" on this page is a program with one job: it reads the result of the agent before it, decides, and hands the result on. It is our own code and trained models, not an LLM. The page says so.

## Files

| File | Job |
|---|---|
| `map.html` | Layout, styles and all drawing code |
| `build_map.py` | Reads one run (and the input tables with `--data`) and embeds it |
| `evidence.py` | Measured results from the committed reports in `docs/`. Missing file: `None`, and the page says the result is not there |

## Sections of the fire page

One clock (scenario and checkpoint, with Play) sits at the top. Every figure that depends on the run follows it.

| Section | What it shows | Data |
|---|---|---|
| `#live` | 3D ground from the organizer terrain (heights drawn 2x), fire, forecast, crew moves, treated cells, wind; a flat map; six layers; values of the selected cell; top five risks. Without WebGL 2 only the flat map is offered | `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, input tables |
| `#agents` | Intake, State, Spread, Forecast, Guard, Crew, then a person. For each: what it sees, decides and hands over, its safety rule, its code file and its real numbers at this checkpoint. "Watch one decision" plays all seven. Approve/Reject stays in the page and is not sent or saved | `trace.json`, input tables |
| `#models` | One cell through every model; score after each step of the recipe; CAL01 forecast against truth; trained against physics; most used inputs; reliability; ideas we rejected; external model improvements (first vs best result, from `evidence.py` and `docs/vision/*.json`) | `trace.json`, `evidence.py`, `cal01_left_out.json` |
| `#stress` | Scores with damaged sensors | `damaged_sensors.json` |
| `#crews` | Timeline of every crew; crew policies compared on CAL01 and on synthetic fires, including where ours came last | `crew_plan.csv`, `crew_policies*.json` |
| `#satellite` (its own screen) | Separate satellite evidence (#18), never an input to the forecast: saved test tiles, a live run on one file, and the score over all test tiles | `demo_tiles.json`, `evidence.py`, `POST /v1/satellite` |
| `#honest` | What we do not claim, the model status table, the source of every number, and the raw tables | all of the above |

Rules kept by the page:

- Only fire is fire-coloured. Purple is the forecast, cyan is crews, blue is the trained model, ochre is physics.
- "Hectares burning" is the sum of the cell probabilities. One cell is one hectare. The page says it is a forecast.
- CAL01 shows a warning, because the shipped weights were trained on it. **Forecast against truth** uses other models, each trained without the checkpoint shown.
- That figure appears only if the SHA-256 of `calibration_truth.csv` and `thermal_packets.csv` equals the value in `app/ps1/weights/MANIFEST.json`, so uploaded data never gets a wrong truth map.
- `<h1>The Blackout: fire map</h1>` must stay exactly like this: `run_demo.py` uses it to label a map from an earlier run.

## Run your files

`#uploadform` checks the files in the browser with the server's limits (20 files, 10 MB each, 50 MB total, `.csv/.json/.jsonl/.parquet`, no duplicate names). After `POST /v1/runs` the page asks `GET /v1/runs/{run_id}` once per second and stops on `succeeded` or `failed`; three failed status calls in a row also stop it. Every answer is checked against the current `run_id` and old results are cleared first, so a failed run never shows results from an earlier one. "Back to the demo fire" appears only while an uploaded run is open.

## Model status table (both modes, exactly)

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

1. `replay.py` writes `forecasts.csv`, `crew_plan.csv`, `run_info.json`, `top_risk.csv`, `trace.json` (and `cells.csv` when input cell IDs were remapped).
2. `build_map.collect(run_dir, data_dir=None, scores=None)` builds one view per checkpoint. Optional parts stay `None` or empty when a file or `--data` is missing. Nothing is filled in.
3. `build_map.build(...)` replaces `/*DATA*/null` and `/*EVIDENCE*/null`, escaping `<` so data cannot close the script.
4. The page runs `if (D) initMap(); else initUpload();`. Text is written with `textContent`, never `innerHTML`.

## Commands

```powershell
python run_demo.py --data data/ps1 --require-trained          # replay + page + API in one command
python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1 --scores docs/ps1_blackout/synthetic_scores.json
python docs/ps1_blackout/export_left_out.py --data data/ps1 --out docs/ps1_blackout/outputs/cal01_left_out.json   # trains five models, slow on a CPU
python -m pytest tests/test_ui tests/test_api -q
```

The page is about 2.6 MB for the 15 PS1 checkpoints.

## Evidence and verification

- `tests/test_ui/test_map.py`: values come from the run; older runs without new files show nothing invented; intake counts add up on known damage; truth needs the exact organizer files; every id used by the script exists; both modes are offline with one `<script>`.
- `tests/test_ui/test_page_evidence.py`: the numbers typed in or read by `evidence.py` equal the reports they come from, including the external model improvement table (`improved`).
- `tests/test_ps1_replay.py`: the trace does not change the forecast, and the three votes add up to the answer.
- `tests/test_api/`: upload to map flow, one address with three screens, redirects from the old links, `no-store`, no dispatch endpoint.
- Checked by hand on 23 Dec 2026 (scratch scripts, not committed): every control of both modes in jsdom, and headless Edge screenshots at 1920 px, 1440 px and in a 375 px frame.

## Limitations

- 3D needs WebGL 2. The flat map shows the same data.
- Top-risk lists hold 20 cells per checkpoint. Other cells show "not in the top 20".
- The figures show our own measurements: CAL01 is one fire that was also used for tuning, and all other fires are synthetic.
- Fallback reasons are cut to their first part to avoid exposing local paths.

## History

Added in `a35f8f0` (2026-12-22). Remapped cell IDs in `c68f4e5`. Top-risk panel (AUDIT G18), upload form and satellite evidence (#18, `5e194e7`) on 23 Dec 2026. Home screen and tabs for #26 on 23 Dec 2026, then redesigned the same day into the page described here. See `docs/ARCHITECTURE_HISTORY.md`.
