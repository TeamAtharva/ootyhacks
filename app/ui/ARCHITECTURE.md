# `app/ui` architecture: offline Fireline UI

## Scope and status

One HTML template, `app/ui/map.html`, provides the Fireline interface. `GET /` serves one address with two main destinations plus a file-processing view:

- **Fire map** (`#fire`): a replay embedded by `build_map.py`, or an honest empty state when no fire is loaded. Starts paused; the round `i` button opens example/recording playback. A finished upload opens at `/?run=<id>` and is labelled "From your files". The side panel holds the selected square, top risk and crew plan; crew suggestions have no approve/reject controls.
- **How it works** (`#how`): explanation and evidence only, with a hero overview (`Inside the Fireline forecast` and four at-a-glance facts), a sticky section switcher, and section cards driven by the hash: `#agents` (forecast steps, six-stage playback and fixed model weighting), `#models` (per-target member estimates, evaluation charts, excluded variants, external benchmarks), `#stress` (three damage-level summary cards, measured headline and sensor-damage charts), `#crews` (crew timeline and policy comparison) and `#honest` (About, model-coverage Limitations, data sources and back-to-top). It has no upload controls. Switching sections scrolls to the section below the sticky bar; direct hash links land on their section after first paint. `#agents` shows an explicit notice when no forecast data is loaded and another when a saved preview has forecasts only; its fallback stage copy contains no invented counts or placeholder numbers.
- **Use my own files** (`#run`): the upload form, background run progress and a processing summary. Hidden when the file is opened from disk, where it needs no server.

The same file opens offline. "Use my own files" and the satellite/photo file uploads are hidden offline. The separate satellite section and the `/photo` link are currently parked as a hidden, unlinked block outside `<main id="how">`, pending the upload/navigation update; their endpoints remain available. No external assets are loaded: one inline `<script>`, no network URLs, fonts or images.

## Files

| File | Job |
|---|---|
| `app/ui/map.html` | Layout, styles, interaction and all drawing code |
| `app/ui/build_map.py` | Reads one run (and optional input tables) and embeds data, evidence and routing |
| `app/ui/evidence.py` | Measured results from committed reports; missing files become `None` |
| `app/ps1/analysis.py` | Builds the file audit, dataset profile and fixed weighting explanation |
| `app/ps1/ingest.py` | Recognises tables by file name, sheet name and column signatures; optional audit |
| `app/api/runs.py` | Upload limits, background replay/build, status and results including optional `analysis.json` |

## Pipeline and model names

The processing summary appears on `#run` after a successful upload and at the top of `#agents` for uploaded runs. For the built-in example, only the weighting section is shown.

1. **Files read** — filename/sheet rules and column signatures, plus exclusions and heat-image handling. This is rule-based recognition, not a learned classifier. `ingest.collect(root, audit=audit)` records each role; `replay.py` writes `out/analysis.json`.
2. **Dataset profile** — counts from the adapted tables: scenarios, checkpoints, thermal/weather observations, sources, crew resources and grid size.
3. **Model weighting** — fixed across datasets: physics spread model (input feature and fallback); LightGBM 50% + MLP 30% + ExtraTrees 20%; isotonic calibration for 30/60-minute outputs; U-Net re-ranker at 30% of cell order; rule guard. There is no dataset-adaptive model router. If the ensemble cannot load or fails at a checkpoint, the physics spread model produces all four outputs for that checkpoint.
4. **Unified forecast** — the four final outputs in the fire map; member estimates can be inspected per target on `#models`.

Model status uses architecture names, not internal M-codes. It lists models in use, separate experiments, synthetic-only work and variants not used.

## Fire map sections

| Section | What it shows | Data |
|---|---|---|
| `#fire` map | 3D ground and fire, flat fallback, layers, top-risk outline, crew routes, selected square by keyboard/pointer/hover | `forecasts.csv`, `crew_plan.csv`, `top_risk.csv`, terrain |
| `#agents` | Intake, State, Spread, Forecast, Guard, Crew. Each shows what it sees, decides, hands over and its rule. Playback of the six steps is opt-in | `trace.json`, input tables |
| `#models` | Per-square member outputs for burning now, burnt or burning, new in 30 min and new in 60 min; score by component; held-out CAL01 truth when organizer hashes match; trained vs physics; input gains; reliability; excluded variants; external benchmarks | `trace.json`, `evidence.py`, `cal01_left_out.json` |
| `#stress` | Scores with damaged sensor readings | `damaged_sensors.json` |
| `#crews` | Crew timeline; crew policies compared on CAL01 and synthetic fires | `crew_plan.csv`, `crew_policies*.json` |
| parked `#satellite` | Not part of `#how` or its navigation; separate next-day U-Net and a link to `/photo` are kept hidden for the later upload/navigation update | `demo_tiles.json`, `evidence.py`, `POST /v1/satellite` |
| `#honest` | About, Limitations (model coverage), data sources | static and evidence |

## Rules kept by the page

- Only fire is fire-coloured. Purple is forecast, cyan crews, blue trained ensemble, ochre physics.
- One square is about one hectare (100 × 100 m). Display labels use "Square row-column" and "Crew 1", not internal `C####` / `U#` forms. Internal IDs remain for data joins and lookups only.
- Playback and wind/crew motion only run after explicit Play; the landing map is still. Reduced-motion preference disables motion.
- CAL01 evaluation notes disclose that it was used for tuning; **Forecast against truth** appears only when uploaded files match the organizer SHA-256 in `app/ps1/weights/MANIFEST.json`.
- `<h1>Fire map</h1>` is the exact title used by `run_demo.py` when labelling an earlier-run map.
- No crew approval workflow or dispatch endpoint exists.

## Run your files

`#uploadform` checks the browser limits that match `app/api/runs.py`: 20 files, 50 MB each, 100 MB total, listed extensions, no duplicate names. `POST /v1/runs` returns a run id. The page polls `GET /v1/runs/{run_id}` once per second and stops on `succeeded` or `failed`; three status failures also stop it. Every async response is checked against the current run id, and old summaries are cleared first. On success the page loads `GET /v1/runs/{run_id}/results` for `analysis` and renders the processing summary. `analysis.json` is optional for older/fake runs; the UI then says no summary was recorded.

Failures delete the run directory and show captured error text. No uploaded bytes are sent anywhere except the local server.

## Flow

1. `replay.py` writes `forecasts.csv`, `crew_plan.csv`, `run_info.json`, `top_risk.csv`, `trace.json`, `analysis.json` (and `cells.csv` when IDs were remapped).
2. `explain.py` packs member outputs for all four targets when available: burning now (`physics`, members), affected now (members), new in 30/60 min (`physics`, members, calibrated, U-Net ordering, re-ranked).
3. `build_map.collect(...)` embeds one view per checkpoint plus optional terrain, intake, traces, analysis and evidence. Missing parts stay absent.
4. `build_map.build(...)` replaces `/*DATA*/null`, `/*EVIDENCE*/null` and `/*ROUTING*/null`, escaping `<` so data cannot close the script.
5. On load, `startScreens()` attaches navigation, the optional example and upload UI. `GET /` only serves a generated `out/map.html` that contains the current `id="runanalysis"` sentinel; older pages fall back to the template.

## Commands

```powershell
python run_demo.py --data data/ps1 --require-trained
python app/ps1/replay.py --data data/ps1 --out out
python app/ui/build_map.py --run out --html out/map.html --data data/ps1 --scores docs/ps1_blackout/synthetic_scores.json
python -m pytest tests/test_ui tests/test_api -q
```

## Verification

- `tests/test_ui/test_map.py`: replay values, offline single-script page, empty dashboard, architecture names, Limitations without holistic caveat list, upload/processing markup, IDs used by the script, component values.
- `tests/test_ui/test_page_evidence.py`: evidence values equal source reports and JSON escaping.
- `tests/test_api/test_api.py`, `tests/test_api/test_uploads.py`: page routing, stale-page replacement, upload lifecycle, processing summary result, no-store and offline output.
- `tests/test_ps1_ingest.py`: column recognition and audit records.
- `tests/test_ps1_replay.py`: trace member layers for all targets, analysis.json and unchanged forecast values.
- Browser walkthrough on 24 Dec 2026: default example, empty cold start, Upload dashboard using `data/ps1`, uploaded map, and every `#how` section checked for errors and layout.
