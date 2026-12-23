# Dependencies

Python 3.12. The pinned versions live in [`requirements.txt`](../../../requirements.txt), the single source of truth. Install with `pip install -r requirements.txt`; do not install packages one by one from this page.

**Why these exact versions:** the shipped weights in `app/ps1/weights/` were saved with scikit-learn 1.9.1, numpy 2.5.3 and pandas 3.0.6 (recorded in `app/ps1/weights/MANIFEST.json`). With scikit-learn 1.10.0 the weights fail to load and replay silently falls back to the physics model at every checkpoint. Do not upgrade these three without retraining.

| Library | Version | Why |
|---|---|---|
| numpy | 2.5.3 | Grids and the spread simulator (matches the weights) |
| pandas | 3.0.6 | Tabular data (matches the weights) |
| scipy | 1.18.1 | Spatial and numeric helpers |
| scikit-learn | 1.9.1 | Model blend and calibration (must match the weights) |
| lightgbm | 4.7.0 | Tabular risk and spread model |
| joblib | 1.6.0 | Load the saved tabular weights |
| torch | 2.11.0 | CNN part of the PS1 forecast (CPU is enough) |
| ortools | 9.15.6755 | Mission 01 crew routing (`app/crew/`) |
| rasterio | 1.5.2 | Elevation and land-cover rasters |
| pyarrow | 26.0.1 | Parquet tables |
| osmium | 4.4.0 | Read OpenStreetMap extracts |
| pillow | 12.1.1 | Images |
| fastapi | 0.142.2 | One endpoint per stage |
| uvicorn | 0.54.0 | API server |
| python-dotenv | 1.2.4 | Load `.env` |
| httpx | 0.29.0 | Data downloads |
| pytest | 9.2.0 | Tests |

Earlier planning (19 Dec) also listed shap, xarray, pyproj, pydantic, openai, streamlit, pydeck and matplotlib. They are not in `requirements.txt`; install them separately only for the code that needs them.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

In Git Bash, activate with `source .venv/Scripts/activate`. Check the result with `python -c "import sklearn; print(sklearn.__version__)"`, which must print `1.9.1`.

## APIs and keys
| Service | Key | Where to get it |
|---|---|---|
| NASA FIRMS | `FIRMS_MAP_KEY` (MAP_KEY) | Free, request at firms.modaps.eosdis.nasa.gov/api/map_key/ |
| OpenRouter | `OPENROUTER_API_KEY` | openrouter.ai, account keys page |

Weather, elevation and land-cover sources are not chosen. Candidates are in the Resource Bank. TODO: confirm their keys and licences.

## `.env` template
Copy `.env.example` to `.env` and fill it in. `.env` is git-ignored.

```
OPENROUTER_API_KEY=
OPENROUTER_MODEL=
FIRMS_MAP_KEY=
```

`OPENROUTER_MODEL` is set to the selected OpenRouter model ID. TODO: confirm the exact live model identifier.
