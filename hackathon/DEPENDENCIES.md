# Dependencies

Python 3.12.10. Versions were resolved together by a pip dry run on 19 Dec (Windows). Installed and import-tested on one laptop, in a virtual environment outside OneDrive.

| Library | Version | Why |
|---|---|---|
| numpy | 2.5.5 | Grids and the spread simulator |
| pandas | 3.1.2 | Tabular data |
| scipy | 1.18.1 | Spatial and numeric helpers |
| scikit-learn | 1.10.0 | Splits, metrics, calibration |
| lightgbm | 4.7.0 | Risk model |
| shap | 0.54.1 | Explanations |
| ortools | 9.15.6755 | Crew routing |
| xarray | TODO: confirm version | Unified per-patch grid Dataset (not installed yet) |
| pyproj | TODO: confirm version | UTM zone per patch (not installed yet; also a rasterio dependency) |
| rasterio | 1.5.2 | Elevation and land-cover rasters |
| fastapi | 0.168.3 | One endpoint per stage |
| uvicorn | 0.58.0 | API server |
| pydantic | 2.14.4 | Request and response shapes |
| python-dotenv | 1.2.4 | Load `.env` |
| httpx | 0.29.0 | Data downloads |
| openai | 3.74.1 | Client for OpenRouter's OpenAI-compatible API |
| streamlit | 1.68.0 | Demo UI |
| pydeck | 0.9.4 | Map layers |
| matplotlib | 3.11.2 | Figures for research notes |
| pytest | 9.2.0 | Tests |
| osmium | 4.4.0 | Read OpenStreetMap extracts |
| pyarrow | 26.0.1 | Parquet tables |

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 scikit-learn==1.10.0 lightgbm==4.7.0 shap==0.54.1 ortools==9.15.6755 rasterio==1.5.2 fastapi==0.168.3 "uvicorn[standard]==0.58.0" pydantic==2.14.4 python-dotenv==1.2.4 httpx==0.29.0 openai==3.74.1 streamlit==1.68.0 pydeck==0.9.4 matplotlib==3.11.2 pytest==9.2.0 osmium==4.4.0 pyarrow==26.0.1
```

In Git Bash, activate with `source .venv/Scripts/activate`.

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

`OPENROUTER_MODEL` is the DeepSeek model ID. TODO: confirm.
