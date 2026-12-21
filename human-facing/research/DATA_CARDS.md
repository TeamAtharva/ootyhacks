# Data cards

Downloaded 19-20 Dec 2026 by `python -m app.data.fetch`. Raw files are kept outside Git in `~/fireline-data/raw`. Region boxes are in `app/config.py`.

| Dataset | Source | Licence | What we use | Processing | Known gaps |
|---|---|---|---|---|---|
| NASA FIRMS VIIRS (S-NPP), India, 2012-2025 | firms.modaps.eosdis.nasa.gov, country yearly files | NASA open data; TODO: confirm terms | Vegetation fires (type 0): position, time, FRP | UTC converted to Indian date, gridded to 1 km | Overpass times only; cloud and small fires missed |
| Open-Meteo historical weather | archive-api.open-meteo.com | TODO: confirm (free for non-commercial use) | Daily temperature, humidity, wind, rain, VPD, ET0, soil moisture, Dec-May | Fire Weather Index computed by us; nearest point per cell | Reanalysis, 0.25 degrees (0.4 outside the Nilgiris) |
| Copernicus DEM GLO-30 | AWS open data | Copernicus licence, free; TODO: confirm attribution text | Elevation | Resampled to 100 m; slope, aspect, relief | Surface model includes tree canopy |
| ESA WorldCover 10 m 2021 v200 | AWS open data | CC BY 4.0 | Land cover as fuel type | Majority class per 100 m cell | Single year |
| OpenStreetMap, India zone extracts | download.geofabrik.de | ODbL 1.0 | Roads and settlements | Distance to nearest, in km | Mapping completeness varies |
| Next Day Wildfire Spread (zarr copy) | huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread | CC BY 4.0 (dataset card) | Planned: neural correction of the spread model | Not processed yet | US data, 1 km |
| Kaggle/other patch inventory | Retained at `KAGGLE_DATASETS.txt` | Per source; many items TODO: confirm | Candidate links and six-patch boxes for training/test handoff | Not the canonical local data path | Licence and download status must be checked before reuse |

## Sizes (Nilgiris)
- 98 x 129 cells at 1 km, 10,656 of them wildland (at least half tree, shrub or grass)
- About 1.6 million cell-days per season, 14 seasons

## Other regions
| Region | Wildland 1 km cells |
|---|---|
| Uttarakhand | 9,887 |
| Central India | 7,212 |
| Mizoram | 9,002 |
