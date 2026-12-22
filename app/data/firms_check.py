"""Count VIIRS fire detections per patch, per year and per month. No API key needed.

Downloads each FIRMS country-year file, keeps vegetation-fire rows (type 0, not low confidence)
inside a patch box, writes
research/results/firms_patch_counts.csv. Run: python -m app.data.firms_check
"""
import io

import httpx
import numpy as np
import pandas as pd

from app.config import ALL_YEARS, RESULTS
from app.data.patches import FIRMS_URL, PATCHES


def year_counts(country, year):
    url = FIRMS_URL.format(y=year, c=country)
    with httpx.Client(timeout=300, follow_redirects=True) as c:
        r = c.get(url)
        r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), usecols=["latitude", "longitude", "acq_date", "confidence", "type"])
    rows = []
    for p in (p for p in PATCHES.values() if p.firms_country == country):
        s, n, w, e = p.box
        m = d[d.latitude.between(s, n) & d.longitude.between(w, e) & (d.confidence != "l") & (d.type == 0)]
        dlat = 0.009  # about 1 km
        dlon = dlat / np.cos(np.radians(p.centre[0]))
        cell = (m.latitude // dlat).astype(int).astype(str) + "_" + (m.longitude // dlon).astype(int).astype(str)
        month = pd.to_datetime(m.acq_date).dt.month
        key = pd.DataFrame({"cell": cell, "day": m.acq_date, "month": month})
        for mo, g in key.groupby("month"):
            rows.append((p.name, year, mo, len(g), g.drop_duplicates(["cell", "day"]).shape[0]))
    return rows


def main():
    out = []
    for country in sorted({p.firms_country for p in PATCHES.values()}):
        for y in ALL_YEARS:
            try:
                out += year_counts(country, y)
            except httpx.HTTPError as e:
                print("skip", country, y, e)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(out, columns=["patch", "year", "month", "detections", "cell_days"])
    df.to_csv(RESULTS / "firms_patch_counts.csv", index=False)
    print(df.groupby("patch")[["detections", "cell_days"]].sum())


if __name__ == "__main__":
    main()
