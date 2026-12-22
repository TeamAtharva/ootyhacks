"""Load the per-patch daily tables (app/data/dataset.py) for the risk model."""
from pathlib import Path

import pandas as pd

from app.config import SEED, TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from app.data.dataset import OUT

NEG_PER_POS = 30
# Columns observed on the day itself; "lag 1" shifts them back one day (yesterday's weather).
DAILY = ["tmax", "rhmin", "wind", "rain", "vpd", "et0", "soil", "rain_7", "rain_30", "dry_days",
         "wind_from", "ffmc", "dmc", "dc", "isi", "bui", "fwi"]


def sample(table):
    """All fire rows and a random slice of the rest, so training fits in memory."""
    pos, neg = table[table.fire == 1], table[table.fire == 0]
    return pd.concat([pos, neg.sample(min(len(neg), NEG_PER_POS * len(pos)), random_state=SEED)])


def lag_weather(table):
    """Replace same-day weather with the previous day's. Rows are day-major with a fixed cell order."""
    n_days = table.date.nunique()
    n_cells = len(table) // n_days
    out = table.copy()
    for c in DAILY:
        out[c] = out[c].shift(n_cells)
    return out.iloc[n_cells:]  # first day has no yesterday


def load(patch, years, sampled=False, lag=0, only=None, root=None):
    """`only`: optional function keeping some rows (e.g. cells with no fire in the last 3 days).
    `root`: optional processed_patches root (defaults to app.data.dataset.OUT)."""
    base = Path(root) if root is not None else OUT
    parts = []
    for y in years:
        t = pd.read_parquet(base / patch / "days" / f"{y}.parquet")
        t = lag_weather(t) if lag else t
        t = t if only is None else t[only(t)]
        parts.append(sample(t) if sampled else t)
    return pd.concat(parts, ignore_index=True)


def splits(patch, root=None, **kw):
    return {"train": load(patch, TRAIN_YEARS, sampled=True, root=root, **kw),
            "val_s": load(patch, VAL_YEARS, sampled=True, root=root, **kw),
            "val": load(patch, VAL_YEARS, root=root, **kw),
            "test": load(patch, TEST_YEARS, root=root, **kw)}
