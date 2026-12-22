"""Does the simulator predict tomorrow's detections better than simple guesses?

For a day with a fire cluster, start from that day's detections and predict the next day's.
The rate and probability threshold are fitted on training years and scored on test years.
FIRMS shows where heat was seen at overpass time, not the burned outline, so scores are low by nature.
"""
import json
from functools import lru_cache

import numpy as np
from scipy.ndimage import binary_dilation, label

from app.config import FINE_M, OUT, REGION, RESULTS, TEST_YEARS, TRAIN_YEARS
from app.data.features import load_fires, season_weather
from app.data.grid import to_rc
from app.spread import ca

HALF = 100  # window half-size in 100 m cells (20 km square)
BLOCK = 4  # score at 400 m, close to the VIIRS pixel
MIN_POINTS = 5
RATES = [5, 15, 40, 100]  # base spread, metres per hour
THRESHOLDS = [0.2, 0.4, 0.6]
BUFFERS = [0, 2, 4, 8]  # baseline: grow today's mask by this many 100 m cells
weather_of = lru_cache(maxsize=None)(season_weather)


def find_events(years, fires, shape, x0, y1, limit):
    """Consecutive-day fire clusters: window, both days' masks, and that day's weather."""
    r, c = to_rc(fires.latitude, fires.longitude, x0, y1, FINE_M)
    day = fires.date.to_numpy("datetime64[D]")
    lat, lon = fires.latitude.to_numpy(), fires.longitude.to_numpy()
    found = []
    for d in np.unique(day):
        year, month = int(str(d)[:4]), int(str(d)[5:7])
        today, tomorrow = day == d, day == d + np.timedelta64(1, "D")
        if year not in years or month > 5 or today.sum() < MIN_POINTS or tomorrow.sum() < MIN_POINTS:
            continue
        seeds = np.zeros(shape, bool)
        inside = today & (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
        seeds[r[inside], c[inside]] = True
        groups, n = label(binary_dilation(seeds, iterations=8))
        for g in range(1, n + 1):
            member = inside.copy()
            member[inside] = groups[r[inside], c[inside]] == g
            if member.sum() < MIN_POINTS:
                continue
            top = int(np.clip(r[member].mean() - HALF, 0, shape[0] - 2 * HALF))
            left = int(np.clip(c[member].mean() - HALF, 0, shape[1] - 2 * HALF))
            masks = []
            for when in (member, tomorrow):
                m = np.zeros((2 * HALF, 2 * HALF), bool)
                rr, cc = r[when] - top, c[when] - left
                ok = (rr >= 0) & (rr < 2 * HALF) & (cc >= 0) & (cc < 2 * HALF)
                m[rr[ok], cc[ok]] = True
                masks.append(binary_dilation(m, iterations=2))  # one detection covers about 375 m
            if not masks[1].any():
                continue
            days, w, pts = weather_of(year)
            p = np.argmin((pts[:, 0] - lat[member].mean()) ** 2 + (pts[:, 1] - lon[member].mean()) ** 2)
            i = days.get_loc(d + np.timedelta64(1, "D"))
            found.append({"box": (slice(top, top + 2 * HALF), slice(left, left + 2 * HALF)),
                          "today": masks[0], "tomorrow": masks[1], "date": str(d),
                          "wind": float(w["wind"][i, p]), "wind_from": float(w["wind_from"][i, p]),
                          "ffmc": float(w["ffmc"][i, p])})
    order = np.random.default_rng(0).permutation(len(found))[:limit]
    return [found[i] for i in sorted(order)]


def predict(event, fine, rate, runs=10):
    box = event["box"]
    return ca.simulate(event["today"], fine["fuel"][box], fine["dzdx"][box], fine["dzdy"][box],
                       event["wind"], event["wind_from"], rate, runs=runs,
                       moisture=float(np.exp(0.03 * (event["ffmc"] - 85))))


def pool(a):
    h, w = a.shape
    return a.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).max(axis=(1, 3))


def iou(pred, truth):
    pred, truth = pool(pred), pool(truth)
    return float((pred & truth).sum() / max((pred | truth).sum(), 1))


def grow(mask, n):
    return binary_dilation(mask, iterations=n) if n else mask


def main():
    fine = dict(np.load(OUT / "fine.npz"))
    x0, y1 = fine["origin"]
    fires = load_fires()
    train = find_events(TRAIN_YEARS, fires, fine["dem"].shape, x0, y1, limit=20)
    test = find_events(TEST_YEARS, fires, fine["dem"].shape, x0, y1, limit=40)
    print(len(train), "fitting events,", len(test), "test events", flush=True)

    grid = {}
    for rate in RATES:
        probs = [predict(e, fine, rate) for e in train]
        for th in THRESHOLDS:
            grid[rate, th] = np.mean([iou(p >= th, e["tomorrow"]) for p, e in zip(probs, train)])
        print("rate", rate, {th: round(float(grid[rate, th]), 4) for th in THRESHOLDS}, flush=True)
    rate, th = max(grid, key=grid.get)
    buffer = max(BUFFERS, key=lambda n: np.mean([iou(grow(e["today"], n), e["tomorrow"]) for e in train]))

    scores = {"simulator": [iou(predict(e, fine, rate, runs=30) >= th, e["tomorrow"]) for e in test],
              "persistence": [iou(e["today"], e["tomorrow"]) for e in test],
              "circle buffer": [iou(grow(e["today"], buffer), e["tomorrow"]) for e in test]}
    report = {"region": REGION, "fit_events": len(train), "test_events": len(test),
              "base_rate_m_per_h": rate, "threshold": th, "buffer_cells": buffer,
              "iou_at_400m": {k: float(np.mean(v)) for k, v in scores.items()},
              "simulator_beats_buffer_share": float(np.mean(np.array(scores["simulator"])
                                                            > np.array(scores["circle buffer"])))}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"spread_{REGION}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
