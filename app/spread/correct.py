"""Learned correction on top of the simulator, on local satellite events.

LightGBM predicts which 400 m pixels are detected tomorrow. It is trained with and without the
simulator's burn probability, so the table shows what the physics adds. Events are split by year.
"""
import json
import pickle

import lightgbm as lgb
import numpy as np
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import average_precision_score

from app.config import OUT, REGION, RESULTS, SEED, TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from app.data.features import load_fires
from app.spread import ca
from app.spread.evaluate import BLOCK, find_events, grow, iou, pool, predict

CA_RATES = [5, 40]
REACH = 10  # only pixels within 4 km of today's fire can be predicted
LOCAL = ["distance", "burning_near", "today", "fuel", "rise", "downwind", "wind", "ffmc", "today_size"]
PHYSICS = [f"ca_{r}" for r in CA_RATES]
THRESHOLDS = np.arange(0.05, 0.65, 0.05)


def mean_pool(a):
    h, w = a.shape
    return a.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))


def pixels(event, fine):
    """Feature columns, label and mask for the 400 m pixels near today's fire."""
    box = event["box"]
    today, truth = pool(event["today"]), pool(event["tomorrow"])
    dist = distance_transform_edt(~today)
    near = dist <= REACH
    fuel = mean_pool(ca.fuel_rate(fine["fuel"][box]))
    elev = mean_pool(fine["dem"][box])
    rows, cols = np.indices(today.shape)
    north, east = rows[today].mean() - rows, cols - cols[today].mean()
    toward = np.radians(event["wind_from"] + 180)
    length = np.hypot(north, east) + 1e-6
    size = today.shape
    features = {
        "distance": dist, "burning_near": mean_pool(grow(event["today"], 4).astype("float32")),
        "today": today.astype("float32"), "fuel": fuel, "rise": elev - elev[today].mean(),
        "downwind": (north * np.cos(toward) + east * np.sin(toward)) / length,
        "wind": np.full(size, event["wind"]), "ffmc": np.full(size, event["ffmc"]),
        "today_size": np.full(size, today.sum()),
    }
    for rate in CA_RATES:
        features[f"ca_{rate}"] = mean_pool(predict(event, fine, rate))
    X = np.stack([features[c][near] for c in LOCAL + PHYSICS], axis=1).astype("float32")
    return X, truth[near], near, truth


def score(model, cols, items, th):
    """Mean IoU over events at a probability threshold."""
    values = []
    for X, _, near, truth in items:
        pred = np.zeros(truth.shape, bool)
        pred[near] = model.predict(X[:, cols]) >= th
        values.append((pred & truth).sum() / max((pred | truth).sum(), 1))
    return np.array(values)


def main():
    fine = dict(np.load(OUT / "fine.npz"))
    x0, y1 = fine["origin"]
    fires = load_fires()
    splits = {}
    for name, years, limit in (("train", TRAIN_YEARS, 10_000), ("val", VAL_YEARS, 10_000),
                               ("test", TEST_YEARS, 40)):
        events = find_events(years, fires, fine["dem"].shape, x0, y1, limit=limit)
        splits[name] = [pixels(e, fine) for e in events]
        print(name, len(events), "events", flush=True)
        if name == "test":
            test_events = events

    stack = lambda items, i: np.concatenate([it[i] for it in items])
    X, y = stack(splits["train"], 0), stack(splits["train"], 1)
    Xv, yv = stack(splits["val"], 0), stack(splits["val"], 1)
    every = list(range(len(LOCAL + PHYSICS)))
    variants = {"learned, no physics": every[:len(LOCAL)], "learned + physics": every}
    buffer = json.loads((RESULTS / f"spread_{REGION}.json").read_text())["buffer_cells"]
    results = {"grown buffer": {"iou": float(np.mean([iou(grow(e["today"], buffer), e["tomorrow"])
                                                       for e in test_events]))}}
    yt = stack(splits["test"], 1)
    for name, cols in variants.items():
        params = {"objective": "binary", "learning_rate": 0.02, "num_leaves": 15,
                  "min_data_in_leaf": 300, "lambda_l2": 5.0, "seed": SEED, "verbosity": -1}
        model = lgb.train(params, lgb.Dataset(X[:, cols], y), num_boost_round=2000,
                          valid_sets=[lgb.Dataset(Xv[:, cols], yv)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
        # The validation years hold too few events to pick a threshold, so training events are included.
        pick = splits["train"] + splits["val"]
        th = max(THRESHOLDS, key=lambda t: score(model, cols, pick, t).mean())
        ious = score(model, cols, splits["test"], th)
        ap = average_precision_score(yt, model.predict(stack(splits["test"], 0)[:, cols]))
        results[name] = {"iou": float(ious.mean()), "pr_auc": float(ap), "threshold": float(th),
                         "trees": model.best_iteration}
        with open(OUT / f"spread_{'physics' if len(cols) > len(LOCAL) else 'local'}.pkl", "wb") as f:
            pickle.dump({"model": model, "columns": cols, "threshold": float(th)}, f)

    report = {"region": REGION, "events": {k: len(v) for k, v in splits.items()}, "results": results}
    (RESULTS / f"spread_correction_{REGION}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
