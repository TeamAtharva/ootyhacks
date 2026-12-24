"""Leave-one-biome-out (LOBO) transfer on the six patches.

python -m app.risk.transfer -> human-facing/research/results/risk_transfer.json

Train on five patches, test on the sixth over 2023-25. Features that cannot move between places are left
out: no `recent_near` (continuation of a fire already burning), no `place_km`, no `doy` (the fire season
falls in different months in different places). Weather is yesterday's (lag 1), the deployable setting.
`hist_rate` is the held-out patch's own earlier fire history, used only in the "+ own history" rows.
few-shot rows add a random share of the held-out patch's 2012-2020 days to training.
"""
import json

import numpy as np
import pandas as pd

from app.config import RESULTS, SEED, TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from app.data.patches import PATCHES
from app.risk.evaluate import day_bootstrap
from app.risk.model import COVER, TERRAIN, WEATHER, fit
from app.risk.tables import load, sample

COLS = [c for c in WEATHER if c != "doy"] + TERRAIN + COVER + ["road_km"]
SHARES = (0.0, 0.1, 0.25, 1.0)


def fold_rng(patch, offset=0):
    """Independent deterministic RNG per fold, so resuming never changes another patch's rows/CIs."""
    return np.random.default_rng([SEED, list(PATCHES).index(patch), offset])


def sampled_days(patch, years, share, rng):
    """1:30-sampled rows from a random share of days, read one season at a time to save memory."""
    parts = []
    for y in years:
        t = load(patch, [y], lag=1)
        days = t.date.unique()
        keep = rng.choice(days, int(len(days) * share), replace=False)
        parts.append(sample(t[t.date.isin(keep)]))
        del t
    return pd.concat(parts)


def run():
    train = {p: sampled_days(p, TRAIN_YEARS, 1.0, fold_rng(p)) for p in PATCHES}
    val = {p: load(p, VAL_YEARS, lag=1, sampled=True) for p in PATCHES}
    path = RESULTS / "risk_transfer.json"
    out = json.loads(path.read_text()) if path.exists() else {}  # resume after a crash
    for held in PATCHES:
        if held in out:
            continue
        rng = fold_rng(held, 1)
        others = [p for p in PATCHES if p != held]
        test = load(held, TEST_YEARS, lag=1)
        y, day = test.fire.to_numpy(), test.date.to_numpy()
        entry = {"test_fire_cell_days": int(y.sum()), "test_days": int(len(np.unique(day))),
                 "baseline: FWI only": day_bootstrap(y, test.fwi.to_numpy(), day, rng),
                 "baseline: own fire history only": day_bootstrap(y, test.hist_rate.fillna(0).to_numpy(), day, rng)}
        base_train = pd.concat([train[p] for p in others])
        base_val = pd.concat([val[p] for p in others])
        for share in SHARES:
            extra = None if share == 0 else (train[held] if share == 1 else
                                             sampled_days(held, TRAIN_YEARS, share, rng))
            tr = base_train if extra is None else pd.concat([base_train, extra])
            for label, cols in (("", COLS), (" + own history", COLS + ["hist_rate"])):
                m = fit(tr, base_val, cols)
                name = f"transfer, {int(share * 100)}% of own days{label}"
                entry[name] = day_bootstrap(y, m.predict(test[cols]), day, rng) | {"trees": m.best_iteration}
                print(held, name, round(entry[name]["caught_top5"], 3), round(entry[name]["pr_auc"], 4), flush=True)
        m = fit(train[held], val[held], COLS)
        entry["own patch only"] = day_bootstrap(y, m.predict(test[COLS]), day, rng) | {"trees": m.best_iteration}
        out[held] = entry
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "risk_transfer.json").write_text(json.dumps(out, indent=2))
        del test


if __name__ == "__main__":
    run()
