"""Leave one region out: how well does risk learned in other forests work in an unseen one?

For each region we score its test years with (a) a model trained on that region's own past and
(b) a model trained only on the other regions' past.
"""
import json

import pandas as pd

from app.config import DATA, REGIONS, RESULTS, TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from app.risk.metrics import score
from app.risk.model import LADDER, fit, load

COLS = LADDER["+ last 3 days"]


def main():
    ready = [r for r in REGIONS if (DATA / "processed" / r / "days" / f"{max(TEST_YEARS)}.parquet").exists()]
    folder = {r: DATA / "processed" / r / "days" for r in ready}
    train = {r: load(TRAIN_YEARS, folder[r], sampled=True) for r in ready}
    val = {r: load(VAL_YEARS, folder[r], sampled=True) for r in ready}
    results = {}
    for held in ready:
        others = [r for r in ready if r != held]
        test = load(TEST_YEARS, folder[held])
        y, day = test.fire.to_numpy(), test.date.to_numpy()
        row = {}
        for name, sources in (("own region", [held]), ("other regions only", others)):
            model = fit(pd.concat([train[r] for r in sources]), pd.concat([val[r] for r in sources]), COLS)
            row[name] = score(y, model.predict(test[COLS]), day)
        row["fire history only"] = score(y, test.hist_rate.to_numpy(), day)
        row["fire_cell_days"] = int(y.sum())
        results[held] = row
        print(held, {k: round(v["caught_top5"], 3) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "risk_transfer.json").write_text(json.dumps({"regions": ready, "results": results}, indent=2))


if __name__ == "__main__":
    main()
