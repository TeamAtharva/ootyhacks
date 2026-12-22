"""Daily fire-risk model: LightGBM with an ablation ladder, calibrated on the validation years."""
import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from app.config import OUT, REGION, RESULTS, SEED, TEST_YEARS, TRAIN_YEARS, VAL_YEARS
from app.risk.metrics import score

WEATHER = ["doy", "tmax", "rhmin", "wind", "rain", "vpd", "et0", "soil", "rain_7", "rain_30",
           "dry_days", "ffmc", "dmc", "dc", "isi", "bui", "fwi"]
TERRAIN = ["elev", "relief", "slope", "south_facing", "west_facing"]
COVER = ["tree", "shrub", "grass", "crop", "built"]
PEOPLE = ["road_km", "place_km"]
PAST = ["hist_rate"]  # fires near the cell in earlier seasons
RECENT = ["recent_near"]  # fires near the cell in the previous 3 days
LADDER = {
    "weather + FWI": WEATHER,
    "+ terrain": WEATHER + TERRAIN,
    "+ land cover": WEATHER + TERRAIN + COVER,
    "+ roads and villages": WEATHER + TERRAIN + COVER + PEOPLE,
    "+ past seasons": WEATHER + TERRAIN + COVER + PEOPLE + PAST,
    "+ last 3 days": WEATHER + TERRAIN + COVER + PEOPLE + PAST + RECENT,
}
NEG_PER_POS = 30


def load(years, folder=OUT / "days", sampled=False):
    """Sampling happens year by year so the full 16 million rows never sit in memory."""
    keep = sample if sampled else lambda t: t
    return pd.concat([keep(pd.read_parquet(folder / f"{y}.parquet")) for y in years], ignore_index=True)


def sample(table):
    """All fire rows and a random slice of the rest, so training fits in memory."""
    pos = table[table.fire == 1]
    neg = table[table.fire == 0]
    return pd.concat([pos, neg.sample(min(len(neg), NEG_PER_POS * len(pos)), random_state=SEED)])


def fit(train, val, cols):
    params = {"objective": "binary", "metric": "average_precision", "learning_rate": 0.02,
              "num_leaves": 31, "min_data_in_leaf": 200, "feature_fraction": 0.7,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "seed": SEED,
              "verbosity": -1}
    return lgb.train(params, lgb.Dataset(train[cols], train.fire), num_boost_round=2000,
                     valid_sets=[lgb.Dataset(val[cols], val.fire)],
                     callbacks=[lgb.early_stopping(150, verbose=False)])


def main():
    train, val = load(TRAIN_YEARS, sampled=True), load(VAL_YEARS, sampled=True)
    val_full, test = load(VAL_YEARS), load(TEST_YEARS)
    y, day = test.fire.to_numpy(), test.date.to_numpy()
    results = {"baseline: fire history only": score(y, test.hist_rate.to_numpy(), day),
               "baseline: FWI only": score(y, test.fwi.to_numpy(), day)}
    model = cols = None
    for name, cols in LADDER.items():
        model = fit(train, val, cols)
        calib = IsotonicRegression(out_of_bounds="clip").fit(model.predict(val_full[cols]), val_full.fire)
        raw = model.predict(test[cols])
        results[name] = score(y, raw, day, calib.predict(raw)) | {"trees": model.best_iteration}
        print(name, {k: round(v, 4) for k, v in results[name].items()}, flush=True)

    part = test.sample(min(len(test), 20000), random_state=SEED)
    contrib = np.abs(model.predict(part[cols], pred_contrib=True))[:, :-1].mean(axis=0)
    drivers = dict(sorted(zip(cols, contrib.round(4).tolist()), key=lambda kv: -kv[1]))

    with open(OUT / "risk_model.pkl", "wb") as f:
        pickle.dump({"model": model, "calibrator": calib, "features": cols}, f)
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = {"region": REGION, "train_years": list(TRAIN_YEARS), "val_years": list(VAL_YEARS),
              "test_years": list(TEST_YEARS), "test_rows": len(test), "test_fire_rows": int(y.sum()),
              "results": results, "shap_mean_abs": drivers}
    (RESULTS / f"risk_{REGION}.json").write_text(json.dumps(report, indent=2))
    print("top drivers", list(drivers)[:8])


if __name__ == "__main__":
    main()
