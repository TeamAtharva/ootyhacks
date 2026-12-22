"""Score crew plans two ways, on test years the risk model never saw.

A. Fresh simulated fires (not the ones the plan was optimised on).
B. Real fires: was each day's detected fire within reach of a crew placed that morning?
"""
import json
import pickle
import sys

import numpy as np
import pandas as pd

from app.config import OUT, REGION, RESULTS, SEED, TEST_YEARS, TRAIN_YEARS
from app.crew import plan
from app.data.features import season_weather
from app.risk.model import load

CREWS = 5
SCENARIOS = 60
DAYS = 60


def main(scenarios_per_day=SCENARIOS):
    fine = dict(np.load(OUT / "fine.npz"))
    cells = pd.read_parquet(OUT / "cells.parquet")
    shape = (int(cells.row.max()) + 1, int(cells.col.max()) + 1)
    road_km = np.zeros(shape)
    road_km[cells.row, cells.col] = cells.road_km
    roadside = cells[cells.road_km < 0.6][["row", "col"]].to_numpy()
    with open(OUT / "risk_model.pkl", "rb") as f:
        bundle = pickle.load(f)

    test = load(TEST_YEARS)
    fire_days = np.sort(test[test.fire == 1].date.unique())
    rng = np.random.default_rng(SEED)
    days = np.sort(rng.choice(fire_days, min(DAYS, len(fire_days)), replace=False))
    test = test[test.date.isin(days)]
    past = load(TRAIN_YEARS, sampled=True)
    hot = past[past.fire == 1].groupby(["row", "col"]).size()  # for the fixed-hotspot baseline

    wild = test[test.date == days[0]][["row", "col"]].to_numpy()
    reach_all = plan.minutes(roadside, wild, road_km) <= plan.RESPONSE_MIN
    index = {tuple(c): i for i, c in enumerate(wild)}
    hotness = np.array([hot.get(tuple(c), 0) for c in wild], float)

    def cover_best(weight):
        chosen, covered = [], np.zeros(len(wild), bool)
        for _ in range(CREWS):
            j = int(np.argmax((reach_all & ~covered) @ weight))
            chosen.append(j)
            covered |= reach_all[j]
        return chosen

    static = cover_best(hotness)
    weather_cache = {}
    real = {k: [] for k in ("optimised", "greedy on today's risk", "fixed hotspots", "random")}
    sim = {k: [] for k in (*real, "no crews")}
    in_sample, in_sample_greedy = [], []
    for n, day in enumerate(days):
        t = test[test.date == day]
        risk = bundle["calibrator"].predict(bundle["model"].predict(t[bundle["features"]])) + 1e-9
        year = pd.Timestamp(day).year
        if year not in weather_cache:
            weather_cache[year] = season_weather(year)
        idx, w, pts = weather_cache[year]
        i, p = idx.get_loc(day), len(pts) // 2
        wind, wind_from = float(w["wind"][i, p]), float(w["wind_from"][i, p])

        def scenarios(seed):
            pick = np.random.default_rng(seed).choice(len(wild), scenarios_per_day, p=risk / risk.sum())
            d = plan.damage(wild[pick], fine, wind, wind_from, seed)
            return pick, d[:, 1], np.maximum(d[:, 1] - d[:, 0], 0)

        pick, late, avoid = scenarios(n * 2)
        gain = reach_all[:, pick] * avoid[None, :]
        cand = plan.distinct(gain)
        chosen_opt = [int(cand[j]) for j in plan.optimise(gain[cand], late, CREWS)]
        plans = {"optimised": chosen_opt,
                 "greedy on today's risk": cover_best(risk), "fixed hotspots": static,
                 "random": list(rng.choice(len(roadside), CREWS, replace=False))}
        in_sample.append(plan.losses(plans["optimised"], gain, late))
        in_sample_greedy.append(plan.losses(plans["greedy on today's risk"], gain, late))

        fresh_pick, fresh_late, fresh_avoid = scenarios(n * 2 + 1)
        fresh_gain = reach_all[:, fresh_pick] * fresh_avoid[None, :]
        burning = [index[tuple(c)] for c in t[t.fire == 1][["row", "col"]].to_numpy()]
        for name, chosen in plans.items():
            sim[name].append(plan.losses(chosen, fresh_gain, fresh_late))
            real[name].append(reach_all[np.ix_(chosen, burning)].any(axis=0))
        sim["no crews"].append(fresh_late)
        if n % 10 == 0:
            print("day", n + 1, "of", len(days), flush=True)

    report = {"region": REGION, "days": len(days), "crews": CREWS, "scenarios_per_day": scenarios_per_day,
              "optimised_damage_in_sample": float(np.mean(np.concatenate(in_sample))),
              "greedy_damage_in_sample": float(np.mean(np.concatenate(in_sample_greedy))),
              "assumptions": {"road_kmh": plan.ROAD_KMH, "foot_kmh": plan.FOOT_KMH,
                              "response_min": plan.RESPONSE_MIN, "built_weight": plan.BUILT_WEIGHT},
              "real_fire_cells": int(sum(len(a) for a in real["random"])),
              "real_fires_within_reach": {k: float(np.concatenate(v).mean()) for k, v in real.items()},
              "simulated_damage_mean": {k: float(np.mean(np.concatenate(v))) for k, v in sim.items()},
              "simulated_damage_worst10pct": {k: plan.cvar(np.concatenate(v)) for k, v in sim.items()}}
    (RESULTS / f"crew_{REGION}_{scenarios_per_day}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else SCENARIOS)
