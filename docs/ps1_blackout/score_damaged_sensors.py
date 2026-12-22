"""Score the shipped forecast pipeline on CAL01 with clean, lightly and heavily damaged heat readings.

    python docs/ps1_blackout/score_damaged_sensors.py --data data/ps1 --out docs/ps1_blackout/outputs/damaged_sensors.json
    add --use trust or --use wind to measure one optional input

left_out:    train.fit on four checkpoints, score the fifth. This is the number to quote.
saved_files: the weights in app/ps1/weights. They were trained on these same checkpoints, so this is not a fair
             score. It only shows how much damage changes the output of the real files.
physics:     the fallback that needs no weights.

Only the scored checkpoint is damaged. The damage is applied to the raw packets, before cleaning.
CAL01 is one fire and was also used for tuning.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "ps1"))
import clean  # noqa: E402
import train  # noqa: E402
from features import SWITCHES, fit_ignition  # noqa: E402
from forecast import predict_snapshot  # noqa: E402
from forecast_eval import LATER, NOW, reliability_table, score  # noqa: E402
from replay import physics_forecast  # noqa: E402

# share of packets lost, repeated, replaced by a random value. Same levels as m2_ml_blend/m2_robust.py
LEVELS = {"clean": (0, 0, 0), "light": (.30, .15, .10), "heavy": (.50, .30, .25)}


def damage(packets, level, seed):
    """Random values stay inside the range seen for that source and unit, so range checks cannot catch them."""
    lose, repeat, garbage = LEVELS[level]
    if not (lose or repeat or garbage):
        return packets
    r = np.random.default_rng(seed)
    d = packets[r.random(len(packets)) >= lose].copy()
    d["thermal_value"] = d.thermal_value.astype(float)
    valid = d.thermal_value.where(d.thermal_value > -900)
    by = valid.groupby([d.source_id, d.thermal_unit])
    low, high = by.transform("min"), by.transform("max")
    bad = r.random(len(d)) < garbage
    d.loc[bad, "thermal_value"] = (low + r.random(len(d)) * (high - low))[bad]
    return pd.concat([d, d[r.random(len(d)) < repeat]], ignore_index=True)


def main(data, use, seed):
    clean.DATA = data
    tables, truth = clean.read_tables(data), clean.load("calibration_truth")
    truth = truth[truth.scenario_id == "CAL01"]
    ign = fit_ignition(tables["historical_transitions"])
    saved = None if use else train.load()
    preds, given = {}, {}
    for c in sorted(truth.cutoff_step.unique()):
        bundle = train.fit(tables, truth[truth.cutoff_step != c], ["CAL01"], seed, use=use)
        t = truth[truth.cutoff_step == c]
        for level in LEVELS:
            raw = {**tables, "thermal_packets": damage(tables["thermal_packets"], level, seed)}
            snap = clean.build_snapshot(raw, "CAL01", int(c))
            out = {"left_out": predict_snapshot(snap, bundle),
                   "left_out_calibrated": predict_snapshot(snap, {**bundle, "calibrate": True}),
                   "physics": physics_forecast(snap, ign)}
            if saved:
                out["saved_files"] = predict_snapshot(snap, saved)
            for m, p in out.items():
                preds.setdefault((level, m), []).append(p)
            m = t.merge(predict_snapshot(snap, bundle, given_unaffected=True), on="cell_id", suffixes=("_y", "_p"))
            m = m[(m.burnable == 1) & (m.affected_now_y == 0)]
            given.setdefault(level, []).append(
                {k: float(average_precision_score(m[k + "_y"], m[k + "_p"])) for k in LATER})
        print("checkpoint", c, "done", flush=True)
    result = {"scenario": "CAL01", "seed": seed, "use": list(use), "levels_lost_repeated_random": LEVELS,
              "cells": "all burnable cells, mean over checkpoints", "pr_auc": {}, "brier": {}, "reliability": {}}
    for (level, m), ps in preds.items():
        each = [score(p, truth[truth.cutoff_step == p.cutoff_step.iloc[0]]) for p in ps]
        for k in ("pr_auc", "brier"):
            result[k].setdefault(level, {})[m] = {t: round(float(np.mean([e[t][k] for e in each])), 4)
                                                  for t in NOW + LATER}
        if m.startswith("left_out") and level == "clean":
            table = reliability_table(pd.concat(ps), truth)
            result["reliability"][m] = json.loads(table[table.target.isin(NOW)].round(4).to_json(orient="records"))
    result["pr_auc_new_fires_given_unaffected_left_out"] = {
        level: {k: round(float(np.mean([g[k] for g in gs])), 4) for k in LATER} for level, gs in given.items()}
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=clean.DATA)
    ap.add_argument("--use", nargs="*", default=[], choices=SWITCHES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    r = main(a.data, a.use, a.seed)
    print(json.dumps({k: v for k, v in r.items() if k != "reliability"}, indent=1))
    if a.out:
        a.out.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
