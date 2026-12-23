"""One scoring function for every model, so results can be compared fairly. Issue #14, tasks C4 and C5.

    python app/ps1/forecast_eval.py --data data/ps1 --train 6 --test 4 --out results.json

The numbers from synthetic fires show whether a model carries over to another fire made by the SAME simulator.
They are not evidence about real fires.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

KEYS = ["scenario_id", "cutoff_step", "cell_id"]
NOW, LATER = ("burning_now", "affected_now"), ("new_affected_3", "new_affected_6")


def _pairs(pred, truth):
    """Yield target, probabilities, outcomes over all burnable cells.

    Affected cells stay in for the new-fire targets: their truth is 0, and the default forecast already
    includes the chance that a cell is affected now.
    """
    keys = [k for k in KEYS if k in pred and k in truth]
    m = truth.merge(pred, on=keys, suffixes=("_y", "_p"), validate="one_to_one")
    if len(m) != len(truth):
        raise ValueError(f"prediction covers {len(m)} of {len(truth)} truth rows")
    m = m[m.burnable == 1]
    for t in NOW + LATER:
        yield t, m[t + "_p"].to_numpy(), m[t + "_y"].to_numpy()


def score(pred, truth) -> dict:
    """Per target: PR-AUC and Brier score beside the no-skill baseline (always predicting the base rate)."""
    out = {}
    for t, p, y in _pairs(pred, truth):
        base = float(y.mean()) if len(y) else float("nan")
        out[t] = {"pr_auc": float(average_precision_score(y, p)) if y.any() else None, "baseline_pr_auc": base,
                  "brier": float(np.mean((p - y) ** 2)), "baseline_brier": base * (1 - base),
                  "positives": int(y.sum()), "rows": len(y)}
    return out


def reliability_table(pred, truth, bins: int = 10):
    """Predicted probability against observed frequency, per target and bin. Empty bins are left out."""
    rows = []
    for t, p, y in _pairs(pred, truth):
        b = np.minimum((p * bins).astype(int), bins - 1)
        rows += [{"target": t, "bin_low": k / bins, "bin_high": (k + 1) / bins, "count": int((b == k).sum()),
                  "mean_predicted": float(p[b == k].mean()), "observed": float(y[b == k].mean())} for k in np.unique(b)]
    return pd.DataFrame(rows)


def evaluate_held_out_fires(train_ids: list, test_ids: list, seed: int = 0, tables=None, size=None, cutoffs=None,
                            use=(), calibrated=False):
    """Train on some synthetic fires and score others. Ids are integers, one fire each.

    `use` turns on optional inputs (features.SWITCHES). `calibrated` also scores the same model with its
    burning_now and affected_now rescaled.

    Returns the trained blend and the no-training physics baseline, scored per test fire and averaged.
    """
    import clean
    import models
    import synthetic
    import train
    from features import fit_ignition
    from forecast import predict_snapshot
    from replay import physics_forecast
    both = set(train_ids) & set(test_ids)
    if both or not train_ids or not test_ids:
        raise ValueError(f"train and test fires must be non-empty and separate, shared: {sorted(both)}")
    tables = dict(tables or clean.read_tables())
    cutoffs = cutoffs or synthetic.CUTOFFS
    history = tables["historical_transitions"]
    ids = sorted(history.scenario_id.unique())
    rule = synthetic.fit_spread_rule(history, ids[::5])
    name = {i: f"SYN{i:03d}" for i in [*train_ids, *test_ids]}
    rows = []
    for i, n in name.items():
        synthetic.add_fire(tables, rows, rule, n, 1000 * seed + i, cutoffs)
    truth = pd.concat(rows, ignore_index=True)
    train_names = [name[i] for i in train_ids]
    bundle = train.fit(tables, truth[truth.scenario_id.isin(train_names)], train_names, seed, size or models.FULL,
                       use)
    ign = fit_ignition(history)
    result = {"spread_rule": {k: v for k, v in rule.items() if k != "model"}, "train": train_names, "fires": {}}
    pooled = {}
    for i in test_ids:
        t = truth[truth.scenario_id == name[i]]
        snaps = [clean.build_snapshot(tables, name[i], c) for c in cutoffs]
        preds = {"trained_blend": pd.concat([predict_snapshot(s, bundle) for s in snaps]),
                 "physics_baseline": pd.concat([physics_forecast(s, ign) for s in snaps])}
        if calibrated:
            preds["trained_blend_calibrated"] = pd.concat(
                [predict_snapshot(s, {**bundle, "calibrate": True}) for s in snaps])
        result["fires"][name[i]] = {m: score(p, t) for m, p in preds.items()}
        for m, p in preds.items():
            pooled.setdefault(m, []).append(p.assign(scenario_id=name[i]))
    result["mean_pr_auc"] = {m: {k: float(np.nanmean([np.nan if f[m][k]["pr_auc"] is None else f[m][k]["pr_auc"]
                                                      for f in result["fires"].values()]))
                                 for k in NOW + LATER} for m in pooled}
    result["mean_brier"] = {m: {k: float(np.mean([f[m][k]["brier"] for f in result["fires"].values()]))
                                for k in NOW + LATER} for m in pooled}
    held = truth[truth.scenario_id.isin([name[i] for i in test_ids])]
    result["reliability"] = {m: json.loads(reliability_table(pd.concat(p), held).to_json(orient="records"))
                             for m, p in pooled.items()}
    return result


# Shares of thermal readings that go missing, repeat, or turn into an invalid value.
DAMAGE = {"simulated_normal": (.033, .022, .01), "light": (.30, .15, .10), "heavy": (.50, .30, .25)}


def evaluate_damaged_cal01(tables, truth, seed: int = 0, size=None):
    """Score CAL01 with one checkpoint left out at a time, on real and on simulated damaged readings.

    Models learn from the real packets of the other checkpoints. "real_packets" scores the real packets too. The
    other levels replace them with synthetic.degrade_sensors output, which only has readings at the steps in
    `truth`, so those levels are compared with "simulated_normal" and not with "real_packets".
    """
    import clean
    import models
    import synthetic
    import train
    from features import fit_ignition
    from forecast import predict_snapshot
    from replay import physics_forecast
    scenario = truth.scenario_id.iloc[0]
    ign = fit_ignition(tables["historical_transitions"])
    levels = {"real_packets": tables} | {
        n: {**tables, "thermal_packets": synthetic.degrade_sensors(truth, seed, *d)} for n, d in DAMAGE.items()}
    per = {}
    for c in sorted(truth.cutoff_step.unique()):
        bundle = train.fit(tables, truth[truth.cutoff_step != c], [scenario], seed, size or models.FULL)
        for n, tb in levels.items():
            snap = clean.build_snapshot(tb, scenario, int(c))
            for m, p in (("trained_blend", predict_snapshot(snap, bundle)), ("physics", physics_forecast(snap, ign))):
                per.setdefault(n, {}).setdefault(m, []).append(score(p, truth[truth.cutoff_step == c]))
    return {k: {n: {m: {t: float(np.mean([s[t][k] for s in ss])) for t in NOW + LATER} for m, ss in v.items()}
                for n, v in per.items()} for k in ("pr_auc", "brier")}


if __name__ == "__main__":
    import clean
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=clean.DATA)
    ap.add_argument("--train", type=int, default=6, help="number of training fires")
    ap.add_argument("--test", type=int, default=4, help="number of test fires")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--use", nargs="*", default=[], choices=("trust", "wind"), help="optional inputs to turn on")
    ap.add_argument("--calibrated", action="store_true", help="also score rescaled burning_now and affected_now")
    ap.add_argument("--damaged-cal01", action="store_true", help="score CAL01 with damaged sensor readings instead")
    a = ap.parse_args()
    if a.damaged_cal01:
        clean.DATA = a.data
        cal = clean.load("calibration_truth")
        r = evaluate_damaged_cal01(clean.read_tables(a.data), cal[cal.scenario_id == "CAL01"])
        print(json.dumps(r, indent=1))
        if a.out:
            a.out.write_text(json.dumps(r, indent=1))
        raise SystemExit
    r = evaluate_held_out_fires(list(range(a.train)), list(range(a.train, a.train + a.test)),
                                tables=clean.read_tables(a.data), use=a.use, calibrated=a.calibrated)
    print(json.dumps({k: r[k] for k in ("spread_rule", "mean_pr_auc")}, indent=1))
    if a.out:
        a.out.write_text(json.dumps(r, indent=1))
