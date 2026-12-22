"""Fit every PS1 model once and save it, so prediction never retrains. Issue #14.

    python train.py              train on CAL01, save to app/ps1/weights
    python train.py --check      honest score: hide one checkpoint at a time, train on the rest
"""
import argparse
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import clean
import features as FT
import models as MD
from baseline import N
from clean import build_snapshot, load as load_table, read_tables
from pipeline import feats_of

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
BELIEFS = ["burning_now", "affected_now"]
FORECASTS = ["new_affected_3", "new_affected_6"]
SIM_COLS = ["bel_burning_now", "bel_affected_now", "sim_new3", "sim_new6"]


def _out_of_fold(X, y, group, size, seed):
    """Predict each group (a checkpoint, or a whole fire) with a model that never saw it."""
    out = np.zeros(len(X))
    for g in np.unique(group):
        k = group == g
        print(f"  out-of-fold {g + 1}/{group.max() + 1}", flush=True)
        out[k] = MD.Blend(size, seed).fit(X[~k], y[~k]).predict(X[k])
    return out


def fit(tables: dict, truth, train_scenarios: list, seed: int = 0, size: dict = MD.FULL) -> dict:
    """Return a bundle of fitted models. Reads only `train_scenarios`, and only checkpoints present in `truth`."""
    truth = truth[truth.scenario_id.isin(train_scenarios)]
    keys = sorted({(s, int(c)) for s, c in zip(truth.scenario_id, truth.cutoff_step)})
    if len(keys) < 2:
        raise ValueError("training needs truth for at least 2 checkpoints")
    ign = FT.fit_ignition(tables["historical_transitions"])
    frames, spread = [], []
    for g, (s, c) in enumerate(keys):
        snap = build_snapshot(tables, s, c)
        F, P = FT.build(snap, ign)
        T = truth[(truth.scenario_id == s) & (truth.cutoff_step == c)].sort_values("cell_id").reset_index(drop=True)
        if not T.cell_id.equals(F.cell_id):
            raise ValueError(f"truth for {s} step {c} does not cover every cell once")
        for t in BELIEFS + FORECASTS:
            F[t] = T[t].to_numpy()
        F["burnable"] = FT.burnable(snap["terrain"]).astype(int)
        frames.append(F)
        spread.append(P)
    f1 = feats_of(frames[0])
    A = pd.concat(frames, ignore_index=True)
    group = np.repeat(np.arange(len(keys)), N * N)

    # several fires: hold out a whole fire (fewer refits, no same-fire leakage). One fire: hold out a checkpoint.
    fires = sorted({s for s, _ in keys})
    fold = np.repeat([fires.index(s) for s, _ in keys], N * N) if len(fires) > 1 else group

    bundle = dict(ignition=ign, f1=f1, f2=f1 + SIM_COLS, now={}, later={}, iso={})
    for t in BELIEFS:
        bundle["now"][t] = MD.Blend(size, seed).fit(A[f1], A[t].to_numpy())
        A["bel_" + t] = _out_of_fold(A[f1], A[t].to_numpy(), fold, size, seed)
    A = pd.concat([FT.add_simulation(A[group == g].copy(), P) for g, P in enumerate(spread)])
    ok = ((A.burnable == 1) & (A.affected_now == 0)).to_numpy()
    X = A.loc[ok, bundle["f2"]]
    for t in FORECASTS:
        y = A.loc[ok, t].to_numpy()
        bundle["later"][t] = MD.Blend(size, seed).fit(X, y)
        bundle["iso"][t] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            _out_of_fold(X, y, fold[ok], size, seed), y)

    Z = np.nan_to_num(A[f1].to_numpy(np.float32))
    bundle["cnn_scale"] = MD.quantile().fit(Z)

    def grid(a):
        return a.reshape(len(keys), N, N, -1).transpose(0, 3, 1, 2)
    masks = np.stack([A.burnable == 1, ok, ok], 1)
    bundle["cnn"] = MD.fit_cnn(grid(bundle["cnn_scale"].transform(Z)), grid(A[MD.HEADS].to_numpy()), grid(masks),
                               size["cnn_seeds"], size["cnn_steps"], seed)
    bundle["meta"] = dict(seed=seed, trained_on=[f"{s}:{c}" for s, c in keys], size=size,
                          python=platform.python_version(),
                          versions={p: version(p) for p in ("lightgbm", "scikit-learn", "numpy", "pandas", "torch")})
    return bundle


def save(bundle: dict, out_dir: Path = WEIGHTS_DIR) -> None:
    import torch
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({k: v for k, v in bundle.items() if k != "cnn"}, out / "tabular.joblib", compress=3)
    torch.save(bundle["cnn"], out / "cnn.pt")


def load(weights_dir: Path = WEIGHTS_DIR) -> dict:
    """Works without a GPU. Only load weight files from this repo: joblib files can run code."""
    import torch
    bundle = joblib.load(Path(weights_dir) / "tabular.joblib")
    bundle["cnn"] = torch.load(Path(weights_dir) / "cnn.pt", map_location="cpu", weights_only=True)
    return bundle


def check(tables, truth, scenario, seed=0):
    from sklearn.metrics import average_precision_score as pr
    from forecast import predict_snapshot
    rows = []
    for c in sorted(truth.cutoff_step.unique()):
        b = fit(tables, truth[truth.cutoff_step != c], [scenario], seed)
        snap = build_snapshot(tables, scenario, int(c))
        p, q = predict_snapshot(snap, b), predict_snapshot(snap, b, given_unaffected=True)
        t = truth[truth.cutoff_step == c].sort_values("cell_id")
        burn = (t.burnable == 1).to_numpy()
        free = burn & (t.affected_now == 0).to_numpy()
        rows.append(dict(cutoff=c, **{k: pr(t[k][m], p[k][m]) for k, m in (
            ("burning_now", burn), ("affected_now", burn))},
            **{f"{k}_all_cells": pr(t[k][burn], p[k][burn]) for k in FORECASTS},
            **{f"{k}_unaffected_cells": pr(t[k][free], q[k][free]) for k in FORECASTS}))
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).set_index("cutoff").mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--scenario", default="CAL01")
    ap.add_argument("--data", type=Path, default=clean.DATA, help="folder with the organizer CSVs")
    a = ap.parse_args()
    clean.DATA = a.data
    tables, truth = read_tables(), load_table("calibration_truth")
    truth = truth[truth.scenario_id == a.scenario]
    if a.check:
        check(tables, truth, a.scenario)
    else:
        save(fit(tables, truth, [a.scenario]))
        print("saved", {f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in WEIGHTS_DIR.iterdir()})
