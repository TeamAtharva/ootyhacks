"""Fit every PS1 model once and save it, so prediction never retrains. Issue #14.

    python train.py              train on CAL01, save to app/ps1/weights
    python train.py --check      honest score: hide one checkpoint at a time, train on the rest
"""
import argparse
import hashlib
import json
import platform
import subprocess
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import clean
import features as FT
import models as MD
from baseline import N
from clean import build_snapshot, load as load_table, read_tables
from forecast import logit
from pipeline import feats_of

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
MANIFEST = "MANIFEST.json"
PACKAGES = ("lightgbm", "scikit-learn", "numpy", "pandas", "torch")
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


def fit(tables: dict, truth, train_scenarios: list, seed: int = 0, size: dict = MD.FULL, use=()) -> dict:
    """Return a bundle of fitted models. Reads only `train_scenarios`, and only checkpoints present in `truth`.

    `use` turns on optional inputs, see features.SWITCHES.
    """
    truth = truth[truth.scenario_id.isin(train_scenarios)]
    keys = sorted({(s, int(c)) for s, c in zip(truth.scenario_id, truth.cutoff_step)})
    if len(keys) < 2:
        raise ValueError("training needs truth for at least 2 checkpoints")
    ign = FT.fit_ignition(tables["historical_transitions"])
    frames, spread = [], []
    for g, (s, c) in enumerate(keys):
        snap = build_snapshot(tables, s, c)
        F, P = FT.build(snap, ign, use)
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

    bundle = dict(ignition=ign, f1=f1, f2=f1 + SIM_COLS, now={}, now_cal={}, later={}, iso={},
                  use=tuple(use), calibrate=False)  # predict_snapshot applies now_cal only if calibrate is True
    can_burn = (A.burnable == 1).to_numpy()
    for t in BELIEFS:
        bundle["now"][t] = MD.Blend(size, seed).fit(A[f1], A[t].to_numpy())
        A["bel_" + t] = _out_of_fold(A[f1], A[t].to_numpy(), fold, size, seed)
        bundle["now_cal"][t] = LogisticRegression(C=1e6).fit(logit(A.loc[can_burn, "bel_" + t]), A.loc[can_burn, t])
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
                          versions={p: version(p) for p in PACKAGES})
    return bundle


def write_manifest(meta: dict, out_dir: Path, data_dir: Path | None = None, note: str = "") -> None:
    """Record what made the weights. Readable without opening the joblib file, which fails on a wrong version."""
    try:
        commit = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
                                cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    files = sorted(Path(data_dir).rglob("*.csv")) if data_dir else []
    m = dict(python=meta["python"], versions=meta["versions"], trained_on=meta["trained_on"], seed=meta["seed"],
             size=meta["size"],
             git_commit=commit, note=note,
             data_sha256={f.relative_to(data_dir).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in files})
    (Path(out_dir) / MANIFEST).write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")


def version_problems(saved: dict) -> list[str]:
    """Compare saved and installed library versions. A build tag such as +cu128 is ignored."""
    out = []
    for p, want in saved.items():
        try:
            have = version(p)
        except PackageNotFoundError:
            have = "not installed"
        if have.split("+")[0] != want.split("+")[0]:
            out.append(f"weights were saved with {p} {want}, installed: {have}")
    return out


def save(bundle: dict, out_dir: Path = WEIGHTS_DIR, data_dir: Path | None = None) -> None:
    import torch
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({k: v for k, v in bundle.items() if k != "cnn"}, out / "tabular.joblib", compress=3)
    torch.save(bundle["cnn"], out / "cnn.pt")
    write_manifest(bundle["meta"], out, data_dir)


def load(weights_dir: Path = WEIGHTS_DIR) -> dict:
    """Works without a GPU. Only load weight files from this repo: joblib files can run code.

    A version mismatch is warned about and listed in bundle["warnings"]. If the files then cannot be read,
    the error names the mismatch.
    """
    import torch
    d = Path(weights_dir)
    if (d / MANIFEST).exists():
        problems = version_problems(json.loads((d / MANIFEST).read_text(encoding="utf-8"))["versions"])
    else:
        problems = [f"{MANIFEST} is missing: no data hash, and library versions of the weights were not checked"]
    for p in problems:
        warnings.warn(p, stacklevel=2)
    try:
        bundle = joblib.load(d / "tabular.joblib")
        bundle["cnn"] = torch.load(d / "cnn.pt", map_location="cpu", weights_only=True)
    except Exception as e:
        if not problems or isinstance(e, FileNotFoundError):
            raise
        raise RuntimeError(f"cannot read the saved weights ({'; '.join(problems)}): {type(e).__name__}: {e}") from e
    bundle["warnings"] = problems
    return bundle


def check(tables, truth, scenario, seed=0, use=()):
    from sklearn.metrics import average_precision_score as pr
    from forecast import predict_snapshot
    rows = []
    for c in sorted(truth.cutoff_step.unique()):
        b = fit(tables, truth[truth.cutoff_step != c], [scenario], seed, use=use)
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
    ap.add_argument("--use", nargs="*", default=[], choices=FT.SWITCHES, help="optional inputs to turn on")
    ap.add_argument("--manifest", metavar="NOTE", help="only write MANIFEST.json for the weights already saved")
    a = ap.parse_args()
    clean.DATA = a.data
    if a.manifest:
        write_manifest(joblib.load(WEIGHTS_DIR / "tabular.joblib")["meta"], WEIGHTS_DIR, a.data, a.manifest)
        raise SystemExit
    tables, truth = read_tables(), load_table("calibration_truth")
    truth = truth[truth.scenario_id == a.scenario]
    if a.check:
        check(tables, truth, a.scenario, use=a.use)
    else:
        save(fit(tables, truth, [a.scenario], use=a.use), data_dir=a.data)
        print("saved", {f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in WEIGHTS_DIR.iterdir()})
