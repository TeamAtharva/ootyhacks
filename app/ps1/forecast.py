"""Run the saved models on the snapshot that was passed in. Never looks up a stored answer. Issue #14."""
import numpy as np
import pandas as pd

import features as FT
import models as MD
from baseline import N

OUT_COLS = ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]
CNN_WEIGHT = 0.3


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def platt(model, p):
    """Rescale probabilities with a one-input logistic regression. Keeps the order of the cells."""
    return model.predict_proba(logit(p))[:, 1]


def predict_snapshot(snapshot: dict, bundle: dict, given_unaffected: bool = False):
    """Snapshot from `clean.load_snapshot` -> DataFrame with cell_id, cutoff_step and OUT_COLS.

    One row per cell, 4,096 unique cells, every probability finite and in [0, 1].
    new_affected_* is the chance a cell is newly affected, so it already excludes cells affected now.
    With given_unaffected=True it is instead the chance IF the cell is not affected yet. That ranks better
    when only truly unaffected cells are scored, and worse when every cell is. Crew planning needs the default.
    """
    F, P = FT.build(snapshot, bundle["ignition"], bundle.get("use", ()))
    for t, m in bundle["now"].items():
        F["bel_" + t] = m.predict(F[bundle["f1"]])
    F = FT.add_simulation(F, P)
    x = bundle["cnn_scale"].transform(np.nan_to_num(F[bundle["f1"]].to_numpy(np.float32)))
    cnn = MD.predict_cnn(bundle["cnn"], x.reshape(N, N, -1).transpose(2, 0, 1))
    out = pd.DataFrame(dict(cell_id=F.cell_id, cutoff_step=snapshot["cutoff_step"],
                            burning_now=F.bel_burning_now, affected_now=F.bel_affected_now))
    if bundle.get("calibrate"):  # only the outputs change; the later models were trained on the raw beliefs
        for t, m in bundle["now_cal"].items():
            out[t] = platt(m, out[t])
    for t, m in bundle["later"].items():
        p = bundle["iso"][t].transform(m.predict(F[bundle["f2"]]))
        rank = np.argsort(np.argsort(cnn[MD.HEADS.index(t)].ravel(), kind="stable"), kind="stable")
        p = (1 - CNN_WEIGHT) * p + CNN_WEIGHT * np.sort(p)[rank]  # CNN re-orders cells, keeps the calibrated scale
        # the model is conditional on "not affected yet"; the factor is applied once, here only
        out[t] = p if given_unaffected else p * (1 - out.affected_now)
    return apply_constraints(out, snapshot["terrain"])


def apply_constraints(pred, terrain):
    """Remove impossible values and return a new frame:

    1. rock cells -> 0 for all four outputs
    2. new_affected_6 >= new_affected_3
    3. affected_now >= burning_now
    """
    out = pred.copy()
    rock = out.cell_id.isin(terrain.loc[terrain.land_cover == "rock", "cell_id"])
    out[OUT_COLS] = out[OUT_COLS].clip(0, 1)
    out.loc[rock, OUT_COLS] = 0.0
    out["new_affected_6"] = out[["new_affected_3", "new_affected_6"]].max(axis=1)
    out["affected_now"] = out[["burning_now", "affected_now"]].max(axis=1)
    return out
