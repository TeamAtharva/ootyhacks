"""Run the saved models on the snapshot that was passed in. Never looks up a stored answer. Issue #14."""
import numpy as np
import pandas as pd

import features as FT
import models as MD
import tracker as TR
from baseline import N

OUT_COLS = ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]
CNN_WEIGHT = 0.3
# Below this overlap with the sensor tracker the saved model does not recognise the fire.
# Overlap measured: 0.62-0.63 on CAL01, BLIND01 and BLIND02; 0.07-0.34 on fires with another start point.
MIN_AGREEMENT = 0.48


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def platt(model, p):
    """Rescale probabilities with a one-input logistic regression. Keeps the order of the cells."""
    return model.predict_proba(logit(p))[:, 1]


def predict_snapshot(snapshot: dict, bundle: dict, given_unaffected: bool = False, trace: dict | None = None):
    """Snapshot from `clean.load_snapshot` -> DataFrame with cell_id, cutoff_step and OUT_COLS.

    One row per cell, 4,096 unique cells, every probability finite and in [0, 1].
    new_affected_* is the chance a cell is newly affected, so it already excludes cells affected now.
    With given_unaffected=True it is instead the chance IF the cell is not affected yet. That ranks better
    when only truly unaffected cells are scored, and worse when every cell is. Crew planning needs the default.
    A dict passed as `trace` receives the steps in between (see explain.py). It never changes the forecast.
    """
    F, P = FT.build(snapshot, bundle["ignition"], bundle.get("use", ()))
    for t, m in bundle["now"].items():
        F["bel_" + t] = m.predict(F[bundle["f1"]], _parts(trace, t))
    F = FT.add_simulation(F, P)
    x = bundle["cnn_scale"].transform(np.nan_to_num(F[bundle["f1"]].to_numpy(np.float32)))
    cnn = MD.predict_cnn(bundle["cnn"], x.reshape(N, N, -1).transpose(2, 0, 1))
    out = pd.DataFrame(dict(cell_id=F.cell_id, cutoff_step=snapshot["cutoff_step"],
                            burning_now=F.bel_burning_now, affected_now=F.bel_affected_now))
    if bundle.get("calibrate"):  # only the outputs change; the later models were trained on the raw beliefs
        for t, m in bundle["now_cal"].items():
            out[t] = platt(m, out[t])
    for t, m in bundle["later"].items():
        p = bundle["iso"][t].transform(m.predict(F[bundle["f2"]], _parts(trace, t)))
        if trace is not None:
            trace[t].update(calibrated=p, cnn=cnn[MD.HEADS.index(t)].ravel())
        rank = np.argsort(np.argsort(cnn[MD.HEADS.index(t)].ravel(), kind="stable"), kind="stable")
        p = (1 - CNN_WEIGHT) * p + CNN_WEIGHT * np.sort(p)[rank]  # CNN re-orders cells, keeps the calibrated scale
        # the model is conditional on "not affected yet"; the factor is applied once, here only
        if trace is not None:
            trace[t]["reranked"] = p
        out[t] = p if given_unaffected else p * (1 - out.affected_now)
    if trace is not None:
        trace["burning_now"]["physics"] = F.asm_b.to_numpy()
        trace["new_affected_3"]["physics"], trace["new_affected_6"]["physics"] = F.sim_new3.to_numpy(), F.sim_new6.to_numpy()
        trace["inputs"] = {"state": len(bundle["f1"]), "forecast": len(bundle["f2"])}
        trace["guard"] = guard_counts(out, snapshot["terrain"])
    out = _unfamiliar_fire(out, snapshot, bundle["ignition"], given_unaffected, trace)
    return apply_constraints(out, snapshot["terrain"])


def agreement(a, b) -> float:
    """Overlap of two probability maps, 0 (nothing shared) to 1 (identical)."""
    return float(np.minimum(a, b).sum() / max(np.maximum(a, b).sum(), 1e-9))


def _unfamiliar_fire(out, snapshot, ignition, given_unaffected, trace):
    """Return the tracker's forecast when the saved model and the tracker disagree widely.

    The saved model learned one fire, so on a fire elsewhere it can keep drawing the old one.
    """
    start = snapshot.get("ignition_cell")
    if not isinstance(start, str) or not snapshot["thermal"].thermal_value.notna().any():
        return out  # the tracker needs a start point and at least one reading
    tracked = TR.frame(snapshot, ignition).set_index("cell_id").loc[out.cell_id]
    score = np.mean([agreement(out[t].to_numpy(), tracked[t].to_numpy()) for t in ("burning_now", "affected_now")])
    if trace is not None:
        trace["tracker"] = dict(agreement=float(score), used=bool(score < MIN_AGREEMENT))
    if score >= MIN_AGREEMENT:
        return out
    out = out.copy()
    for t in OUT_COLS:
        out[t] = tracked[t].to_numpy()
    if given_unaffected:
        for t in ("new_affected_3", "new_affected_6"):
            out[t] = np.clip(out[t] / np.maximum(1 - out.affected_now, 1e-6), 0, 1)
    return out


def _parts(trace, target):
    return None if trace is None else trace.setdefault(target, {})


def guard_counts(pred, terrain) -> dict:
    """How many cells each rule in `apply_constraints` is about to correct."""
    rock = pred.cell_id.isin(terrain.loc[terrain.land_cover == "rock", "cell_id"])
    p = pred.loc[~rock]
    return {"rock_cells": int(rock.sum()), "rock_set_to_zero": int((pred.loc[rock, OUT_COLS] > 0).any(axis=1).sum()),
            "out_of_range": int(((p[OUT_COLS] < 0) | (p[OUT_COLS] > 1)).any(axis=1).sum()),
            "later_below_sooner": int((p.new_affected_6 < p.new_affected_3).sum()),
            "burning_above_affected": int((p.burning_now > p.affected_now).sum())}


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
