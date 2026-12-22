"""Pool plugins. Each: fn(tables, scenario_id, cutoff) -> DataFrame[cell_id + contract.OUT_COLS].
m1_ca = physics only (fallback). m2_blend_cnn = looks up stored rows in blind_predictions_v3.csv: NOT a model run, and only works for the blind scenarios.
Experiment record: app/ps1/replay.py is the supported command and does not use this package."""
from pathlib import Path
import sys, numpy as np, pandas as pd
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from pipeline import SCALE, STAY, ignition_model
from stages import pair_probs, wind_now, simulate
from prior import prior_state
from clean import clean_weather, clean_terrain
from baseline import N


def m1_ca(tables, scn, cutoff, ign_cell):
    wx, ter = clean_weather(tables["weather"]), clean_terrain(tables["terrain"])
    ign = ignition_model()
    pb, pa = prior_state(ign, ter, wx, scn, cutoff, ign_cell, SCALE, STAY)
    P = pair_probs(ign, ter, *wind_now(wx, scn, cutoff))
    out = {"cell_id": [f"C{i:04d}" for i in range(N * N)], "burning_now": pb.ravel(), "affected_now": pa.ravel()}
    for h in (3, 6): out[f"new_affected_{h}"] = simulate(pb, pa, P, h, SCALE, STAY).ravel() * (1 - pa.ravel())
    return pd.DataFrame(out).clip(upper=1) if False else pd.DataFrame(out).assign(**{c: lambda d, c=c: d[c].clip(0, 1) for c in ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]})


def m2_blend_cnn(tables, scn, cutoff, ign_cell, csv=HERE / "blind_predictions_v3.csv"):
    d = pd.read_csv(csv); d = d[(d.scenario_id == scn) & (d.cutoff_step == cutoff)]
    if d.empty: raise LookupError(f"no precomputed M2 rows for {scn}@{cutoff}")
    return d.rename(columns={"bel_burning_now": "burning_now", "bel_affected_now": "affected_now", "p_new_affected_3": "new_affected_3", "p_new_affected_6": "new_affected_6"})[["cell_id", "burning_now", "affected_now", "new_affected_3", "new_affected_6"]]


PLUGINS = {"plugins:m1_ca": m1_ca, "plugins:m2_blend_cnn": m2_blend_cnn}
