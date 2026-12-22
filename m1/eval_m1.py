"""Compare deterministic simulate() vs GPU ensemble run_ensemble() on CAL01 (PR-AUC new_affected_3/6). Called by hand only.
New file: no existing script evaluates the GPU ensemble. User instruction: "RUN ON GPU" / "go M1"."""
import sys, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from m1_gpu import run_ensemble, DEV
from prior import prior_assim
from stages import *
from sklearn.metrics import average_precision_score as ap

SCALE, STAY = 0.5, 0.9
wx, ter, th = clean_weather(load("weather_packets")), clean_terrain(load("terrain")), clean_thermal(load("thermal_packets"))
T = load("calibration_truth"); ign = ignition_model()
rows = []
for c in (18, 30, 42, 54, 66):
    d = T[T.cutoff_step == c].sort_values("cell_id")
    qb, qa = prior_assim(ign, ter, wx, th, "CAL01", c, "C2015", SCALE, STAY, 0.6, 0.5, rad=2)
    P = pair_probs(ign, ter, *wind_now(wx, "CAL01", c))
    r = [c]
    for h, col in ((3, "new_affected_3"), (6, "new_affected_6")):
        y = d[col].to_numpy(); m = d.burnable.to_numpy() == 1
        det = simulate(qb, qa, P, h, SCALE, STAY).ravel()
        t0 = time.time(); ens, _, _ = run_ensemble(qb, qa, P, h, SCALE, STAY, n=300); dt = time.time() - t0
        r += [ap(y[m], det[m]), ap(y[m], ens.ravel()[m]), dt]
    rows.append(r)
print("device", DEV); print("cutoff | new3 det, ens, s | new6 det, ens, s")
for r in rows: print(np.round(r, 3))
print("MEAN", np.round(np.mean(rows, 0), 3))
