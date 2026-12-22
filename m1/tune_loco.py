"""Leave-one-cutoff-out tuning of scale/stay for M1 on CAL01: pick best on 4 cutoffs, score the held-out one.
New file, sibling of eval_m1.py; user said "go M1"."""
import sys, os, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from m1_gpu import run_ensemble
from prior import prior_assim
from stages import *
from sklearn.metrics import average_precision_score as ap

CUTS = (18, 30, 42, 54, 66)
wx, ter, th = clean_weather(load("weather_packets")), clean_terrain(load("terrain")), clean_thermal(load("thermal_packets"))
T = load("calibration_truth"); ign = ignition_model()
GRID = list(itertools.product([0.3, 0.4, 0.5, 0.6, 0.8], [0.85, 0.9, 0.95]))
S = {}  # (scale,stay,cutoff) -> mean PR over h=3,6
for sc, st in GRID:
    for c in CUTS:
        d = T[T.cutoff_step == c].sort_values("cell_id"); m = d.burnable.to_numpy() == 1
        qb, qa = prior_assim(ign, ter, wx, th, "CAL01", c, "C2015", sc, st, 0.6, 0.5, rad=2)
        P = pair_probs(ign, ter, *wind_now(wx, "CAL01", c)); v = []
        for h, col in ((3, "new_affected_3"), (6, "new_affected_6")):
            e, _, _ = run_ensemble(qb, qa, P, h, sc, st, n=100)
            v.append(ap(d[col].to_numpy()[m], e.ravel()[m]))
        S[(sc, st, c)] = np.mean(v)
    print("done", sc, st, flush=True)
held = []
for c in CUTS:
    best = max(GRID, key=lambda g: np.mean([S[g + (k,)] for k in CUTS if k != c]))
    held.append(S[best + (c,)]); print("held-out", c, "picked", best, "score", round(held[-1], 3))
fixed = np.mean([S[(0.5, 0.9, c)] for c in CUTS])
print("LOCO mean", round(np.mean(held), 3), "| fixed(0.5,0.9) mean", round(fixed, 3))
g = max(GRID, key=lambda g: np.mean([S[g + (k,)] for k in CUTS])); print("best all-cutoff", g, round(np.mean([S[g + (k,)] for k in CUTS]), 3))
