import numpy as np, itertools
from sklearn.metrics import average_precision_score as ap, roc_auc_score as ra
from prior import *
th, wx, ter = clean_thermal(load("thermal_packets")), clean_weather(load("weather_packets")), clean_terrain(load("terrain")); T = load("calibration_truth"); ign = ignition_model()
for w, thr, rad in itertools.product([0.3, 0.6], [0.5, 0.7], [1, 2]):
    r = []
    for c in (18, 30, 42, 54, 66):
        d = T[T.cutoff_step == c].sort_values("cell_id")
        b, a = prior_assim(ign, ter, wx, th, "CAL01", c, "C2015", 0.5, 0.9, w, thr, rad=rad)
        r.append((ap(d.affected_now, a.ravel()), ap(d.burning_now, b.ravel()), ra(d.burning_now, b.ravel())))
    print(w, thr, rad, np.round(np.mean(r, 0), 3), flush=True)
