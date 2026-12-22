"""M1 improvement experiments (start-state assimilation, spread scaling). Called by hand: cd app/ps1 && python ../../m1/improve.py.
New file, sibling of eval_m1.py; no existing script runs these experiments. User said: "do the best enhance the reuslts do everythin one by one"."""
import sys, os, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "app", "ps1"))
from scipy.ndimage import maximum_filter
from stages import *
from prior import wind_at
from sklearn.metrics import average_precision_score as ap

CUTS = (18, 30, 42, 54, 66)
wx, ter, th = clean_weather(load("weather_packets")), clean_terrain(load("terrain")), clean_thermal(load("thermal_packets"))
T = load("calibration_truth"); ign = ignition_model()
TRUTH = {c: T[T.cutoff_step == c].sort_values("cell_id") for c in CUTS}


def ev_by_source(c):
    d = visible(th[th.scenario_id == "CAL01"], c); out = {}
    for s in SRC:
        x = d[d.source_id == s]; E = np.zeros((c + 1, N, N)); k = x.cell_id.str[1:].astype(int).to_numpy()
        np.maximum.at(E, (np.clip(x.event_step.to_numpy().astype(int), 0, c), k // N, k % N), (x.thermal_value * x.quality_hint).to_numpy())
        out[s] = E
    return out


CACHE = {}
for c in CUTS:
    Ps = {t: pair_probs(ign, ter, *wind_at(wx, "CAL01", c, t)) for t in range(1, c + 1, 3)}
    CACHE[c] = dict(P=Ps, E=ev_by_source(c), Pnow=pair_probs(ign, ter, *wind_now(wx, "CAL01", c)))


def run(c, scale=0.5, stay=0.9, w=0.6, thr=0.5, rad=2, sw=None, pw=1.0, hard=0.0):
    sw = sw or {s: 1.0 for s in SRC}; K = CACHE[c]
    E = sum(sw[s] * K["E"][s] for s in SRC) / max(sum(sw.values()), 1e-9) if len(set(sw.values())) > 1 else np.max([K["E"][s] for s in SRC], 0)
    b = np.zeros((N, N)); a = np.zeros((N, N)); i = 2015; b[i // N, i % N] = 1; a[i // N, i % N] = 1
    for t in range(1, c + 1):
        P = K["P"][((t - 1) // 3) * 3 + 1]
        surv = np.ones((N, N))
        for k, (dr, dc) in enumerate(OFFS):
            surv *= 1 - np.clip(scale * P[k] ** pw, 0, 1) * np.roll(b, (-dr, -dc), (0, 1))
        new = (1 - a) * (1 - surv); b = b * stay + new; a = np.clip(a + new, 0, 1)
        e = np.clip((E[t] - thr) / (1 - thr), 0, 1) * w * maximum_filter(a, 2 * rad + 1)
        b = b + (1 - b) * e; a = np.maximum(a, b)
    if hard: b = np.where(b > hard, 1.0, b)
    res = {"burn": ap(TRUTH[c].burning_now, b.ravel()), "aff": ap(TRUTH[c].affected_now, a.ravel())}
    for h in (3, 6):
        s = simulate(b, a, K["Pnow"] ** pw, h, scale, stay).ravel()
        res[f"n{h}"] = ap(TRUTH[c][f"new_affected_{h}"], s)
    return res


def score(**kw):
    r = [run(c, **kw) for c in CUTS]
    return {k: round(float(np.mean([x[k] for x in r])), 3) for k in r[0]}


def show(tag, kw):
    s = score(**kw); print(f"{tag:42s}", s, "avg_new", round((s["n3"] + s["n6"]) / 2, 3), flush=True); return s


if __name__ == "__main__":
    show("baseline", {})
    print("-- assimilation gain/threshold/radius")
    for w, thr, rad in itertools.product([0.4, 0.6, 0.8, 0.95], [0.3, 0.5, 0.7], [1, 2, 3, 4]):
        show(f"w={w} thr={thr} rad={rad}", dict(w=w, thr=thr, rad=rad))
    print("-- per-source weights")
    for name, sw in {"drone_only": dict(DRONE_A=1, DRONE_B=1, SAT_A=0.01, GROUND_A=0.01),
                     "no_sat": dict(DRONE_A=1, DRONE_B=1, SAT_A=0.01, GROUND_A=1),
                     "no_ground": dict(DRONE_A=1, DRONE_B=1, SAT_A=1, GROUND_A=0.01),
                     "no_droneB": dict(DRONE_A=1, DRONE_B=0.01, SAT_A=1, GROUND_A=1),
                     "no_droneA": dict(DRONE_A=0.01, DRONE_B=1, SAT_A=1, GROUND_A=1),
                     "mean_all": dict(DRONE_A=1, DRONE_B=1, SAT_A=1.0000001, GROUND_A=1)}.items():
        show(name, dict(sw=sw, thr=0.3))
    print("-- spread shape: P exponent")
    for pw in (0.7, 0.85, 1.0, 1.2, 1.5):
        show(f"pw={pw}", dict(pw=pw))
