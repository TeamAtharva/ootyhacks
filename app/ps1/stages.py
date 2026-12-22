"""Two-stage PS1 model. A: packets -> burning/affected belief (learned source trust). B: belief -> spread forecast."""
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.ndimage import maximum_filter
from clean import load, visible, clean_thermal, clean_weather, clean_terrain
from baseline import grid, N

SRC = ["DRONE_A", "DRONE_B", "SAT_A", "GROUND_A"]
OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def cell_idx(s):
    i = s.str[1:].astype(int).to_numpy()
    return i // N, i % N


def stage_a_features(th, scn, cutoff):
    th = visible(th[th.scenario_id == scn], cutoff)
    cols = {}
    for s in SRC:
        d = th[th.source_id == s]
        for name, sub in (("all", d), ("r3", d[d.event_step >= cutoff - 3]), ("r8", d[d.event_step >= cutoff - 8])):
            mx = np.zeros((N, N)); sm = np.zeros((N, N)); ct = np.zeros((N, N))
            if len(sub):
                r, c = cell_idx(sub.cell_id)
                np.maximum.at(mx, (r, c), sub.thermal_value.to_numpy())
                np.add.at(sm, (r, c), sub.thermal_value.to_numpy()); np.add.at(ct, (r, c), 1)
            cols[f"{s}_{name}_max"] = mx.ravel()
            cols[f"{s}_{name}_mean"] = (sm / np.maximum(ct, 1)).ravel()
            cols[f"{s}_{name}_n"] = ct.ravel()
        last = np.full((N, N), -1.0)
        if len(d):
            r, c = cell_idx(d.cell_id); np.maximum.at(last, (r, c), cutoff - d.event_step.to_numpy())
        cols[f"{s}_age"] = last.ravel()
    f = pd.DataFrame(cols)
    anyr3 = f[[f"{s}_r3_max" for s in SRC]].max(axis=1).to_numpy().reshape(N, N)
    anyall = f[[f"{s}_all_max" for s in SRC]].max(axis=1).to_numpy().reshape(N, N)
    f["nb_r3"] = maximum_filter(anyr3, 3).ravel(); f["nb_all"] = maximum_filter(anyall, 5).ravel()
    f.insert(0, "cell_id", [f"C{i:04d}" for i in range(N * N)]); f["cutoff_step"] = cutoff
    return f


def wind_now(wx, scn, cutoff):
    w = visible(wx[wx.scenario_id == scn], cutoff); w = w[w.event_step >= cutoff - 6]
    if not len(w): return 0.0, 0.0
    a = np.deg2rad(w.wind_from_deg)  # wind blows TOWARD from+180
    return float((-w.wind_speed * np.sin(a)).mean()), float((-w.wind_speed * np.cos(a)).mean())


def ignition_model():
    h = load("historical_transitions")
    X = h[["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]]
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1).fit(X, h.ignited_next_step)


def neighbour(g, dr, dc, fill=0.0):
    """Value of cell (r+dr, c+dc) at (r, c). Off-grid neighbours get `fill`, so nothing wraps."""
    out = np.full(g.shape, fill, dtype=float)
    r, c = g.shape
    out[max(0, -dr):r - max(0, dr), max(0, -dc):c - max(0, dc)] = \
        g[max(0, dr):r - max(0, -dr), max(0, dc):c - max(0, -dc)]
    return out


def pair_probs(ign, ter, wu, wv):
    elev = grid(ter, "elevation"); fuel = np.nan_to_num(grid(ter, "fuel_density"), nan=0.3); moist = grid(ter, "fuel_moisture")
    P = np.zeros((len(OFFS), N, N))
    for k, (dr, dc) in enumerate(OFFS):  # source cell j = target + (dr,dc)... p[k][i] = prob j->i
        dist = 100 * np.hypot(dr, dc)
        src_elev = neighbour(elev, dr, dc, np.nan)
        src_elev = np.where(np.isnan(src_elev), elev, src_elev)
        slope = np.degrees(np.arctan2(elev - src_elev, dist))
        # direction j->i is (-dr,-dc) in (row,col); rows grow with y
        dx, dy = -dc, -dr
        toward = (wu * dx + wv * dy) / np.hypot(dx, dy)
        X = pd.DataFrame({"fuel_density": fuel.ravel(), "moisture": moist.ravel(), "slope_deg": slope.ravel(),
                          "wind_toward_target_ms": np.full(N * N, toward), "distance_m": dist})
        P[k] = ign.predict_proba(X)[:, 1].reshape(N, N)
    return P


def simulate(b0, a0, P, steps, scale, stay):
    b, a = b0.copy(), a0.copy(); new_tot = np.zeros((N, N))
    for _ in range(steps):
        surv = np.ones((N, N))
        for k, (dr, dc) in enumerate(OFFS):
            bj = neighbour(b, dr, dc)
            surv *= 1 - np.clip(scale * P[k], 0, 1) * bj
        new = (1 - a) * (1 - surv)
        b = b * stay + new; a = np.clip(a + new, 0, 1); new_tot += new
    return new_tot
