"""Physics prior: simulate fire from the known ignition cell with time-varying visible wind."""
import numpy as np
from stages import *

def wind_at(wx, scn, cutoff, t):
    w = visible(wx[wx.scenario_id == scn], cutoff); w = w[(w.event_step <= t) & (w.event_step >= t - 8)]
    if not len(w):
        w = visible(wx[wx.scenario_id == scn], cutoff); w = w[w.event_step <= t].sort_values("event_step").tail(5)
    if not len(w): return 0.0, 0.0
    a = np.deg2rad(w.wind_from_deg)
    return float((-w.wind_speed * np.sin(a)).mean()), float((-w.wind_speed * np.cos(a)).mean())

def prior_state(ign, ter, wx, scn, cutoff, ign_cell, scale, stay, block=3):
    b = np.zeros((N, N)); a = np.zeros((N, N)); i = int(ign_cell[1:]); b[i // N, i % N] = 1; a[i // N, i % N] = 1
    P = None
    for t in range(1, cutoff + 1):
        if P is None or t % block == 1:
            P = pair_probs(ign, ter, *wind_at(wx, scn, cutoff, t))
        surv = np.ones((N, N))
        for k, (dr, dc) in enumerate(OFFS):
            surv *= 1 - np.clip(scale * P[k], 0, 1) * np.roll(b, (-dr, -dc), (0, 1))
        new = (1 - a) * (1 - surv)
        b = b * stay + new; a = np.clip(a + new, 0, 1)
    return b, a

def evidence(th, scn, cutoff):
    """visible thermal evidence grid per event_step: max(thermal_value*quality_hint)."""
    d = visible(th[th.scenario_id == scn], cutoff)
    E = np.zeros((cutoff + 1, N, N)); c = d["cell_id"].str[1:].astype(int).to_numpy()
    s = np.clip(d.event_step.to_numpy().astype(int), 0, cutoff)
    np.maximum.at(E, (s, c // N, c % N), (d.thermal_value * d.quality_hint).to_numpy())
    return E

def prior_assim(ign, ter, wx, th, scn, cutoff, ign_cell, scale, stay, w=0.5, thr=0.3, block=3, rad=2):
    """Physics prior plus in-loop sensor assimilation: strong thermal evidence pulls belief up."""
    E = evidence(th, scn, cutoff)
    b = np.zeros((N, N)); a = np.zeros((N, N)); i = int(ign_cell[1:]); b[i // N, i % N] = 1; a[i // N, i % N] = 1
    P = None
    for t in range(1, cutoff + 1):
        if P is None or t % block == 1:
            P = pair_probs(ign, ter, *wind_at(wx, scn, cutoff, t))
        surv = np.ones((N, N))
        for k, (dr, dc) in enumerate(OFFS):
            surv *= 1 - np.clip(scale * P[k], 0, 1) * np.roll(b, (-dr, -dc), (0, 1))
        new = (1 - a) * (1 - surv)
        b = b * stay + new; a = np.clip(a + new, 0, 1)
        from scipy.ndimage import maximum_filter
        gate = maximum_filter(a, 2 * rad + 1)
        e = np.clip((E[t] - thr) / (1 - thr), 0, 1) * w * gate
        b = b + (1 - b) * e; a = np.maximum(a, b)
    return b, a


if __name__ == "__main__":
    import itertools
    from sklearn.metrics import average_precision_score as ap, roc_auc_score as ra
    wx, ter = clean_weather(load("weather_packets")), clean_terrain(load("terrain")); T = load("calibration_truth"); ign = ignition_model()
    for scale, stay in itertools.product([0.15, 0.25, 0.35, 0.5], [0.85, 0.9]):
        r = []
        for c in (18, 30, 42, 54, 66):
            d = T[T.cutoff_step == c].sort_values("cell_id")
            b, a = prior_state(ign, ter, wx, "CAL01", c, "C2015", scale, stay)
            r.append((ap(d.affected_now, a.ravel()), ap(d.burning_now, b.ravel()), ra(d.burning_now, b.ravel())))
        print(scale, stay, np.round(np.mean(r, 0), 3))
