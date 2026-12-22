"""One feature table per snapshot. Training and prediction both call this, so they cannot drift apart."""
import lightgbm as lgb
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, uniform_filter

import pipeline as PL
from baseline import N
from prior import evidence
from source_trust import source_scores
from stages import pair_probs, simulate
from wind import local_wind

IGN_COLS = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]


def fit_ignition(history):
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1).fit(
        history[IGN_COLS], history.ignited_next_step)


def add_evidence(F, thermal, scn, c):
    """Heat-history features: how strong, how recent and how near the hot readings are."""
    E = evidence(thermal, scn, c)
    strong = E > 0.5

    def last(n):
        return E[max(0, c - n + 1):c + 1]
    seen = strong.any(0)
    since = np.where(seen, strong[::-1].argmax(0), 99)
    recent = strong[max(0, c - 5):c + 1].any(0)

    def dist(m):
        return distance_transform_edt(~m) if m.any() else np.full((N, N), 99.0)
    m3, m6, mean6, cum = last(3).max(0), last(6).max(0), last(6).mean(0), strong.sum(0)
    out = dict(ev_last1=E[c], ev_max3=m3, ev_max6=m6, ev_max12=last(12).max(0), ev_mean6=mean6,
               ev_cum_strong=cum, ev_cum_sum=E.sum(0), ev_since_strong=since, ev_dist_recent=dist(recent),
               ev_dist_ever=dist(seen), ev_nb_max6_5=maximum_filter(m6, 5), ev_nb_mean6_9=uniform_filter(mean6, 9),
               ev_nb_cum_5=uniform_filter(cum.astype(float), 5),
               ev_trend=m3 - E[max(0, c - 8):max(1, c - 5)].max(0))
    for k, v in out.items():
        F[k] = np.asarray(v, float).ravel()
    return F


SWITCHES = ("trust", "wind")  # optional inputs, off unless a bundle was trained with them


def add_trust(F, snap):
    """Mean heat over the last 6 steps, each reading weighted by how reliable its source looks so far."""
    c, th = snap["cutoff_step"], snap["thermal"]
    trust = source_scores(th, snap["sources"], c).set_index("source_id").score
    r = th[th.event_step > c - 6]
    w = r.source_id.map(trust).fillna(0).astype(float)
    total = w.groupby(r.cell_id).sum()
    heat = (w * r.thermal_value).groupby(r.cell_id).sum() / total.where(total > 0)
    F["trust_heat6"] = F.cell_id.map(heat).fillna(0).astype(float)
    F["trust_weight6"] = F.cell_id.map(total).fillna(0).astype(float)
    return F


def add_local_wind(F, snap, ign, P):
    """Wind per cell instead of one mean for the map. Also recomputes the spread probabilities with it."""
    wx = snap["weather"]
    wx = wx[wx.event_step >= snap["cutoff_step"] - 6]
    if wx.empty:
        return F.assign(local_u=0.0, local_v=0.0), P
    ter = snap["terrain"].sort_values("cell_id").reset_index(drop=True)
    u, v = (np.asarray(k, float) for k in local_wind(wx, ter))
    return F.assign(local_u=u, local_v=v), pair_probs(ign, ter, u, v)


def build(snap, ign, use=()):
    """-> (feature frame in cell_id order, spread probabilities for simulate()). `use` picks from SWITCHES."""
    if set(use) - set(SWITCHES):
        raise ValueError(f"unknown feature switch {sorted(set(use) - set(SWITCHES))}, choose from {SWITCHES}")
    s, c = snap["scenario_id"], snap["cutoff_step"]
    F, P, _, _ = PL.build(s, c, snap["thermal"], snap["weather"], snap["terrain"], ign, snap["ignition_cell"])
    assert F.cell_id.is_monotonic_increasing and len(F) == N * N
    F = add_evidence(F.reset_index(drop=True), snap["thermal"], s, c)
    if "trust" in use:
        F = add_trust(F, snap)
    if "wind" in use:
        F, P = add_local_wind(F, snap, ign, P)
    return F, P


def add_simulation(F, P):
    b, a = (F[k].to_numpy().reshape(N, N) for k in ("bel_burning_now", "bel_affected_now"))
    for h in (3, 6):
        F[f"sim_new{h}"] = simulate(b, a, P, h, PL.SCALE, PL.STAY).ravel()
    return F


def burnable(terrain):
    """Rock cannot burn. In CAL01 this matches the truth file's `burnable` column exactly."""
    return (terrain.sort_values("cell_id").land_cover.to_numpy() != "rock")
