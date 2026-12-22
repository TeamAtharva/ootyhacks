"""One feature table per snapshot. Training and prediction both call this, so they cannot drift apart."""
import lightgbm as lgb
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, uniform_filter

import pipeline as PL
from baseline import N
from prior import evidence
from stages import simulate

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


def build(snap, ign):
    """-> (feature frame in cell_id order, spread probabilities for simulate())."""
    s, c = snap["scenario_id"], snap["cutoff_step"]
    F, P, _, _ = PL.build(s, c, snap["thermal"], snap["weather"], snap["terrain"], ign, snap["ignition_cell"])
    assert F.cell_id.is_monotonic_increasing and len(F) == N * N
    return add_evidence(F.reset_index(drop=True), snap["thermal"], s, c), P


def add_simulation(F, P):
    b, a = (F[k].to_numpy().reshape(N, N) for k in ("bel_burning_now", "bel_affected_now"))
    for h in (3, 6):
        F[f"sim_new{h}"] = simulate(b, a, P, h, PL.SCALE, PL.STAY).ravel()
    return F


def burnable(terrain):
    """Rock cannot burn. In CAL01 this matches the truth file's `burnable` column exactly."""
    return (terrain.sort_values("cell_id").land_cover.to_numpy() != "rock")
