"""M2 boost: adds state-estimate features (evidence time profile, cumulative strong counts, recency, distance to strong evidence, neighbour aggregates) and reruns the honest LOCO from m2_eval.run.
Run by hand: cd app/ps1 && python ../../docs/ps1_blackout/m2_ml_blend/m2_boost.py. Called by nothing. No duplicate: m2_eval.py only has spatial smoothing features, none from the evidence time series.
Reuses m2_eval.run (monkeypatching its add_feats) and prior.evidence(th, scn, cutoff)->E[cutoff+1,N,N]. Writes stdout only. User said (m01599): "make m1 and m2 the awsome period".
"""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import m2_eval as M
from scipy.ndimage import uniform_filter, maximum_filter, distance_transform_edt
from prior import evidence
from stages import load, clean_thermal, N

TH = clean_thermal(load("thermal_packets"))


def boost_feats(F, scn="CAL01"):
    F = F.sort_values(["cutoff_step", "cell_id"]).reset_index(drop=True)
    for c in F.cutoff_step.unique():
        m = (F.cutoff_step == c).to_numpy(); c = int(c); E = evidence(TH, scn, c)
        strong = E > 0.5
        cols = {}
        cols["ev_last1"] = E[c]
        cols["ev_max3"] = E[max(0, c - 2):c + 1].max(0)
        cols["ev_max6"] = E[max(0, c - 5):c + 1].max(0)
        cols["ev_max12"] = E[max(0, c - 11):c + 1].max(0)
        cols["ev_mean6"] = E[max(0, c - 5):c + 1].mean(0)
        cols["ev_cum_strong"] = strong.sum(0).astype(float)
        cols["ev_cum_sum"] = E.sum(0)
        last = (np.arange(c + 1)[:, None, None] * strong + (-1) * (~strong)).max(0)
        cols["ev_since_strong"] = np.where(last >= 0, c - last, 99).astype(float)
        any_s = strong[max(0, c - 5):c + 1].any(0)
        cols["ev_dist_recent"] = distance_transform_edt(~any_s) if any_s.any() else np.full((N, N), 99.0)
        ever = strong.any(0)
        cols["ev_dist_ever"] = distance_transform_edt(~ever) if ever.any() else np.full((N, N), 99.0)
        cols["ev_nb_max6_5"] = maximum_filter(cols["ev_max6"], 5)
        cols["ev_nb_mean6_9"] = uniform_filter(cols["ev_mean6"], 9)
        cols["ev_nb_cum_5"] = uniform_filter(cols["ev_cum_strong"], 5)
        cols["ev_trend"] = cols["ev_max3"] - E[max(0, c - 8):max(1, c - 5)].max(0)
        for k, v in cols.items(): F.loc[m, k] = np.asarray(v).ravel()
    return F


if __name__ == "__main__":
    M.add_feats = boost_feats
    M.run(M.make_fit(), extra=True, tag="boost feats base")
    M.run(M.make_fit(num_leaves=7, n_estimators=300), extra=True, tag="boost leaves7 n300")
    M.run(M.make_fit(seeds=(0, 1, 2, 3, 4), num_leaves=7, n_estimators=300), extra=True, tag="boost leaves7 bag5")
