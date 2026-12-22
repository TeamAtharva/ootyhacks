"""M2 experiments: LightGBM stage A/B + isotonic, LOCO on CAL01, with variants (seed bagging, params, extra features).
Run by hand: cd app/ps1 && python ../../docs/ps1_blackout/m2_ml_blend/m2_eval.py. Called by nothing else. No existing file serves this: app/ps1/pipeline.py main() is the fixed baseline; this copies its loop with a pluggable fit().
Reads CAL01 packets via stages.load(); writes only stdout. User said: "go m2".
"""
import sys, os, numpy as np, pandas as pd, lightgbm as lgb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "app", "ps1"))
from scipy.ndimage import maximum_filter, uniform_filter
from sklearn.metrics import average_precision_score as AP, brier_score_loss as BR
from sklearn.isotonic import IsotonicRegression
from stages import *
from pipeline import build, feats_of, TARGETS, SCALE, STAY

BASE = dict(n_estimators=200, learning_rate=0.04, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=8)


def make_fit(seeds=(0,), **kw):
    p = {**BASE, **kw}
    def fit(X, y):
        ms = [lgb.LGBMClassifier(random_state=s, **p).fit(X, y) for s in seeds]
        class Bag:
            def predict_proba(self, X): return np.mean([m.predict_proba(X) for m in ms], 0)
        return Bag()
    return fit


def add_feats(F):
    """extra spatial features from existing columns (cell_id order == row order within cutoff)"""
    F = F.sort_values(["cutoff_step", "cell_id"]).reset_index(drop=True)
    for c in F.cutoff_step.unique():
        m = (F.cutoff_step == c).to_numpy()
        for col in ("asm_b", "asm_a", "prior_new3"):
            g = F.loc[m, col].to_numpy().reshape(N, N)
            F.loc[m, col + "_u5"] = uniform_filter(g, 5).ravel()
            F.loc[m, col + "_u9"] = uniform_filter(g, 9).ravel()
        g = F.loc[m, "asm_a"].to_numpy().reshape(N, N)
        F.loc[m, "asm_a_max9"] = maximum_filter(g, 9).ravel()
    return F


def run(fit, extra=False, tag=""):
    th, wx, ter = clean_thermal(load("thermal_packets")), clean_weather(load("weather_packets")), clean_terrain(load("terrain"))
    truth = load("calibration_truth"); cuts = sorted(truth.cutoff_step.unique()); ign = ignition_model()
    if not hasattr(run, "B"): run.B = {c: build("CAL01", c, th, wx, ter, ign, "C2015") for c in cuts}
    B = run.B
    FA = pd.concat([B[c][0] for c in cuts]).merge(truth, on=["cell_id", "cutoff_step"])
    if extra: FA = add_feats(FA)
    f1 = feats_of(FA); res = {t: [] for t in TARGETS}; bri = {t: [] for t in TARGETS[2:]}
    for c in cuts:
        tr, te = FA[FA.cutoff_step != c].copy(), FA[FA.cutoff_step == c].copy()
        for t in ("burning_now", "affected_now"):
            te["bel_" + t] = fit(tr[f1], tr[t]).predict_proba(te[f1])[:, 1]
            oof = np.zeros(len(tr))
            for c2 in tr.cutoff_step.unique():
                m = (tr.cutoff_step == c2).to_numpy(); oof[m] = fit(tr[~m][f1], tr[~m][t]).predict_proba(tr[m][f1])[:, 1]
            tr["bel_" + t] = oof
        tr = tr.sort_values(["cutoff_step", "cell_id"]).reset_index(drop=True)
        te = te.sort_values(["cutoff_step", "cell_id"]).reset_index(drop=True)
        for D in (tr, te):
            for cc in D.cutoff_step.unique():
                m = (D.cutoff_step == cc).to_numpy(); d = D[m]
                b = d.bel_burning_now.to_numpy().reshape(N, N); a = d.bel_affected_now.to_numpy().reshape(N, N)
                for h in (3, 6): D.loc[m, f"sim_new{h}"] = simulate(b, a, B[cc][1], h, SCALE, STAY).ravel()
        f2 = f1 + ["bel_burning_now", "bel_affected_now", "sim_new3", "sim_new6"]
        for t in TARGETS:
            m = (te.burnable == 1)
            if t.startswith("new"): m &= (te.affected_now == 0)
            if t in ("burning_now", "affected_now"): p = te["bel_" + t].to_numpy()
            else:
                mt = (tr.burnable == 1) & (tr.affected_now == 0); trm = tr[mt]
                p = fit(trm[f2], trm[t]).predict_proba(te[f2])[:, 1]; oof = np.zeros(len(trm))
                for c2 in trm.cutoff_step.unique():
                    k = (trm.cutoff_step == c2).to_numpy(); oof[k] = fit(trm[~k][f2], trm[~k][t]).predict_proba(trm[k][f2])[:, 1]
                p = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, trm[t]).transform(p)
                bri[t].append(BR(te[t][m], p[m.to_numpy()]))
            res[t].append(AP(te[t][m], np.asarray(p)[m.to_numpy()]))
    out = {t: round(float(np.mean(v)), 3) for t, v in res.items()}
    print(f"{tag:34s}", out, "brier", {t: round(float(np.mean(v)), 3) for t, v in bri.items()}, flush=True)
    return out


if __name__ == "__main__":
    run(make_fit(), tag="baseline (seed0)")
    run(make_fit(seeds=(0, 1, 2, 3, 4)), tag="bag5")
    run(make_fit(), extra=True, tag="extra feats")
    run(make_fit(num_leaves=7, n_estimators=300), tag="leaves7 n300")
    run(make_fit(num_leaves=31, min_child_samples=30), tag="leaves31 mcs30")
    run(make_fit(n_estimators=400, learning_rate=0.02), tag="n400 lr.02")
    run(make_fit(reg_lambda=5.0, min_child_samples=40), tag="reg5 mcs40")
