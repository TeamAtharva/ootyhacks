"""PS1 pipeline: clean -> visible() -> physics prior + sensor features -> LGBM state belief -> spread forecast -> LGBM correction.
Leave-one-cutoff-out on CAL01 (honest: model never sees the cutoff it is scored on)."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.ndimage import maximum_filter, uniform_filter
from sklearn.metrics import average_precision_score as AP, roc_auc_score as ROC, brier_score_loss as BR
from sklearn.isotonic import IsotonicRegression
from stages import *
from prior import prior_state, prior_assim

SCALE, STAY = 0.5, 0.9
TARGETS = ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]

def build(scn, cutoff, th, wx, ter, ign, ign_cell):
    F = stage_a_features(th, scn, cutoff)
    pb, pa = prior_state(ign, ter, wx, scn, cutoff, ign_cell, SCALE, STAY)
    F["prior_b"], F["prior_a"] = pb.ravel(), pa.ravel()
    qb, qa = prior_assim(ign, ter, wx, th, scn, cutoff, ign_cell, SCALE, STAY, 0.6, 0.5, rad=2)
    F["asm_b"], F["asm_a"] = qb.ravel(), qa.ravel(); F["asm_b_nb"] = maximum_filter(qb, 3).ravel()
    for h in (3, 6): F[f"asm_new{h}"] = simulate(qb, qa, pair_probs(ign, ter, *wind_now(wx, scn, cutoff)), h, SCALE, STAY).ravel()
    F["prior_b_nb"] = maximum_filter(pb, 3).ravel(); F["prior_a_nb"] = uniform_filter(pa, 5).ravel()
    P = pair_probs(ign, ter, *wind_now(wx, scn, cutoff))
    for h in (3, 6):
        F[f"prior_new{h}"] = simulate(pb, pa, P, h, SCALE, STAY).ravel()
    return F, P, pb, pa

def feats_of(F): return [c for c in F.columns if c not in ("cell_id", "cutoff_step", "scenario_id") and c not in TARGETS + ["burnable"] and not c.startswith("new_aff")]

def fit(X, y): return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.04, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1).fit(X, y)

def main():
    th, wx, ter = clean_thermal(load("thermal_packets")), clean_weather(load("weather_packets")), clean_terrain(load("terrain"))
    truth = load("calibration_truth"); cuts = sorted(truth.cutoff_step.unique()); ign = ignition_model()
    B = {c: build("CAL01", c, th, wx, ter, ign, "C2015") for c in cuts}
    FA = pd.concat([B[c][0] for c in cuts]).merge(truth, on=["cell_id", "cutoff_step"])
    f1 = feats_of(FA); rows = []; PRED = []
    for c in cuts:
        tr, te = FA[FA.cutoff_step != c], FA[FA.cutoff_step == c].copy()
        # stage A: beliefs
        for t in ("burning_now", "affected_now"):
            te["bel_" + t] = fit(tr[f1], tr[t]).predict_proba(te[f1])[:, 1]
        tr = tr.copy()
        for t in ("burning_now", "affected_now"):  # out-of-fold beliefs for train rows (inner LOCO) to avoid optimism
            oof = np.zeros(len(tr))
            for c2 in tr.cutoff_step.unique():
                m = (tr.cutoff_step == c2).to_numpy(); oof[m] = fit(tr[~m][f1], tr[~m][t]).predict_proba(tr[m][f1])[:, 1]
            tr["bel_" + t] = oof
        # stage B: simulate from beliefs, then LGBM correction on forecasts
        for D in (tr, te):
            for cc in D.cutoff_step.unique():
                m = (D.cutoff_step == cc).to_numpy(); d = D[m].sort_values("cell_id")
                b = d.bel_burning_now.to_numpy().reshape(N, N); a = d.bel_affected_now.to_numpy().reshape(N, N)
                P = B[cc][1]
                for h in (3, 6):
                    s = simulate(b, a, P, h, SCALE, STAY).ravel()
                    D.loc[d.index if False else D.index[m][np.argsort(D[m].cell_id.to_numpy())], f"sim_new{h}"] = s
        f2 = f1 + ["bel_burning_now", "bel_affected_now", "sim_new3", "sim_new6"]
        for t in TARGETS:
            m = (te.burnable == 1)
            praw = None
            if t.startswith("new"): m &= (te.affected_now == 0)
            if t in ("burning_now", "affected_now"): p = te["bel_" + t]
            else:
                mt = (tr.burnable == 1) & (tr.affected_now == 0)
                p = fit(tr[mt][f2], tr[mt][t]).predict_proba(te[f2])[:, 1]
                trm = tr[mt]; oof = np.zeros(len(trm))
                for c2 in trm.cutoff_step.unique():
                    k = (trm.cutoff_step == c2).to_numpy(); oof[k] = fit(trm[~k][f2], trm[~k][t]).predict_proba(trm[k][f2])[:, 1]
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, trm[t]); praw = p; p = iso.transform(p)
            y = te[t]
            if t.startswith('new'): PRED.append(pd.DataFrame(dict(cutoff_step=c, cell_id=te.cell_id.to_numpy(), target=t, p=p, y=y.to_numpy(), ok=m.to_numpy())))
            naive = te["nb_r3"] if t != "affected_now" else te["nb_all"]
            h = t[-1]
            rows.append(dict(cutoff=c, target=t, brier=BR(y[m], p[m]), brier_raw=BR(y[m], praw[m]) if t.startswith('new') else np.nan, psum=float(np.sum(p[m])), ysum=float(y[m].sum()), pr=AP(y[m], p[m]), roc=ROC(y[m], p[m]), base=y[m].mean(),
                             naive_pr=AP(y[m], naive[m]), naive_roc=ROC(y[m], naive[m]),
                             prior_pr=AP(y[m], te["prior_new" + h][m] if t.startswith("new") else te["prior_b" if t == "burning_now" else "prior_a"][m])))
    pd.concat(PRED).to_csv("cal01_preds.csv", index=False)
    R = pd.DataFrame(rows); R.to_csv("cal01_results.csv", index=False)
    print(R.round(3).to_string()); print(R.groupby("target")[["brier","brier_raw","psum","ysum","pr", "naive_pr", "prior_pr", "roc", "naive_roc", "base"]].mean().round(3))

if __name__ == "__main__":
    main()
