"""M2 CNN+blend ensemble test: honest LOCO on CAL01, rank-averages the blend v2 probabilities (m2_eval.run logic) with the U-Net (m2_cnn.train_predict).
Run by hand: cd app/ps1 && python ../../docs/ps1_blackout/m2_ml_blend/m2_cnn_blend.py. Called by nothing. Writes stdout only.
No duplicate: m2_eval.run returns only mean PR, m2_cnn.py has CNN alone; neither combines predictions per cutoff.
Data: same CAL01 frames as m2_cnn (columns cell_id, cutoff_step, burnable, affected_now, burning_now, new_affected_3/6 + features; cell_id 0..4095 row-major 64x64).
User said: "make it better" / "goo yeaaa" (improve CNN baseline / CNN+blend ensemble; join only if > +.02 PR).
"""
import sys, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "app", "ps1"))
import m2_boost as B, m2_blend as BL, m2_cnn as C
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as AP
from sklearn.preprocessing import QuantileTransformer
from stages import load, clean_thermal, clean_weather, clean_terrain, ignition_model, simulate, N
from pipeline import build, feats_of, SCALE, STAY

HEADS = C.HEADS


def blend_preds(fit, FA, Bd, te_cut, f1):
    tr, te = FA[FA.cutoff_step != te_cut].copy(), FA[FA.cutoff_step == te_cut].copy()
    for t in ("burning_now", "affected_now"):
        te["bel_" + t] = fit(tr[f1], tr[t]).predict_proba(te[f1])[:, 1]
        oof = np.zeros(len(tr))
        for c2 in tr.cutoff_step.unique():
            m = (tr.cutoff_step == c2).to_numpy(); oof[m] = fit(tr[~m][f1], tr[~m][t]).predict_proba(tr[m][f1])[:, 1]
        tr["bel_" + t] = oof
    tr = tr.sort_values(["cutoff_step", "cell_id"]).reset_index(drop=True); te = te.sort_values(["cutoff_step", "cell_id"]).reset_index(drop=True)
    for D in (tr, te):
        for cc in D.cutoff_step.unique():
            m = (D.cutoff_step == cc).to_numpy(); d = D[m]
            b = d.bel_burning_now.to_numpy().reshape(N, N); a = d.bel_affected_now.to_numpy().reshape(N, N)
            for h in (3, 6): D.loc[m, f"sim_new{h}"] = simulate(b, a, Bd[cc][1], h, SCALE, STAY).ravel()
    f2 = f1 + ["bel_burning_now", "bel_affected_now", "sim_new3", "sim_new6"]
    out = {"burning_now": te["bel_burning_now"].to_numpy()}
    mt = (tr.burnable == 1) & (tr.affected_now == 0); trm = tr[mt]
    for t in HEADS[1:]:
        p = fit(trm[f2], trm[t]).predict_proba(te[f2])[:, 1]; oof = np.zeros(len(trm))
        for c2 in trm.cutoff_step.unique():
            k = (trm.cutoff_step == c2).to_numpy(); oof[k] = fit(trm[~k][f2], trm[~k][t]).predict_proba(trm[k][f2])[:, 1]
        out[t] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, trm[t]).transform(p)
    return out, te


def main():
    th, wx, ter = clean_thermal(load("thermal_packets")), clean_weather(load("weather_packets")), clean_terrain(load("terrain"))
    truth = load("calibration_truth"); cuts = sorted(truth.cutoff_step.unique()); ign = ignition_model()
    Bd = {c: build("CAL01", c, th, wx, ter, ign, "C2015") for c in cuts}
    FA = pd.concat([Bd[c][0] for c in cuts]).merge(truth, on=["cell_id", "cutoff_step"])
    FA = B.boost_feats(FA); f1 = feats_of(FA)
    cols = [c for c in f1 if FA[c].dtype != object]; FA[cols] = FA[cols].astype(float).fillna(0)
    X, Y, M = C.frames(FA, cols); fit = BL.make_blend()
    W = (0.0, 0.3, 0.5, 0.7, 1.0); res = {(h, w): [] for h in HEADS for w in W}
    for c in cuts:
        pb, te = blend_preds(fit, FA, Bd, c, f1)
        tr = [k for k in cuts if k != c]
        qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=10**9).fit(np.concatenate([X[k].reshape(len(cols), -1).T for k in tr]))
        nz = lambda a: qt.transform(a.reshape(len(cols), -1).T).T.reshape(len(cols), N, N).astype(np.float32)
        P = C.train_predict([nz(X[k]) for k in tr], [Y[k] for k in tr], [M[k] for k in tr], nz(X[c]))
        for i, h in enumerate(HEADS):
            m = (M[c][i] > 0).ravel(); y = Y[c][i].ravel()[m]; a = np.asarray(pb[h])[m]; b = P[i].ravel()[m]
            ra, rb = rankdata(a) / len(a), rankdata(b) / len(b)
            for w in W: res[(h, w)].append(AP(y, (1 - w) * ra + w * rb))
        print(c, "done", flush=True)
    for w in W: print("w_cnn", w, {h: round(float(np.mean(res[(h, w)])), 3) for h in HEADS})
    print("ref blend v2 .450/.522/.666 (burning/new3/new6)")


if __name__ == "__main__":
    main()
