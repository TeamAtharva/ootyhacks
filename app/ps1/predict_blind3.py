"""predict_blind3: predict_blind2 flow (blend v2 + boost) plus 30% augmented U-Net CNN for new_affected_3/6. Writes blind_predictions_v3.csv.
Run by hand: cd app/ps1 && python predict_blind3.py. Called by nothing. No duplicate: predict_blind2.py has no CNN; this adds it (CAL01 LOCO: new3 .522->.547, new6 .666->.698 at w=.3).
Reads CAL01 truth + BLIND thermal/weather/terrain via pipeline.load; same output columns as v2.
CNN prob is quantile-mapped onto the blend's per-(scenario,cutoff) distribution, then p = 0.7*p_blend + 0.3*p_cnn_mapped (keeps totals of the calibrated blend).
User said: "okok do whatever is best i should get best results and win havvakthon" (plan run 6).
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "../../docs/ps1_blackout/m2_ml_blend")
from pipeline import *
import m2_boost as MB, m2_blend as BL, m2_cnn as C
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import QuantileTransformer

W_CNN = 0.3
fit = BL.make_blend()


def main():
    th, wx, ter = clean_thermal(load("thermal_packets")), clean_weather(load("weather_packets")), clean_terrain(load("terrain"))
    truth = load("calibration_truth"); cuts = sorted(truth.cutoff_step.unique()); ign = ignition_model()
    cat = load("scenario_catalog").set_index("scenario_id")
    B = {c: build("CAL01", c, th, wx, ter, ign, "C2015") for c in cuts}
    FA = MB.boost_feats(pd.concat([B[c][0] for c in cuts]), "CAL01").merge(truth, on=["cell_id", "cutoff_step"]); f1 = feats_of(FA)
    ma = {t: fit(FA[f1], FA[t]) for t in ("burning_now", "affected_now")}
    tr = FA.copy()
    for t in ("burning_now", "affected_now"):
        oof = np.zeros(len(tr))
        for c2 in cuts:
            m = (tr.cutoff_step == c2).to_numpy(); oof[m] = fit(tr[~m][f1], tr[~m][t]).predict_proba(tr[m][f1])[:, 1]
        tr["bel_" + t] = oof

    def sim_cols(D, Pmap):
        for cc in D.cutoff_step.unique():
            idx = D.index[(D.cutoff_step == cc).to_numpy()]; d = D.loc[idx].sort_values("cell_id")
            b = d.bel_burning_now.to_numpy().reshape(N, N); a = d.bel_affected_now.to_numpy().reshape(N, N)
            for h in (3, 6): D.loc[d.index, f"sim_new{h}"] = simulate(b, a, Pmap[cc], h, SCALE, STAY).ravel()

    sim_cols(tr, {c: B[c][1] for c in cuts})
    f2 = f1 + ["bel_burning_now", "bel_affected_now", "sim_new3", "sim_new6"]
    mt = (tr.burnable == 1) & (tr.affected_now == 0)
    mb = {t: fit(tr[mt][f2], tr[mt][t]) for t in ("new_affected_3", "new_affected_6")}
    iso = {}
    for t in mb:
        trm = tr[mt]; oof = np.zeros(len(trm))
        for c2 in cuts:
            k = (trm.cutoff_step == c2).to_numpy(); oof[k] = fit(trm[~k][f2], trm[~k][t]).predict_proba(trm[k][f2])[:, 1]
        iso[t] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, trm[t])

    # CNN on all 5 CAL01 frames, augmented, 600 steps, same recipe as m2_cnn_aug (LOCO-validated)
    cols = [c for c in f1 if FA[c].dtype != object]
    FA[cols] = FA[cols].astype(float).fillna(0)
    X, Y, M = C.frames(FA, cols)
    qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=10**9).fit(np.concatenate([X[k].reshape(len(cols), -1).T for k in cuts]))
    nz = lambda a: qt.transform(a.reshape(len(cols), -1).T).T.reshape(len(cols), N, N).astype(np.float32)
    Xtr = [nz(X[k]) for k in cuts]; Ytr = [Y[k] for k in cuts]; Mtr = [M[k] for k in cuts]

    out = []
    for scn in cat.index[cat.split == "blind"]:
        Bs = {c: build(scn, c, th, wx, ter, ign, cat.loc[scn, "initial_ignition_cell"]) for c in cuts}
        D = MB.boost_feats(pd.concat([Bs[c][0] for c in cuts]), scn).reset_index(drop=True)
        for t in ("burning_now", "affected_now"): D["bel_" + t] = ma[t].predict_proba(D[f1])[:, 1]
        sim_cols(D, {c: Bs[c][1] for c in cuts})
        for t in mb: D["p_" + t] = iso[t].transform(mb[t].predict_proba(D[f2])[:, 1])
        for c in cuts:
            d = D[D.cutoff_step == c].sort_values("cell_id")
            xe = d[cols].astype(float).fillna(0).to_numpy(dtype=np.float32).T.reshape(len(cols), N, N)
            P = C.train_predict(Xtr, Ytr, Mtr, nz(xe), aug=True, steps=600)
            for i, t in ((1, "new_affected_3"), (2, "new_affected_6")):
                pc = P[i].ravel(); pb = d["p_" + t].to_numpy()
                mapped = np.sort(pb)[np.argsort(np.argsort(pc))]  # quantile-map CNN onto blend distribution
                D.loc[d.index, "p_" + t] = (1 - W_CNN) * pb + W_CNN * mapped
            print(scn, c, "cnn done", flush=True)
        for t in mb: D["p_" + t] *= (1 - D["bel_affected_now"])
        D["scenario_id"] = scn
        out.append(D[["scenario_id", "cutoff_step", "cell_id", "bel_burning_now", "bel_affected_now", "p_new_affected_3", "p_new_affected_6"]])
    O = pd.concat(out); O.to_csv("blind_predictions_v3.csv", index=False)
    print(O.groupby(["scenario_id", "cutoff_step"])[["bel_burning_now", "bel_affected_now", "p_new_affected_3", "p_new_affected_6"]].sum().round(1))
    print(truth.groupby("cutoff_step")[["burning_now", "affected_now", "new_affected_3", "new_affected_6"]].sum())


if __name__ == "__main__":
    main()
