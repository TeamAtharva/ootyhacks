import itertools, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from stages import *

th, wx, ter = clean_thermal(load("thermal_packets")), clean_weather(load("weather_packets")), clean_terrain(load("terrain"))
truth = load("calibration_truth"); cuts = sorted(truth.cutoff_step.unique())
FA = pd.concat([stage_a_features(th, "CAL01", c) for c in cuts]).merge(truth, on=["cell_id", "cutoff_step"])
feats = [c for c in FA.columns if c.startswith(("DRONE", "SAT", "GROUND", "nb_"))]
ign = ignition_model()
pw = {c: pair_probs(ign, ter, *wind_now(wx, "CAL01", c)) for c in cuts}

# stage A out-of-fold beliefs (leave-one-cutoff-out)
bel = {}
for c in cuts:
    tr, te = FA[FA.cutoff_step != c], FA[FA.cutoff_step == c]
    mb = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, verbose=-1).fit(tr[feats], tr.burning_now)
    ma = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, verbose=-1).fit(tr[feats], tr.affected_now)
    bel[c] = (mb.predict_proba(te[feats])[:, 1].reshape(N, N), ma.predict_proba(te[feats])[:, 1].reshape(N, N))
    print(f"stage A cutoff {c}: burning PR-AUC {average_precision_score(te.burning_now, bel[c][0].ravel()):.3f} | affected PR-AUC {average_precision_score(te.affected_now, bel[c][1].ravel()):.3f}")

def evaluate(scale, stay, verbose=False):
    out = []
    for c in cuts:
        T = FA[FA.cutoff_step == c]; m = ((T.burnable == 1) & (T.affected_now == 0)).to_numpy()
        b0, a0 = bel[c]
        for steps, tgt in ((3, "new_affected_3"), (6, "new_affected_6")):
            s = simulate(b0, a0, pw[c], steps, scale, stay).ravel()[m]
            y = T[tgt].to_numpy()[m]
            out.append((c, tgt, average_precision_score(y, s), roc_auc_score(y, s)))
    return pd.DataFrame(out, columns=["cutoff", "target", "pr", "roc"])

best = None
for scale, stay in itertools.product([0.5, 1, 2, 4], [0.5, 0.8, 0.95]):
    r = evaluate(scale, stay); print(f"scale {scale} stay {stay}: PR {r.pr.mean():.3f} ROC {r.roc.mean():.3f}")
    if best is None or r.pr.mean() > best[0]: best = (r.pr.mean(), scale, stay)
print("best", best); print(evaluate(best[1], best[2]).round(3).to_string())
