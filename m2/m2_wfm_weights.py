"""Wildfire-FM zero-shot (via mm/wfm_adapter.py) instead of M1; same metric. Score router weight of M1 (physics) mixed into M2 blend, CAL01 leave-one-cutoff-out. Rank-average, same metric as m2_cnn_blend.py.
Run: cd app/ps1 && python ../../m2/m2_router_weights.py. Linked from FINAL_WORKFLOW_PLAN.md run 2 follow-up. Prints stdout only."""
import sys, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "app", "ps1"))
import m2_boost as B, m2_blend as BL, m2_cnn as C
from m2_cnn_blend import blend_preds
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as AP
from stages import load, clean_thermal, clean_weather, clean_terrain, ignition_model, pair_probs, wind_now, simulate, N
from pipeline import build, feats_of, SCALE, STAY
from prior import prior_state
from mm.wfm_adapter import score as wfm_score
th, wx, ter = clean_thermal(load("thermal_packets")), clean_weather(load("weather_packets")), clean_terrain(load("terrain"))
truth = load("calibration_truth"); cuts = sorted(truth.cutoff_step.unique()); ign = ignition_model()
Bd = {c: build("CAL01", c, th, wx, ter, ign, "C2015") for c in cuts}
FA = pd.concat([Bd[c][0] for c in cuts]).merge(truth, on=["cell_id", "cutoff_step"])
FA = B.boost_feats(FA); f1 = feats_of(FA); cols = [c for c in f1 if FA[c].dtype != object]; FA[cols] = FA[cols].astype(float).fillna(0)
fit = BL.make_blend(); W = (0, .1, .2, .3, .5, 1.0); H = ("new_affected_3", "new_affected_6"); res = {(h, w): [] for h in H for w in W}
for c in cuts:
    pb, te = blend_preds(fit, FA, Bd, c, f1)
    pf = wfm_score(wx, ter, "CAL01", c).ravel()
    pbm, pam = prior_state(ign, ter, wx, "CAL01", c, "C2015", SCALE, STAY); P = pair_probs(ign, ter, *wind_now(wx, "CAL01", c))
    for h, k in zip(H, (3, 6)):
        m1 = pf
        d = te; msk = ((d.burnable == 1) & (d.affected_now == 0)).to_numpy(); y = d[h].to_numpy()[msk]
        a = np.asarray(pb[h])[msk]; b = m1[msk]; ra, rb = rankdata(a) / len(a), rankdata(b) / len(b)
        for w in W: res[(h, w)].append(AP(y, (1 - w) * ra + w * rb))
    print(c, "done", flush=True)
for w in W: print("w_M1", w, {h: round(float(np.mean(res[(h, w)])), 3) for h in H})
