"""Robustness of the FINAL shipped model (blend v2 + 30% augmented U-Net CNN) on corrupted CAL01 thermal packets, honest LOCO.
Run by hand: cd app/ps1 && python ../../docs/ps1_blackout/m2_ml_blend/m2_robust_final.py [level] > ../../docs/ps1_blackout/logs/robust_final_l<level>.log. Linked from FINAL_WORKFLOW_PLAN.md (robustness rerun on final blend).
No duplicate: m2_robust.py corrupts blend v2 only (no CNN); m2_cnn_aug.py runs the final blend on clean data only. This combines both.
Reads thermal_packets (scenario_id,packet_id,source_id,cell_id,event_step,available_step,thermal_value,thermal_unit,quality_hint); writes stdout only.
Level 1 = 30% lost/15% dup/10% garbage; level 2 = 50/30/25. The w_cnn=0.3 row is the shipped model.
User said: "keep runnign one after another choose the best thing u can choose we need to win thehackathon stick to the md file ok?"
"""
import functools, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "app", "ps1"))
import numpy as np, pandas as pd
import stages
LV = {1: (0.30, 0.15, 0.10), 2: (0.50, 0.30, 0.25)}[int(sys.argv[1]) if len(sys.argv) > 1 else 1]
orig = stages.clean_thermal


def corrupt(df, seed=0):
    lose, dup, garb = LV
    r = np.random.default_rng(seed); d = df.copy()
    d = d[r.random(len(d)) > lose]
    d = pd.concat([d, d.sample(frac=dup, random_state=1)])
    j = r.random(len(d)) < garb; d.loc[j, "thermal_value"] = r.random(j.sum())
    return d


stages.clean_thermal = lambda df: corrupt(orig(df))
import m2_cnn as C, m2_cnn_blend as CB
CB.clean_thermal = stages.clean_thermal  # m2_cnn_blend imported the name directly
C.train_predict = functools.partial(C.train_predict, aug=True, steps=600)
print("corruption (lose, dup, garbage):", LV, flush=True)
CB.main()
