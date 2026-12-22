"""M2 robustness test on blend v2: corrupt CAL01 thermal packets, rerun honest LOCO, compare mean PR to the clean run (.450/.522/.666).
Run by hand: cd app/ps1 && python ../../docs/ps1_blackout/m2_ml_blend/m2_robust.py [level]   level 1 = robust.py corruption (30% lost, 15% dup, 10% garbage), level 2 = heavy (50/30/25).
Called by nothing. Reads thermal_packets (scenario_id,packet_id,source_id,cell_id,event_step,available_step,thermal_value,thermal_unit,quality_hint); writes stdout only.
No duplicate: app/ps1/robust.py corrupts the old LGBM pipeline only; this patches stages.clean_thermal BEFORE m2_eval/m2_boost import it.
User said: "okok do whatever is best i should get best results and win havvakthon dont say u cant i brainstromed for this pipeline i wamt it to be best".
"""
import sys, os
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
import m2_eval as M, m2_boost as B, m2_blend as BL
M.add_feats = B.boost_feats
print("corruption (lose, dup, garbage):", LV, flush=True)
M.run(BL.make_blend(), extra=True, tag=f"blend v2 CORRUPTED {LV}")
