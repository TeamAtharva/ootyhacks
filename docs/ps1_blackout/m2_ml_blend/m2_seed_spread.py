"""Seed spread of the FINAL model (blend v2 + 30% aug CNN) on clean CAL01 LOCO: shifts LightGBM bag seeds and CNN torch seeds by an offset.
Run by hand: cd app/ps1 && python ../../docs/ps1_blackout/m2_ml_blend/m2_seed_spread.py <offset> > ../../docs/ps1_blackout/logs/seed_spread_<offset>.log. Linked from FINAL_WORKFLOW_PLAN.md (seed spread item). Called by nothing.
No duplicate: m2_cnn_aug.py runs one fixed seed set (offset 0); this repeats it with other seeds to show variance. ExtraTrees seed stays 0 (not varied).
Reads thermal/weather/terrain/calibration_truth via m2_cnn_blend.main; writes stdout only.
User said: "keep runnign one after another choose the best thing u can choose we need to win thehackathon stick to the md file ok?"
"""
import functools, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "app", "ps1"))
import torch
import m2_cnn as C, m2_cnn_blend as CB, m2_blend as BL
off = int(sys.argv[1]) if len(sys.argv) > 1 else 1
_ms = torch.manual_seed
torch.manual_seed = lambda s: _ms(s + 100 * off)
_mk = BL.make_blend
BL.make_blend = lambda *a, **k: _mk(*a, **{**k, "seeds": tuple(range(10 * off, 10 * off + 5))})
C.train_predict = functools.partial(C.train_predict, aug=True, steps=600)
print("seed offset", off, flush=True)
CB.main()
