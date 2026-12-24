"""CAL01 leave-one-cutoff-out gate for the Wildfire-FM synthetic transfer experiment.

Same protocol as docs/ps1_blackout/m2_ml_blend/m2_wfm_weights.py: rank-average of the
frozen M2 blend and Wildfire-FM score, weights (0,.1,.2,.3,.5,1). External comparator
evidence only; never PS1 100 m / 10 min evidence and never wired into replay.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as AP

ROOT = Path(__file__).resolve().parents[3]
PS1 = ROOT / "app" / "ps1"
BLEND = ROOT / "docs" / "ps1_blackout" / "m2_ml_blend"
for p in (str(BLEND), str(PS1)):
    if p not in sys.path:
        sys.path.insert(0, p)

import m2_boost as B
import m2_blend as BL
import m2_cnn as C  # noqa: F401 (same imports as m2_wfm_weights.py)
from m2_cnn_blend import blend_preds
from stages import load, clean_thermal, clean_weather, clean_terrain, ignition_model, N
from pipeline import build, feats_of
from mm import wfm_adapter as W
from . import build_input_with_fire
from modeling_unet import UNetSmallFlex

WEIGHTS = (0, .1, .2, .3, .5, 1.0)
HEADS = ("new_affected_3", "new_affected_6")


@torch.no_grad()
def ft_score(models, x, device):
    xt = torch.from_numpy(x)[None].to(device)
    probs = [torch.sigmoid(m(xt.to(device))).cpu().numpy()[0, 0] for m in models]
    return np.mean(probs, axis=0)


def load_ft(out_dir: Path, device):
    models = []
    meta = []
    for seed in (1, 7, 42, 99, 123):
        ck = torch.load(out_dir / f"seed_{seed}" / "best.pt", map_location="cpu")
        m = UNetSmallFlex(in_ch=16, base=32, dropout=0.1, norm_type="group", norm_groups=8,
                          use_aux_spatial_head=True)
        m.load_state_dict(ck["model"])
        m.to(device).eval()
        models.append(m)
        meta.append({"seed": seed, "epoch": ck.get("epoch"), "val": ck.get("val")})
    return models, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs" / "vision" / "wildfire_fm_eval.json"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    started = time.perf_counter()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else (args.device if args.device != "auto" else "cpu"))
    ft_dir = Path(args.ft_dir)
    ft_models, ft_meta = load_ft(ft_dir, device)
    train_summary = json.loads((ft_dir / "train_summary.json").read_text(encoding="utf-8"))

    th = clean_thermal(load("thermal_packets"))
    wx = clean_weather(load("weather_packets"))
    ter = clean_terrain(load("terrain"))
    truth = load("calibration_truth")
    cuts = sorted(truth.cutoff_step.unique())
    ign = ignition_model()
    Bd = {c: build("CAL01", c, th, wx, ter, ign, "C2015") for c in cuts}
    FA = pd.concat([Bd[c][0] for c in cuts]).merge(truth, on=["cell_id", "cutoff_step"])
    FA = B.boost_feats(FA)
    f1 = feats_of(FA)
    cols = [c for c in f1 if FA[c].dtype != object]
    FA[cols] = FA[cols].astype(float).fillna(0)
    fit = BL.make_blend()

    res = {"zero_shot": {(h, w): [] for h in HEADS for w in WEIGHTS},
           "fine_tuned": {(h, w): [] for h in HEADS for w in WEIGHTS}}
    per_cutoff = {}
    for c in cuts:
        pb, te = blend_preds(fit, FA, Bd, c, f1)
        p_zero = W.score(wx, ter, "CAL01", c).ravel()
        x_ft = build_input_with_fire(wx, ter, "CAL01", c, th)
        p_ft = ft_score(ft_models, x_ft, device).ravel()
        d = te
        msk = ((d.burnable == 1) & (d.affected_now == 0)).to_numpy()
        row = {"zero_shot_alone": {}, "fine_tuned_alone": {}, "weights": {}}
        for h in HEADS:
            y = d[h].to_numpy()[msk]
            row["zero_shot_alone"][h] = round(float(AP(y, p_zero[msk])), 6)
            row["fine_tuned_alone"][h] = round(float(AP(y, p_ft[msk])), 6)
            a = np.asarray(pb[h])[msk]
            ra = rankdata(a) / len(a)
            for tag, b_all in (("zero_shot", p_zero), ("fine_tuned", p_ft)):
                b = b_all[msk]
                rb = rankdata(b) / len(b)
                row["weights"].setdefault(tag, {})
                for w in WEIGHTS:
                    v = float(AP(y, (1 - w) * ra + w * rb))
                    res[tag][(h, w)].append(v)
                    row["weights"][tag][f"{h}@w{w}"] = round(v, 6)
        per_cutoff[str(int(c))] = row
        print(c, "done", flush=True)

    def table(tag):
        return {str(w): {h: round(float(np.mean(res[tag][(h, w)])), 6) for h in HEADS} for w in WEIGHTS}

    zero_table, ft_table = table("zero_shot"), table("fine_tuned")
    base3, base6 = zero_table["0"]["new_affected_3"], zero_table["0"]["new_affected_6"]
    best_ft = {h: max(ft_table[str(w)][h] for w in WEIGHTS) for h in HEADS}
    deltas = {h: round(best_ft[h] - (base3 if h == "new_affected_3" else base6), 6) for h in HEADS}
    evidence = {
        "label": "External California-trained 5 km / 12 h comparator; not PS1 100 m / 10 min evidence",
        "scope_labels": {
            "external_comparator": True,
            "california_trained_5km_12h": True,
            "not_ps1_100m_10min_evidence": True,
            "cal01_one_fire_used_for_tuning": True,
            "cal01_used_for_training_or_selection": False,
            "not_wired_into_replay": True,
            "synthetic_training_only": True,
        },
        "command": " ".join(sys.argv),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "library_versions": {k: version(k) for k in ("numpy", "pandas", "scipy", "scikit-learn") if _has(k)},
        "runtime_seconds": None,
        "protocol": "CAL01 leave-one-cutoff-out rank-average with M2 blend, same as m2_wfm_weights.py",
        "weights_swept": list(WEIGHTS),
        "before_zero_shot": zero_table,
        "after_fine_tuned": ft_table,
        "per_cutoff": per_cutoff,
        "best_fine_tuned": best_ft,
        "gain_vs_w0_zero_shot": deltas,
        "promotion_bar": 0.02,
        "gate_passed": bool(deltas["new_affected_3"] >= 0.02 or deltas["new_affected_6"] >= 0.02),
        "training": train_summary,
        "fine_tuned_checkpoints": ft_meta,
        "weights_location": str(ft_dir),
        "weights_committed": False,
    }
    evidence["runtime_seconds"] = round(time.perf_counter() - started, 3)
    out = Path(args.out)
    out.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("before zero-shot:", json.dumps(zero_table))
    print("after fine-tuned:", json.dumps(ft_table))
    print("gains:", json.dumps(deltas), "gate_passed=", evidence["gate_passed"])


def _has(name):
    try:
        version(name)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
