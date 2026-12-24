"""Predeclared bounded Wildfire-FM fine-tune on PS1 synthetic fires.

Never reads calibration_truth/CAL01. Uses the shared terrain and BLIND01 weather only.
Run from repository root (see docs/vision/WILDFIRE_FM_RESEARCH.md section 7):
  python -m app.vision.wildfire_fm.train --data data/ps1 --out-dir <temp dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score as AP

ROOT = Path(__file__).resolve().parents[3]
PS1 = ROOT / "app" / "ps1"
if str(PS1) not in sys.path:
    sys.path.insert(0, str(PS1))

import clean
import synthetic
from . import FIRE_STATE_CHANNEL, build_input_with_fire
from mm import wfm_adapter as W
from modeling_unet import UNetSmallFlex

SEEDS = (1, 7, 42, 99, 123)
TRAIN_IDS = tuple(range(100, 108))
VAL_IDS = tuple(range(108, 110))
TARGET = "new_affected_6"


def build_tables(data_dir: Path) -> dict:
    tables = clean.read_tables(data_dir)
    # Never use CAL01 rows anywhere in synthetic generation/training/selection.
    for key in ("weather_packets", "thermal_packets", "checkpoints", "scenario_catalog"):
        tables[key] = tables[key][tables[key]["scenario_id"] == "BLIND01"].copy()
    return tables


def generate_synthetic(tables: dict, ids: tuple[int, ...]) -> tuple[dict, pd.DataFrame, dict]:
    history = tables["historical_transitions"]
    rule = synthetic.fit_spread_rule(history, sorted(history.scenario_id.unique())[::5])
    rows = []
    names = []
    for i in ids:
        name = f"SYN{i:03d}"
        names.append(name)
        synthetic.add_fire(tables, rows, rule, name, 1000 + i, cutoffs=synthetic.CUTOFFS)
    truth = pd.concat(rows, ignore_index=True)
    return tables, truth, {"names": names, "rule": {k: v for k, v in rule.items() if k != "model"}}


def snapshots(tables: dict, truth: pd.DataFrame, names: list[str]):
    xs, y6s, y3s, masks, keys = [], [], [], [], []
    for name in names:
        for step in synthetic.CUTOFFS:
            snap = clean.build_snapshot(tables, name, step)
            x = build_input_with_fire(snap["weather"], snap["terrain"], name, step, snap["thermal"])
            t = truth[(truth.scenario_id == name) & (truth.cutoff_step == step)].sort_values("cell_id")
            if len(t) != 64 * 64:
                raise ValueError("truth grid mismatch")
            m = ((t.burnable == 1) & (t.affected_now == 0)).to_numpy().reshape(64, 64)
            xs.append(x)
            y6s.append(t["new_affected_6"].to_numpy().astype(np.float32).reshape(1, 64, 64))
            y3s.append(t["new_affected_3"].to_numpy().astype(np.float32).reshape(1, 64, 64))
            masks.append(m)
            keys.append((name, int(step)))
    return (torch.as_tensor(np.stack(xs), dtype=torch.float32),
            torch.as_tensor(np.stack(y6s), dtype=torch.float32),
            torch.as_tensor(np.stack(y3s), dtype=torch.float32),
            torch.as_tensor(np.stack(masks), dtype=torch.bool), keys)


@torch.no_grad()
def predict_logits(model, x, device, batch=8):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(model(x[i:i + batch].to(device)).float().cpu())
    return torch.cat(out)


def selection_score(model, x, y3, y6, mask, keys, device) -> dict:
    p = torch.sigmoid(predict_logits(model, x, device))[:, 0].numpy()
    fires = sorted({k[0] for k in keys})
    per_target = {}
    for target, y in (("new_affected_3", y3), ("new_affected_6", y6)):
        vals = []
        yy = y[:, 0].numpy()
        mm = mask.numpy()
        for fire in fires:
            idx = [i for i, k in enumerate(keys) if k[0] == fire]
            a = np.concatenate([yy[i][mm[i]] for i in idx])
            b = np.concatenate([p[i][mm[i]] for i in idx])
            if 0 < a.sum() < len(a):
                vals.append(float(AP(a, b)))
        per_target[target] = float(np.mean(vals)) if vals else None
    valid = [v for v in per_target.values() if v is not None]
    return {"selection_score": float(np.mean(valid)) if valid else 0.0, **per_target}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "ps1"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    started = time.perf_counter()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else (args.device if args.device != "auto" else "cpu"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = build_tables(Path(args.data))
    tables, truth, train_info = generate_synthetic(tables, TRAIN_IDS + VAL_IDS)
    train_names = [f"SYN{i:03d}" for i in TRAIN_IDS]
    val_names = [f"SYN{i:03d}" for i in VAL_IDS]
    x_tr, y6_tr, y3_tr, m_tr, _ = snapshots(tables, truth, train_names)
    x_va, y6_va, y3_va, m_va, keys_va = snapshots(tables, truth, val_names)

    pos = float(((y6_tr[:, 0] > 0.5) & m_tr).sum())
    neg = float(((y6_tr[:, 0] <= 0.5) & m_tr).sum())
    pos_weight = float(min(20.0, neg / max(pos, 1.0)))
    print(f"train snapshots={len(x_tr)} val snapshots={len(x_va)} pos={pos:.0f} neg={neg:.0f} pos_weight={pos_weight:.3f}", flush=True)

    summary = {
        "experiment": "wildfire_fm_synthetic_transfer_v1",
        "scope_labels": {
            "external_comparator": True,
            "california_trained_5km_12h": True,
            "not_ps1_100m_10min_evidence": True,
            "cal01_one_fire_used_for_tuning": True,
            "cal01_used_for_training_or_selection": False,
            "not_wired_into_replay": True,
            "synthetic_training_only": True,
        },
        "target": TARGET,
        "fire_state_channel": FIRE_STATE_CHANNEL,
        "fire_state_channel_units": "fraction 0..1: max(thermal_value*quality_hint) over available_step<=cutoff and event_step>=cutoff-6",
        "train_fires": train_names,
        "validation_fires": val_names,
        "fire_rule": train_info["rule"],
        "config": {"seeds": list(SEEDS), "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                   "weight_decay": args.weight_decay, "patience": args.patience,
                   "pos_weight": pos_weight, "loss": "masked BCEWithLogits on new_affected_6",
                   "selection": "mean fire-level PR-AUC over new_affected_3 and new_affected_6 on validation fires; earliest tie"},
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "per_seed": {},
    }

    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = UNetSmallFlex(in_ch=16, base=32, dropout=0.1, norm_type="group", norm_groups=8,
                              use_aux_spatial_head=True)
        ck = torch.load(Path(W.WD) / "models" / "wildfire_fm" / "checkpoints" / f"seed_{seed}" / "best_firms_prauc.pt",
                        map_location="cpu")
        model.load_state_dict(ck.get("model", ck))
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best = {"score": -1.0, "epoch": 0, "state": None, "val": None}
        stale = 0
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(len(x_tr))
            for i in range(0, len(order), args.batch):
                idx = order[i:i + args.batch]
                xb = x_tr[idx].to(device)
                yb = y6_tr[idx, 0].to(device)
                mb = m_tr[idx].to(device)
                logits = model(xb)[:, 0]
                loss = F.binary_cross_entropy_with_logits(
                    logits, yb, reduction="none", pos_weight=torch.tensor(pos_weight, device=device))
                loss = (loss * mb).sum() / mb.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            val = selection_score(model, x_va, y3_va, y6_va, m_va, keys_va, device)
            history.append({"epoch": epoch, "val": val})
            print(f"seed {seed} epoch {epoch}: val_score={val['selection_score']:.6f} "
                  f"new3={val['new_affected_3']} new6={val['new_affected_6']}", flush=True)
            if val["selection_score"] > best["score"] + 1e-9:
                best = {"score": val["selection_score"], "epoch": epoch, "val": val,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    break
        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": best["state"], "seed": seed, "epoch": best["epoch"],
                    "val": best["val"], "config": summary["config"]}, seed_dir / "best.pt")
        summary["per_seed"][str(seed)] = {"best_epoch": best["epoch"], "best_val": best["val"],
                                          "history": history}
        print(f"seed {seed} selected epoch {best['epoch']} score {best['score']:.6f}", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary["runtime_seconds"] = round(time.perf_counter() - started, 3)
    summary["command"] = " ".join(sys.argv)
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"done runtime_seconds={summary['runtime_seconds']}", flush=True)


if __name__ == "__main__":
    main()
