"""Save a few satellite test tiles and the U-Net's output for the demo map.

This is separate evidence: next-day fire on 1 km squares in the US. It never
feeds the PS1 forecast or the crew plan. The map reads the saved JSON, so the
demo needs neither torch nor internet.

    python -m app.vision.demo_tiles --ndws-dir data/vision/ndws/data \
        --weights-dir data/vision/sfsu_unet --out docs/vision/demo_tiles.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from app.vision.metrics import per_tile_counts, score_predictions
from app.vision.ndws import FEATURES, NDWSSplit
from app.vision.ndws_eval import library_versions, resolve_device
from app.vision.sfsu_unet import load_model, predict_batch

EVAL_JSON = Path(__file__).resolve().parents[2] / "docs" / "vision" / "ndws_eval.json"
SEED = "seed0"
MIN_FIRE_TODAY = 20
MIN_NEW_FIRE = 50
N_TILES = 3
LABEL = ("Separate satellite evidence: next-day fire on 1 km squares in the US. "
         "Not used in the PS1 forecast or the crew plan.")
RULE = (f"First {N_TILES} test tiles in file order with every cell labelled, at least "
        f"{MIN_FIRE_TODAY} cells on fire today and at least {MIN_NEW_FIRE} new fire cells "
        "the next day. Large, growing fires were chosen so there is something to see; "
        "the model's score played no part in the choice.")


def choose_tiles(counts, n=N_TILES):
    """Tile indices that meet RULE. Uses fire counts only, never model output."""
    ok = [c["tile"] for c in counts
          if c["unknown_label_cells"] == 0 and c["prev_unknown_cells"] == 0
          and c["prev_positive_cells"] >= MIN_FIRE_TODAY
          and c["spread_positive_cells"] >= MIN_NEW_FIRE]
    return ok[:n]


def export(ndws_dir, weights_dir, device="auto"):
    import torch

    device = resolve_device(torch, device)
    weights_dir = Path(weights_dir)
    model, stats = load_model(weights_dir / "unet" / f"{SEED}.safetensors",
                              weights_dir / "unet" / "unet.yaml",
                              weights_dir / "training_statistics.json", device=device)
    tiles = []
    with NDWSSplit.open(ndws_dir, "test") as split:
        n = split.n_tiles
        after, today = split.read("FireMask", 0, n), split.read("PrevFireMask", 0, n)
        for t in choose_tiles(per_tile_counts(after, today)):
            raw = {name: split.read(name, t, t + 1) for name in FEATURES}
            prob = np.asarray(predict_batch(model, raw, stats, device=device))
            s = score_predictions(prob, after[t:t + 1], today[t:t + 1])
            tiles.append({
                "tile": int(t),
                "today": today[t].astype(int).ravel().tolist(),
                "next_day": after[t].astype(int).ravel().tolist(),
                "probability": [round(float(p), 2) for p in prob[0].ravel()],
                "pr_auc_new_fire": round(float(s["pr_auc_spread"]), 4),
                "new_fire_share": round(float(((after[t] == 1) & (today[t] == 0)).sum()
                                              / (today[t] == 0).sum()), 4),
            })
    metrics = json.loads(EVAL_JSON.read_text(encoding="utf-8"))["metrics"]
    return {
        "label": LABEL,
        "tile_rule": RULE,
        "model": "sfsu-wildfire-spread/ndws-next-day-fire-spread, U-Net, seed 0 (MIT)",
        "model_revision": "3afe9699ce8e64fc2eb3045568e7f1e081620daa",
        "dataset": "TheRootOf3/next-day-wildfire-spread, test split (CC BY 4.0)",
        "dataset_revision": "aca7cf3a58ad52d81c1b91c202143eb180f7938c",
        "test_tiles": int(n),
        "whole_test_pr_auc_new_fire": {
            "model": round(metrics[SEED]["pr_auc_spread"], 4),
            "fire_stays_put": round(metrics["persistence"]["pr_auc_spread"], 4)},
        "scores_from": "docs/vision/ndws_eval.json",
        "versions": library_versions(),
        "tiles": tiles,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ndws-dir", required=True)
    p.add_argument("--weights-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    out = export(a.ndws_dir, a.weights_dir, a.device)
    if len(out["tiles"]) < N_TILES:
        raise SystemExit(f"only {len(out['tiles'])} tiles meet the rule; nothing written")
    Path(a.out).write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    for t in out["tiles"]:
        print(t["tile"], "PR-AUC new fire", t["pr_auc_new_fire"], "share", t["new_fire_share"])


if __name__ == "__main__":
    main()
