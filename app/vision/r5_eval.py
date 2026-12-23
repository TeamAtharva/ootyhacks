"""Score the R5 U-Net on every NDWS test tile. External dataset, not PS1 evidence.

python -m app.vision.r5_eval --ndws-dir data/vision/ndws/data --out docs/vision/r5_eval.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from app.vision.metrics import score_predictions
from app.vision.ndws import FEATURES, NDWSSplit
from app.vision.ndws_eval import device_metadata, evaluate_test_split, resolve_device
from app.vision.r5_unet import SEEDS, SOURCE_COMMIT, load_models, predict_batch

AVERAGE = "average_of_five"


def evaluate(ndws_dir, device="auto", batch_size=64):
    import torch

    device = resolve_device(torch, device)
    start = time.time()
    result = evaluate_test_split(ndws_dir, model=False)
    result.pop("per_tile_counts", None)
    result["seeds"]["model_seeds"] = list(SEEDS)

    split = NDWSSplit.open(ndws_dir, "test")
    raw = {name: split.read(name) for name in FEATURES}
    labels = split.read("FireMask")
    models = load_models(device=device)
    copies = []
    for model in models:
        copies.append(np.concatenate([
            predict_batch([model], {k: v[i:i + batch_size] for k, v in raw.items()}, device=device)
            for i in range(0, split.n_tiles, batch_size)
        ]))
    probs = {f"seed{seed}": p for seed, p in zip(SEEDS, copies)}
    probs[AVERAGE] = np.mean(copies, axis=0)
    for name, p in probs.items():
        result["metrics"][name] = score_predictions(p, labels, raw["PrevFireMask"])

    result["model"] = {
        "name": "mcybar/ndws-wildfire-spread, run R5, five U-Net copies averaged",
        "source": "https://github.com/mcybar/ndws-wildfire-spread",
        "commit": SOURCE_COMMIT,
        "licence": "MIT; layer ranges from Google Research, Apache-2.0",
        "trained_by_us": False,
    }
    result["device"] = device_metadata(torch, device)
    result["runtime_seconds"] = round(time.time() - start, 1)
    result["provenance"] = {
        "script": "app/vision/r5_eval.py",
        "command": "python -m app.vision.r5_eval --ndws-dir data/vision/ndws/data --out docs/vision/r5_eval.json",
        "raw_data_committed": False,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ndws-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    result = evaluate(args.ndws_dir, args.device)
    args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    for name, scores in result["metrics"].items():
        print(name, scores)


if __name__ == "__main__":
    main()
