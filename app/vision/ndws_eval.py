"""Score persistence and the supplied SFSU U-Net on the NDWS test split.

This is an isolated external-dataset benchmark. Its numbers are never PS1 or
CAL01 scores and are labelled accordingly in the output JSON.

Run from the repository root:
    python -m app.vision.ndws_eval --ndws-dir data/vision/ndws/data \
        --weights-dir data/vision/sfsu_unet --out docs/vision/ndws_eval.json
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from app.vision.metrics import (
    per_tile_counts,
    score_predictions,
    spread_mask,
    valid_mask,
)
from app.vision.ndws import FEATURES, NDWSSplit, split_path

LABEL = "external dataset / synthetic-style demonstration, not PS1 CAL01 evidence"
DEFAULT_SEEDS = ("seed0", "seed1", "seed2")


def library_versions():
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for dist, key in (
        ("torch", "torch"), ("numpy", "numpy"), ("scikit-learn", "sklearn"),
        ("safetensors", "safetensors"), ("zarr", "zarr"), ("numcodecs", "numcodecs"),
        ("rasterio", "rasterio"), ("pandas", "pandas"), ("scipy", "scipy"),
    ):
        try:
            versions[key] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def resolve_device(torch, requested="auto"):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {requested!r} but torch.cuda.is_available() is False")
    return requested


def device_metadata(torch, device):
    info = {
        "requested_device": device,
        "device": str(torch.device(device)),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": None,
    }
    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
    return info


def evaluate_test_split(ndws_dir, weights_dir=None, device="auto", seeds=DEFAULT_SEEDS,
                        batch_size=64, max_tiles=None, model=True):
    started = time.time()
    ndws_dir = str(ndws_dir)
    archive = split_path(ndws_dir, "test")
    split = NDWSSplit.open(ndws_dir, "test")
    try:
        n_tiles = split.n_tiles if max_tiles is None else min(int(max_tiles), split.n_tiles)
        if n_tiles <= 0:
            raise ValueError("no tiles selected")
        labels = split.read("FireMask", 0, n_tiles)
        prev = split.read("PrevFireMask", 0, n_tiles)

        exact = (n_tiles == split.n_tiles)
        metrics = {}
        persistence = np.where(prev == 1, 1.0, 0.0).astype(np.float32)
        metrics["persistence"] = score_predictions(persistence, labels, prev)

        model_info = None
        metrics_models = {}
        if model and weights_dir is not None:
            import torch
            from app.vision.sfsu_unet import load_model, predict_batch

            torch.manual_seed(0)
            np.random.seed(0)
            torch.use_deterministic_algorithms(False)
            resolved = resolve_device(torch, device)
            weights_dir = Path(weights_dir)
            yaml_path = weights_dir / "unet" / "unet.yaml"
            stats_path = weights_dir / "training_statistics.json"
            if not yaml_path.exists() or not stats_path.exists():
                raise FileNotFoundError(f"missing SFSU U-Net config/stats under {weights_dir}")
            loaded = {}
            for seed in seeds:
                weights_path = weights_dir / "unet" / f"{seed}.safetensors"
                if not weights_path.exists():
                    continue
                model_obj, stats = load_model(weights_path, yaml_path, stats_path, device=resolved)
                loaded[seed] = (model_obj, stats, weights_path.name)
            if loaded:
                probs_by_seed = {
                    seed: np.empty((n_tiles, 64, 64), dtype=np.float32) for seed in loaded
                }
                inference_start = time.time()
                for start in range(0, n_tiles, int(batch_size)):
                    stop = min(start + int(batch_size), n_tiles)
                    raw = {name: split.read(name, start, stop) for name in FEATURES}
                    for seed, (model_obj, stats, _name) in loaded.items():
                        probs_by_seed[seed][start:stop] = predict_batch(
                            model_obj, raw, stats, device=resolved
                        )
                inference_seconds = time.time() - inference_start
                for seed, (model_obj, _stats, weight_file) in loaded.items():
                    block = score_predictions(probs_by_seed[seed], labels, prev)
                    block["weights_file"] = weight_file
                    metrics_models[seed] = block
                params = int(sum(p.numel() for p in next(iter(loaded.values()))[0].parameters()))
                model_info = {
                    "name": "SFSU NDWS U-Net baseline",
                    "source": "https://huggingface.co/sfsu-wildfire-spread/ndws-next-day-fire-spread",
                    "code": "https://github.com/Tieahapani/Wildfire-Spread-Prediction-DeepLearning",
                    "license": "MIT",
                    "parameters": params,
                    "seeds_evaluated": sorted(loaded),
                    "seeds_requested": list(seeds),
                    "weights_dir": str(weights_dir),
                    "inference_seconds": round(inference_seconds, 3),
                    "inference_tiles_per_second": round(n_tiles / inference_seconds, 2) if inference_seconds > 0 else None,
                }
            else:
                model_info = {
                    "name": "SFSU NDWS U-Net baseline",
                    "skipped_reason": f"no requested seed weights found under {weights_dir / 'unet'}",
                    "seeds_requested": list(seeds),
                }
            metrics.update(metrics_models)
            device_block = device_metadata(torch, resolved)
        else:
            device_block = {"requested_device": device, "device": None, "skipped_reason": "model disabled"}

        valid = valid_mask(labels)
        spread = spread_mask(labels, prev)
        counts = {
            "tiles": int(n_tiles),
            "split_tiles": int(split.n_tiles),
            "tile_shape": [64, 64],
            "total_cells": int(labels.size),
            "valid_cells": int(valid.sum()),
            "unknown_label_cells": int((labels == -1).sum()),
            "positive_cells": int((labels == 1).sum()),
            "prev_positive_cells": int((prev == 1).sum()),
            "prev_unknown_cells": int((prev == -1).sum()),
            "spread_cells": int(spread.sum()),
            "spread_positive_cells": int(((labels == 1) & spread).sum()),
            "tiles_with_next_positive": int(((labels == 1).any(axis=(1, 2))).sum()),
            "tiles_with_spread_positive": int((((labels == 1) & spread).any(axis=(1, 2))).sum()),
        }
        tile_rows = per_tile_counts(labels, prev)
        result = {
            "label": LABEL,
            "external_dataset_only": True,
            "not_ps1_data": True,
            "not_ps1_cal01_evidence": True,
            "dataset": "Next Day Wildfire Spread",
            "dataset_source": (
                "TheRootOf3/next-day-wildfire-spread (Hugging Face), CC BY 4.0; "
                "original Huot et al., arXiv:2112.02447"
            ),
            "resolution_m": 1000,
            "time_step_hours": 24,
            "split": "test",
            "split_is_fixed_unshuffled": True,
            "tiles_evaluated": int(n_tiles),
            "full_test_split": bool(exact),
            "seeds": {
                "eval_seed": 0,
                "model_seeds": sorted(metrics_models),
            },
            "device": device_block,
            "environment": library_versions(),
            "runtime_seconds": None,
            "dataset_counts": counts,
            "per_tile_counts": {
                "summary": {
                    "total_preview_rows": len(tile_rows),
                    "next_positive_min": min(r["next_positive_cells"] for r in tile_rows),
                    "next_positive_mean": round(float(np.mean([r["next_positive_cells"] for r in tile_rows])), 4),
                    "next_positive_max": max(r["next_positive_cells"] for r in tile_rows),
                    "spread_positive_min": min(r["spread_positive_cells"] for r in tile_rows),
                    "spread_positive_mean": round(float(np.mean([r["spread_positive_cells"] for r in tile_rows])), 4),
                    "spread_positive_max": max(r["spread_positive_cells"] for r in tile_rows),
                },
                "per_tile": tile_rows,
            },
            "metrics": metrics,
            "model": model_info,
            "metric_definitions": {
                "pr_auc_all": "step-wise average precision over cells whose next-day label is 0 or 1 (label -1 excluded); ties grouped",
                "pr_auc_spread": "same, restricted to labels known and PrevFireMask == 0 (prev unknown -1 excluded)",
                "brier_all": "mean((probability - next_day_fire)^2) over known next-day labels",
                "brier_spread": "same, on the spread region",
                "persistence_probability": "1 where PrevFireMask == 1 else 0 (unknown previous pixels treated as 0 only on the all-cell region; excluded from spread region)",
                "positive_cells": "count of next-day FireMask == 1 cells in the scored region",
            },
            "provenance": {
                "script": "app/vision/ndws_eval.py",
                "ndws_dir": ndws_dir,
                "test_archive": str(archive),
                "test_archive_bytes": archive.stat().st_size if archive.exists() else None,
                "weights_dir": str(weights_dir) if weights_dir is not None else None,
                "command": (
                    "python -m app.vision.ndws_eval --ndws-dir data/vision/ndws/data "
                    "--weights-dir data/vision/sfsu_unet --out docs/vision/ndws_eval.json"
                ),
                "raw_data_committed": False,
            },
            "limitations": [
                "External US-only, 1 km, next-day dataset; not PS1 100 m / 10-minute data.",
                "NDWS splits are random, not temporal or spatial, so scores may be optimistic.",
                "Every NDWS tile has fire today; models were not trained to detect new far-away ignitions.",
                "Labels are satellite fire detections that miss fire under cloud/smoke.",
                "Cannot support a PS1 tactical decision or be mixed with CAL01 scores.",
            ],
        }
        result["runtime_seconds"] = round(time.time() - started, 3)
        return result
    finally:
        split.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="NDWS external-dataset evaluation (not PS1)")
    parser.add_argument("--ndws-dir", default="data/vision/ndws/data")
    parser.add_argument("--weights-dir", default="data/vision/sfsu_unet")
    parser.add_argument("--out", default="docs/vision/ndws_eval.json")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--seeds", default=",".join(DEFAULT_SEEDS), help="comma-separated seed names")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--no-model", action="store_true")
    args = parser.parse_args(argv)
    seeds = tuple(s.strip() for s in args.seeds.split(",") if s.strip())
    result = evaluate_test_split(
        args.ndws_dir,
        weights_dir=args.weights_dir,
        device=args.device,
        seeds=seeds,
        batch_size=args.batch_size,
        max_tiles=args.max_tiles,
        model=not args.no_model,
    )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
    counts = result["dataset_counts"]
    print(
        f"NDWS test split: {counts['tiles']} tiles, {counts['valid_cells']} valid cells, "
        f"{counts['positive_cells']} next-day positives, {counts['spread_positive_cells']} spread positives "
        f"[{LABEL}]"
    )
    for name, block in result["metrics"].items():
        print(
            f"{name}: PR-AUC all={block['pr_auc_all']:.4f}, spread={block['pr_auc_spread']:.4f}, "
            f"Brier all={block['brier_all']:.6f}, spread={block['brier_spread']:.6f}"
        )
    print(
        f"device={result['device'].get('device')} runtime={result['runtime_seconds']}s "
        f"out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
