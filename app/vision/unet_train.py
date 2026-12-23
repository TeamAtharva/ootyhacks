"""Train a compact U-Net from scratch on NDWS train, select on eval, score test once.

This is an isolated external-dataset experiment. Nothing here touches PS1 or
CAL01. Test labels are only read after the best epoch has been selected on eval.
Preprocessing statistics are the supplied training-split statistics from the
SFSU baseline release (`training_statistics.json`), never computed from eval/test.

Run from repository root:
    python -m app.vision.unet_train --ndws-dir data/vision/ndws/data \
        --stats data/vision/sfsu_unet/training_statistics.json \
        --baseline-json docs/vision/ndws_eval.json \
        --out docs/vision/ndws_train_eval.json
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from app.vision.metrics import per_tile_counts, score_predictions, spread_mask, valid_mask
from app.vision.ndws import TARGET, NDWSSplit, split_path
from app.vision.sfsu_preprocessing import INPUT_FEATURES, clean_features, to_inputs
from app.vision.sfsu_unet import UNet

LABEL = "external dataset / synthetic-style demonstration, not PS1 CAL01 evidence"
DEFAULT_ENCODERS = (16, 32, 64)
DEFAULT_BOTTLENECK = 64


def weighted_bce_loss(logits, targets, positive_weight=3.0):
    """BCE with logits; label -1 unknown ignored, positive fire pixels weighted x3."""
    valid = targets != -1
    y = torch.where(valid, targets, torch.zeros_like(targets))
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    weights = torch.where(y == 1, torch.full_like(y, float(positive_weight)), torch.ones_like(y))
    weights = weights * valid.to(weights.dtype)
    denom = weights.sum().clamp_min(1.0)
    return (bce * weights).sum() / denom


def raw_to_inputs(raw, stats):
    """Clean raw NDWS feature arrays and stack to model channels (B, 13, 64, 64)."""
    cleaned = clean_features({name: raw[name] for name in INPUT_FEATURES}, stats)
    return to_inputs(cleaned)


def iter_split_batches(split, stats, batch_size=64, include_target=True, start=0, stop=None):
    """Yield (tile_index, inputs, target_or_None), aligned to stored chunk blocks.

    Reading each array in blocks matching its time-chunk size avoids decompressing
    the same 423-tile chunk for every mini-batch.
    """
    stop = split.n_tiles if stop is None else min(int(stop), split.n_tiles)
    block_size = max(1, int(split.array(TARGET).chunks[0]))
    for block_start in range(int(start), stop, block_size):
        block_stop = min(block_start + block_size, stop)
        raw = {name: split.read(name, block_start, block_stop) for name in INPUT_FEATURES}
        inputs = raw_to_inputs(raw, stats)
        target_block = split.read(TARGET, block_start, block_stop) if include_target else None
        for offset in range(0, block_stop - block_start, int(batch_size)):
            idx = block_start + offset
            x = inputs[offset:offset + int(batch_size)]
            y = target_block[offset:offset + int(batch_size)] if target_block is not None else None
            yield idx, x, y


def build_device_input_cache(split, stats, device, start=0, stop=None,
                             include_target=True, batch_size=256):
    """Precompute cleaned 13-channel tiles once on ``device`` (float16) for fast epochs.

    Label mask stays in int8 (values -1, 0, 1). Used on CUDA runs to avoid re-reading
    and re-decompressing the zip every epoch. Eval/test labels are not modified.
    """
    stop = split.n_tiles if stop is None else min(int(stop), split.n_tiles)
    start = int(start)
    n = stop - start
    x_cache = torch.empty((n, 13, 64, 64), dtype=torch.float16, device=device)
    y_cache = torch.empty((n, 64, 64), dtype=torch.int8, device=device) if include_target else None
    for idx, x_np, y_np in iter_split_batches(
        split, stats, batch_size=batch_size, include_target=include_target, start=start, stop=stop
    ):
        count = len(x_np)
        x_cache[idx - start:idx - start + count] = torch.from_numpy(
            np.asarray(x_np, dtype=np.float32)
        ).to(device=device, dtype=torch.float16)
        if y_cache is not None:
            y_cache[idx - start:idx - start + count] = torch.from_numpy(
                np.asarray(y_np)
            ).to(device=device, dtype=torch.int8)
    return x_cache, y_cache


def cached_batches(x_cache, y_cache, batch_size=64):
    """Yield (index, inputs, targets) slices from cached tensors in stored order."""
    n = int(x_cache.shape[0])
    for i in range(0, n, int(batch_size)):
        yield i, x_cache[i:i + int(batch_size)], y_cache[i:i + int(batch_size)]


@torch.no_grad()
def predict_cached(model, x_cache, device, batch_size=64):
    """Return float32 probabilities for cached float16 inputs in stored order."""
    model.eval()
    n = int(x_cache.shape[0])
    probs = np.empty((n, 64, 64), dtype=np.float32)
    for i in range(0, n, int(batch_size)):
        x = x_cache[i:i + int(batch_size)].to(device=device, dtype=torch.float32)
        logits = model(x).float()
        probs[i:i + len(x)] = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
    return probs


def train_epoch(model, batches, optimizer, device, positive_weight=3.0, max_steps=None):
    """One pass over batches yielding (inputs, targets) or (index, inputs, targets)."""
    model.train()
    total_loss = 0.0
    steps = 0
    tiles = 0
    for item in batches:
        if len(item) == 3:
            _, inputs, targets = item
        else:
            inputs, targets = item
        if torch.is_tensor(inputs):
            x = inputs.to(device=device, dtype=torch.float32)
            y = targets.to(device=device, dtype=torch.float32)
        else:
            x = torch.from_numpy(np.asarray(inputs, dtype=np.float32)).to(device)
            y = torch.from_numpy(np.asarray(targets, dtype=np.float32)).to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = weighted_bce_loss(logits, y, positive_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += float(loss.detach().item())
        steps += 1
        tiles += int(x.shape[0])
        if max_steps is not None and steps >= max_steps:
            break
    return {
        "loss": total_loss / max(steps, 1),
        "steps": steps,
        "tiles": tiles,
    }


@torch.no_grad()
def predict_split(model, split, stats, device, batch_size=64, start=0, stop=None):
    """Return float32 probabilities (stop-start, 64, 64) in stored tile order."""
    stop = split.n_tiles if stop is None else min(int(stop), split.n_tiles)
    start = int(start)
    probs = np.empty((stop - start, 64, 64), dtype=np.float32)
    model.eval()
    for idx, inputs, _ in iter_split_batches(
        split, stats, batch_size=batch_size, include_target=False, start=start, stop=stop
    ):
        x = torch.from_numpy(np.asarray(inputs, dtype=np.float32)).to(device)
        logits = model(x).float()
        batch_probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
        probs[idx - start:idx - start + len(batch_probs)] = batch_probs
    return probs


def resolve_device(torch_mod, requested="auto"):
    if requested == "auto":
        return "cuda" if torch_mod.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch_mod.cuda.is_available():
        raise RuntimeError(f"requested device {requested!r} but torch.cuda.is_available() is False")
    return requested


def environment_metadata(torch_mod, device):
    cuda = bool(torch_mod.cuda.is_available())
    info = {
        "device": str(torch_mod.device(device)),
        "device_name": torch_mod.cuda.get_device_name(0) if cuda else platform.processor() or "CPU",
        "device_type": "cuda" if str(device).startswith("cuda") else "cpu",
        "cuda_available": cuda,
        "torch": torch_mod.__version__,
        "torch_cuda_version": torch_mod.version.cuda,
        "cudnn_version": torch_mod.backends.cudnn.version() if torch_mod.backends.cudnn.is_available() else None,
        "cuda_device_count": torch_mod.cuda.device_count() if cuda else 0,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    import importlib.metadata
    for dist, key in (
        ("torch", "torch_dist"), ("numpy", "numpy"), ("scikit-learn", "sklearn"),
        ("numcodecs", "numcodecs"), ("safetensors", "safetensors"), ("zarr", "zarr"),
        ("rasterio", "rasterio"), ("pandas", "pandas"), ("scipy", "scipy"),
    ):
        try:
            info[key] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            info[key] = None
    return info


def _metric_summary(metrics):
    return {
        "pr_auc_all": metrics["pr_auc_all"],
        "pr_auc_spread": metrics["pr_auc_spread"],
        "brier_all": metrics["brier_all"],
        "brier_spread": metrics["brier_spread"],
        "all": metrics["all"],
        "spread": metrics["spread"],
        "unknown_label_cells": metrics["unknown_label_cells"],
        "spread_region_cells": metrics["spread_region_cells"],
    }


def _tile_summary(tile_rows):
    return {
        "total_tiles": len(tile_rows),
        "next_positive_min": min(r["next_positive_cells"] for r in tile_rows),
        "next_positive_mean": round(float(np.mean([r["next_positive_cells"] for r in tile_rows])), 4),
        "next_positive_max": max(r["next_positive_cells"] for r in tile_rows),
        "spread_positive_min": min(r["spread_positive_cells"] for r in tile_rows),
        "spread_positive_mean": round(float(np.mean([r["spread_positive_cells"] for r in tile_rows])), 4),
        "spread_positive_max": max(r["spread_positive_cells"] for r in tile_rows),
    }


def load_baselines(path, expected_counts):
    """Load persistence + supplied SFSU seed metrics from ndws_eval.json and check split match."""
    path = Path(path)
    if not path.exists():
        return {}, {"status": "unavailable", "reason": f"baseline file not found: {path}"}
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = data.get("dataset_counts", {})
    for key in ("tiles", "valid_cells", "positive_cells", "spread_positive_cells"):
        if counts.get(key) != expected_counts.get(key):
            raise ValueError(
                f"baseline {path} split mismatch for {key}: {counts.get(key)} vs {expected_counts.get(key)}"
            )
    raw_metrics = data.get("metrics", {})
    baselines = {}
    for name in ("persistence", "seed0", "seed1", "seed2"):
        if name in raw_metrics:
            baselines[name] = copy.deepcopy(raw_metrics[name])
    if "persistence" not in baselines:
        return {}, {"status": "unavailable", "reason": f"no persistence metrics in {path}"}
    return baselines, {
        "status": "loaded",
        "path": str(path),
        "label": data.get("label"),
        "note": "Baseline metrics copied from ndws_eval.json after verifying identical test-split counts.",
    }


def compare_baselines(trained, baselines):
    if not baselines:
        return {}
    base = baselines["persistence"]
    return {
        "trained_minus_persistence_pr_auc_all": (
            trained["pr_auc_all"] - base["pr_auc_all"]
            if trained.get("pr_auc_all") is not None and base.get("pr_auc_all") is not None else None
        ),
        "trained_minus_persistence_pr_auc_spread": (
            trained["pr_auc_spread"] - base["pr_auc_spread"]
            if trained.get("pr_auc_spread") is not None and base.get("pr_auc_spread") is not None else None
        ),
    }


def run_training(ndws_dir, stats_path, baseline_json=None, out=None, epochs=4, batch_size=64,
                 lr=1e-3, weight_decay=0.01, positive_weight=3.0,
                 enc_channels=DEFAULT_ENCODERS, bottleneck_ch=DEFAULT_BOTTLENECK, dropout=0.1,
                 seed=0, device="auto", max_train_tiles=None, max_eval_tiles=None,
                 max_test_tiles=None, selection_key="pr_auc_all"):
    started = time.time()
    ndws_dir = str(ndws_dir)
    stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    resolved = resolve_device(torch, device)
    if resolved.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    model = UNet(in_ch=13, enc_channels=list(enc_channels), bottleneck_ch=int(bottleneck_ch), dropout=dropout)
    model.to(resolved)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(epochs), 1), eta_min=lr * 0.1)
    config = {
        "architecture": "UNet (3 encoder levels, ConvBlock x2 per level, MaxPool, ConvTranspose decoder)",
        "in_ch": 13,
        "enc_channels": list(enc_channels),
        "bottleneck_ch": int(bottleneck_ch),
        "dropout": dropout,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "optimizer": "AdamW",
        "lr": lr,
        "weight_decay": weight_decay,
        "loss": "weighted BCE with logits (unknown label -1 ignored, fire weight x" + str(positive_weight) + ")",
        "positive_weight": positive_weight,
        "scheduler": "CosineAnnealingLR (eta_min = lr * 0.1)",
        "selection_split": "eval",
        "selection_metric": selection_key,
        "test_used_for_training_or_selection": False,
        "preprocessing_statistics": str(stats_path),
        "preprocessing_statistics_source": "supplied SFSU training_statistics.json (training split; per upstream README)",
        "max_train_tiles": max_train_tiles,
        "max_eval_tiles": max_eval_tiles,
        "max_test_tiles": max_test_tiles,
        "input_cache": "disabled",
    }
    environment = environment_metadata(torch, resolved)

    # Eval labels are read before training only for epoch selection; test is opened later.
    train = NDWSSplit.open(ndws_dir, "train")
    eval_split = NDWSSplit.open(ndws_dir, "eval")
    try:
        total_train = int(train.n_tiles)
        total_eval = int(eval_split.n_tiles)
        n_train = total_train if max_train_tiles is None else min(int(max_train_tiles), total_train)
        n_eval = total_eval if max_eval_tiles is None else min(int(max_eval_tiles), total_eval)
        eval_labels = eval_split.read("FireMask", 0, n_eval)
        eval_prev = eval_split.read("PrevFireMask", 0, n_eval)

        history = []
        best_score = -np.inf
        best_state = None
        best_epoch = None
        best_eval_metrics = None
        train_started = time.time()
        cache_used = False
        cache_seconds = 0.0
        train_x_cache = train_y_cache = eval_x_cache = None
        if resolved.startswith("cuda"):
            cache_started = time.time()
            try:
                train_x_cache, train_y_cache = build_device_input_cache(
                    train, stats, resolved, 0, n_train, include_target=True
                )
                eval_x_cache, _ = build_device_input_cache(
                    eval_split, stats, resolved, 0, n_eval, include_target=False
                )
                cache_used = True
                config["input_cache"] = "cuda_float16_device_cache"
            except RuntimeError as exc:
                print(f"GPU cache unavailable, falling back to streamed zip batches: {exc}", flush=True)
                train_x_cache = train_y_cache = eval_x_cache = None
            cache_seconds = time.time() - cache_started
        for epoch in range(1, int(epochs) + 1):
            epoch_started = time.time()
            if cache_used:
                batches = cached_batches(train_x_cache, train_y_cache, batch_size=batch_size)
            else:
                batches = iter_split_batches(
                    train, stats, batch_size=batch_size, include_target=True, start=0, stop=n_train
                )
            train_stats = train_epoch(
                model, batches, optimizer, resolved, positive_weight=positive_weight
            )
            lr_used = optimizer.param_groups[0]["lr"]
            scheduler.step()
            if cache_used:
                eval_probs = predict_cached(model, eval_x_cache, resolved, batch_size=batch_size)
            else:
                eval_probs = predict_split(model, eval_split, stats, resolved, batch_size=batch_size,
                                           start=0, stop=n_eval)
            eval_metrics = _metric_summary(score_predictions(eval_probs, eval_labels, eval_prev))
            score = eval_metrics.get(selection_key)
            selected = False
            if score is not None and (not np.isfinite(best_score) or score > best_score):
                best_score = float(score)
                best_epoch = epoch
                best_eval_metrics = copy.deepcopy(eval_metrics)
                best_state = copy.deepcopy(model.state_dict())
                selected = True
            entry = {
                "epoch": epoch,
                "lr": lr_used,
                "train_loss": round(train_stats["loss"], 6),
                "train_steps": train_stats["steps"],
                "train_tiles": train_stats["tiles"],
                "eval": eval_metrics,
                "selected_best": selected,
                "seconds": round(time.time() - epoch_started, 3),
                "device": str(torch.device(resolved)),
            }
            history.append(entry)
            print(
                f"epoch {epoch}/{epochs}: loss={train_stats['loss']:.5f} "
                f"eval PR-AUC all={eval_metrics['pr_auc_all']} spread={eval_metrics['pr_auc_spread']} "
                f"selected={selected} ({entry['seconds']}s)", flush=True
            )
        training_seconds = time.time() - train_started
        if best_state is None:
            raise RuntimeError(f"no epoch produced a finite {selection_key!r} on eval")
        model.load_state_dict(best_state)
        model.to(resolved).eval()
        if cache_used:
            del train_x_cache, train_y_cache, eval_x_cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        train.close()
        eval_split.close()

    # Score the untouched test split once, after model/checkpoint selection.
    test_started = time.time()
    test_split = NDWSSplit.open(ndws_dir, "test")
    try:
        total_test = int(test_split.n_tiles)
        n_test = total_test if max_test_tiles is None else min(int(max_test_tiles), total_test)
        test_labels = test_split.read("FireMask", 0, n_test)
        test_prev = test_split.read("PrevFireMask", 0, n_test)
        test_probs = predict_split(model, test_split, stats, resolved, batch_size=batch_size,
                                   start=0, stop=n_test)
    finally:
        test_split.close()
    test_metrics = _metric_summary(score_predictions(test_probs, test_labels, test_prev))
    tile_rows = per_tile_counts(test_labels, test_prev)
    test_seconds = time.time() - test_started

    valid = valid_mask(test_labels)
    spread = spread_mask(test_labels, test_prev)
    counts = {
        "tiles": int(n_test),
        "split_tiles": total_test,
        "tile_shape": [64, 64],
        "total_cells": int(test_labels.size),
        "valid_cells": int(valid.sum()),
        "unknown_label_cells": int((test_labels == -1).sum()),
        "positive_cells": int((test_labels == 1).sum()),
        "prev_positive_cells": int((test_prev == 1).sum()),
        "prev_unknown_cells": int((test_prev == -1).sum()),
        "spread_cells": int(spread.sum()),
        "spread_positive_cells": int(((test_labels == 1) & spread).sum()),
    }
    if baseline_json and n_test == total_test:
        baselines, baseline_provenance = load_baselines(baseline_json, counts)
    elif baseline_json:
        baselines, baseline_provenance = {}, {
            "status": "skipped_partial_test",
            "reason": "baseline metrics require the full test split; --max-test-tiles was set",
        }
    else:
        baselines, baseline_provenance = {}, {"status": "not_requested"}
    if "persistence" in baselines:
        # Cross-check the copied baseline persistence against our own test arrays.
        persisted = np.where(test_prev == 1, 1.0, 0.0).astype(np.float32)
        own = score_predictions(persisted, test_labels, test_prev)
        for key in ("pr_auc_all", "pr_auc_spread", "brier_all", "brier_spread"):
            if own[key] is not None and baselines["persistence"].get(key) is not None:
                if abs(own[key] - baselines["persistence"][key]) > 1e-4:
                    raise ValueError(f"baseline persistence mismatch for {key}: {own[key]} vs {baselines['persistence'][key]}")
    metrics_all = {"trained_compact_unet": test_metrics}
    for name, block in baselines.items():
        metrics_all[name] = block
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
        "split_usage": {
            "train": {"tiles_used": int(n_train), "split_tiles": total_train, "labels_used_for_training": True},
            "eval": {"tiles_used": int(n_eval), "split_tiles": total_eval, "labels_used_for_selection": True},
            "test": {"tiles_used": int(n_test), "split_tiles": total_test, "labels_used_for_training_or_selection": False},
        },
        "seeds": {"train_seed": int(seed), "numpy_seed": int(seed), "python_random_seed": int(seed)},
        "device": environment,
        "config": config,
        "runtime_seconds": round(time.time() - started, 3),
        "training_seconds": round(training_seconds, 3),
        "cache_seconds": round(cache_seconds, 3),
        "test_evaluation_seconds": round(test_seconds, 3),
        "best_epoch": best_epoch,
        "best_eval_metrics": best_eval_metrics,
        "epoch_history": history,
        "dataset_counts": counts,
        "per_tile_counts": {"summary": _tile_summary(tile_rows), "per_tile": tile_rows},
        "test_metrics": test_metrics,
        "metrics": metrics_all,
        "baselines": baselines,
        "baseline_provenance": baseline_provenance,
        "comparison": compare_baselines(test_metrics, baselines),
        "metric_definitions": {
            "pr_auc_all": "step-wise average precision over cells whose next-day label is 0 or 1 (label -1 excluded); ties grouped",
            "pr_auc_spread": "same, restricted to labels known and PrevFireMask == 0 (prev unknown -1 excluded)",
            "brier_all": "mean((probability - next_day_fire)^2) over known next-day labels",
            "brier_spread": "same, on the spread region",
        },
        "provenance": {
            "script": "app/vision/unet_train.py",
            "ndws_dir": ndws_dir,
            "stats_path": str(stats_path),
            "baseline_json": str(baseline_json) if baseline_json else None,
            "train_archive": str(split_path(ndws_dir, "train")),
            "eval_archive": str(split_path(ndws_dir, "eval")),
            "test_archive": str(split_path(ndws_dir, "test")),
            "weights_saved": False,
            "weights_note": "Best state kept in memory only; no model weights written or committed.",
            "command": (
                "python -m app.vision.unet_train --ndws-dir data/vision/ndws/data "
                "--stats data/vision/sfsu_unet/training_statistics.json "
                "--baseline-json docs/vision/ndws_eval.json --out docs/vision/ndws_train_eval.json"
            ),
        },
        "limitations": [
            "External US-only, 1 km, next-day dataset; not PS1 100 m / 10-minute data or CAL01 evidence.",
            "NDWS splits are random, not temporal or spatial, so scores may be optimistic.",
            "Compact model trained from scratch for a small number of epochs, one seed; not a tuned benchmark.",
            "Every NDWS tile has fire today; model was not trained to detect new far-away ignitions.",
            "Labels are satellite fire detections that miss fire under cloud/smoke.",
        ],
    }
    if out:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
    return result


def parse_channels(text):
    return tuple(int(v.strip()) for v in str(text).split(",") if v.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a compact NDWS U-Net from scratch (external baseline, not PS1)")
    parser.add_argument("--ndws-dir", default="data/vision/ndws/data")
    parser.add_argument("--stats", default="data/vision/sfsu_unet/training_statistics.json")
    parser.add_argument("--baseline-json", default="docs/vision/ndws_eval.json")
    parser.add_argument("--out", default="docs/vision/ndws_train_eval.json")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--positive-weight", type=float, default=3.0)
    parser.add_argument("--enc-channels", default="16,32,64")
    parser.add_argument("--bottleneck", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-tiles", type=int, default=None)
    parser.add_argument("--max-eval-tiles", type=int, default=None)
    parser.add_argument("--max-test-tiles", type=int, default=None)
    parser.add_argument("--selection-key", default="pr_auc_all")
    args = parser.parse_args(argv)
    result = run_training(
        args.ndws_dir, args.stats, baseline_json=args.baseline_json, out=args.out,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, positive_weight=args.positive_weight,
        enc_channels=parse_channels(args.enc_channels), bottleneck_ch=args.bottleneck,
        dropout=args.dropout, seed=args.seed, device=args.device,
        max_train_tiles=args.max_train_tiles, max_eval_tiles=args.max_eval_tiles,
        max_test_tiles=args.max_test_tiles, selection_key=args.selection_key,
    )
    tm = result["test_metrics"]
    print(
        f"trained compact U-Net test: PR-AUC all={tm['pr_auc_all']:.4f}, spread={tm['pr_auc_spread']:.4f}, "
        f"Brier all={tm['brier_all']:.6f}, spread={tm['brier_spread']:.6f}; "
        f"best_epoch={result['best_epoch']} device={result['device']['device']} "
        f"runtime={result['runtime_seconds']}s out={args.out} [{LABEL}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
