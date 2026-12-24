"""Bounded GPU proxy experiment for M4: warm-start SFSU U-Net fine-tuning.

M4 (``eitanlebras/fire-spread-forecast-v1-small``) weights are not publicly
available (Hugging Face API returns HTTP 401).  This module runs one bounded
external-dataset experiment instead: fine-tune the three supplied SFSU NDWS
U-Net seeds on the NDWS train split, select checkpoints on the eval split, and
score the untouched test split once.  Everything here is external NDWS evidence
(US-only, 1 km, next-day) and is never PS1 or CAL01 evidence.  Nothing in this
module is wired into PS1 replay, the API, or the UI.

The upstream SFSU code (verified 24 Dec 2026) already applies wind-vector-
consistent flips/90-degree rotations during training.  This experiment keeps
that augmentation, warm-starts each seed from its matching SFSU checkpoint, and
uses a low-LR cosine schedule, weighted BCE + soft Dice, and parameter EMA.

Run from the repository root:
    python -m app.vision.m4_proxy --ndws-dir data/vision/ndws/data \
        --weights-dir data/vision/sfsu_unet --out docs/vision/m4_proxy_eval.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from app.vision.metrics import per_tile_counts, score_predictions, spread_mask, valid_mask
from app.vision.ndws import TARGET, NDWSSplit, split_path
from app.vision.sfsu_preprocessing import INPUT_FEATURES
from app.vision.sfsu_unet import UNet, read_unet_config
from app.vision.unet_train import (
    build_device_input_cache,
    environment_metadata,
    predict_cached,
    raw_to_inputs,
    resolve_device,
)

LABEL = "external dataset / synthetic-style demonstration, not PS1 CAL01 evidence"
DEFAULT_SEED_NAMES = ("seed0", "seed1", "seed2")
WIND_SIN_CHANNEL = 1
WIND_COS_CHANNEL = 2

# All 8 distinct elements of D4, expressed as the upstream order:
# horizontal flip, vertical flip, then counter-clockwise 90-degree rotations.
D4_TRANSFORMS = tuple((bool(h), False, k) for h in (0, 1) for k in range(4))

REFERENCE_METRICS = {
    "sfsu_mean": {
        "pr_auc_all": 0.3508,
        "pr_auc_spread": 0.2551,
        "source": "docs/vision/ndws_eval.json, mean of supplied SFSU seed0-seed2",
    },
    "compact_unet": {
        "pr_auc_all": 0.3601,
        "pr_auc_spread": 0.2660,
        "source": "docs/vision/ndws_train_eval.json, GPU compact U-Net seed0 best eval epoch 9/12",
    },
    "r5_unet": {
        "pr_auc_all": 0.3736,
        "pr_auc_spread": 0.2834,
        "source": "docs/vision/r5_eval.json, average_of_five",
    },
    "persistence": {
        "pr_auc_all": 0.1065,
        "pr_auc_spread": 0.0092,
        "source": "docs/vision/ndws_eval.json, persistence baseline",
    },
}


def transform_wind_degrees(
    th: np.ndarray,
    horizontal_flip: bool = False,
    vertical_flip: bool = False,
    rotations_ccw: int = 0,
) -> np.ndarray:
    """Apply the upstream wind-direction correction formulas to degrees.

    Matches ``wfspread.data.transforms.transform_tile`` verified 24 Dec 2026:
    left-right flip ``360 - th``, up-down flip ``(180 - th) % 360``, and
    counter-clockwise rotation by ``k * 90``: ``(th - 90k) % 360``.
    """
    if rotations_ccw not in (0, 1, 2, 3):
        raise ValueError("rotations_ccw must be 0, 1, 2 or 3")
    wind = np.array(th, dtype=np.float32, copy=True)
    valid = np.isfinite(wind)
    if horizontal_flip:
        wind[valid] = 360.0 - wind[valid]
    if vertical_flip:
        wind[valid] = (180.0 - wind[valid]) % 360.0
    if rotations_ccw:
        wind[valid] = (wind[valid] - 90.0 * float(rotations_ccw)) % 360.0
    return wind


def transform_wind_sin_cos(
    sin_values: torch.Tensor,
    cos_values: torch.Tensor,
    horizontal_flip: bool = False,
    vertical_flip: bool = False,
    rotations_ccw: int = 0,
):
    """Apply the same spatial transform to the wind (sin, cos) channels."""
    if rotations_ccw not in (0, 1, 2, 3):
        raise ValueError("rotations_ccw must be 0, 1, 2 or 3")
    s = -sin_values if horizontal_flip else sin_values
    c = -cos_values if vertical_flip else cos_values
    if rotations_ccw == 0:
        return s, c
    if rotations_ccw == 1:
        return -c, s
    if rotations_ccw == 2:
        return -s, -c
    return c, -s


def apply_d4_batch(x: torch.Tensor, y: torch.Tensor, transforms):
    """Apply per-tile D4 transforms to input tiles and labels.

    ``x`` is ``(B, 13, H, W)`` cleaned model input, ``y`` is ``(B, H, W)``
    target label, and ``transforms`` selects one of the 8 ``D4_TRANSFORMS`` per
    tile.  Spatial flips/rotations act on all channels and labels; the wind
    direction sin/cos channels are transformed as a vector so physical wind
    alignment is preserved.  Spatial transforms are flipped horizontally and/or
    vertically, then rotated counter-clockwise, matching the upstream code.
    """
    if x.ndim != 4 or y.ndim != 3:
        raise ValueError("expected x (B, C, H, W) and y (B, H, W)")
    if x.shape[0] != y.shape[0] or x.shape[-2:] != y.shape[-2:]:
        raise ValueError(f"shape mismatch: x {tuple(x.shape)} vs y {tuple(y.shape)}")
    t_idx = torch.as_tensor(transforms, dtype=torch.long, device=x.device).reshape(-1)
    if t_idx.numel() != x.shape[0]:
        raise ValueError("transforms length must match batch size")
    if int(t_idx.min()) < 0 or int(t_idx.max()) >= len(D4_TRANSFORMS):
        raise ValueError("transform index out of range")
    x_out = torch.empty_like(x)
    y_out = torch.empty_like(y)
    for index, (h_flip, v_flip, rot) in enumerate(D4_TRANSFORMS):
        selected = (t_idx == index).nonzero(as_tuple=False).flatten()
        if selected.numel() == 0:
            continue
        xb = x.index_select(0, selected)
        yb = y.index_select(0, selected)
        if h_flip:
            xb = torch.flip(xb, dims=(-1,))
            yb = torch.flip(yb, dims=(-1,))
        if v_flip:
            xb = torch.flip(xb, dims=(-2,))
            yb = torch.flip(yb, dims=(-2,))
        if rot:
            xb = torch.rot90(xb, rot, dims=(-2, -1))
            yb = torch.rot90(yb, rot, dims=(-2, -1))
        sin_values = xb[:, WIND_SIN_CHANNEL].clone()
        cos_values = xb[:, WIND_COS_CHANNEL].clone()
        sin_new, cos_new = transform_wind_sin_cos(
            sin_values, cos_values, h_flip, v_flip, rot
        )
        xb[:, WIND_SIN_CHANNEL] = sin_new
        xb[:, WIND_COS_CHANNEL] = cos_new
        x_out.index_copy_(0, selected, xb)
        y_out.index_copy_(0, selected, yb)
    return x_out, y_out


def masked_bce_loss(logits: torch.Tensor, targets: torch.Tensor, positive_weight: float = 3.0):
    """Mean BCE over valid pixels; label -1 ignored and fire weighted ``positive_weight``."""
    if logits.shape != targets.shape:
        raise ValueError(f"logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}")
    valid = targets != -1
    if not bool(valid.any()):
        return logits.float().sum() * 0.0
    target = (targets[valid] == 1).float()
    pos_weight = logits.new_tensor(float(positive_weight), dtype=target.dtype)
    return F.binary_cross_entropy_with_logits(
        logits[valid].float(), target, pos_weight=pos_weight
    )


def masked_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0):
    """Soft Dice loss over all valid pixels in the batch; unknown pixels ignored."""
    if logits.shape != targets.shape:
        raise ValueError(f"logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}")
    valid = targets != -1
    if not bool(valid.any()):
        return logits.float().sum() * 0.0
    probs = torch.sigmoid(logits[valid].float())
    target = (targets[valid] == 1).float()
    overlap = (probs * target).sum()
    return 1.0 - (2.0 * overlap + smooth) / (probs.sum() + target.sum() + smooth)


def combined_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    bce_weight: float = 0.7,
    dice_weight: float = 0.3,
    positive_weight: float = 3.0,
):
    """Weighted BCE + Soft Dice, both masked on unknown labels (-1)."""
    return (
        float(bce_weight) * masked_bce_loss(logits, targets, positive_weight)
        + float(dice_weight) * masked_dice_loss(logits, targets)
    )


def warmup_cosine(step: int, warmup_steps: int, total_steps: int, min_ratio: float) -> float:
    """Linear warmup followed by cosine decay to ``min_ratio`` (upstream schedule)."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / float(warmup_steps)
    progress = min(
        1.0,
        max(0.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps))),
    )
    return float(min_ratio) + (1.0 - float(min_ratio)) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


class ModelEMA:
    """Exponential moving average of model parameters; buffers follow the model."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        if not 0.0 <= float(decay) <= 1.0:
            raise ValueError("decay must be in [0, 1]")
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for ema_param, param in zip(self.ema.parameters(), model.parameters(), strict=True):
            ema_param.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)
        for ema_buffer, buffer in zip(self.ema.buffers(), model.buffers(), strict=True):
            ema_buffer.copy_(buffer.detach())


def select_train_tiles(raw_block, target_block, seen):
    """Keep first unique, non-empty training tiles using the upstream hash rule.

    ``raw_block`` maps the 12 raw NDWS input names to ``(N, H, W)`` float arrays;
    ``target_block`` is ``(N, H, W)``.  ``seen`` is mutated with SHA-256 digests.
    Returns ``(keep_mask, counts)`` where counts include duplicates, empty tiles
    and their union, all removed from the training split only.
    """
    n = int(target_block.shape[0])
    keep = np.ones(n, dtype=bool)
    duplicates = 0
    empty = 0
    union = 0
    for i in range(n):
        digest = hashlib.sha256()
        for name in INPUT_FEATURES:
            values = np.ascontiguousarray(raw_block[name][i], dtype="<f4")
            digest.update(values.tobytes())
        digest.update(np.ascontiguousarray(target_block[i], dtype="<f4").tobytes())
        tile_hash = digest.digest()
        is_duplicate = tile_hash in seen
        if not is_duplicate:
            seen.add(tile_hash)
        is_empty = bool(np.all(target_block[i] == -1))
        if is_duplicate:
            duplicates += 1
        if is_empty:
            empty += 1
        if is_duplicate or is_empty:
            keep[i] = False
            union += 1
    return keep, {
        "duplicates_removed": int(duplicates),
        "empty_removed": int(empty),
        "union_removed": int(union),
        "kept": int(keep.sum()),
    }


def build_filtered_train_cache(split, stats, device, max_tiles=None):
    """Clean and cache unique, non-empty train tiles as float16 on ``device``.

    Only the train split is filtered (duplicates and all-unknown tiles, matching
    upstream cleaning).  Eval and test are never filtered or reordered.
    """
    total = int(split.n_tiles) if max_tiles is None else min(int(max_tiles), int(split.n_tiles))
    x_cache = torch.empty((total, 13, 64, 64), dtype=torch.float16, device=device)
    y_cache = torch.empty((total, 64, 64), dtype=torch.int8, device=device)
    block_size = max(1, int(split.array(TARGET).chunks[0]))
    seen = set()
    kept = 0
    duplicates = 0
    empty = 0
    union = 0
    for block_start in range(0, total, block_size):
        block_stop = min(block_start + block_size, total)
        raw = {name: split.read(name, block_start, block_stop) for name in INPUT_FEATURES}
        target_block = split.read(TARGET, block_start, block_stop)
        keep_mask, counts = select_train_tiles(raw, target_block, seen)
        duplicates += counts["duplicates_removed"]
        empty += counts["empty_removed"]
        union += counts["union_removed"]
        if not bool(keep_mask.any()):
            continue
        filtered_raw = {name: raw[name][keep_mask] for name in INPUT_FEATURES}
        inputs = raw_to_inputs(filtered_raw, stats)
        count = int(keep_mask.sum())
        x_cache[kept:kept + count] = torch.from_numpy(
            np.asarray(inputs, dtype=np.float32)
        ).to(device=device, dtype=torch.float16)
        y_cache[kept:kept + count] = torch.from_numpy(
            np.asarray(target_block[keep_mask], dtype=np.float32)
        ).to(device=device, dtype=torch.int8)
        kept += count
    cleaning = {
        "original_tiles": int(total),
        "tiles_used": int(kept),
        "duplicates_removed": int(duplicates),
        "empty_removed": int(empty),
        "union_removed": int(union),
    }
    return x_cache[:kept], y_cache[:kept], cleaning


def selection_score(metrics) -> float | None:
    """Eval selection objective: mean of all-pixel and spread PR-AUC."""
    if not metrics:
        return None
    all_score = metrics.get("pr_auc_all")
    spread_score = metrics.get("pr_auc_spread")
    if all_score is None or spread_score is None:
        return None
    if not np.isfinite(all_score) or not np.isfinite(spread_score):
        return None
    return 0.5 * (float(all_score) + float(spread_score))


def build_unet_from_yaml(yaml_path, device):
    """Build the supplied SFSU U-Net architecture on ``device``."""
    args = read_unet_config(yaml_path)
    model = UNet(
        in_ch=int(args.get("in_ch", 13)),
        enc_channels=[int(c) for c in args.get("enc_channels", [32, 64, 128])],
        bottleneck_ch=int(args.get("bottleneck_ch", 256)),
        dropout=float(args.get("dropout", 0.1)),
    )
    return model.to(device)


def load_weights_into_model(model, weights_path, device):
    """Load a supplied ``.safetensors`` state dict strictly into ``model``."""
    from safetensors.torch import load_file

    state = load_file(str(weights_path), device="cpu")
    model.load_state_dict(state, strict=True)
    return model.to(device)


def metric_summary(metrics):
    """Compact copy of :func:`score_predictions` output for JSON/progress logs."""
    return {
        "pr_auc_all": float(metrics["pr_auc_all"]),
        "pr_auc_spread": float(metrics["pr_auc_spread"]),
        "brier_all": float(metrics["brier_all"]),
        "brier_spread": float(metrics["brier_spread"]),
        "all": copy.deepcopy(metrics["all"]),
        "spread": copy.deepcopy(metrics["spread"]),
        "unknown_label_cells": int(metrics["unknown_label_cells"]),
        "spread_region_cells": int(metrics["spread_region_cells"]),
    }


def _finite_stats(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"min": None, "mean": None, "max": None}
    return {
        "min": float(array.min()),
        "mean": float(array.mean()),
        "max": float(array.max()),
    }


def per_tile_probability_aggregates(probs, labels, prev):
    """Per-tile prediction and label aggregates over valid/spread pixels."""
    probs = np.asarray(probs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    prev = np.asarray(prev, dtype=np.float32)
    n_tiles = int(probs.shape[0])
    mean_all, mean_spread, brier_all = [], [], []
    positives_all, positives_spread = [], []
    for i in range(n_tiles):
        valid = valid_mask(labels[i])
        spread = spread_mask(labels[i], prev[i])
        positives_all.append(int((labels[i][valid] == 1).sum()))
        positives_spread.append(int((labels[i][spread] == 1).sum()))
        if bool(valid.any()):
            p = probs[i][valid].astype(np.float64)
            y = labels[i][valid].astype(np.float64)
            mean_all.append(float(p.mean()))
            brier_all.append(float(((p - y) ** 2).mean()))
        if bool(spread.any()):
            mean_spread.append(float(probs[i][spread].astype(np.float64).mean()))
    pos_all_stats = _finite_stats(positives_all)
    pos_all_stats["total"] = int(sum(positives_all))
    pos_spread_stats = _finite_stats(positives_spread)
    pos_spread_stats["total"] = int(sum(positives_spread))
    return {
        "tiles": n_tiles,
        "tiles_with_valid_cells": len(mean_all),
        "tiles_with_spread_cells": len(mean_spread),
        "positive_cells_per_tile_all": pos_all_stats,
        "positive_cells_per_tile_spread": pos_spread_stats,
        "tile_mean_probability_all": _finite_stats(mean_all),
        "tile_mean_probability_spread": _finite_stats(mean_spread),
        "tile_brier_all": _finite_stats(brier_all),
    }


def score_block(probs, labels, prev):
    """Full metric block including positives and per-tile aggregates."""
    summary = metric_summary(score_predictions(probs, labels, prev))
    summary["positives"] = {
        "all": int(summary["all"]["positive_cells"]),
        "spread": int(summary["spread"]["positive_cells"]),
    }
    summary["per_tile_aggregates"] = per_tile_probability_aggregates(probs, labels, prev)
    return summary


def evaluate_sfsu_seeds_on_eval(eval_x, eval_labels, eval_prev, weights_dir, device,
                                seed_names=DEFAULT_SEED_NAMES, batch_size=64):
    """Score original SFSU seeds on the eval split (used only for eval gate)."""
    from app.vision.sfsu_unet import load_model

    weights_dir = Path(weights_dir)
    yaml_path = weights_dir / "unet" / "unet.yaml"
    stats_path = weights_dir / "training_statistics.json"
    results = {}
    for seed_name in seed_names:
        weights_path = weights_dir / "unet" / f"{seed_name}.safetensors"
        if not weights_path.exists():
            raise FileNotFoundError(weights_path)
        model, _stats = load_model(weights_path, yaml_path, stats_path, device=device)
        probs = predict_cached(model, eval_x, device, batch_size=batch_size)
        results[seed_name] = metric_summary(score_predictions(probs, eval_labels, eval_prev))
        del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def eval_gate(fine_tuned_eval, sfsu_eval, seed_names=DEFAULT_SEED_NAMES):
    """Gate: every seed must improve both all and spread PR-AUC on eval."""
    per_seed = {}
    for seed_name in seed_names:
        ft = fine_tuned_eval[seed_name]
        base = sfsu_eval[seed_name]
        delta_all = float(ft["pr_auc_all"] - base["pr_auc_all"])
        delta_spread = float(ft["pr_auc_spread"] - base["pr_auc_spread"])
        per_seed[seed_name] = {
            "sfsu_eval_pr_auc_all": float(base["pr_auc_all"]),
            "sfsu_eval_pr_auc_spread": float(base["pr_auc_spread"]),
            "fine_tuned_eval_pr_auc_all": float(ft["pr_auc_all"]),
            "fine_tuned_eval_pr_auc_spread": float(ft["pr_auc_spread"]),
            "delta_pr_auc_all": delta_all,
            "delta_pr_auc_spread": delta_spread,
            "improved_all": bool(delta_all > 0),
            "improved_spread": bool(delta_spread > 0),
        }
    passed = all(
        row["improved_all"] and row["improved_spread"] for row in per_seed.values()
    )
    return {
        "passed": bool(passed),
        "rule": "positive PR-AUC gain on both all and spread for every seed on eval",
        "per_seed": per_seed,
    }


def fine_tune_seed(
    init_weights,
    yaml_path,
    device,
    train_x,
    train_y,
    eval_x,
    eval_labels,
    eval_prev,
    *,
    seed=0,
    epochs=10,
    batch_size=64,
    lr=1e-4,
    weight_decay=0.01,
    warmup_epochs=1,
    min_lr=1e-6,
    ema_decay=0.995,
    patience=4,
    positive_weight=3.0,
    bce_weight=0.7,
    dice_weight=0.3,
    grad_clip=1.0,
):
    """Fine-tune one warm-started seed and select the best EMA checkpoint on eval."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    model = build_unet_from_yaml(yaml_path, device)
    load_weights_into_model(model, init_weights, device)
    ema = ModelEMA(model, decay=ema_decay)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )

    n_train = int(train_x.shape[0])
    if n_train == 0:
        raise ValueError("train cache is empty")
    steps_per_epoch = max(1, n_train // int(batch_size)) if n_train >= int(batch_size) else 1
    total_steps = max(1, int(epochs) * steps_per_epoch)
    warmup_steps = max(0, int(warmup_epochs)) * steps_per_epoch
    min_ratio = float(min_lr) / float(lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: warmup_cosine(step, warmup_steps, total_steps, min_ratio),
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 1009)

    history = []
    best_score = -np.inf
    best_state = None
    best_epoch = None
    best_eval = None
    stale_epochs = 0
    n_full = (n_train // int(batch_size)) * int(batch_size) if n_train >= int(batch_size) else n_train

    for epoch in range(1, int(epochs) + 1):
        epoch_started = time.time()
        model.train()
        perm = torch.randperm(n_train, generator=generator)
        total_loss = 0.0
        steps = 0
        tiles = 0
        for start in range(0, n_full, int(batch_size)):
            idx = perm[start:start + int(batch_size)].to(device)
            x = train_x.index_select(0, idx).float()
            y = train_y.index_select(0, idx).float()
            transforms = torch.randint(
                0, len(D4_TRANSFORMS), (x.shape[0],), generator=generator
            )
            x, y = apply_d4_batch(x, y, transforms)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = combined_loss(
                logits,
                y,
                bce_weight=bce_weight,
                dice_weight=dice_weight,
                positive_weight=positive_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            scheduler.step()
            ema.update(model)
            total_loss += float(loss.detach().item())
            steps += 1
            tiles += int(x.shape[0])
        lr_used = float(optimizer.param_groups[0]["lr"])
        eval_probs = predict_cached(ema.ema, eval_x, device, batch_size=batch_size)
        eval_metrics = metric_summary(score_predictions(eval_probs, eval_labels, eval_prev))
        score = selection_score(eval_metrics)
        selected = False
        if score is not None and (not np.isfinite(best_score) or score > best_score):
            best_score = float(score)
            best_epoch = epoch
            best_eval = copy.deepcopy(eval_metrics)
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in ema.ema.state_dict().items()
            }
            stale_epochs = 0
            selected = True
        else:
            stale_epochs += 1
        entry = {
            "epoch": epoch,
            "lr": lr_used,
            "train_loss": round(total_loss / max(steps, 1), 6),
            "train_steps": steps,
            "train_tiles": tiles,
            "eval": eval_metrics,
            "selection_score": score,
            "selected_best": selected,
            "seconds": round(time.time() - epoch_started, 3),
            "device": str(torch.device(device)),
        }
        history.append(entry)
        print(
            f"seed {seed} epoch {epoch}/{epochs}: loss={entry['train_loss']:.5f} "
            f"eval PR-AUC all={eval_metrics['pr_auc_all']:.4f} "
            f"spread={eval_metrics['pr_auc_spread']:.4f} "
            f"selection={score:.4f} selected={selected} ({entry['seconds']}s)",
            flush=True,
        )
        if stale_epochs >= int(patience):
            print(f"seed {seed}: early stopping after {stale_epochs} stale epochs", flush=True)
            break
    if best_state is None:
        raise RuntimeError("no epoch produced a finite eval selection score")
    return {
        "best_state": best_state,
        "best_epoch": int(best_epoch),
        "best_eval_metrics": best_eval,
        "best_selection_score": float(best_score),
        "epoch_history": history,
        "steps_per_epoch": int(steps_per_epoch),
        "total_steps": int(total_steps),
    }


def _library_versions():
    import importlib.metadata

    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for dist, key in (
        ("torch", "torch"),
        ("numpy", "numpy"),
        ("scikit-learn", "sklearn"),
        ("safetensors", "safetensors"),
        ("zarr", "zarr"),
        ("numcodecs", "numcodecs"),
        ("rasterio", "rasterio"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
    ):
        try:
            versions[key] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def _current_command():
    return " ".join(
        shlex.quote(str(part))
        for part in [sys.executable, "-m", "app.vision.m4_proxy", *sys.argv[1:]]
    )


def _mean_seed_metrics(metrics_by_seed, seed_names):
    return {
        "pr_auc_all": float(np.mean([metrics_by_seed[s]["pr_auc_all"] for s in seed_names])),
        "pr_auc_spread": float(
            np.mean([metrics_by_seed[s]["pr_auc_spread"] for s in seed_names])
        ),
        "brier_all": float(np.mean([metrics_by_seed[s]["brier_all"] for s in seed_names])),
        "brier_spread": float(
            np.mean([metrics_by_seed[s]["brier_spread"] for s in seed_names])
        ),
    }


def _delta(metrics_values, reference):
    return {
        "pr_auc_all": float(metrics_values["pr_auc_all"] - reference["pr_auc_all"]),
        "pr_auc_spread": float(
            metrics_values["pr_auc_spread"] - reference["pr_auc_spread"]
        ),
    }


def run_experiment(
    ndws_dir,
    weights_dir,
    out=None,
    stats_path=None,
    epochs=10,
    batch_size=64,
    lr=1e-4,
    weight_decay=0.01,
    warmup_epochs=1,
    min_lr=1e-6,
    ema_decay=0.995,
    patience=4,
    positive_weight=3.0,
    bce_weight=0.7,
    dice_weight=0.3,
    device="auto",
    seed_names=DEFAULT_SEED_NAMES,
    command=None,
):
    """Run the bounded fine-tuning experiment and return the evaluation record."""
    started = time.time()
    ndws_dir = str(ndws_dir)
    weights_dir = Path(weights_dir)
    yaml_path = weights_dir / "unet" / "unet.yaml"
    stats_path = Path(stats_path) if stats_path is not None else weights_dir / "training_statistics.json"
    if not yaml_path.exists():
        raise FileNotFoundError(yaml_path)
    if not stats_path.exists():
        raise FileNotFoundError(stats_path)
    for seed_name in seed_names:
        weights_path = weights_dir / "unet" / f"{seed_name}.safetensors"
        if not weights_path.exists():
            raise FileNotFoundError(weights_path)

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    args = read_unet_config(yaml_path)
    resolved = resolve_device(torch, device)
    architecture = build_unet_from_yaml(yaml_path, "cpu")
    parameter_count = int(sum(p.numel() for p in architecture.parameters()))
    del architecture
    environment = environment_metadata(torch, resolved)
    versions = _library_versions()
    if command is None:
        command = _current_command()

    seed_mapping = {}
    for index, seed_name in enumerate(seed_names):
        try:
            seed_mapping[seed_name] = int(str(seed_name).replace("seed", ""))
        except ValueError:
            seed_mapping[seed_name] = index

    # Build caches and read eval labels before training (eval selection only).
    cache_started = time.time()
    train_split = NDWSSplit.open(ndws_dir, "train")
    eval_split = NDWSSplit.open(ndws_dir, "eval")
    try:
        total_train = int(train_split.n_tiles)
        total_eval = int(eval_split.n_tiles)
        train_x, train_y, train_cleaning = build_filtered_train_cache(
            train_split, stats, resolved
        )
        eval_x, _ = build_device_input_cache(
            eval_split, stats, resolved, include_target=False, batch_size=256
        )
        eval_labels = eval_split.read(TARGET, 0, total_eval)
        eval_prev = eval_split.read("PrevFireMask", 0, total_eval)
    finally:
        train_split.close()
        eval_split.close()
    cache_seconds = time.time() - cache_started
    print(
        f"train cache: {train_cleaning['tiles_used']}/{train_cleaning['original_tiles']} tiles "
        f"(duplicates={train_cleaning['duplicates_removed']}, "
        f"empty={train_cleaning['empty_removed']}), eval tiles={total_eval}, "
        f"cache={cache_seconds:.1f}s device={resolved}",
        flush=True,
    )

    # Eval-only baseline scores for the keep/reject gate.
    sfsu_eval = evaluate_sfsu_seeds_on_eval(
        eval_x, eval_labels, eval_prev, weights_dir, resolved,
        seed_names=seed_names, batch_size=batch_size,
    )

    seeds_result = {}
    best_states = {}
    eval_fine_tuned = {}
    training_started = time.time()
    for seed_name in seed_names:
        seed_value = seed_mapping[seed_name]
        init_weights = weights_dir / "unet" / f"{seed_name}.safetensors"
        seed_result = fine_tune_seed(
            init_weights,
            yaml_path,
            resolved,
            train_x,
            train_y,
            eval_x,
            eval_labels,
            eval_prev,
            seed=seed_value,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            warmup_epochs=warmup_epochs,
            min_lr=min_lr,
            ema_decay=ema_decay,
            patience=patience,
            positive_weight=positive_weight,
            bce_weight=bce_weight,
            dice_weight=dice_weight,
        )
        best_states[seed_name] = seed_result.pop("best_state")
        eval_fine_tuned[seed_name] = seed_result["best_eval_metrics"]
        seed_result.update({
            "seed_name": seed_name,
            "train_seed": seed_value,
            "init_weights": str(init_weights),
            "init_weights_file": init_weights.name,
        })
        seeds_result[seed_name] = seed_result
        print(
            f"seed {seed_name}: best epoch={seed_result['best_epoch']} "
            f"eval all={seed_result['best_eval_metrics']['pr_auc_all']:.4f} "
            f"spread={seed_result['best_eval_metrics']['pr_auc_spread']:.4f}",
            flush=True,
        )
    training_seconds = time.time() - training_started
    gate = eval_gate(eval_fine_tuned, sfsu_eval, seed_names=seed_names)
    print(f"eval gate passed={gate['passed']}", flush=True)

    # The test split is opened only now, after all checkpoints are frozen.
    del train_x, train_y
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    test_started = time.time()
    test_split = NDWSSplit.open(ndws_dir, "test")
    try:
        total_test = int(test_split.n_tiles)
        test_labels = test_split.read(TARGET, 0, total_test)
        test_prev = test_split.read("PrevFireMask", 0, total_test)
        test_x, _ = build_device_input_cache(
            test_split, stats, resolved, include_target=False, batch_size=256
        )
    finally:
        test_split.close()

    # Score each frozen fine-tuned seed once, plus its probability ensemble.
    metrics = {}
    probs_by_seed = {}
    for seed_name in seed_names:
        model = build_unet_from_yaml(yaml_path, resolved)
        model.load_state_dict(best_states[seed_name], strict=True)
        model.eval()
        probs = predict_cached(model, test_x, resolved, batch_size=batch_size)
        probs_by_seed[seed_name] = probs
        metrics[seed_name] = score_block(probs, test_labels, test_prev)
        del model
    ensemble_probs = np.mean(
        np.stack([probs_by_seed[name] for name in seed_names], axis=0), axis=0
    ).astype(np.float32)
    metrics["ensemble"] = score_block(ensemble_probs, test_labels, test_prev)

    # Original SFSU weights on the identical test split (for comparison only).
    from app.vision.sfsu_unet import load_model

    sfsu_test_probs = []
    for seed_name in seed_names:
        model, _stats = load_model(
            weights_dir / "unet" / f"{seed_name}.safetensors",
            yaml_path,
            stats_path,
            device=resolved,
        )
        probs = predict_cached(model, test_x, resolved, batch_size=batch_size)
        sfsu_test_probs.append(probs)
        metrics[f"sfsu_{seed_name}"] = score_block(probs, test_labels, test_prev)
        del model
    sfsu_ensemble_probs = np.mean(np.stack(sfsu_test_probs, axis=0), axis=0).astype(np.float32)
    metrics["sfsu_ensemble"] = score_block(sfsu_ensemble_probs, test_labels, test_prev)

    persistence_probs = np.where(test_prev == 1, 1.0, 0.0).astype(np.float32)
    metrics["persistence"] = score_block(persistence_probs, test_labels, test_prev)
    test_evaluation_seconds = time.time() - test_started
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tile_rows = per_tile_counts(test_labels, test_prev)
    valid = valid_mask(test_labels)
    spread = spread_mask(test_labels, test_prev)
    counts = {
        "tiles": int(total_test),
        "split_tiles": int(total_test),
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
    per_seed_mean = _mean_seed_metrics(metrics, seed_names)
    sfsu_seed_mean = _mean_seed_metrics(
        {f"sfsu_{name}": metrics[f"sfsu_{name}"] for name in seed_names},
        [f"sfsu_{name}" for name in seed_names],
    )
    this_experiment = {
        "per_seed_mean": per_seed_mean,
        "ensemble": {
            "pr_auc_all": float(metrics["ensemble"]["pr_auc_all"]),
            "pr_auc_spread": float(metrics["ensemble"]["pr_auc_spread"]),
            "brier_all": float(metrics["ensemble"]["brier_all"]),
            "brier_spread": float(metrics["ensemble"]["brier_spread"]),
        },
        "sfsu_computed_seed_mean": sfsu_seed_mean,
        "sfsu_computed_ensemble": {
            "pr_auc_all": float(metrics["sfsu_ensemble"]["pr_auc_all"]),
            "pr_auc_spread": float(metrics["sfsu_ensemble"]["pr_auc_spread"]),
            "brier_all": float(metrics["sfsu_ensemble"]["brier_all"]),
            "brier_spread": float(metrics["sfsu_ensemble"]["brier_spread"]),
        },
    }
    comparisons = {
        "reference": copy.deepcopy(REFERENCE_METRICS),
        "this_experiment": this_experiment,
        "deltas": {
            "per_seed_mean_minus_reference": {
                name: _delta(per_seed_mean, ref)
                for name, ref in REFERENCE_METRICS.items()
            },
            "ensemble_minus_reference": {
                name: _delta(metrics["ensemble"], ref)
                for name, ref in REFERENCE_METRICS.items()
            },
        },
    }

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
        "tiles_evaluated": int(total_test),
        "full_test_split": True,
        "split_usage": {
            "train": {
                "tiles_used": int(train_cleaning["tiles_used"]),
                "split_tiles": int(total_train),
                "labels_used_for_training": True,
                "train_only_cleaning": train_cleaning,
            },
            "eval": {
                "tiles_used": int(total_eval),
                "split_tiles": int(total_eval),
                "labels_used_for_selection": True,
            },
            "test": {
                "tiles_used": int(total_test),
                "split_tiles": int(total_test),
                "labels_used_for_training_or_selection": False,
            },
        },
        "seeds": {
            "model_seeds": list(seed_names),
            "train_seed_values": dict(seed_mapping),
            "init_weights": {
                name: f"{name}.safetensors" for name in seed_names
            },
        },
        "device": environment,
        "environment": versions,
        "config": {
            "experiment": "warm-started SFSU U-Net fine-tuning with vector-consistent D4 augmentation, weighted BCE + Soft Dice, and EMA",
            "architecture": "SFSU NDWS U-Net (3 encoder levels, ConvBlock x2 per level, MaxPool, ConvTranspose decoder)",
            "in_ch": int(args.get("in_ch", 13)),
            "enc_channels": [int(c) for c in args.get("enc_channels", [32, 64, 128])],
            "bottleneck_ch": int(args.get("bottleneck_ch", 256)),
            "dropout": float(args.get("dropout", 0.1)),
            "parameters": parameter_count,
            "epochs_max": int(epochs),
            "patience": int(patience),
            "batch_size": int(batch_size),
            "optimizer": "AdamW",
            "lr": float(lr),
            "min_lr": float(min_lr),
            "warmup_epochs": int(warmup_epochs),
            "scheduler": "linear warmup then cosine decay (upstream LambdaLR schedule)",
            "weight_decay": float(weight_decay),
            "grad_clip": 1.0,
            "loss": {
                "name": "0.7 * masked weighted BCE + 0.3 * masked Soft Dice",
                "bce_weight": float(bce_weight),
                "dice_weight": float(dice_weight),
                "positive_weight": float(positive_weight),
                "unknown_label_policy": "label -1 ignored in both loss and metrics",
            },
            "ema_decay": float(ema_decay),
            "augmentation": "random D4 flips/90-degree rotations on full 64x64 tiles with wind-direction sin/cos vector correction",
            "precision": "float32 (device input cache float16, model/loss float32)",
            "selection_split": "eval",
            "selection_metric": "mean_pr_auc_all_spread = 0.5 * (PR-AUC all + PR-AUC spread)",
            "test_used_for_training_or_selection": False,
            "preprocessing_statistics": str(stats_path),
            "preprocessing_statistics_source": "supplied SFSU training_statistics.json (training split; frozen, never refit on eval/test)",
            "input_cache": "cuda_float16_device_cache" if resolved.startswith("cuda") else "cpu_float16_device_cache",
        },
        "runtime_seconds": None,
        "training_seconds": round(training_seconds, 3),
        "cache_seconds": round(cache_seconds, 3),
        "test_evaluation_seconds": round(test_evaluation_seconds, 3),
        "dataset_counts": counts,
        "per_tile_counts": {
            "summary": {
                "total_preview_rows": len(tile_rows),
                "next_positive_min": min(r["next_positive_cells"] for r in tile_rows),
                "next_positive_mean": round(
                    float(np.mean([r["next_positive_cells"] for r in tile_rows])), 4
                ),
                "next_positive_max": max(r["next_positive_cells"] for r in tile_rows),
                "spread_positive_min": min(r["spread_positive_cells"] for r in tile_rows),
                "spread_positive_mean": round(
                    float(np.mean([r["spread_positive_cells"] for r in tile_rows])), 4
                ),
                "spread_positive_max": max(r["spread_positive_cells"] for r in tile_rows),
            },
            "per_tile": tile_rows,
        },
        "seeds_detail": seeds_result,
        "eval_sfsu_baseline": sfsu_eval,
        "eval_fine_tuned": eval_fine_tuned,
        "eval_gate": gate,
        "metrics": metrics,
        "comparisons": comparisons,
        "original_m4": {
            "model": "eitanlebras/fire-spread-forecast-v1-small",
            "weights_found": False,
            "evaluated": False,
            "status": "skip",
            "blocker": (
                "Hugging Face API for the original M4 repo returned HTTP 401 Unauthorized; "
                "research found no publicly obtainable weights, fork, mirror, or archive. "
                "No original M4 score on the NDWS test split could be computed."
            ),
            "sfsu_is_only_proxy": True,
            "proxy_statement": (
                "SFSU NDWS U-Net is only a proxy for M4. This experiment is external "
                "NDWS evidence, not the original M4 model and not PS1/CAL01 evidence."
            ),
            "checked_at": "2026-12-24",
            "evidence": {
                "huggingface_api_url": "https://huggingface.co/api/models/eitanlebras/fire-spread-forecast-v1-small",
                "huggingface_api_http_status": 401,
                "search_note": "No public weights, forks, mirrors, or archive copies were found (see docs/vision/M4_PROXY_RESEARCH.md).",
            },
        },
        "metric_definitions": {
            "pr_auc_all": "step-wise average precision over cells whose next-day label is 0 or 1 (label -1 excluded); ties grouped",
            "pr_auc_spread": "same, restricted to labels known and PrevFireMask == 0 (prev unknown -1 excluded)",
            "brier_all": "mean((probability - next_day_fire)^2) over known next-day labels",
            "brier_spread": "same, on the spread region",
            "persistence_probability": "1 where PrevFireMask == 1 else 0 (unknown previous pixels treated as 0 only on the all-cell region; excluded from spread region)",
            "positive_cells": "count of next-day FireMask == 1 cells in the scored region",
            "per_seed_mean": "unweighted mean of the three fine-tuned seed metric values",
            "ensemble": "mean of the three fine-tuned seed probability maps, scored once",
            "selection_score": "0.5 * (eval PR-AUC all + eval PR-AUC spread), used only on eval",
        },
        "provenance": {
            "script": "app/vision/m4_proxy.py",
            "ndws_dir": ndws_dir,
            "weights_dir": str(weights_dir),
            "stats_path": str(stats_path),
            "unet_yaml": str(yaml_path),
            "train_archive": str(split_path(ndws_dir, "train")),
            "eval_archive": str(split_path(ndws_dir, "eval")),
            "test_archive": str(split_path(ndws_dir, "test")),
            "command": command,
            "python_executable": sys.executable,
            "weights_saved": False,
            "weights_note": "Best EMA state kept in memory only; no model weights written or committed.",
            "raw_data_committed": False,
            "artifact_wired_into_ps1_replay_api_ui": False,
        },
        "limitations": [
            "External US-only, 1 km, next-day dataset; not PS1 100 m / 10-minute data or CAL01 evidence.",
            "NDWS splits are random, not temporal or spatial, so scores may be optimistic.",
            "SFSU U-Net is a proxy only; the original M4 weights are unavailable and were not evaluated.",
            "Warm-start fine-tuning uses the same NDWS train split the SFSU proxy was trained on; gains may reflect re-fitting rather than new information.",
            "Every NDWS tile has fire today; models were not trained to detect new far-away ignitions.",
            "Labels are satellite fire detections that miss fire under cloud/smoke.",
            "Nothing in this experiment is wired into PS1 replay, the API, or the UI.",
        ],
    }
    result["runtime_seconds"] = round(time.time() - started, 3)
    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8"
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Bounded M4 proxy experiment: fine-tune SFSU NDWS U-Net (external dataset, not PS1)"
    )
    parser.add_argument("--ndws-dir", default="data/vision/ndws/data")
    parser.add_argument("--weights-dir", default="data/vision/sfsu_unet")
    parser.add_argument("--stats", default=None)
    parser.add_argument("--out", default="docs/vision/m4_proxy_eval.json")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--positive-weight", type=float, default=3.0)
    parser.add_argument("--bce-weight", type=float, default=0.7)
    parser.add_argument("--dice-weight", type=float, default=0.3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", default=",".join(DEFAULT_SEED_NAMES))
    args = parser.parse_args(argv)
    seed_names = tuple(s.strip() for s in args.seeds.split(",") if s.strip())
    result = run_experiment(
        args.ndws_dir,
        args.weights_dir,
        out=args.out,
        stats_path=args.stats,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
        ema_decay=args.ema_decay,
        patience=args.patience,
        positive_weight=args.positive_weight,
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        device=args.device,
        seed_names=seed_names,
        command=_current_command(),
    )
    m = result["metrics"]["ensemble"]
    mean = result["comparisons"]["this_experiment"]["per_seed_mean"]
    print(
        f"M4 proxy (SFSU fine-tune) test ensemble: PR-AUC all={m['pr_auc_all']:.4f}, "
        f"spread={m['pr_auc_spread']:.4f}; per-seed mean all={mean['pr_auc_all']:.4f}, "
        f"spread={mean['pr_auc_spread']:.4f}; eval gate passed={result['eval_gate']['passed']} "
        f"device={result['device']['device']} runtime={result['runtime_seconds']}s "
        f"out={args.out} [{LABEL}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
