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
DEFAULT_BLEND_ALPHAS = tuple(round(i / 10.0, 1) for i in range(11))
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


def read_raw_features(split, start=0, stop=None):
    """Read all 12 raw NDWS input layers for a split range in stored order."""
    from app.vision.ndws import FEATURES

    stop = int(split.n_tiles if stop is None else min(int(stop), split.n_tiles))
    return {name: split.read(name, int(start), stop) for name in FEATURES}


def build_sfsu_cache_from_raw(raw, stats, device, batch_size=256):
    """Clean already-read raw features into an SFSU float16 input cache."""
    n_tiles = int(raw["PrevFireMask"].shape[0])
    x_cache = torch.empty((n_tiles, 13, 64, 64), dtype=torch.float16, device=device)
    for start in range(0, n_tiles, int(batch_size)):
        stop = min(start + int(batch_size), n_tiles)
        chunk = {name: raw[name][start:stop] for name in INPUT_FEATURES}
        inputs = raw_to_inputs(chunk, stats)
        x_cache[start:stop] = torch.from_numpy(
            np.asarray(inputs, dtype=np.float32)
        ).to(device=device, dtype=torch.float16)
    return x_cache


def predict_r5_average(raw_features, device, batch_size=64):
    """Return the R5 five-seed average probability map for raw NDWS tiles."""
    from app.vision.r5_unet import load_models, predict_batch

    models = load_models(device=device)
    n_tiles = int(raw_features["PrevFireMask"].shape[0])
    probs = np.empty((n_tiles, 64, 64), dtype=np.float32)
    for start in range(0, n_tiles, int(batch_size)):
        stop = min(start + int(batch_size), n_tiles)
        batch = {name: values[start:stop] for name, values in raw_features.items()}
        probs[start:stop] = predict_batch(models, batch, device=device).astype(np.float32)
    return probs


def blend_probabilities(proxy_probs, r5_probs, alpha_on_proxy):
    """Linear probability blend: alpha * proxy + (1 - alpha) * R5."""
    alpha = float(alpha_on_proxy)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha_on_proxy must be in [0, 1]")
    proxy = np.asarray(proxy_probs, dtype=np.float32)
    r5 = np.asarray(r5_probs, dtype=np.float32)
    if proxy.shape != r5.shape:
        raise ValueError(f"shape mismatch: proxy {proxy.shape} vs R5 {r5.shape}")
    return (alpha * proxy + (1.0 - alpha) * r5).astype(np.float32)


def choose_blend_alpha(rows):
    """Pick the eval blend row with highest finite selection score; ties -> lower alpha."""
    valid = [
        row for row in rows
        if row.get("selection_score") is not None
        and np.isfinite(row["selection_score"])
    ]
    if not valid:
        raise ValueError("no blend candidate has a finite selection score")
    return max(
        valid,
        key=lambda row: (float(row["selection_score"]), -float(row["alpha_on_proxy"])),
    )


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


def candidate_is_better(candidate_eval, baseline_eval, best_score,
                        require_both_improve=False):
    """Return (accepted, score) for an eval candidate under the selection rule."""
    score = selection_score(candidate_eval)
    if score is None:
        return False, None
    if np.isfinite(best_score) and score <= best_score:
        return False, score
    if require_both_improve and baseline_eval is not None:
        if not (
            candidate_eval["pr_auc_all"] >= baseline_eval["pr_auc_all"]
            and candidate_eval["pr_auc_spread"] >= baseline_eval["pr_auc_spread"]
        ):
            return False, score
    return True, score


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
    baseline_eval_metrics=None,
    require_both_improve=False,
):
    """Fine-tune one warm-started seed and select the best EMA checkpoint on eval."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    model = build_unet_from_yaml(yaml_path, device)
    load_weights_into_model(model, init_weights, device)
    initial_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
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
    if baseline_eval_metrics is not None:
        best_score = selection_score(baseline_eval_metrics)
        if best_score is None:
            raise ValueError("baseline_eval_metrics has no finite PR-AUC")
        best_score = float(best_score)
        best_state = initial_state
        best_epoch = 0
        best_eval = copy.deepcopy(baseline_eval_metrics)
    else:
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
        selected, score = candidate_is_better(
            eval_metrics,
            baseline_eval_metrics,
            best_score,
            require_both_improve=require_both_improve,
        )
        if selected:
            best_score = float(score)
            best_epoch = epoch
            best_eval = copy.deepcopy(eval_metrics)
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in ema.ema.state_dict().items()
            }
            stale_epochs = 0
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
        "baseline_eval_metrics": copy.deepcopy(baseline_eval_metrics),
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


def run_experiment_v2(
    ndws_dir,
    weights_dir,
    out=None,
    stats_path=None,
    epochs=2,
    batch_size=64,
    lr=2e-5,
    weight_decay=0.01,
    warmup_epochs=0,
    min_lr=2e-6,
    ema_decay=0.995,
    patience=2,
    positive_weight=3.0,
    bce_weight=1.0,
    dice_weight=0.0,
    device="auto",
    seed_names=DEFAULT_SEED_NAMES,
    command=None,
    skip_finetune=False,
):
    """Run the predeclared v2 experiments and return the evaluation record.

    Experiment 1: gentle warm-started BCE-only fine-tuning with epoch-0 SFSU
    fallback, accepted per seed only when both eval PR-AUC metrics do not drop.
    Experiment 2: eval-chosen probability blend of the selected proxy ensemble
    and the R5 five-seed average, with blend weights frozen on eval before the
    untouched test split is opened once.
    """
    started = time.time()
    ndws_dir = str(ndws_dir)
    weights_dir = Path(weights_dir)
    yaml_path = weights_dir / "unet" / "unet.yaml"
    stats_path = (
        Path(stats_path) if stats_path is not None
        else weights_dir / "training_statistics.json"
    )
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

    predeclared = {
        "experiment_1_gentle_finetune": {
            "goal": "fix eval regression with warm-started SFSU seeds and per-seed epoch-0 fallback",
            "init_weights": {name: f"{name}.safetensors" for name in seed_names},
            "train_split": "NDWS train, deduplicated/empty-filtered train-only cleaning",
            "eval_split": "NDWS eval for checkpoint selection and gate only",
            "loss": "1.0 * masked weighted BCE (pos_weight=3), 0.0 * Dice",
            "optimizer": "AdamW",
            "lr": float(lr),
            "min_lr": float(min_lr),
            "warmup_epochs": int(warmup_epochs),
            "weight_decay": float(weight_decay),
            "ema_decay": float(ema_decay),
            "batch_size": int(batch_size),
            "epochs_max": int(epochs),
            "patience": int(patience),
            "augmentation": "vector-consistent D4 flips/90-degree rotations",
            "selection_rule": (
                "For each seed compare epoch-0 original SFSU metrics against end-of-epoch EMA "
                "candidates on eval; accept a candidate only if both PR-AUC all and PR-AUC "
                "spread are >= epoch-0 and mean(all, spread) is higher. Otherwise keep epoch-0."
            ),
        },
        "experiment_2_eval_chosen_blend_with_r5": {
            "goal": "try to beat R5 by blending the selected proxy ensemble with the R5 five-seed average",
            "proxy_ensemble": "equal mean of selected seed0-seed2 probability maps",
            "r5_ensemble": "equal mean of R5 five copies from local app/vision/weights/r5/r5_seeds0-4.safetensors",
            "blend_grid_alpha_on_proxy": list(DEFAULT_BLEND_ALPHAS),
            "selection_rule": (
                "On eval only, choose alpha maximizing 0.5*(PR-AUC all + PR-AUC spread); "
                "ties go to the lower alpha (more R5). Freeze alpha and checkpoints before test."
            ),
            "success_rule": (
                "Beats R5 only if selected alpha > 0, selected blend eval score > pure R5 eval "
                "score, and test PR-AUC all and spread both exceed R5 reference and recomputed R5."
            ),
        },
        "frozen_before_test": True,
        "test_labels_used_for_training_or_selection": False,
    }
    predeclared["experiment_1_gentle_finetune"]["executed"] = not bool(skip_finetune)
    predeclared["experiment_1_gentle_finetune"]["status"] = (
        "not_executed_before_test_concurrent_gpu_contention_epoch0_fallback_used"
        if skip_finetune else "executed"
    )
    predeclared["experiment_2_eval_chosen_blend_with_r5"]["executed"] = True

    cache_started = time.time()
    if skip_finetune:
        train_meta = NDWSSplit.open(ndws_dir, "train")
        try:
            total_train = int(train_meta.n_tiles)
        finally:
            train_meta.close()
        eval_split = NDWSSplit.open(ndws_dir, "eval")
        try:
            total_eval = int(eval_split.n_tiles)
            eval_raw = read_raw_features(eval_split, 0, total_eval)
            eval_labels = eval_split.read(TARGET, 0, total_eval)
            eval_prev = eval_split.read("PrevFireMask", 0, total_eval)
        finally:
            eval_split.close()
        train_x = train_y = None
        train_cleaning = {
            "original_tiles": int(total_train),
            "tiles_used": 0,
            "skipped": True,
            "reason": "Experiment 1 fine-tuning was not executed; epoch-0 SFSU fallback was frozen before test.",
        }
    else:
        train_split = NDWSSplit.open(ndws_dir, "train")
        eval_split = NDWSSplit.open(ndws_dir, "eval")
        try:
            total_train = int(train_split.n_tiles)
            total_eval = int(eval_split.n_tiles)
            train_x, train_y, train_cleaning = build_filtered_train_cache(
                train_split, stats, resolved
            )
            eval_raw = read_raw_features(eval_split, 0, total_eval)
            eval_labels = eval_split.read(TARGET, 0, total_eval)
            eval_prev = eval_split.read("PrevFireMask", 0, total_eval)
        finally:
            train_split.close()
            eval_split.close()
    eval_x = build_sfsu_cache_from_raw(eval_raw, stats, resolved)
    cache_seconds = time.time() - cache_started
    print(
        f"train cache: {train_cleaning.get('tiles_used')}/{train_cleaning.get('original_tiles')} tiles "
        f"(skipped={skip_finetune}), eval tiles={total_eval}, "
        f"cache={cache_seconds:.1f}s device={resolved}",
        flush=True,
    )

    # Eval baseline metrics and probabilities for the original SFSU seeds.
    from app.vision.sfsu_unet import load_model

    sfsu_eval = {}
    sfsu_eval_probs = {}
    for seed_name in seed_names:
        model, _stats = load_model(
            weights_dir / "unet" / f"{seed_name}.safetensors",
            yaml_path,
            stats_path,
            device=resolved,
        )
        probs = predict_cached(model, eval_x, resolved, batch_size=batch_size)
        sfsu_eval_probs[seed_name] = probs
        sfsu_eval[seed_name] = metric_summary(
            score_predictions(probs, eval_labels, eval_prev)
        )
        del model
    sfsu_eval_ensemble_probs = np.mean(
        np.stack([sfsu_eval_probs[name] for name in seed_names], axis=0), axis=0
    ).astype(np.float32)
    sfsu_eval_ensemble = metric_summary(
        score_predictions(sfsu_eval_ensemble_probs, eval_labels, eval_prev)
    )

    seeds_result = {}
    best_states = {}
    eval_selected_metrics = {}
    eval_selected_probs = {}
    training_started = time.time()
    for seed_name in seed_names:
        seed_value = seed_mapping[seed_name]
        init_weights = weights_dir / "unet" / f"{seed_name}.safetensors"
        if skip_finetune:
            best_states[seed_name] = None
            selected_eval = sfsu_eval[seed_name]
            selected_eval_probs = sfsu_eval_probs[seed_name]
            selected_source = "epoch0_sfsu_fallback_finetune_skipped"
            seed_result = {
                "best_epoch": 0,
                "best_eval_metrics": copy.deepcopy(selected_eval),
                "baseline_eval_metrics": copy.deepcopy(selected_eval),
                "best_selection_score": selection_score(selected_eval),
                "epoch_history": [],
                "steps_per_epoch": 0,
                "total_steps": 0,
            }
        else:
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
                baseline_eval_metrics=sfsu_eval[seed_name],
                require_both_improve=True,
            )
            best_states[seed_name] = seed_result.pop("best_state")
            selected_eval = seed_result["best_eval_metrics"]
            if seed_result["best_epoch"] == 0:
                selected_eval_probs = sfsu_eval_probs[seed_name]
                selected_source = "epoch0_sfsu_fallback"
            else:
                model = build_unet_from_yaml(yaml_path, resolved)
                model.load_state_dict(best_states[seed_name], strict=True)
                model.eval()
                selected_eval_probs = predict_cached(
                    model, eval_x, resolved, batch_size=batch_size
                )
                del model
                selected_source = "gentle_fine_tune_ema"
        eval_selected_metrics[seed_name] = selected_eval
        eval_selected_probs[seed_name] = selected_eval_probs
        seed_result.update({
            "seed_name": seed_name,
            "train_seed": seed_value,
            "init_weights": str(init_weights),
            "init_weights_file": init_weights.name,
            "selected_source": selected_source,
        })
        seeds_result[seed_name] = seed_result
        print(
            f"seed {seed_name}: selected epoch={seed_result['best_epoch']} "
            f"source={selected_source} eval all={selected_eval['pr_auc_all']:.4f} "
            f"spread={selected_eval['pr_auc_spread']:.4f}",
            flush=True,
        )
    training_seconds = time.time() - training_started

    # Eval gate: no per-seed regression on either PR-AUC metric.
    strict_gate = eval_gate(eval_selected_metrics, sfsu_eval, seed_names=seed_names)
    no_regression = True
    for seed_name in seed_names:
        row = strict_gate["per_seed"][seed_name]
        selected_eval = eval_selected_metrics[seed_name]
        baseline_eval = sfsu_eval[seed_name]
        non_regression = bool(
            selected_eval["pr_auc_all"] >= baseline_eval["pr_auc_all"]
            and selected_eval["pr_auc_spread"] >= baseline_eval["pr_auc_spread"]
        )
        row["chosen_epoch"] = int(seeds_result[seed_name]["best_epoch"])
        row["selected_source"] = seeds_result[seed_name]["selected_source"]
        row["non_regression_both"] = non_regression
        row["strict_positive_both"] = bool(
            row["delta_pr_auc_all"] > 0 and row["delta_pr_auc_spread"] > 0
        )
        no_regression = no_regression and non_regression
    eval_gate_v2 = {
        "passed": bool(no_regression),
        "rule": (
            "selected per-seed eval PR-AUC all and spread must be >= original SFSU "
            "(epoch-0 fallback is allowed); strict_positive_all_seeds is reported separately"
        ),
        "strict_positive_all_seeds": bool(strict_gate["passed"]),
        "per_seed": strict_gate["per_seed"],
    }
    print(f"eval no-regression gate passed={eval_gate_v2['passed']} "
          f"strict_all_seeds={eval_gate_v2['strict_positive_all_seeds']}", flush=True)

    # Selected proxy ensemble on eval.
    proxy_eval_probs = np.mean(
        np.stack([eval_selected_probs[name] for name in seed_names], axis=0), axis=0
    ).astype(np.float32)
    proxy_eval_metrics = metric_summary(
        score_predictions(proxy_eval_probs, eval_labels, eval_prev)
    )

    # R5 average on eval and eval grid for the blend with the proxy ensemble.
    r5_eval_probs = predict_r5_average(eval_raw, resolved, batch_size=batch_size)
    r5_eval_metrics = metric_summary(
        score_predictions(r5_eval_probs, eval_labels, eval_prev)
    )
    r5_eval_selection_score = selection_score(r5_eval_metrics)
    blend_rows = []
    for alpha in DEFAULT_BLEND_ALPHAS:
        blend_probs = blend_probabilities(proxy_eval_probs, r5_eval_probs, alpha)
        metrics_row = metric_summary(
            score_predictions(blend_probs, eval_labels, eval_prev)
        )
        blend_rows.append({
            "alpha_on_proxy": float(alpha),
            "alpha_on_r5": float(round(1.0 - float(alpha), 1)),
            "metrics": metrics_row,
            "selection_score": selection_score(metrics_row),
            "selected": False,
        })
    selected_blend_row = choose_blend_alpha(blend_rows)
    selected_alpha = float(selected_blend_row["alpha_on_proxy"])
    for row in blend_rows:
        row["selected"] = bool(row["alpha_on_proxy"] == selected_alpha)
    eval_blend_beats_r5 = bool(
        selected_alpha > 0.0
        and selected_blend_row["selection_score"] is not None
        and r5_eval_selection_score is not None
        and selected_blend_row["selection_score"] > r5_eval_selection_score
    )
    print(
        f"eval selection frozen: alpha_on_proxy={selected_alpha} "
        f"blend_score={selected_blend_row['selection_score']:.4f} "
        f"r5_score={r5_eval_selection_score:.4f} "
        f"eval_blend_beats_r5={eval_blend_beats_r5}",
        flush=True,
    )

    # Freeze everything, drop train/eval tensors, then open test once.
    del train_x, train_y, eval_x, eval_raw, eval_selected_probs
    del sfsu_eval_probs, sfsu_eval_ensemble_probs, proxy_eval_probs, r5_eval_probs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    test_started = time.time()
    test_split = NDWSSplit.open(ndws_dir, "test")
    try:
        total_test = int(test_split.n_tiles)
        test_raw = read_raw_features(test_split, 0, total_test)
        test_labels = test_split.read(TARGET, 0, total_test)
        test_prev = test_split.read("PrevFireMask", 0, total_test)
    finally:
        test_split.close()
    test_x = build_sfsu_cache_from_raw(test_raw, stats, resolved)

    metrics = {}
    test_selected_probs = {}
    for seed_name in seed_names:
        model = build_unet_from_yaml(yaml_path, resolved)
        if best_states[seed_name] is None:
            init_weights = weights_dir / "unet" / f"{seed_name}.safetensors"
            load_weights_into_model(model, init_weights, resolved)
        else:
            model.load_state_dict(best_states[seed_name], strict=True)
        model.eval()
        probs = predict_cached(model, test_x, resolved, batch_size=batch_size)
        test_selected_probs[seed_name] = probs
        metrics[seed_name] = score_block(probs, test_labels, test_prev)
        del model
    proxy_test_probs = np.mean(
        np.stack([test_selected_probs[name] for name in seed_names], axis=0), axis=0
    ).astype(np.float32)
    metrics["proxy_ensemble"] = score_block(proxy_test_probs, test_labels, test_prev)
    r5_test_probs = predict_r5_average(test_raw, resolved, batch_size=batch_size)
    metrics["r5_average"] = score_block(r5_test_probs, test_labels, test_prev)
    selected_blend_probs = blend_probabilities(
        proxy_test_probs, r5_test_probs, selected_alpha
    )
    metrics["selected_blend"] = score_block(
        selected_blend_probs, test_labels, test_prev
    )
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
    previous_v1 = {
        "per_seed_mean": {
            "pr_auc_all": 0.3571, "pr_auc_spread": 0.2643,
            "brier_all": 0.013419, "brier_spread": 0.010268,
            "source": "docs/vision/m4_proxy_eval.json",
        },
        "ensemble": {
            "pr_auc_all": 0.3643, "pr_auc_spread": 0.2715,
            "brier_all": 0.013069, "brier_spread": 0.009971,
            "source": "docs/vision/m4_proxy_eval.json",
        },
        "sfsu_recomputed_ensemble": {
            "pr_auc_all": 0.3612, "pr_auc_spread": 0.2659,
            "brier_all": 0.011719, "brier_spread": 0.009437,
            "source": "docs/vision/m4_proxy_eval.json",
        },
    }
    comparisons = {
        "reference": copy.deepcopy(REFERENCE_METRICS),
        "previous_v1": previous_v1,
        "this_experiment": {
            "per_seed_mean": per_seed_mean,
            "proxy_ensemble": {
                "pr_auc_all": float(metrics["proxy_ensemble"]["pr_auc_all"]),
                "pr_auc_spread": float(metrics["proxy_ensemble"]["pr_auc_spread"]),
                "brier_all": float(metrics["proxy_ensemble"]["brier_all"]),
                "brier_spread": float(metrics["proxy_ensemble"]["brier_spread"]),
            },
            "r5_recomputed_average": {
                "pr_auc_all": float(metrics["r5_average"]["pr_auc_all"]),
                "pr_auc_spread": float(metrics["r5_average"]["pr_auc_spread"]),
                "brier_all": float(metrics["r5_average"]["brier_all"]),
                "brier_spread": float(metrics["r5_average"]["brier_spread"]),
            },
            "selected_blend": {
                "alpha_on_proxy": selected_alpha,
                "alpha_on_r5": float(round(1.0 - selected_alpha, 1)),
                "pr_auc_all": float(metrics["selected_blend"]["pr_auc_all"]),
                "pr_auc_spread": float(metrics["selected_blend"]["pr_auc_spread"]),
                "brier_all": float(metrics["selected_blend"]["brier_all"]),
                "brier_spread": float(metrics["selected_blend"]["brier_spread"]),
            },
        },
        "deltas": {
            "selected_blend_minus_reference": {
                name: _delta(metrics["selected_blend"], ref)
                for name, ref in REFERENCE_METRICS.items()
            },
            "proxy_ensemble_minus_reference": {
                name: _delta(metrics["proxy_ensemble"], ref)
                for name, ref in REFERENCE_METRICS.items()
            },
            "per_seed_mean_minus_reference": {
                name: _delta(per_seed_mean, ref)
                for name, ref in REFERENCE_METRICS.items()
            },
            "selected_blend_minus_recomputed_r5": _delta(
                metrics["selected_blend"], metrics["r5_average"]
            ),
        },
    }
    r5_ref = REFERENCE_METRICS["r5_unet"]
    blend_metrics = metrics["selected_blend"]
    beats_r5_reference = bool(
        blend_metrics["pr_auc_all"] > r5_ref["pr_auc_all"]
        and blend_metrics["pr_auc_spread"] > r5_ref["pr_auc_spread"]
    )
    beats_r5_recomputed = bool(
        blend_metrics["pr_auc_all"] > metrics["r5_average"]["pr_auc_all"]
        and blend_metrics["pr_auc_spread"] > metrics["r5_average"]["pr_auc_spread"]
    )
    promoted = bool(
        beats_r5_reference
        and beats_r5_recomputed
        and eval_blend_beats_r5
        and eval_gate_v2["passed"]
    )
    verdict = {
        "verdict": "promote" if promoted else "negative_result",
        "promoted": promoted,
        "eval_blend_beats_r5": eval_blend_beats_r5,
        "eval_gate_no_regression": eval_gate_v2["passed"],
        "beats_r5_reference_both_pr_auc": beats_r5_reference,
        "beats_recomputed_r5_both_pr_auc": beats_r5_recomputed,
        "statement": (
            "External NDWS proxy result only; not original M4 and not PS1/CAL01 evidence. "
            + (
                "Selected eval-frozen blend beats R5 on both test PR-AUC metrics."
                if promoted else
                "Did not meet the predeclared rule to beat R5 on both test PR-AUC metrics; "
                "recorded as a negative result and not promoted."
            )
        ),
    }
    print(f"verdict: {verdict['verdict']} promoted={promoted} "
          f"blend_test_all={blend_metrics['pr_auc_all']:.4f} "
          f"spread={blend_metrics['pr_auc_spread']:.4f}", flush=True)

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
        "predeclared_experiments": predeclared,
        "split_usage": {
            "train": {
                "tiles_used": int(train_cleaning["tiles_used"]),
                "split_tiles": int(total_train),
                "labels_used_for_training": not bool(skip_finetune),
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
                "scored_once_after_freeze": True,
            },
        },
        "seeds": {
            "model_seeds": list(seed_names),
            "train_seed_values": dict(seed_mapping),
            "init_weights": {name: f"{name}.safetensors" for name in seed_names},
            "selected_epoch": {
                name: int(seeds_result[name]["best_epoch"]) for name in seed_names
            },
            "selected_source": {
                name: seeds_result[name]["selected_source"] for name in seed_names
            },
        },
        "device": environment,
        "environment": versions,
        "config": {
            "experiment": "v2: gentle warm-started SFSU fine-tuning with epoch-0 eval fallback, then eval-chosen R5 blend",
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
                "name": "masked weighted BCE only",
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
            "blend_grid_alpha_on_proxy": list(DEFAULT_BLEND_ALPHAS),
            "selected_alpha_on_proxy": selected_alpha,
            "test_used_for_training_or_selection": False,
            "preprocessing_statistics": str(stats_path),
            "preprocessing_statistics_source": "supplied SFSU training_statistics.json (training split; frozen, never refit on eval/test)",
            "input_cache": "cuda_float16_device_cache" if resolved.startswith("cuda") else "cpu_float16_device_cache",
            "r5_weights": "app/vision/weights/r5/r5_seeds0-4.safetensors",
            "finetune_skipped": bool(skip_finetune),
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
        "eval": {
            "sfsu_baseline_per_seed": sfsu_eval,
            "sfsu_baseline_ensemble": sfsu_eval_ensemble,
            "fine_tune_epoch_history": {
                name: seeds_result[name]["epoch_history"] for name in seed_names
            },
            "selected_per_seed": eval_selected_metrics,
            "proxy_ensemble": proxy_eval_metrics,
            "r5_average": r5_eval_metrics,
            "blend_grid": blend_rows,
            "selected_blend": selected_blend_row,
            "eval_blend_beats_r5": eval_blend_beats_r5,
        },
        "eval_gate": eval_gate_v2,
        "seeds_detail": seeds_result,
        "metrics": metrics,
        "comparisons": comparisons,
        "verdict": verdict,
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
            "positive_cells": "count of next-day FireMask == 1 cells in the scored region",
            "per_seed_mean": "unweighted mean of the three selected seed metric values",
            "proxy_ensemble": "unweighted mean of selected seed0-seed2 probability maps, scored once",
            "r5_average": "unweighted mean of R5 five-copy probability maps, scored once",
            "selected_blend": "alpha * proxy_ensemble + (1-alpha) * r5_average, alpha fixed on eval",
            "selection_score": "0.5 * (eval PR-AUC all + eval PR-AUC spread), used only on eval",
        },
        "provenance": {
            "script": "app/vision/m4_proxy.py",
            "experiment": "v2",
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
            "weights_note": "Selected states kept in memory only; no model weights written or committed.",
            "raw_data_committed": False,
            "artifact_wired_into_ps1_replay_api_ui": False,
            "previous_run_preserved": "docs/vision/m4_proxy_eval.json",
        },
        "limitations": [
            "External US-only, 1 km, next-day dataset; not PS1 100 m / 10-minute data or CAL01 evidence.",
            "NDWS splits are random, not temporal or spatial, so scores may be optimistic.",
            "SFSU U-Net is a proxy only; the original M4 weights are unavailable and were not evaluated.",
            "The selected blend includes the external R5 U-Net average; it is an ensemble result, not a pure M4/SFSU fine-tune gain.",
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
    parser.add_argument("--experiment", choices=("v1", "v2"), default="v1")
    parser.add_argument("--skip-finetune", action="store_true")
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
    runner = run_experiment_v2 if args.experiment == "v2" else run_experiment
    kwargs = dict(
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
    if args.experiment == "v2":
        kwargs["skip_finetune"] = bool(args.skip_finetune)
    result = runner(args.ndws_dir, args.weights_dir, **kwargs)
    if args.experiment == "v2":
        blend = result["metrics"]["selected_blend"]
        proxy = result["metrics"]["proxy_ensemble"]
        r5 = result["metrics"]["r5_average"]
        print(
            f"M4 proxy v2: alpha={result['config']['selected_alpha_on_proxy']} "
            f"selected blend PR-AUC all={blend['pr_auc_all']:.4f}, spread={blend['pr_auc_spread']:.4f} "
            f"(Brier {blend['brier_all']:.6f}/{blend['brier_spread']:.6f}); "
            f"proxy ensemble {proxy['pr_auc_all']:.4f}/{proxy['pr_auc_spread']:.4f}; "
            f"R5 {r5['pr_auc_all']:.4f}/{r5['pr_auc_spread']:.4f}; "
            f"eval gate passed={result['eval_gate']['passed']} "
            f"verdict={result['verdict']['verdict']} "
            f"device={result['device']['device']} runtime={result['runtime_seconds']}s "
            f"out={args.out} [{LABEL}]"
        )
    else:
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
