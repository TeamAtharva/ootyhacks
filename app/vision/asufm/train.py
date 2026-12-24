"""Train ASUFM from scratch on local NDWS train, select on eval, score test once.

Isolated external-dataset experiment (not PS1/CAL01 evidence).  No official
ASUFM weights are used; the model is trained from scratch following the
reference repo hyperparameters (AdamW lr 1e-4, weight decay 0.05, batch 16,
weighted BCE pos_weight 3.0, cosine schedule with linear warm-up) with two
documented corrections: FireMask == -1 pixels are ignored by the loss and
metrics, and the best epoch is selected on eval pr_auc_all before test is read.

Run from repository root:
    python -m app.vision.asufm.train --ndws-dir data/vision/ndws/data \
        --out docs/vision/asufm_eval.json --epochs 10 --batch-size 16 --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from app.vision.metrics import per_tile_counts, pr_auc, score_predictions
from app.vision.ndws import NDWSSplit

from .config import INPUT_FEATURES, SIX_FEATURES, get_asfum_6_configs, get_asufm_12_configs
from .data import DATA_STATS, build_cache, raw_to_inputs  # noqa: F401 (re-exported docs)
from .model import ASUFM

LABEL = "external dataset / synthetic-style demonstration, not PS1 CAL01 evidence"
TARGET = "FireMask"
PREV = "PrevFireMask"


def weighted_bce_loss(
    logits: torch.Tensor, targets: torch.Tensor, positive_weight: float = 3.0
) -> torch.Tensor:
    """Masked weighted BCE (paper Eq. 8): FireMask -1 ignored, fire weighted x3.

    Mean is over valid pixels, matching tf.nn.weighted_cross_entropy_with_logits /
    BCEWithLogitsLoss(pos_weight=3) semantics in the reference repo.
    """
    if logits.ndim == 4 and logits.shape[1] == 1:
        logits = logits[:, 0]
    targets = targets.to(dtype=logits.dtype)
    valid = targets != -1
    y = torch.where(valid, targets, torch.zeros_like(targets))
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    weights = torch.where(y == 1, torch.full_like(y, float(positive_weight)), torch.ones_like(y))
    weights = weights * valid.to(weights.dtype)
    return (bce * weights).sum() / valid.sum().clamp_min(1)


D4_ANGLE_PARAMS = {
    # Local NDWS arrays are stored south-up (row 0 = southern edge, column 0
    # = western edge): east = +col, north = +row.  Wind direction th is degrees
    # clockwise from north, so vector (east, north) = (sin th, cos th).
    # Each transform maps th' = a * th + b (mod 360).
    0: (1.0, 0.0),      # identity
    1: (1.0, 90.0),     # rot90 k=1 (numpy CCW in array layout)
    2: (1.0, 180.0),    # rot180
    3: (1.0, 270.0),    # rot90 k=3
    4: (-1.0, 0.0),     # horizontal flip (reverse columns, mirror E-W)
    5: (-1.0, 180.0),   # vertical flip (reverse rows, mirror N-S)
    6: (-1.0, 90.0),    # transpose (swap rows/columns)
    7: (-1.0, 270.0),   # transpose then flip both axes
}


def _spatial_d4(tensor: torch.Tensor, transform_id: int) -> torch.Tensor:
    """Apply one D4 transform to the last two spatial dimensions."""
    if transform_id == 0:
        return tensor
    if transform_id in (1, 2, 3):
        return torch.rot90(tensor, transform_id, dims=(-2, -1))
    if transform_id == 4:
        return torch.flip(tensor, dims=(-1,))
    if transform_id == 5:
        return torch.flip(tensor, dims=(-2,))
    if transform_id == 6:
        return tensor.transpose(-2, -1)
    if transform_id == 7:
        return tensor.transpose(-2, -1).flip(-2, -1)
    raise ValueError(f"unknown D4 transform id {transform_id}")


def apply_d4_augmentation(
    x: torch.Tensor,
    y: torch.Tensor,
    transform_ids: torch.Tensor,
    th_channel: int = 1,
    th_stats: tuple[float, float, float, float] = DATA_STATS["th"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply per-tile D4 dihedral augmentation to inputs (B,C,H,W) and target (B,H,W).

    The wind-direction channel ``th`` is stored normalized (clip + z-score);
    it is mapped back to degrees, transformed consistently with the spatial
    transform, wrapped modulo 360, and re-normalized with the same DATA_STATS.
    """
    if x.shape[0] != y.shape[0] or transform_ids.shape[0] != x.shape[0]:
        raise ValueError("batch size mismatch in D4 augmentation")
    if bool(((transform_ids < 0) | (transform_ids > 7)).any()):
        raise ValueError("unknown D4 transform id (expected 0..7)")
    mean, std = float(th_stats[2]), float(th_stats[3])
    x_out = torch.empty_like(x)
    y_out = torch.empty_like(y)
    for transform_id in range(8):
        idx = (transform_ids == transform_id).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        xb = _spatial_d4(x.index_select(0, idx), transform_id)
        yb = _spatial_d4(y.index_select(0, idx), transform_id)
        if transform_id != 0:
            a, b = D4_ANGLE_PARAMS[transform_id]
            theta = xb[:, th_channel] * std + mean
            theta_new = torch.remainder(a * theta + b, 360.0)
            # Clip + z-score exactly as the data adapter did for raw th.
            theta_new = theta_new.clamp(0.0, 360.0)
            xb = xb.clone()
            xb[:, th_channel] = (theta_new - mean) / std
        x_out.index_copy_(0, idx, xb)
        y_out.index_copy_(0, idx, yb)
    return x_out, y_out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"requested device {requested!r} but torch.cuda.is_available() is False"
        )
    return torch.device(requested)


def lr_lambda_for(total_steps: int, warmup_steps: int):
    """Linear warm-up then cosine annealing to 0 (reference: CosineAnnealingLR + warmup)."""
    warmup_steps = max(1, min(int(warmup_steps), max(1, int(total_steps))))
    total_steps = max(1, int(total_steps))

    def fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return fn


def predict_cache(
    model: torch.nn.Module,
    x_cache: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> np.ndarray:
    """Return float32 sigmoid probabilities (N, 64, 64) in stored order."""
    model.eval()
    n = int(x_cache.shape[0])
    probs = np.empty((n, 64, 64), dtype=np.float32)
    autocast_ctx = (
        (lambda: torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True))
        if (amp and device.type == "cuda")
        else (lambda: torch.autocast(device_type="cpu", enabled=False))
    )
    with torch.no_grad():
        for i in range(0, n, int(batch_size)):
            x = torch.from_numpy(np.ascontiguousarray(x_cache[i : i + batch_size])).to(
                device=device, dtype=torch.float32
            )
            with autocast_ctx():
                logits = model(x)
            batch_probs = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
            probs[i : i + len(x)] = batch_probs.astype(np.float32)
    return probs


def train_epoch(
    model: torch.nn.Module,
    x_cache: np.ndarray,
    y_cache: np.ndarray,
    optimizer: torch.optim.Optimizer,
    scheduler,
    rng: np.random.Generator,
    device: torch.device,
    batch_size: int = 16,
    positive_weight: float = 3.0,
    amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    grad_clip: float = 1.0,
    max_steps: int | None = None,
    augment_d4: bool = False,
) -> dict:
    model.train()
    n = int(x_cache.shape[0])
    order = rng.permutation(n)
    steps = 0
    tiles = 0
    total_loss = 0.0
    for start in range(0, n, int(batch_size)):
        idx = order[start : start + batch_size]
        if len(idx) == 0:
            continue
        x = torch.from_numpy(np.ascontiguousarray(x_cache[idx])).to(
            device=device, dtype=torch.float32
        )
        y = torch.from_numpy(np.ascontiguousarray(y_cache[idx])).to(
            device=device, dtype=torch.float32
        )
        if augment_d4:
            transform_ids = torch.from_numpy(
                rng.integers(0, 8, size=len(idx)).astype(np.int64)
            ).to(device)
            x, y = apply_d4_augmentation(x, y, transform_ids)
        optimizer.zero_grad(set_to_none=True)
        if amp and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                logits = model(x)
            loss = weighted_bce_loss(logits.float(), y, positive_weight)
        else:
            logits = model(x)
            loss = weighted_bce_loss(logits, y, positive_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.detach().item())
        steps += 1
        tiles += int(len(idx))
        if max_steps is not None and steps >= max_steps:
            break
    return {
        "loss": total_loss / max(steps, 1),
        "steps": steps,
        "tiles": tiles,
        "lr_end": float(optimizer.param_groups[0]["lr"]),
    }


def _eval_metrics(
    probs: np.ndarray, labels: np.ndarray, prev: np.ndarray
) -> dict:
    return score_predictions(probs, labels, prev)


def _device_info(requested: str, device: torch.device) -> dict:
    info = {
        "requested_device": requested,
        "device": str(device),
        "device_type": device.type,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_device_count": int(torch.cuda.device_count()),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["device_name"] = torch.cuda.get_device_name(device)
        info["total_memory_gb"] = round(props.total_memory / 1e9, 3)
        info["compute_capability"] = f"{props.major}.{props.minor}"
        info["peak_memory_allocated_gb"] = round(
            torch.cuda.max_memory_allocated(device) / 1e9, 3
        )
    return info


def _versions() -> dict:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torch_dist": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "numpy": np.__version__,
    }
    for package in ("numcodecs", "sklearn", "zarr", "safetensors"):
        try:
            module = __import__(package)
            versions[package] = getattr(module, "__version__", None)
        except Exception:
            versions[package] = None
    return versions


def _round_metric(value):
    if value is None:
        return None
    return float(value)


def _compact_metrics(metrics: dict) -> dict:
    return {
        "pr_auc_all": _round_metric(metrics["pr_auc_all"]),
        "pr_auc_spread": _round_metric(metrics["pr_auc_spread"]),
        "brier_all": _round_metric(metrics["brier_all"]),
        "brier_spread": _round_metric(metrics["brier_spread"]),
        "all": metrics["all"],
        "spread": metrics["spread"],
        "unknown_label_cells": metrics["unknown_label_cells"],
        "spread_region_cells": metrics["spread_region_cells"],
    }


def _per_tile_aggregates(
    probs: np.ndarray, labels: np.ndarray, prev: np.ndarray
) -> dict:
    counts = per_tile_counts(labels, prev)
    next_counts = np.array([r["next_positive_cells"] for r in counts])
    spread_counts = np.array([r["spread_positive_cells"] for r in counts])
    tile_brier = []
    tile_pr_auc = []
    rows = []
    for i in range(labels.shape[0]):
        y = labels[i]
        p = probs[i]
        valid = (y == 0) | (y == 1)
        brier_i = None
        auc_i = None
        if valid.any():
            brier_i = float(
                np.mean((p[valid].astype(np.float64) - y[valid]) ** 2)
            )
            tile_brier.append(brier_i)
        else:
            tile_brier.append(None)
        if valid.any() and int((y[valid] == 1).sum()) > 0:
            auc_i = float(pr_auc(y[valid], p[valid]))
            tile_pr_auc.append(auc_i)
        row = dict(counts[i])
        row["brier"] = brier_i
        row["pr_auc"] = auc_i
        rows.append(row)
    brier_vals = np.array([v for v in tile_brier if v is not None], dtype=np.float64)
    ap_vals = np.array(tile_pr_auc, dtype=np.float64)
    summary = {
        "total_tiles": len(counts),
        "next_positive_min": int(next_counts.min()),
        "next_positive_mean": round(float(next_counts.mean()), 4),
        "next_positive_max": int(next_counts.max()),
        "spread_positive_min": int(spread_counts.min()),
        "spread_positive_mean": round(float(spread_counts.mean()), 4),
        "spread_positive_max": int(spread_counts.max()),
        "tiles_with_next_positive": int((next_counts > 0).sum()),
        "tiles_with_spread_positive": int((spread_counts > 0).sum()),
        "score_aggregates_available": True,
        "score_aggregates_source": "test predictions computed in this run",
        "tile_brier_mean": round(float(brier_vals.mean()), 8) if brier_vals.size else None,
        "tile_brier_min": round(float(brier_vals.min()), 8) if brier_vals.size else None,
        "tile_brier_max": round(float(brier_vals.max()), 8) if brier_vals.size else None,
        "tiles_with_pr_auc_defined": int(ap_vals.size),
        "tile_pr_auc_mean": round(float(ap_vals.mean()), 6) if ap_vals.size else None,
        "tile_pr_auc_min": round(float(ap_vals.min()), 6) if ap_vals.size else None,
        "tile_pr_auc_max": round(float(ap_vals.max()), 6) if ap_vals.size else None,
    }
    return {"summary": summary, "per_tile": rows}


def _load_companion_runs(paths: list[str]) -> list[dict]:
    runs = []
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not (
            data.get("external_dataset_only") is True
            and data.get("not_ps1_data") is True
            and data.get("not_ps1_cal01_evidence") is True
        ):
            raise ValueError(f"companion {path} lacks required external-evidence labels")
        if int(data.get("tiles_evaluated", -1)) != 1689:
            raise ValueError(f"companion {path} is not the full 1689-tile test split")
        runs.append({
            "source_json": str(path),
            "tag": data.get("tag"),
            "experiment": data.get("experiment"),
            "seed": data.get("seeds", {}).get("train_seed"),
            "features": data.get("config", {}).get("in_ch"),
            "augmentation": data.get("config", {}).get("augmentation"),
            "best_epoch": data.get("best_epoch"),
            "metrics": {
                "pr_auc_all": data["pr_auc_all"],
                "pr_auc_spread": data["pr_auc_spread"],
                "brier_all": data["brier_all"],
                "brier_spread": data["brier_spread"],
            },
            "completed_in_one_run": data.get("provenance", {}).get("completed_in_one_run"),
            "command": data.get("provenance", {}).get("command"),
        })
    return runs


def _multi_seed_summary(primary: dict, companions: list[dict]) -> dict:
    """Group 12-ch baseline seed runs and report mean/std/min/max across seeds."""
    runs = [
        {
            "tag": primary["tag"],
            "seed": primary["seed"],
            "metrics": primary["metrics"],
        }
    ]
    for run in companions:
        if run.get("experiment") != primary["experiment"]:
            continue
        if str(run.get("augmentation")) != str(primary["augmentation"]):
            continue
        runs.append({
            "tag": run.get("tag"),
            "seed": run.get("seed"),
            "metrics": run["metrics"],
        })
    runs.sort(key=lambda r: (-1 if r["seed"] is None else r["seed"]))
    out = {
        "experiment": primary["experiment"],
        "seeds": [r["seed"] for r in runs],
        "n_seeds": len(runs),
        "runs": runs,
        "aggregates": {},
    }
    for metric in ("pr_auc_all", "pr_auc_spread", "brier_all", "brier_spread"):
        vals = np.array([float(r["metrics"][metric]) for r in runs], dtype=np.float64)
        out["aggregates"][metric] = {
            "mean": float(vals.mean()),
            "std_population": float(vals.std(ddof=0)),
            "std_sample": float(vals.std(ddof=1)) if len(vals) > 1 else None,
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    return out


def _dataset_counts(
    labels: np.ndarray, prev: np.ndarray, split_tiles: int
) -> dict:
    valid = (labels == 0) | (labels == 1)
    spread = valid & (prev == 0)
    return {
        "tiles": int(labels.shape[0]),
        "split_tiles": int(split_tiles),
        "tile_shape": [int(labels.shape[1]), int(labels.shape[2])],
        "total_cells": int(labels.size),
        "valid_cells": int(valid.sum()),
        "unknown_label_cells": int((~valid).sum()),
        "positive_cells": int((labels == 1).sum()),
        "prev_positive_cells": int((prev == 1).sum()),
        "prev_unknown_cells": int((prev == -1).sum()),
        "spread_cells": int(spread.sum()),
        "spread_positive_cells": int((spread & (labels == 1)).sum()),
        "tiles_with_next_positive": int(np.any(labels == 1, axis=(1, 2)).sum()),
        "tiles_with_spread_positive": int(
            np.any(spread & (labels == 1), axis=(1, 2)).sum()
        ),
    }


def _load_baselines(repo_root: Path) -> dict:
    """Load exact project baseline values from existing docs when present."""
    fallback = {
        "persistence": {"pr_auc_all": 0.10654796377303914, "pr_auc_spread": 0.009220647524441742, "source": "docs/vision/ndws_eval.json (fallback constant)"},
        "sfsu_unet_mean": {"pr_auc_all": 0.3508, "pr_auc_spread": 0.2551, "source": "README SFSU seed0-2 mean (fallback constant)"},
        "compact_unet_seed0": {"pr_auc_all": 0.36014701400072024, "pr_auc_spread": 0.2660340299403964, "source": "docs/vision/ndws_train_eval.json (fallback constant)"},
        "r5_unet": {"pr_auc_all": 0.3736, "pr_auc_spread": 0.2834, "source": "README R5 five-copy average (fallback constant)"},
    }
    try:
        ndws_eval = json.loads((repo_root / "docs/vision/ndws_eval.json").read_text(encoding="utf-8"))
        m = ndws_eval["metrics"]
        fallback["persistence"] = {
            "pr_auc_all": float(m["persistence"]["pr_auc_all"]),
            "pr_auc_spread": float(m["persistence"]["pr_auc_spread"]),
            "source": "docs/vision/ndws_eval.json::metrics.persistence",
        }
        seeds = [m[f"seed{i}"] for i in (0, 1, 2)]
        fallback["sfsu_unet_mean"] = {
            "pr_auc_all": float(np.mean([s["pr_auc_all"] for s in seeds])),
            "pr_auc_spread": float(np.mean([s["pr_auc_spread"] for s in seeds])),
            "source": "docs/vision/ndws_eval.json::metrics.seed0..seed2 mean",
        }
    except Exception:
        pass
    try:
        train_eval = json.loads((repo_root / "docs/vision/ndws_train_eval.json").read_text(encoding="utf-8"))
        tm = train_eval["test_metrics"]
        fallback["compact_unet_seed0"] = {
            "pr_auc_all": float(tm["pr_auc_all"]),
            "pr_auc_spread": float(tm["pr_auc_spread"]),
            "source": "docs/vision/ndws_train_eval.json::test_metrics",
        }
    except Exception:
        pass
    try:
        r5_eval = json.loads((repo_root / "docs/vision/r5_eval.json").read_text(encoding="utf-8"))
        rm = r5_eval["metrics"]["average_of_five"]
        fallback["r5_unet"] = {
            "pr_auc_all": float(rm["pr_auc_all"]),
            "pr_auc_spread": float(rm["pr_auc_spread"]),
            "source": "docs/vision/r5_eval.json::metrics.average_of_five",
        }
    except Exception:
        pass
    return fallback


def _comparison(metrics: dict, baselines: dict) -> dict:
    comparison = {}
    for name, base in baselines.items():
        d_all = float(metrics["pr_auc_all"]) - base["pr_auc_all"]
        d_spread = float(metrics["pr_auc_spread"]) - base["pr_auc_spread"]
        comparison[f"asufm_minus_{name}_pr_auc_all"] = d_all
        comparison[f"asufm_minus_{name}_pr_auc_spread"] = d_spread
        comparison[f"asufm_beats_{name}"] = bool(d_all > 0 and d_spread > 0)
    comparison["beats_all_listed_baselines"] = bool(
        all(
            comparison[f"asufm_beats_{name}"]
            for name in ("persistence", "sfsu_unet_mean", "compact_unet_seed0", "r5_unet")
        )
    )
    return comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train ASUFM on local NDWS and score test once.")
    parser.add_argument("--ndws-dir", type=str, required=True, help="folder with {train,eval,test}.zarr.zip")
    parser.add_argument("--out", type=str, default="docs/vision/asufm_eval.json")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--test-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--positive-weight", type=float, default=3.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--features", choices=("12", "6"), default="12")
    parser.add_argument("--augment-d4", action="store_true", help="D4 dihedral augmentation with consistent wind-direction rotation (train only)")
    parser.add_argument("--weights-out", type=str, default=None, help="optional git-ignored temp path to save best checkpoint")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--companions", nargs="*", default=[], help="optional completed run JSONs to aggregate (e.g. seed 1 / 6-ch / D4)")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--use-checkpoint", action="store_true")
    parser.add_argument("--max-train-tiles", type=int, default=None)
    parser.add_argument("--max-eval-tiles", type=int, default=None)
    parser.add_argument("--max-test-tiles", type=int, default=None)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--skip-test", action="store_true", help="for bounded smoke runs only; writes no JSON")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    print(f"[ASUFM] device={device} torch={torch.__version__} cuda={torch.version.cuda}", flush=True)

    features = INPUT_FEATURES if args.features == "12" else SIX_FEATURES
    experiment = args.experiment or (
        f"asufm_{len(features)}ch" + ("_d4" if args.augment_d4 else "")
    )
    tag = args.tag or f"{experiment}_seed{args.seed}"
    config = get_asufm_12_configs() if args.features == "12" else get_asfum_6_configs()
    config = type(config)(**{**config.__dict__, "in_chans": len(features), "drop_path_rate": args.drop_path_rate, "use_checkpoint": args.use_checkpoint})
    model = ASUFM(config=config, num_classes=1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[ASUFM] params={n_params:,} trainable={n_train_params:,} features={len(features)}", flush=True)

    ndws_dir = Path(args.ndws_dir)
    cache_t0 = time.perf_counter()
    train_split = NDWSSplit.open(ndws_dir, "train")
    n_train_tiles = train_split.n_tiles if args.max_train_tiles is None else min(args.max_train_tiles, train_split.n_tiles)
    print(f"[ASUFM] caching train split ({n_train_tiles}/{train_split.n_tiles} tiles)...", flush=True)
    x_train, y_train = build_cache(train_split, features, include_target=True, stop=n_train_tiles)
    eval_split = NDWSSplit.open(ndws_dir, "eval")
    n_eval_tiles = eval_split.n_tiles if args.max_eval_tiles is None else min(args.max_eval_tiles, eval_split.n_tiles)
    print(f"[ASUFM] caching eval split ({n_eval_tiles}/{eval_split.n_tiles} tiles)...", flush=True)
    x_eval, y_eval = build_cache(eval_split, features, include_target=True, stop=n_eval_tiles)
    prev_eval = eval_split.read(PREV, 0, n_eval_tiles)
    cache_seconds = time.perf_counter() - cache_t0
    print(f"[ASUFM] cache_seconds={cache_seconds:.3f} train={x_train.shape} eval={x_eval.shape}", flush=True)

    steps_per_epoch = math.ceil(int(x_train.shape[0]) / int(args.batch_size))
    if args.max_steps_per_epoch is not None:
        steps_per_epoch = min(steps_per_epoch, int(args.max_steps_per_epoch))
    total_steps = max(1, steps_per_epoch * int(args.epochs))
    warmup_steps = max(1, int(round(total_steps * args.warmup_fraction)))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        amsgrad=True,
        foreach=True,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_for(total_steps, warmup_steps)
    )
    amp = not args.no_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16
    rng = np.random.default_rng(args.seed)

    history = []
    best_eval_pr_auc = -1.0
    best_epoch = None
    best_state = None
    best_eval_metrics = None
    train_start = time.perf_counter()
    for epoch in range(1, int(args.epochs) + 1):
        ep_t0 = time.perf_counter()
        lr_start = float(optimizer.param_groups[0]["lr"])
        train_stats = train_epoch(
            model,
            x_train,
            y_train,
            optimizer,
            scheduler,
            rng,
            device,
            batch_size=args.batch_size,
            positive_weight=args.positive_weight,
            amp=amp,
            amp_dtype=amp_dtype,
            grad_clip=args.grad_clip,
            max_steps=args.max_steps_per_epoch,
            augment_d4=args.augment_d4,
        )
        train_sec = time.perf_counter() - ep_t0
        ev_t0 = time.perf_counter()
        eval_probs = predict_cache(
            model, x_eval, device, batch_size=args.eval_batch_size, amp=amp, amp_dtype=amp_dtype
        )
        eval_metrics = _eval_metrics(eval_probs, y_eval, prev_eval)
        eval_sec = time.perf_counter() - ev_t0
        pr_all = eval_metrics["pr_auc_all"]
        is_best = pr_all is not None and float(pr_all) > best_eval_pr_auc
        if is_best:
            best_eval_pr_auc = float(pr_all)
            best_epoch = epoch
            best_eval_metrics = eval_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        entry = {
            "epoch": epoch,
            "lr_start": lr_start,
            "lr_end": train_stats["lr_end"],
            "train_loss": round(train_stats["loss"], 6),
            "train_steps": train_stats["steps"],
            "train_tiles": train_stats["tiles"],
            "train_seconds": round(train_sec, 3),
            "eval_seconds": round(eval_sec, 3),
            "eval": _compact_metrics(eval_metrics),
            "is_best": bool(is_best),
        }
        history.append(entry)
        print(
            f"[ASUFM] epoch {epoch}/{args.epochs} lr={lr_start:.6g}->{train_stats['lr_end']:.6g} "
            f"loss={train_stats['loss']:.6f} train_s={train_sec:.1f} eval_s={eval_sec:.1f} "
            f"eval_pr_auc_all={pr_all:.6f} eval_pr_auc_spread={eval_metrics['pr_auc_spread']:.6f} "
            f"eval_brier_all={eval_metrics['brier_all']:.6f} best={is_best}",
            flush=True,
        )
    training_seconds = time.perf_counter() - train_start
    if best_state is None:
        raise RuntimeError("no epoch produced a defined eval pr_auc_all")
    model.load_state_dict(best_state)
    print(
        f"[ASUFM] selected best epoch {best_epoch} eval_pr_auc_all={best_eval_pr_auc:.6f} "
        f"training_seconds={training_seconds:.3f}",
        flush=True,
    )
    weights_info = {
        "weights_saved": False,
        "weights_path": None,
        "weights_committed": False,
        "weights_reloaded_from_disk_for_test": False,
        "weights_note": "No weights committed; test is scored once after selecting the best eval epoch.",
    }
    if args.weights_out:
        weights_path = Path(args.weights_out)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "config": config.to_dict(),
                "tag": tag,
                "experiment": experiment,
                "seed": args.seed,
                "features": list(features),
                "best_epoch": best_epoch,
                "best_eval_metrics": _compact_metrics(best_eval_metrics),
            },
            weights_path,
        )
        saved = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        weights_info = {
            "weights_saved": True,
            "weights_path": str(weights_path),
            "weights_committed": False,
            "weights_reloaded_from_disk_for_test": True,
            "weights_note": "Best checkpoint saved to a git-ignored temp path outside the repository, reloaded from disk, then used for the single test scoring pass; no weights are committed.",
        }
        print(f"[ASUFM] saved and reloaded temp checkpoint {weights_path}", flush=True)
    n_train_used = int(y_train.shape[0])
    n_eval_used = int(y_eval.shape[0])
    # Release train/eval caches before reading test labels.
    del x_train, y_train, x_eval, y_eval, prev_eval, best_state

    if args.skip_test:
        print("[ASUFM] --skip-test set: test split not opened; no JSON written.", flush=True)
        return 0

    # Test labels are only read after the best epoch has been selected on eval.
    test_t0 = time.perf_counter()
    test_split = NDWSSplit.open(ndws_dir, "test")
    n_test_tiles = test_split.n_tiles if args.max_test_tiles is None else min(args.max_test_tiles, test_split.n_tiles)
    print(f"[ASUFM] scoring test split once ({n_test_tiles}/{test_split.n_tiles} tiles)...", flush=True)
    x_test, y_test = build_cache(test_split, features, include_target=True, stop=n_test_tiles)
    prev_test = test_split.read(PREV, 0, n_test_tiles)
    test_probs = predict_cache(
        model, x_test, device, batch_size=args.test_batch_size, amp=amp, amp_dtype=amp_dtype
    )
    test_metrics = _eval_metrics(test_probs, y_test, prev_test)
    test_evaluation_seconds = time.perf_counter() - test_t0
    per_tile = _per_tile_aggregates(test_probs, y_test, prev_test)
    counts = _dataset_counts(y_test, prev_test, test_split.n_tiles)
    print(
        f"[ASUFM] test pr_auc_all={test_metrics['pr_auc_all']:.6f} "
        f"pr_auc_spread={test_metrics['pr_auc_spread']:.6f} "
        f"brier_all={test_metrics['brier_all']:.6f} "
        f"brier_spread={test_metrics['brier_spread']:.6f} "
        f"valid={counts['valid_cells']} pos={counts['positive_cells']} "
        f"spread_pos={counts['spread_positive_cells']}",
        flush=True,
    )

    if n_test_tiles == test_split.n_tiles:
        expected = (1689, 6727699, 84331, 60758)
        got = (
            counts["tiles"],
            counts["valid_cells"],
            counts["positive_cells"],
            counts["spread_positive_cells"],
        )
        if got != expected:
            raise RuntimeError(f"full test split counts {got} != expected {expected}")

    baselines = _load_baselines(Path(__file__).resolve().parents[3])
    comparison = _comparison(test_metrics, baselines)
    runtime_seconds = time.perf_counter() - t_start
    command = " ".join([sys.executable, "-m", "app.vision.asufm.train", *(sys.argv[1:] if argv is None else argv)])
    augmentation = "d4_with_th_rotation" if args.augment_d4 else "none"
    self_metrics = {
        "pr_auc_all": _round_metric(test_metrics["pr_auc_all"]),
        "pr_auc_spread": _round_metric(test_metrics["pr_auc_spread"]),
        "brier_all": _round_metric(test_metrics["brier_all"]),
        "brier_spread": _round_metric(test_metrics["brier_spread"]),
    }
    self_run = {
        "tag": tag,
        "experiment": experiment,
        "seed": args.seed,
        "features": len(features),
        "augmentation": augmentation,
        "best_epoch": best_epoch,
        "metrics": self_metrics,
        "source_json": str(args.out),
    }
    companions = _load_companion_runs(args.companions)
    all_runs = [self_run] + companions
    primary_for_summary = {
        "tag": tag,
        "experiment": experiment,
        "seed": args.seed,
        "augmentation": augmentation,
        "metrics": self_metrics,
    }
    multi_seed_summary = _multi_seed_summary(primary_for_summary, companions)

    result = {
        "label": LABEL,
        "external_dataset_only": True,
        "not_ps1_data": True,
        "not_ps1_cal01_evidence": True,
        "dataset": "Next Day Wildfire Spread",
        "dataset_source": "TheRootOf3/next-day-wildfire-spread (Hugging Face), CC BY 4.0; original Huot et al., arXiv:2112.02447",
        "resolution_m": 1000,
        "time_step_hours": 24,
        "split": "test",
        "split_is_fixed_unshuffled": True,
        "tiles_evaluated": int(y_test.shape[0]),
        "full_test_split": bool(n_test_tiles == test_split.n_tiles),
        "evaluated": True,
        "run": True,
        "tag": tag,
        "experiment": experiment,
        "augmentation": augmentation,
        "model": "ASUFM (pure-PyTorch port of bronteee/fire-asufm, trained from scratch, no official weights)",
        "paper": {
            "citation": "B. Li and R. Rad, 'Wildfire Spread Prediction in North America Using Satellite Imagery and Vision Transformer,' 2024 IEEE Conference on Artificial Intelligence (CAI), 2024, pp. 1536-1541.",
            "doi": "10.1109/CAI59869.2024.00278",
            "code_repo": "https://github.com/bronteee/fire-asufm",
            "code_commit": "688dda94dec9e3b22f149f2b9335d3b38fd2277f",
            "code_license": "Apache-2.0 (license and NOTICE in app/vision/asufm/); adapted code, modifications documented in docs/vision/ASUFM_RESEARCH.md",
        },
        "split_usage": {
            "train": {"tiles_used": n_train_used, "split_tiles": int(train_split.n_tiles), "labels_used_for_training": True},
            "eval": {"tiles_used": n_eval_used, "split_tiles": int(eval_split.n_tiles), "labels_used_for_selection": True},
            "test": {"tiles_used": int(y_test.shape[0]), "split_tiles": int(test_split.n_tiles), "labels_used_for_training_or_selection": False},
        },
        "seeds": {"train_seed": args.seed, "numpy_seed": args.seed, "python_random_seed": args.seed},
        "device": _device_info(args.device, device),
        "versions": _versions(),
        "runtime_seconds": round(runtime_seconds, 3),
        "cache_seconds": round(cache_seconds, 3),
        "training_seconds": round(training_seconds, 3),
        "eval_seconds_total": round(sum(e["eval_seconds"] for e in history), 3),
        "test_evaluation_seconds": round(test_evaluation_seconds, 3),
        "config": {
            "architecture": "ASUFM: Swin U-Net (patch 4, embed 96, depths [2,2,2,2], heads [3,6,12,24], window 8) + Focal Modulation in encoder blocks (focal_level 1, focal_window 3, focal_factor 2); decoder blocks built with unused FM modules matching reference structure",
            "features": list(features),
            "in_ch": len(features),
            "parameters": n_params,
            "trainable_parameters": n_train_params,
            "model_config": config.to_dict(),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "test_batch_size": args.test_batch_size,
            "optimizer": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "amsgrad": True,
            "scheduler": "LambdaLR: linear warmup then cosine annealing to 0 (per step)",
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "grad_clip": args.grad_clip,
            "drop_path_rate": args.drop_path_rate,
            "loss": "masked weighted BCE with logits (FireMask == -1 ignored, fire weight x3.0, mean over valid pixels)",
            "positive_weight": args.positive_weight,
            "amp": bool(amp),
            "amp_dtype": "bfloat16" if amp else None,
            "augmentation": augmentation,
            "augmentation_details": (
                "Per-tile random D4 dihedral transform (8 elements) in training only; "
                "wind direction th transformed as th' = a*th + b (mod 360) under the "
                "stored south-up convention (row 0 = south, col 0 = west): "
                "id (th), rot90 (+90), rot180 (+180), rot270 (+270), "
                "hflip (-th), vflip (180-th), transpose (90-th), anti-transpose (270-th)."
                if args.augment_d4
                else "none"
            ),
            "use_checkpoint": bool(args.use_checkpoint),
            "selection_split": "eval",
            "selection_metric": "pr_auc_all",
            "test_used_for_training_or_selection": False,
            "preprocessing": "bronteee/fire-asufm/data_utils.py DATA_STATS clip + z-score per feature; cached float16",
            "input_cache": "host_float16_numpy",
            "max_train_tiles": args.max_train_tiles,
            "max_eval_tiles": args.max_eval_tiles,
            "max_test_tiles": args.max_test_tiles,
            "max_steps_per_epoch": args.max_steps_per_epoch,
        },
        "best_epoch": best_epoch,
        "best_eval_metrics": _compact_metrics(best_eval_metrics),
        "epoch_history": history,
        "dataset_counts": counts,
        "positive_counts": {
            "tiles": counts["tiles"],
            "valid_cells": counts["valid_cells"],
            "unknown_label_cells": counts["unknown_label_cells"],
            "next_day_positives": counts["positive_cells"],
            "prev_day_positives": counts["prev_positive_cells"],
            "spread_cells": counts["spread_cells"],
            "spread_positives": counts["spread_positive_cells"],
        },
        "per_tile_aggregates": per_tile["summary"],
        "per_tile_counts": per_tile,
        "test_metrics": _compact_metrics(test_metrics),
        "metrics": {"asufm": _compact_metrics(test_metrics), **{k: {"pr_auc_all": v["pr_auc_all"], "pr_auc_spread": v["pr_auc_spread"], "source": v["source"]} for k, v in baselines.items()}},
        "pr_auc_all": _round_metric(test_metrics["pr_auc_all"]),
        "pr_auc_spread": _round_metric(test_metrics["pr_auc_spread"]),
        "brier_all": _round_metric(test_metrics["brier_all"]),
        "brier_spread": _round_metric(test_metrics["brier_spread"]),
        "baselines": baselines,
        "comparison": comparison,
        "verdict": {
            "beats_all_listed_baselines": comparison["beats_all_listed_baselines"],
            "note": "ASUFM beats a baseline only if strictly higher on both test PR-AUC all and PR-AUC spread. These are external NDWS metrics, not PS1/CAL01 evidence.",
        },
        "metric_definitions": {
            "pr_auc_all": "step-wise average precision over cells whose next-day label is 0 or 1 (label -1 excluded); ties grouped",
            "pr_auc_spread": "same, restricted to labels known and PrevFireMask == 0 (prev unknown -1 excluded)",
            "brier_all": "mean((probability - next_day_fire)^2) over known next-day labels",
            "brier_spread": "same, on the spread region",
        },
        "companion_runs": companions,
        "all_runs": all_runs,
        "multi_seed_summary": multi_seed_summary,
        "provenance": {
            "script": "app/vision/asufm/train.py",
            "keys": ["pr_auc_all", "pr_auc_spread", "brier_all", "brier_spread"],
            "ndws_dir": str(ndws_dir),
            "train_archive": str(ndws_dir / "train.zarr.zip"),
            "eval_archive": str(ndws_dir / "eval.zarr.zip"),
            "test_archive": str(ndws_dir / "test.zarr.zip"),
            "command": command,
            "completed_in_one_run": True,
            "results_source": "written directly by app/vision/asufm/train.py at the end of this run after the single test scoring pass; no post-hoc reconstruction",
            "tag": tag,
            "experiment": experiment,
            "augmentation": augmentation,
            **weights_info,
            "companion_json_count": len(companions),
            "license_files": ["app/vision/asufm/LICENSE", "app/vision/asufm/NOTICE"],
        },
        "limitations": [
            "External US-only, 1 km, next-day dataset; not PS1 100 m / 10-minute data or CAL01 evidence.",
            "ASUFM was trained from scratch on the original NDWS train split (not the extended 2012-2023 North America dataset and not the paper's official weights, which are unavailable).",
            f"This run uses {len(features)} input features ({'canonical 12-channel' if len(features) == 12 else 'upstream main.py 6-feature subset'}) and augmentation={augmentation}; one training seed per run, not a tuned benchmark or an official reproduction of the paper's Table I/IV scores.",
            "NDWS splits are random, not temporal or spatial, so scores may be optimistic.",
            "No calibration step; eval was used for epoch selection and best-checkpoint selection.",
            "Not wired into PS1 replay, API, UI, registry or ensemble; no +0.02 improvement decision exists.",
        ],
    }

    if not args.no_write and not args.skip_test:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"[ASUFM] wrote {out_path} runtime_seconds={runtime_seconds:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
