"""Pixel-level scoring helpers for external NDWS evidence (not PS1 metrics)."""
from __future__ import annotations

import numpy as np


def valid_mask(labels):
    """Pixels whose next-day label is known: values 0 or 1 (NDWS uses -1 unknown)."""
    labels = np.asarray(labels)
    return (labels == 0) | (labels == 1)


def spread_mask(labels, prev_fire):
    """Known next-day pixels not burning today (prev mask == 0; -1 excluded)."""
    return valid_mask(labels) & (np.asarray(prev_fire) == 0)


def _binary(labels):
    y = np.asarray(labels)
    if y.size and not np.isin(y, (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1")
    return y.astype(np.int8).ravel()


def _scores(values):
    s = np.asarray(values, dtype=np.float64).ravel()
    if s.size and not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    return s


def pr_auc(labels, scores):
    """Step-wise average precision (equal to sklearn average_precision_score).

    Tied scores are grouped into one threshold. Raises ValueError if there are no
    positive labels or the inputs have different lengths.
    """
    y = _binary(labels)
    s = _scores(scores)
    if y.shape != s.shape:
        raise ValueError(f"shape mismatch: labels {y.shape} vs scores {s.shape}")
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("no positive labels; PR-AUC is undefined")
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    tp = np.cumsum(y, dtype=np.float64)
    # Last position of each tied score group.
    run_end = np.empty(len(s), dtype=bool)
    run_end[:-1] = s[1:] != s[:-1]
    run_end[-1] = True
    predicted = np.nonzero(run_end)[0].astype(np.float64) + 1.0
    tp = tp[run_end]
    precision = tp / predicted
    recall = tp / n_pos
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def brier_score(labels, scores):
    """Mean squared error of probabilities against 0/1 labels."""
    y = _binary(labels).astype(np.float64)
    s = _scores(scores)
    if y.shape != s.shape:
        raise ValueError(f"shape mismatch: labels {y.shape} vs scores {s.shape}")
    if y.size == 0:
        raise ValueError("no cells to score")
    return float(np.mean((s - y) ** 2))


def _region(labels, scores):
    y = labels.reshape(-1)
    p = scores.reshape(-1)
    n = int(y.size)
    positives = int((y == 1).sum())
    out = {
        "cells": n,
        "positive_cells": positives,
        "fire_rate": (positives / n) if n else None,
        "pr_auc": None,
        "pr_auc_defined": False,
        "brier": brier_score(y, p) if n else None,
    }
    if positives:
        out["pr_auc"] = pr_auc(y, p)
        out["pr_auc_defined"] = True
    return out


def score_predictions(probs, labels, prev_fire):
    """Score one set of probabilities on all known cells and the spread region."""
    probs = np.asarray(probs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    prev = np.asarray(prev_fire, dtype=np.float32)
    if not (probs.shape == labels.shape == prev.shape):
        raise ValueError("probs, labels and prev_fire must have the same shape")
    valid = valid_mask(labels)
    spread = spread_mask(labels, prev)
    return {
        "pr_auc_all": _region(labels[valid], probs[valid])["pr_auc"],
        "pr_auc_spread": _region(labels[spread], probs[spread])["pr_auc"],
        "brier_all": _region(labels[valid], probs[valid])["brier"],
        "brier_spread": _region(labels[spread], probs[spread])["brier"],
        "all": _region(labels[valid], probs[valid]),
        "spread": _region(labels[spread], probs[spread]),
        "unknown_label_cells": int((~valid).sum()),
        "spread_region_cells": int(spread.sum()),
    }


def per_tile_counts(labels, prev_fire):
    """Per-tile counts in stored order: positives today, tomorrow and spread."""
    labels = np.asarray(labels)
    prev = np.asarray(prev_fire)
    if labels.ndim != 3 or labels.shape != prev.shape:
        raise ValueError("expected matching (tiles, rows, cols) arrays")
    rows = []
    for i in range(labels.shape[0]):
        y, p = labels[i], prev[i]
        rows.append({
            "tile": i,
            "valid_cells": int(((y == 0) | (y == 1)).sum()),
            "unknown_label_cells": int((y == -1).sum()),
            "prev_positive_cells": int((p == 1).sum()),
            "prev_unknown_cells": int((p == -1).sum()),
            "next_positive_cells": int((y == 1).sum()),
            "spread_positive_cells": int(((p == 0) & (y == 1)).sum()),
        })
    return rows
