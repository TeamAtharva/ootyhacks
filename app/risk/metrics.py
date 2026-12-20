"""Scores that make sense when fires are rare."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def caught_in_top(y, score, day, share=0.05):
    """Share of fire cells that fall inside each day's riskiest `share` of cells."""
    order = np.lexsort((-score, day))
    y, day = y[order], day[order]
    _, start, size = np.unique(day, return_index=True, return_counts=True)
    rank = np.arange(len(y)) - np.repeat(start, size)
    top = rank < np.repeat(np.maximum((size * share).astype(int), 1), size)
    return float(y[top].sum() / max(y.sum(), 1))


def score(y, p, day, probability=None):
    out = {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
           "caught_top5": caught_in_top(y, p, day), "base_rate": float(y.mean())}
    if probability is not None:
        out["brier"] = float(brier_score_loss(y, probability))
    return out
