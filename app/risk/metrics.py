"""Scores that make sense when fires are rare."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def top_hits(y, score, day, share=0.05, seed=7):
    """Per day: (fire cells in the day's riskiest `share` of cells, fire cells that day).

    Ties are broken at random, so a coarse score (e.g. the FWI) gets no free help from row order.
    Returns the day labels too, so callers can bootstrap over days.
    """
    noise = np.random.default_rng(seed).random(len(y))
    order = np.lexsort((noise, -score, day))
    y, day = y[order], day[order]
    labels, start, size = np.unique(day, return_index=True, return_counts=True)
    rank = np.arange(len(y)) - np.repeat(start, size)
    top = rank < np.repeat(np.maximum((size * share).astype(int), 1), size)
    cum = np.concatenate([[0], np.cumsum(y.astype(np.int64))])
    cum_top = np.concatenate([[0], np.cumsum((y * top).astype(np.int64))])
    end = start + size
    return labels, cum_top[end] - cum_top[start], cum[end] - cum[start]


def caught_in_top(y, score, day, share=0.05):
    """Share of fire cells that fall inside each day's riskiest `share` of cells."""
    _, hits, fires = top_hits(y, score, day, share)
    return float(hits.sum() / max(fires.sum(), 1))


def score(y, p, day, probability=None):
    out = {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
           "caught_top5": caught_in_top(y, p, day), "base_rate": float(y.mean())}
    if probability is not None:
        out["brier"] = float(brier_score_loss(y, probability))
    return out
