"""Metric edge cases for the NDWS external evaluation (NOT PS1 metrics)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.vision.metrics import (  # noqa: E402
    brier_score,
    per_tile_counts,
    pr_auc,
    score_predictions,
    spread_mask,
    valid_mask,
)


def test_pr_auc_perfect_and_single_positive():
    assert pr_auc([1, 0, 0, 1], [0.9, 0.1, 0.2, 0.8]) == pytest.approx(1.0)
    assert pr_auc([1, 0], [0.7, 0.2]) == pytest.approx(1.0)
    assert pr_auc([0, 1], [0.7, 0.2]) == pytest.approx(0.5)


def test_pr_auc_ties_equal_prevalence():
    # All scores tied: one threshold, precision = prevalence.
    assert pr_auc([1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.25)
    # Tied scores are grouped, not broken arbitrarily.
    assert pr_auc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)


def test_pr_auc_undefined_and_invalid_inputs():
    with pytest.raises(ValueError, match="no positive"):
        pr_auc([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="0 and 1"):
        pr_auc([1, 2], [0.5, 0.5])
    with pytest.raises(ValueError, match="shape mismatch"):
        pr_auc([1, 0], [0.5])
    with pytest.raises(ValueError, match="finite"):
        pr_auc([1, 0], [np.nan, 0.5])


def test_brier_score_and_empty():
    assert brier_score([1, 0], [0.9, 0.1]) == pytest.approx(0.01)
    assert brier_score([1, 1], [1.0, 1.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="no cells"):
        brier_score([], [])


def test_unknown_and_spread_masks():
    labels = np.array([[[1, 0], [-1, 1]]], dtype=np.float32)
    prev = np.array([[[0, 0], [0, 1]]], dtype=np.float32)
    assert valid_mask(labels).tolist() == [[[True, True], [False, True]]]
    assert spread_mask(labels, prev).tolist() == [[[True, True], [False, False]]]


def test_score_predictions_handles_unknowns_and_no_spread_positive():
    labels = np.array([[[1, -1], [0, 1]]], dtype=np.float32)
    prev = np.array([[[1, 0], [1, 1]]], dtype=np.float32)
    # The only prev==0 cell has an unknown next-day label -> empty spread region.
    probs = np.array([[[0.9, 0.5], [0.2, 0.8]]], dtype=np.float32)
    scored = score_predictions(probs, labels, prev)
    assert scored["all"]["positive_cells"] == 2
    assert scored["unknown_label_cells"] == 1
    assert scored["spread"]["cells"] == 0
    assert scored["spread"]["positive_cells"] == 0
    assert scored["pr_auc_spread"] is None
    assert scored["brier_spread"] is None
    assert scored["all"]["pr_auc_defined"] is True
    assert scored["brier_all"] == pytest.approx(np.mean([(0.9 - 1) ** 2, 0.2 ** 2, (0.8 - 1) ** 2]))


def test_per_tile_counts():
    labels = np.array([
        [[1, 0], [0, -1]],
        [[0, 0], [0, 0]],
    ], dtype=np.float32)
    prev = np.array([
        [[1, 0], [-1, 0]],
        [[0, 0], [0, 0]],
    ], dtype=np.float32)
    rows = per_tile_counts(labels, prev)
    assert rows[0] == {
        "tile": 0, "valid_cells": 3, "unknown_label_cells": 1,
        "prev_positive_cells": 1, "prev_unknown_cells": 1,
        "next_positive_cells": 1, "spread_positive_cells": 0,
    }
    assert rows[1]["next_positive_cells"] == 0
    assert rows[1]["spread_positive_cells"] == 0
