"""Checks for the M5 picture check: made-up scores only, no pictures and no training."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.vision import m5_gate as g  # noqa: E402


def example():
    """Two fire pictures (peak 8) and two no-fire pictures with a weaker warm patch (peak 3)."""
    z = torch.full((4, 32, 32), -5.0)
    mask = np.zeros((4, 32, 32), bool)
    z[:2, 4:10, 4:10] = 8.0
    mask[:2, 4:10, 4:10] = True
    z[2:, 4:10, 4:10] = 3.0
    return z, mask, np.array([True, True, False, False])


def test_picture_score_ignores_a_few_bright_pixels():
    z = torch.full((1, 32, 32), -5.0)
    z[0, 0, :g.TOP - 1] = 20.0
    assert g.picture_score(z).item() == -5.0
    z[0, 0, :g.TOP] = 20.0
    assert g.picture_score(z).item() == 20.0


def test_choose_puts_the_gate_between_the_classes():
    z, mask, fire = example()
    pick = g.choose(z, mask, fire)
    assert pick["gate"] == 5.5 and pick["f1"] == 1.0
    result = g.score(z, pick, mask, fire)
    assert result["false_fire_pictures"] == 0 and result["fire_pictures_missed"] == 0
    assert result["f1"] == 1.0


def test_a_closed_gate_is_reported_as_missed_fire():
    z, mask, fire = example()
    result = g.score(z, {"gate": 100.0, "cut": 0.0}, mask, fire)
    assert result["fire_pictures_missed"] == 2 and result["recall"] == 0


def test_choose_refuses_when_no_fire_picture_scores_highest():
    z, mask, fire = example()
    z[2] = 50.0
    assert g.choose(z, mask, fire) is None


def test_loss_punishes_false_fire_in_a_cold_picture():
    y = torch.zeros(1, 1, 32, 32)
    assert g.loss_of(torch.full_like(y, 4.0), y) > g.loss_of(torch.full_like(y, -4.0), y)
