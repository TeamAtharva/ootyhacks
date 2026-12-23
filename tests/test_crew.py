"""The optimiser must pick the crews that avoid the most damage."""
import numpy as np
import pytest

pytest.importorskip("ortools")
from app.crew import plan


def test_optimiser_covers_the_two_big_fires():
    late = np.array([100.0, 100.0, 10.0])
    gain = np.array([[90, 0, 0], [0, 90, 0], [0, 0, 9]], float)
    assert sorted(plan.optimise(gain, late, crews=2)) == [0, 1]


def test_travel_adds_walk_from_road():
    a = np.array([[0, 0]])
    road = np.zeros((2, 2))
    road[0, 1] = 1.0
    t = plan.minutes(a, np.array([[0, 1], [1, 0]]), road)[0]
    assert t[0] > t[1] + 15


def test_duplicate_candidates_are_merged():
    gain = np.array([[0, 0], [5, 0], [5, 0], [0, 3]], float)
    assert list(plan.distinct(gain)) == [1, 3]
