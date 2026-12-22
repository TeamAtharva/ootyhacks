"""Guards against leakage and off-by-one errors in the feature table."""
import numpy as np

from app.data.features import around
from app.risk.metrics import caught_in_top


def test_neighbourhood_sum():
    a = np.zeros((4, 5), bool)
    a[0, 0] = True
    out = around(a)
    assert out[0, 0] == 1 and out[1, 1] == 1 and out[2, 2] == 0 and out.shape == a.shape


def test_caught_in_top_ranks_within_each_day():
    y = np.array([1, 0, 0, 0, 0, 1])
    score = np.array([.9, .1, .2, .8, .7, .6])
    day = np.array([1, 1, 1, 2, 2, 2])
    assert caught_in_top(y, score, day, share=0.34) == 0.5
