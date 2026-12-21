"""Sanity tests for M1 (m1_gpu.run_ensemble, stages.pair_probs). Run: cd app/ps1 && python -m pytest ../../m1/test_m1.py.
New file, sibling of m1_gpu.py; user said "go M1"."""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from m1_gpu import run_ensemble
from stages import *


def _start():
    b = np.zeros((N, N)); b[32, 32] = 1
    return b, b.copy()


def test_shape_and_range():
    b, a = _start(); P = np.full((8, N, N), 0.3)
    for x in run_ensemble(b, a, P, 3, n=50):
        assert x.shape == (N, N) and x.min() >= 0 and x.max() <= 1


def test_zero_prob_no_spread():
    b, a = _start(); P = np.zeros((8, N, N))
    new, _, _ = run_ensemble(b, a, P, 6, n=50)
    assert new.sum() == 0


def test_spread_stays_local():
    b, a = _start(); P = np.full((8, N, N), 0.5)
    new, _, _ = run_ensemble(b, a, P, 3, n=100)
    assert new[:28].sum() == 0 and new[37:].sum() == 0  # max 3 cells per 3 steps


def test_wind_direction():
    ign = ignition_model(); ter = clean_terrain(load("terrain"))
    P = pair_probs(ign, ter, 8.0, 0.0)  # wind blowing toward +x (east)
    west_src = [k for k, o in enumerate(OFFS) if o == (0, -1)][0]  # source west of target
    east_src = [k for k, o in enumerate(OFFS) if o == (0, 1)][0]
    assert P[west_src].mean() > P[east_src].mean()
