"""Physics sanity checks: fire goes downwind and uphill, and does not cross a firebreak."""
import numpy as np

from app.spread import ca

N = 41


def run(wind=0.0, wind_from=0.0, slope_east=0.0, barrier=None):
    start = np.zeros((N, N), bool)
    start[N // 2, N // 2] = True
    zero = np.zeros((N, N), "float32")
    return ca.simulate(start, np.full((N, N), 20, "uint8"), zero + slope_east, zero, wind, wind_from,
                       base_m_per_h=60, hours=6, runs=20, barrier=barrier)


def halves(p):
    return p[:, :N // 2].sum(), p[:, N // 2 + 1:].sum()


def test_wind_pushes_fire_downwind():
    west, east = halves(run(wind=30, wind_from=270))  # wind from the west
    assert east > 2 * west


def test_fire_runs_uphill():
    west, east = halves(run(slope_east=0.4))
    assert east > 1.5 * west


def test_firebreak_stops_spread():
    wall = np.zeros((N, N), bool)
    wall[:, 25] = True
    assert run(wind=30, wind_from=270, barrier=wall)[:, 26:].sum() == 0
