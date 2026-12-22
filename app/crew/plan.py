"""Where should a few crews wait today?

1. Sample fire starts in proportion to the risk model's probabilities.
2. Simulate each one: the damage if a crew arrives early, and if nobody does.
3. Choose waiting cells that minimise a mix of average and worst-case (CVaR) damage.
Travel speeds, response limit and asset weights below are assumptions, not measurements.
"""
import numpy as np
from ortools.linear_solver import pywraplp

from app.config import BLOCK, COARSE_M
from app.spread import ca

ROAD_KMH, FOOT_KMH, DETOUR = 25.0, 3.0, 1.4
RESPONSE_MIN = 45.0
EARLY_H, LATE_H = 1.0, 6.0
BUILT_WEIGHT = 20.0  # one built-up hectare counts as this many forest hectares
BASE_RATE = 60.0  # metres per hour, a planning scenario rather than the fitted next-day rate
WINDOW = 40  # half-size of the simulation window in 100 m cells


def minutes(from_cells, to_cells, road_km):
    """Travel time between 1 km cells: road for most of the way, on foot from the road to the fire."""
    d = np.hypot(from_cells[:, None, 0] - to_cells[None, :, 0],
                 from_cells[:, None, 1] - to_cells[None, :, 1]) * COARSE_M / 1000
    off = road_km[to_cells[:, 0], to_cells[:, 1]]
    return (d * DETOUR / ROAD_KMH + off[None, :] / FOOT_KMH) * 60


def damage(starts, fine, wind, wind_from, seed):
    """(early, late) damage in weighted hectares for each start cell."""
    rng = np.random.default_rng(seed)
    height, width = fine["fuel"].shape
    value = np.where(np.isin(fine["fuel"], [10, 20, 30]), 1.0, 0.0)
    value[fine["fuel"] == 50] = BUILT_WEIGHT
    out = np.zeros((len(starts), 2))
    for s, (row, col) in enumerate(starts):
        r, c = row * BLOCK + rng.integers(BLOCK), col * BLOCK + rng.integers(BLOCK)
        top = int(np.clip(r - WINDOW, 0, height - 2 * WINDOW))
        left = int(np.clip(c - WINDOW, 0, width - 2 * WINDOW))
        box = (slice(top, top + 2 * WINDOW), slice(left, left + 2 * WINDOW))
        start = np.zeros((2 * WINDOW, 2 * WINDOW), bool)
        start[r - top, c - left] = True
        for i, hours in enumerate((EARLY_H, LATE_H)):
            burned = ca.simulate(start, fine["fuel"][box], fine["dzdx"][box], fine["dzdy"][box],
                                 wind, wind_from, BASE_RATE, hours=hours, runs=1, seed=seed * 1000 + s)
            out[s, i] = (burned * value[box]).sum()
    return out


def optimise(gain, late, crews, alpha=0.9, risk_weight=0.5, seconds=20):
    """gain[j, s]: damage avoided in scenario s by a crew at candidate j. Returns chosen candidates.

    Rockafellar-Uryasev linear form of CVaR, mixed with the mean.
    """
    n_cand, n_scen = gain.shape
    solver = pywraplp.Solver.CreateSolver("SCIP")
    solver.SetTimeLimit(int(seconds * 1000))
    x = [solver.BoolVar(f"x{j}") for j in range(n_cand)]
    solver.Add(sum(x) <= crews)
    eta = solver.NumVar(0, solver.infinity(), "eta")
    mean_terms, tail = [], []
    for s in range(n_scen):
        usable = np.nonzero(gain[:, s] > 0)[0]
        z = {j: solver.NumVar(0, 1, f"z{j}_{s}") for j in usable}
        for j, v in z.items():
            solver.Add(v <= x[j])
        if z:
            solver.Add(sum(z.values()) <= 1)  # one crew per fire counts
        loss = float(late[s]) - sum(float(gain[j, s]) * v for j, v in z.items())
        u = solver.NumVar(0, solver.infinity(), f"u{s}")
        solver.Add(u >= loss - eta)
        mean_terms.append(loss)
        tail.append(u)
    mean = sum(mean_terms) * (1 / n_scen)
    cvar = eta + sum(tail) * (1 / ((1 - alpha) * n_scen))
    solver.Minimize((1 - risk_weight) * mean + risk_weight * cvar)
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError("no crew plan found")
    return [j for j in range(n_cand) if x[j].solution_value() > 0.5]


def distinct(gain):
    """One candidate per distinct, non-zero coverage pattern. Exact: duplicates add nothing."""
    _, first = np.unique(gain, axis=0, return_index=True)
    return np.sort(first[gain[first].any(axis=1)])


def losses(chosen, gain, late):
    return late - (gain[chosen].max(axis=0) if len(chosen) else 0)


def cvar(values, alpha=0.9):
    k = max(int(round(len(values) * (1 - alpha))), 1)
    return float(np.sort(values)[-k:].mean())
