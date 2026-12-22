"""Crew plan for PS1: which unit goes where at each checkpoint.

A unit keeps its position between checkpoints and rests for `cooldown_min` after it arrives.
Our own operational rule, which the organizers allow (22 December 2026): a unit travels in a straight line,
must arrive within ARRIVE_WITHIN_MIN, and then treats the `capacity_cells` cells nearest its target.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

N = 64
CELL_M = 100.0
STEP_MIN = 10
ARRIVE_WITHIN_MIN = 36.0  # assumption: 60% of the 60-minute forecast window
MIN_P = 0.01
RR, CC = np.divmod(np.arange(N * N), N)


@dataclass(frozen=True)
class UnitState:
    unit_id: str
    cell_id: str
    ready_at_min: float


def index(cell_id):
    return int(cell_id[1:])


def start_state(resources):
    return [UnitState(r.unit_id, r.start_cell, 0) for r in resources.itertuples()]


def footprint(target, capacity):
    """The `capacity` cells nearest the target, including the target itself."""
    d = np.hypot(RR - RR[target], CC - CC[target])
    return np.argsort(d, kind="stable")[: int(capacity)]


def arrival_times(unit, speed, now_min):
    """Minute at which the unit could reach every cell, after any remaining cooldown."""
    here = index(unit.cell_id)
    metres = np.hypot(RR - RR[here], CC - CC[here]) * CELL_M
    return max(now_min, unit.ready_at_min) + metres / speed


def _grid(forecast):
    p = np.zeros(N * N)
    p[[index(c) for c in forecast.cell_id]] = forecast.new_affected_6.to_numpy()
    return p


def plan_checkpoint(forecast, resources, state, now_min, choose="greedy", rng=None):
    """Return (dispatches, new_state). `choose` is greedy, nearest or random.

    `new_affected_6` already excludes affected cells, so it is used as it is.
    """
    p = _grid(forecast)
    units = {u.unit_id: u for u in state}
    dispatches = []
    for r in resources.sort_values(["capacity_cells", "unit_id"], ascending=[False, True]).itertuples():
        unit = units[r.unit_id]
        arrive = arrival_times(unit, r.speed_m_per_min, now_min)
        targets = np.flatnonzero((arrive <= now_min + ARRIVE_WITHIN_MIN) & (p > MIN_P))
        if not len(targets):
            continue
        if choose == "greedy":
            gains = [p[footprint(t, r.capacity_cells)].sum() for t in targets]
            target = targets[int(np.argmax(gains))]
        elif choose == "nearest":
            target = targets[int(np.argmin(arrive[targets]))]
        elif choose == "random":
            target = rng.choice(targets)
        else:
            raise ValueError(f"unknown choose: {choose}")
        cells = footprint(target, r.capacity_cells)
        cells = cells[p[cells] > 0]
        dispatches.append({
            "unit_id": r.unit_id, "from_cell": unit.cell_id, "target_cell": f"C{target:04d}",
            "depart_min": float(max(now_min, unit.ready_at_min)), "arrive_min": float(arrive[target]),
            "expected_cells": float(p[cells].sum()), "treated_cells": [f"C{i:04d}" for i in cells],
        })
        p[cells] = 0.0  # no two units get credit for the same cell
        units[r.unit_id] = replace(unit, cell_id=f"C{target:04d}",
                                   ready_at_min=float(arrive[target] + r.cooldown_min))
    return dispatches, [units[u.unit_id] for u in state]


POLICIES = {  # name: (how a target is chosen, uses the newest forecast at each checkpoint)
    "No Action": (None, False), "Random": ("random", True), "Nearest": ("nearest", True),
    "Greedy": ("greedy", False), "Adaptive": ("greedy", True),
}


def compare_policies(forecasts, truth, resources, seed=0):
    """One scenario, one row per policy, all under the same unit limits.

    Greedy keeps the first checkpoint's forecast; Adaptive replans on each new forecast.
    `cells_reached` counts distinct treated cells that truly became affected within 6 steps.
    CVaR is not included: it needs sampled fire scenarios, which PS1 does not have here.
    """
    steps = sorted(forecasts.cutoff_step.unique())
    hits = {s: set(g.cell_id[g.new_affected_6 == 1]) for s, g in truth.groupby("cutoff_step")}
    rows = []
    for name, (choose, newest) in POLICIES.items():
        state, rng, reached, trips = start_state(resources), np.random.default_rng(seed), set(), 0
        for s in steps if choose else []:
            f = forecasts[forecasts.cutoff_step == (s if newest else steps[0])]
            sent, state = plan_checkpoint(f, resources, state, s * STEP_MIN, choose, rng)
            trips += len(sent)
            for d in sent:
                reached |= set(d["treated_cells"]) & hits.get(s, set())
        rows.append({"policy": name, "dispatches": trips, "cells_reached": len(reached)})
    return pd.DataFrame(rows)
