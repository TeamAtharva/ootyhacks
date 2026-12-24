"""Cell-by-cell fire tracker: spread prior plus sensor readings, updated every 10 minutes.

Each cell holds the chance of being clean, burning or burnt. A step spreads fire with the learned
spread rule, then reweights every cell by its sensor readings. The spread speed is chosen per
checkpoint as the one that best explains the readings seen so far.
"""
import numpy as np
import pandas as pd

from prior import wind_at
from stages import OFFS, neighbour, pair_probs

N = 64
STAY = .9
SPEEDS = (.03, .07, .12, .2, .3, .5, .7)
# (mean, spread) of a reading for a clean, burning and burnt cell.
# Measured on CAL01: one calibration fire, also used for tuning.
SENSORS = {"DRONE_A": ((.20, .23), (.77, .20), (.29, .19)),
           "DRONE_B": ((.24, .24), (.79, .25), (.30, .22)),
           "SAT_A": ((.20, .22), (.73, .22), (.32, .24)),
           "GROUND_A": ((.17, .22), (.78, .16), (.20, .23))}
UNKNOWN_SOURCE = SENSORS["DRONE_A"]


def _log_likelihood(thermal, cutoff):
    """(step, state, cell) log chance of the readings. Cells without a reading stay at 0."""
    L = np.zeros((cutoff + 1, 3, N * N))
    t = thermal[thermal.thermal_value.notna()]
    if t.empty:
        return L
    cell = t.cell_id.str[1:].astype(int).to_numpy()
    step = t.event_step.astype(int).clip(0, cutoff).to_numpy()
    value = t.thermal_value.to_numpy(float)
    trust = t.quality_hint.fillna(1).clip(0, 1).to_numpy(float)
    for state in range(3):
        par = np.array([SENSORS.get(s, UNKNOWN_SOURCE)[state] for s in t.source_id])
        mean, sd = par[:, 0], par[:, 1]
        np.add.at(L, (step, state, cell), (-.5 * ((value - mean) / sd) ** 2 - np.log(sd)) * trust)
    return L


def _survive(p, speed, burning):
    out = np.ones((N, N))
    for k, (dr, dc) in enumerate(OFFS):
        out *= 1 - np.clip(speed * p[k], 0, 1) * neighbour(burning, dr, dc)
    return out


def track(snapshot: dict, ignition) -> dict:
    """Snapshot -> {burning_now, affected_now, new_affected_3, new_affected_6, speed}, flat over cells.

    new_affected_* is the unconditional chance that a cell is newly affected within 30 or 60 minutes.
    """
    c, scn = snapshot["cutoff_step"], snapshot["scenario_id"]
    terrain, weather = snapshot["terrain"], snapshot["weather"]
    can = (terrain.land_cover.to_numpy() != "rock").reshape(N, N)
    L = _log_likelihood(snapshot["thermal"], c)
    probs = {t: pair_probs(ignition, terrain, *wind_at(weather, scn, c, t)) for t in range(1, c + 1, 3)}
    start = int(snapshot["ignition_cell"][1:])

    best = None
    for speed in SPEEDS:
        burning, burnt = np.zeros((N, N)), np.zeros((N, N))
        burning.flat[start] = 1
        fit = 0.0
        for t in range(1, c + 1):
            p = probs[t - (t - 1) % 3]
            clean = np.clip(1 - burning - burnt, 0, 1)
            new = clean * (1 - _survive(p, speed, burning)) * can
            state = np.stack([clean - new, burning * STAY + new, burnt + burning * (1 - STAY)])
            top = L[t].max(0)
            state *= np.exp(L[t] - top).reshape(3, N, N)
            total = np.maximum(state.sum(0), 1e-300)
            fit += np.log(total).sum() + top.sum()
            clean, burning, burnt = state / total
        if best is None or fit > best[0]:
            best = (fit, speed, burning, burnt)

    _, speed, burning, burnt = best
    p = pair_probs(ignition, terrain, *wind_at(weather, scn, c, c))
    out = {"burning_now": burning, "affected_now": burning + burnt}
    front, affected, new_total = burning.copy(), burning + burnt, np.zeros((N, N))
    for h in range(1, 7):
        new = np.clip(1 - affected, 0, 1) * (1 - _survive(p, speed, front)) * can
        front = front * STAY + new
        affected = affected + new
        new_total = new_total + new
        if h in (3, 6):
            out[f"new_affected_{h}"] = new_total
    out = {k: np.clip(v.ravel(), 0, 1) for k, v in out.items()}
    out["speed"] = speed
    return out


def frame(snapshot: dict, ignition) -> pd.DataFrame:
    """`track` as one row per cell."""
    out = track(snapshot, ignition)
    out.pop("speed")
    return pd.DataFrame(dict(out, cell_id=[f"C{i:04d}" for i in range(N * N)],
                             cutoff_step=snapshot["cutoff_step"]))
