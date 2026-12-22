"""Stochastic cellular-automaton fire spread on the 100 m grid.

A simplified surface-fire model: it borrows Rothermel's drivers (fuel, moisture, wind, slope), not
its equations, and ignores spotting and crown fire.
"""
import numpy as np

from app.config import FINE_M

# Relative spread rate by WorldCover class: tree, shrub, grass, crop. Built, water, bare: no spread.
FUEL_RATE = {10: 0.6, 20: 1.0, 30: 1.6, 40: 0.25}
STEP_H = 0.5
BURN_H = 4.0  # how long a cell keeps spreading
WIND_GAIN = 0.05  # per km/h of wind along the spread direction
SLOPE_GAIN = 2.5  # per unit of rise/run along the spread direction
# (row offset, col offset) of the neighbour being ignited; rows run north to south
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def fuel_rate(fuel):
    out = np.zeros(fuel.shape, "float32")
    for code, rate in FUEL_RATE.items():
        out[fuel == code] = rate
    return out


def shift(a, dr, dc):
    """out[r, c] = a[r - dr, c - dc], zero outside."""
    out = np.zeros_like(a)
    h, w = a.shape[-2:]
    out[..., max(dr, 0):h + min(dr, 0), max(dc, 0):w + min(dc, 0)] = \
        a[..., max(-dr, 0):h + min(-dr, 0), max(-dc, 0):w + min(-dc, 0)]
    return out


def simulate(start, fuel, dzdx, dzdy, wind_kmh, wind_from_deg, base_m_per_h, hours=24, runs=30, seed=0,
             moisture=1.0, barrier=None):
    """Return the share of runs in which each cell burned.

    start: boolean grid of burning cells. barrier: cells that cannot burn (a firebreak).
    Wind speed, wind direction and rate are perturbed per run to express forecast uncertainty.
    """
    rng = np.random.default_rng(seed)
    rate = fuel_rate(fuel) * base_m_per_h * moisture
    if barrier is not None:
        rate = np.where(barrier, 0, rate)
    total = np.zeros(start.shape, "float32")
    burn_steps = int(BURN_H / STEP_H)
    for _ in range(runs):
        speed = wind_kmh * max(rng.normal(1, 0.25), 0)
        toward = np.radians(wind_from_deg + 180 + rng.normal(0, 30))
        east, north = np.sin(toward), np.cos(toward)
        noise = rng.lognormal(0, 0.3)
        probs = []
        for dr, dc in MOVES:
            length = np.hypot(dr, dc)
            ux, uy = dc / length, -dr / length
            slope = np.clip(dzdx * ux + dzdy * uy, -0.6, 0.6)
            r = rate * noise * np.exp(WIND_GAIN * speed * (ux * east + uy * north) + SLOPE_GAIN * slope)
            probs.append((1 - np.exp(-r * STEP_H / (FINE_M * length))).astype("float32"))
        age = np.where(start, 1, 0).astype("int16")  # 0 unburnt, 1..burn_steps burning, more: burnt
        for _ in range(int(hours / STEP_H)):
            burning = ((age > 0) & (age <= burn_steps)).astype("float32")
            if not burning.any():
                break
            escape = np.ones(start.shape, "float32")
            for (dr, dc), p in zip(MOVES, probs):
                escape *= 1 - p * shift(burning, dr, dc)
            new = (age == 0) & (rng.random(start.shape, "float32") < 1 - escape)
            age[age > 0] += 1
            age[new] = 1
        total += age > 0
    return total / runs
