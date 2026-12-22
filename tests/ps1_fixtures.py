"""Small made-up PS1 tables shared by the tests. No organizer data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app" / "ps1"))
N = 64


def make_tables(scenario="TEST_A", cutoffs=(6, 12), seed=0):
    rng = np.random.default_rng(seed)
    cells = [f"C{i:04d}" for i in range(N * N)]
    ix = np.arange(N * N)
    ignition = "C2015"
    r0, c0 = divmod(2015, N)
    rows = []
    for step in range(0, max(cutoffs) + 1):
        for src in ("DRONE_A", "SAT_A"):
            for i in rng.choice(N * N, 40, replace=False):
                near = np.hypot(i // N - r0, i % N - c0) < 1 + step / 2
                rows.append((src, cells[i], step, step + 1, 0.85 if near else 0.05, "fraction", 0.9))
            rows.append((src, ignition, step, step + 1, 0.9, "fraction", 0.9))
    th = pd.DataFrame(rows, columns=["source_id", "cell_id", "event_step", "available_step",
                                     "thermal_value", "thermal_unit", "quality_hint"])
    th.insert(0, "scenario_id", scenario)
    th.insert(1, "packet_id", [f"T{i}" for i in range(len(th))])
    wx = pd.DataFrame([(scenario, f"W{s}{k}", f"S{k}", s, s, x, x, 5.0, "m/s", 270.0, 30.0, 30.0)
                       for s in range(max(cutoffs) + 1) for k, x in enumerate((1000, 5000))],
                      columns=["scenario_id", "packet_id", "station_id", "event_step", "available_step", "x_m",
                               "y_m", "wind_speed", "speed_unit", "wind_from_deg", "temp_c", "humidity_pct"])
    ter = pd.DataFrame({"cell_id": cells, "x_m": ix % N * 100, "y_m": ix // N * 100, "elevation": 1500.0 + ix % N,
                        "elevation_unit": "m", "fuel_density": 0.6, "fuel_moisture": 0.2, "land_cover": "forest"})
    ter.loc[ter.cell_id.isin(["C2017", "C2081"]), "land_cover"] = "rock"
    m = 1500
    hist = pd.DataFrame({"scenario_id": rng.integers(0, 10, m), "fuel_density": rng.random(m),
                         "moisture": rng.random(m), "slope_deg": rng.normal(0, 10, m),
                         "wind_toward_target_ms": rng.normal(0, 5, m), "distance_m": rng.choice([100.0, 141.42], m)})
    hist["ignited_next_step"] = (rng.random(m) < 1 / (1 + np.exp(-2 * hist.fuel_density + 3 * hist.moisture))).astype(int)
    return {
        "scenario_catalog": pd.DataFrame({"scenario_id": [scenario], "split": "blind", "initial_step": 0,
                                          "last_truth_step": 72, "initial_ignition_cell": ignition}),
        "checkpoints": pd.DataFrame({"scenario_id": scenario, "cutoff_step": list(cutoffs),
                                     "cutoff_minute": [c * 10 for c in cutoffs],
                                     "forecast_horizon_steps_1": 3, "forecast_horizon_steps_2": 6}),
        "thermal_packets": th, "weather_packets": wx, "terrain": ter,
        "resources": pd.DataFrame({"unit_id": ["U1", "U2"], "start_cell": ["C0000", "C2048"],
                                   "speed_m_per_min": [90, 85], "capacity_cells": [8, 9], "cooldown_min": [30, 35]}),
        "historical_transitions": hist,
        "sensor_sources": pd.DataFrame({"source_id": ["DRONE_A", "SAT_A"], "sensor_type": "ir",
                                        "thermal_units": "fraction or pct", "description": "fixture"}),
    }
