"""Simulated fires, so we can train on some and test on others. Issue #14, tasks C1 to C3.

Limit to state in every report: synthetic fires share the simulator's assumptions (our spread rule,
scale and burn-out rate). CAL01 stays the reality check.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import pipeline as PL
from baseline import N
from features import IGN_COLS, burnable, fit_ignition
from prior import wind_at
from stages import OFFS, neighbour, pair_probs

CELLS = np.array([f"C{i:04d}" for i in range(N * N)])
CUTOFFS = (18, 30, 42, 54, 66)
# Measured on CAL01: mean and spread of the thermal value for (never burnt, burnt out, burning).
SENSORS = {"DRONE_A": ((.19, .29, .76), (.23, .19, .21), 2, 112), "DRONE_B": ((.24, .30, .78), (.24, .22, .24), 2, 112),
           "SAT_A": ((.20, .32, .74), (.22, .25, .23), 3, 180), "GROUND_A": ((.18, .24, .79), (.23, .23, .15), 1, 77)}
DELAYS = np.array([0, 1, 2, 3, 4, 6, 9, 12])
DELAY_P = np.array([.228, .248, .172, .110, .081, .071, .056, .035])


def fit_spread_rule(transitions, holdout_scenarios: list) -> dict:
    """Ignition probability model, with PR-AUC measured on `holdout_scenarios` only."""
    out = transitions.scenario_id.isin(holdout_scenarios)
    if not out.any() or out.all():
        raise ValueError("holdout_scenarios must leave rows on both sides")
    model = fit_ignition(transitions[~out])
    y = transitions.ignited_next_step[out]
    p = model.predict_proba(transitions.loc[out, IGN_COLS])[:, 1]
    return {"model": model, "pr_auc": float(average_precision_score(y, p)), "base_rate": float(y.mean()),
            "rows_tested": int(out.sum())}


def simulate_fire(rule, terrain, weather, ignition_cell: str, steps: int, seed: int):
    """Truth table with the columns of `calibration_truth.csv`, one block per step 0..steps-6.

    Takes cleaned terrain and cleaned weather of one scenario. Each ignition and burn-out is a random draw.
    """
    if steps < 6:
        raise ValueError("steps must be at least 6, the longest forecast")
    rng = np.random.default_rng(seed)
    can = burnable(terrain).reshape(N, N)
    i = int(ignition_cell[1:])
    if not can[i // N, i % N]:
        raise ValueError(f"{ignition_cell} is rock and cannot ignite")
    scn = weather.scenario_id.iloc[0]
    burning = np.zeros((steps + 1, N, N), bool)
    affected = np.zeros_like(burning)
    burning[0, i // N, i % N] = affected[0, i // N, i % N] = True
    P = None
    for t in range(1, steps + 1):
        if P is None or t % 3 == 1:
            P = pair_probs(rule["model"], terrain, *wind_at(weather, scn, steps, t))
        safe = np.ones((N, N))
        for k, (dr, dc) in enumerate(OFFS):
            safe *= 1 - np.clip(PL.SCALE * P[k], 0, 1) * neighbour(burning[t - 1], dr, dc)
        new = can & ~affected[t - 1] & (rng.random((N, N)) < 1 - safe)
        burning[t] = (burning[t - 1] & (rng.random((N, N)) < PL.STAY)) | new
        affected[t] = affected[t - 1] | new
    return pd.concat([pd.DataFrame({
        "scenario_id": scn, "cutoff_step": t, "cell_id": CELLS,
        "burning_now": burning[t].ravel().astype(int), "affected_now": affected[t].ravel().astype(int),
        "new_affected_3": (affected[t + 3] & ~affected[t]).ravel().astype(int),
        "new_affected_6": (affected[t + 6] & ~affected[t]).ravel().astype(int),
        "burnable": can.ravel().astype(int)}) for t in range(steps - 5)], ignore_index=True)


def degrade_sensors(truth, seed: int, missing: float, duplicate: float, invalid: float):
    """Thermal packets in the official format, with gaps, repeats, bad values and late arrival.

    `missing`, `duplicate` and `invalid` are fractions of readings.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for step, t in truth.groupby("cutoff_step"):
        t = t.sort_values("cell_id")
        state = np.where(t.burning_now == 1, 2, np.where(t.affected_now == 1, 1, 0))
        for src, (mean, sd, every, count) in SENSORS.items():
            if step % every:
                continue
            c = rng.choice(len(t), min(count, len(t)), replace=False)
            v = np.clip(rng.normal(np.take(mean, state[c]), np.take(sd, state[c])), 0, 1)
            parts.append(pd.DataFrame({
                "source_id": src, "cell_id": t.cell_id.to_numpy()[c], "event_step": step,
                "available_step": step + rng.choice(DELAYS, len(c), p=DELAY_P / DELAY_P.sum()),
                "thermal_value": v, "quality_hint": np.clip(rng.normal(.8, .2, len(c)), .05, 1)}))
    d = pd.concat(parts, ignore_index=True)
    pct = rng.random(len(d)) < .46
    d["thermal_unit"] = np.where(pct, "pct", "fraction")
    d["thermal_value"] = np.where(pct, d.thermal_value * 100, d.thermal_value)
    u = rng.random(len(d))
    d.loc[u < missing, "thermal_value"] = np.nan
    d.loc[(u >= missing) & (u < missing + invalid), "thermal_value"] = -999.0
    scn = truth.scenario_id.iloc[0]
    d.insert(0, "scenario_id", scn)
    d.insert(1, "packet_id", [f"{scn}-{i}" for i in range(len(d))])
    d = pd.concat([d, d[rng.random(len(d)) < duplicate]], ignore_index=True)
    return d[["scenario_id", "packet_id", "source_id", "cell_id", "event_step", "available_step", "thermal_value",
              "thermal_unit", "quality_hint"]]


def add_fire(tables: dict, truth_rows: list, rule, name: str, seed: int, cutoffs=CUTOFFS):
    """Append one synthetic scenario to `tables` (raw format) and its truth to `truth_rows`.

    The start cell, wind direction and wind strength vary by seed. Terrain is the organizer's one map.
    """
    from clean import clean_terrain, clean_weather
    rng = np.random.default_rng(seed)
    ter = clean_terrain(tables["terrain"]).sort_values("cell_id").reset_index(drop=True)
    wx = tables["weather_packets"]
    wx = wx[wx.scenario_id == wx.scenario_id.iloc[0]].assign(scenario_id=name)
    wx["wind_from_deg"] = (wx.wind_from_deg + rng.uniform(0, 360)) % 360
    wx["wind_speed"] = wx.wind_speed * rng.uniform(.6, 1.3)
    inner = [i for i in np.flatnonzero(burnable(ter)) if 8 <= i // N < N - 8 and 8 <= i % N < N - 8]
    cell = CELLS[rng.choice(inner)]
    steps = max(cutoffs) + 6
    truth = simulate_fire(rule, ter, clean_weather(wx), cell, steps, seed)
    th = degrade_sensors(truth, seed, missing=.033, duplicate=.022, invalid=.01)
    cp = pd.DataFrame({"scenario_id": name, "cutoff_step": cutoffs, "cutoff_minute": np.array(cutoffs) * 10,
                       "forecast_horizon_steps_1": 3, "forecast_horizon_steps_2": 6})
    cat = pd.DataFrame([{"scenario_id": name, "split": "synthetic", "initial_step": 0, "last_truth_step": steps,
                         "initial_ignition_cell": cell}])
    for key, new in (("thermal_packets", th), ("weather_packets", wx), ("checkpoints", cp), ("scenario_catalog", cat)):
        tables[key] = pd.concat([tables[key], new], ignore_index=True)
    truth_rows.append(truth[truth.cutoff_step.isin(cutoffs)])
