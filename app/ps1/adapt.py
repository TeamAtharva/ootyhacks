"""Fit differently shaped input data to the tables the PS1 pipeline expects.

`adapt(tables)` returns the adjusted tables plus plain-language warnings: every change or assumption is reported.
Values are never guessed when a wrong guess could look right: a temperature in celsius is not a fire fraction, so
such rows stay unknown and are dropped later by `clean.build_snapshot`. Organizer data passes through unchanged.
"""
import re

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

N, CELL_M, STEP_MIN = 64, 100.0, 10
SLOTS = ["DRONE_A", "DRONE_B", "SAT_A", "GROUND_A"]  # the sources the saved model was trained on

COLUMNS = {  # table: the columns it must end up with
    "scenario_catalog": ["scenario_id", "initial_ignition_cell"],
    "checkpoints": ["scenario_id", "cutoff_step", "cutoff_minute"],
    "thermal_packets": ["scenario_id", "source_id", "cell_id", "event_step", "available_step", "thermal_value",
                        "thermal_unit", "quality_hint"],
    "weather_packets": ["scenario_id", "station_id", "event_step", "available_step", "wind_speed", "speed_unit",
                        "wind_from_deg"],
    "terrain": ["cell_id", "elevation", "elevation_unit", "fuel_density", "fuel_moisture", "land_cover"],
    "resources": ["unit_id", "start_cell", "speed_m_per_min", "capacity_cells", "cooldown_min"],
    "historical_transitions": ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m",
                               "ignited_next_step"],
    "sensor_sources": ["source_id", "sensor_type"],
}
OPTIONAL = {"thermal_packets", "weather_packets", "resources", "historical_transitions", "sensor_sources",
            "scenario_catalog"}
ALIASES = {
    "scenario_id": ["scenario", "fire_id", "incident_id"],
    "cell_id": ["cell", "grid_id", "grid_cell"],
    "source_id": ["source", "sensor_id", "sensor"],
    "station_id": ["station"],
    "event_step": ["step", "observed_step", "time_step"],
    "available_step": ["arrival_step", "received_step"],
    "cutoff_step": ["checkpoint", "checkpoint_step", "cutoff"],
    "thermal_value": ["thermal", "temperature", "heat", "heat_value", "intensity", "value"],
    "thermal_unit": ["unit", "units", "thermal_units", "temperature_unit"],
    "quality_hint": ["quality", "confidence"],
    "wind_speed": ["wind", "windspeed", "speed"],
    "speed_unit": ["wind_unit", "wind_speed_unit", "unit", "units"],
    "wind_from_deg": ["wind_dir", "wind_direction", "wind_direction_deg", "wind_deg"],
    "x_m": ["x"], "y_m": ["y"],
    "elevation": ["altitude", "height"],
    "elevation_unit": ["altitude_unit", "unit", "units"],
    "fuel_density": ["fuel", "fuel_load"],
    "fuel_moisture": ["moisture"],
    "moisture": ["fuel_moisture"],
    "land_cover": ["landcover", "cover", "vegetation"],
    "unit_id": ["unit", "crew_id", "crew"],
    "start_cell": ["start", "home_cell", "base_cell"],
    "speed_m_per_min": ["speed"],
    "capacity_cells": ["capacity"],
    "cooldown_min": ["cooldown", "rest_min"],
    "initial_ignition_cell": ["ignition_cell", "ignition", "start_cell"],
    "sensor_type": ["type"],
}
THERMAL = {"fraction": ["frac", "ratio", "0-1"], "pct": ["percent", "%", "percentage"]}
SPEED = {"m/s": ["mps", "ms-1", "m s-1"], "km/h": ["kmph", "km/hr", "kilometres per hour"]}
SPEED_FACTOR = {"mph": 0.44704, "mi/h": 0.44704, "kt": 0.514444, "kts": 0.514444, "knot": 0.514444,
                "knots": 0.514444}  # to m/s
ELEVATION = {"m": ["meter", "meters", "metre", "metres"], "ft": ["foot"]}
UNBURNABLE = ["water", "river", "lake", "urban", "built", "built-up", "bare", "barren", "snow", "ice", "road"]
CELL_COLUMNS = [("thermal_packets", "cell_id"), ("resources", "start_cell"),
                ("scenario_catalog", "initial_ignition_cell")]


def adapt(tables):
    """-> (tables, warnings, names). `names` maps grid ids C0000-C4095 to the input's own ids, or None if equal."""
    t, warn = {k: v.copy() for k, v in tables.items() if v is not None}, []
    for name in COLUMNS:
        if name not in t:
            if name not in OPTIONAL:
                raise ValueError(f"{name} is required and was not supplied")
            warn.append(f"{name}: not supplied, continuing without it")
            t[name] = pd.DataFrame({c: pd.Series(dtype=object if c.endswith(("_id", "_unit", "_cell", "_type"))
                                                 else float) for c in COLUMNS[name]})
        elif t[name].empty:
            warn.append(f"{name}: supplied but has no rows")
        t[name] = _columns(name, t[name], warn)
    _defaults(t, warn)
    _units(t, warn)
    _sources(t, warn)
    names = _grid(t, warn)
    _ignition(t, warn)
    return t, warn, names


def _columns(name, df, warn):
    df = df.rename(columns={c: re.sub(r"[\s\-]+", "_", str(c).strip().lower()) for c in df.columns})
    for want in COLUMNS[name] + (["x_m", "y_m"] if name == "terrain" else []):
        if want in df:
            continue
        # an alias that is itself an expected column of this table is taken already
        have = [a for a in ALIASES.get(want, []) if a in df and a not in COLUMNS[name]]
        if have:
            df = df.rename(columns={have[0]: want})
            warn.append(f"{name}: column '{have[0]}' read as '{want}'")
        elif want.endswith("_step") and want[:-4] + "minute" in df:
            minutes = pd.to_numeric(df[want[:-4] + "minute"], errors="coerce") / STEP_MIN
            # round towards "later", so a packet is never visible before it arrived
            df[want] = np.floor(minutes) if want == "cutoff_step" else np.ceil(minutes)
            warn.append(f"{name}: '{want}' computed from '{want[:-4]}minute'")
    return df


def _defaults(t, warn):
    def fill(name, col, value, why):
        if col not in t[name]:
            t[name][col] = value
            warn.append(f"{name}: no '{col}' column, {why}")

    def need(name, *cols):
        gone = [c for c in cols if c not in t[name]]
        if gone:
            raise ValueError(f"{name}: no column for {', '.join(gone)}; found {', '.join(map(str, t[name].columns))}")

    need("checkpoints", "scenario_id", "cutoff_step")
    fill("checkpoints", "cutoff_minute", t["checkpoints"]["cutoff_step"] * STEP_MIN, "10-minute steps assumed")
    need("terrain", "cell_id")
    fill("terrain", "elevation", 0.0, "flat ground assumed")
    fill("terrain", "elevation_unit", "m", "metres assumed")
    fill("terrain", "fuel_density", np.nan, "a typical fuel value is used")
    fill("terrain", "fuel_moisture", np.nan, "moisture treated as unknown")
    fill("terrain", "land_cover", "unknown", "every cell is treated as able to burn")
    for name in ("thermal_packets", "weather_packets"):
        need(name, "scenario_id", "event_step")
        fill(name, "available_step", t[name]["event_step"], "readings assumed to arrive at once")
    need("thermal_packets", "cell_id", "thermal_value")
    fill("thermal_packets", "source_id", "UNKNOWN", "all readings treated as one source")
    fill("thermal_packets", "quality_hint", 1.0, "all readings trusted equally")
    v = pd.to_numeric(t["thermal_packets"]["thermal_value"], errors="coerce")
    pct = bool((v[v >= 0] > 1).mean() > 0.05)
    fill("thermal_packets", "thermal_unit", "pct" if pct else "fraction",
         f"values look like {'percent' if pct else 'a 0-1 fraction'}, so that is assumed")
    need("weather_packets", "wind_speed", "wind_from_deg")
    fill("weather_packets", "station_id", "UNKNOWN", "all readings treated as one station")
    fill("weather_packets", "speed_unit", "m/s", "m/s assumed")
    need("resources", "start_cell", "speed_m_per_min", "capacity_cells")
    fill("resources", "unit_id", [f"U{i + 1}" for i in range(len(t["resources"]))], "units numbered in file order")
    fill("resources", "cooldown_min", 0.0, "no rest time assumed")
    q = t["thermal_packets"]["quality_hint"]
    if q.isna().any():
        t["thermal_packets"]["quality_hint"] = q.fillna(0.5)
        warn.append(f"thermal_packets: {int(q.isna().sum())} readings without quality_hint set to 0.5")
    # only the physics fallback needs history, so an unusable table is dropped, not fatal
    h = [c for c in COLUMNS["historical_transitions"] if c not in t["historical_transitions"]]
    if h:
        warn.append(f"historical_transitions: ignored, no column for {', '.join(h)}")
        t["historical_transitions"] = pd.DataFrame(columns=COLUMNS["historical_transitions"])


def _units(t, warn):
    def spell(name, col, table):
        raw = t[name][col].astype("string").str.strip().str.lower()
        new = raw.replace({alias: unit for unit, aliases in table.items() for alias in aliases})
        for a in sorted(raw[(raw != new).fillna(False)].unique()):
            warn.append(f"{name}: unit '{a}' read as '{new[raw == a].iloc[0]}'")
        t[name][col] = new.astype(object)

    spell("thermal_packets", "thermal_unit", THERMAL)
    spell("weather_packets", "speed_unit", SPEED)
    spell("terrain", "elevation_unit", ELEVATION)
    w = t["weather_packets"]
    for unit in sorted(set(w["speed_unit"].dropna()) & set(SPEED_FACTOR)):
        m = w["speed_unit"] == unit
        w["wind_speed"] = w["wind_speed"].astype(float).where(~m, w["wind_speed"] * SPEED_FACTOR[unit])
        w.loc[m, "speed_unit"] = "m/s"
        warn.append(f"weather_packets: {int(m.sum())} wind speeds converted from {unit} to m/s")
    cover = t["terrain"]["land_cover"].astype("string").str.strip().str.lower()
    bare = cover.isin(UNBURNABLE).fillna(False).astype(bool)
    if bare.any():
        warn.append(f"terrain: {', '.join(sorted(cover[bare].unique()))} treated as unable to burn, like rock")
    t["terrain"]["land_cover"] = cover.mask(bare, "rock").astype(object)


def _sources(t, warn):
    """Give each unknown source the slot of the most similar trained source, so its readings are used."""
    th, src = t["thermal_packets"], t["sensor_sources"]
    if "source_id" not in src:
        src = pd.DataFrame(columns=COLUMNS["sensor_sources"])
    kind = dict(zip(src["source_id"], src["sensor_type"].astype(str))) if "sensor_type" in src else {}
    ids = list(dict.fromkeys([*src["source_id"], *th["source_id"].dropna().unique()]))
    free, slot = [s for s in SLOTS if s not in ids], {}
    for s in ids:
        if s in SLOTS:
            continue
        text = f"{kind.get(s, '')} {s}".lower()
        like = (["SAT_A"] if re.search(r"sat|remote", text) else
                ["GROUND_A"] if re.search(r"ground|fixed|tower|node", text) else
                ["DRONE_A", "DRONE_B"] if re.search(r"drone|uav|mobile|aerial", text) else SLOTS)
        slot[s] = next((x for x in like if x in free), like[0])
        free = [x for x in free if x != slot[s]]
        warn.append(f"source '{s}' is new to the model: its readings are handled like {slot[s]}")
    if slot:
        th["source_id"] = th["source_id"].replace(slot)
    known = pd.DataFrame({"source_id": ids, "sensor_type": [kind.get(s, "unknown") for s in ids]})
    if slot or len(src) != len(known):
        t["sensor_sources"] = known.assign(source_id=known["source_id"].replace(slot)).drop_duplicates("source_id")


def _positions(ter):
    """Row and column of each cell, and the cell size. From coordinates, else from the C0000 numbering."""
    ids = ter["cell_id"]
    num = ids.str.fullmatch(r"C\d{4}")
    num = ids.str[1:].astype(int).to_numpy() if num.all() else None
    if {"x_m", "y_m"} <= set(ter) and ter[["x_m", "y_m"]].notna().all(axis=None):
        x, y = ter["x_m"].to_numpy(float), ter["y_m"].to_numpy(float)
        gaps = np.concatenate([np.diff(np.unique(x)), np.diff(np.unique(y))])
        size = float(gaps.min()) if len(gaps) else CELL_M
        r, c = np.rint(y / size).astype(int), np.rint(x / size).astype(int)
        if not (np.allclose(r * size, y, atol=size / 10) and np.allclose(c * size, x, atol=size / 10)):
            r, c = np.rint((y - y.min()) / size).astype(int), np.rint((x - x.min()) / size).astype(int)
        if min(r.min(), c.min()) < 0 or max(r.max(), c.max()) >= N:  # far from the origin: move to the corner
            r, c = r - r.min(), c - c.min()
        return r, c, size, "coordinates"
    if num is None:
        raise ValueError("terrain: cell ids are not C0000-C4095, so x_m and y_m are needed to place the cells")
    n = len(num)
    side = int(round(n ** 0.5))
    if n < N * N and side * side == n and sorted(num) == list(range(n)):
        return num // side, num % side, CELL_M, f"a {side}x{side} grid numbered row by row"
    return num // N, num % N, CELL_M, "cell numbers"


def _grid(t, warn):
    ter = t["terrain"]
    ter["cell_id"] = ter["cell_id"].astype(str)
    standard = [f"C{i:04d}" for i in range(N * N)]
    first = ter.drop_duplicates("cell_id")
    r, c, size, how = _positions(first)
    if max(r.max(), c.max()) >= N:
        raise ValueError(f"terrain is {r.max() + 1} rows by {c.max() + 1} columns; at most {N}x{N} is supported")
    ids = [standard[i] for i in r * N + c]
    if len(set(ids)) != len(ids):
        raise ValueError("terrain: two different cell ids share one position")
    if size != CELL_M:
        # keeps travel times right; the spread model itself only knows 100 m cells
        t["resources"]["speed_m_per_min"] = t["resources"]["speed_m_per_min"] * CELL_M / size
        warn.append(f"terrain: cells are {size:g} m, but the fire model was trained on {CELL_M:g} m cells, "
                    "so spread forecasts are less reliable")
    to = dict(zip(first["cell_id"], ids))
    same = all(k == v for k, v in to.items())
    if same and len(to) == N * N:
        return None

    ter["cell_id"] = ter["cell_id"].map(to)
    pad = sorted(set(standard) - set(ids))
    if pad:
        ter = pd.concat([ter, _padding(ter, pad)], ignore_index=True)
        warn.append(f"terrain: {len(ids)} cells placed on the {N}x{N} grid by {how}; "
                    f"the {len(pad)} empty places cannot burn and are left out of the output")
    else:
        warn.append(f"terrain: cells placed on the grid by {how}")
    t["terrain"] = ter
    for name, col in CELL_COLUMNS:
        d = t[name]
        if col not in d or d.empty:
            continue
        given = d[col].astype(str)
        d[col] = given.map(to)
        lost = d[col].isna()
        if lost.any():
            warn.append(f"{name}: {int(lost.sum())} rows outside the terrain ignored")
            if name != "scenario_catalog":
                t[name] = d[~lost].reset_index(drop=True)
    return {v: k for k, v in to.items()}


def _padding(ter, pad):
    """Rows for empty grid places: rock, no fuel, at the height of the nearest real cell so no false slope appears."""
    f = ter.drop_duplicates("cell_id")
    i = f["cell_id"].str[1:].astype(int).to_numpy()
    empty, pos = np.ones((N, N), bool), np.zeros((N, N), int)
    empty.flat[i], pos.flat[i] = False, np.arange(len(f))
    near = distance_transform_edt(empty, return_distances=False, return_indices=True)
    at = pos[tuple(near)].ravel()[[int(p[1:]) for p in pad]]
    return pd.DataFrame({"cell_id": pad, "elevation": f["elevation"].to_numpy()[at],
                         "elevation_unit": f["elevation_unit"].to_numpy()[at], "fuel_density": 0.0,
                         "fuel_moisture": f["fuel_moisture"].to_numpy()[at], "land_cover": "rock"})


def _ignition(t, warn):
    """Fill in a missing ignition cell from the earliest hot reading that had arrived by the first checkpoint."""
    cat, th = t["scenario_catalog"], t["thermal_packets"].reset_index(drop=True)
    if "initial_ignition_cell" not in cat:
        cat["initial_ignition_cell"] = None
    cat = cat[cat["initial_ignition_cell"].notna()]
    value = pd.to_numeric(th["thermal_value"], errors="coerce")
    value = value.where(th["thermal_unit"] != "pct", value / 100)
    found = []
    for s, first in t["checkpoints"].groupby("scenario_id")["cutoff_step"].min().items():
        if (cat["scenario_id"] == s).any():
            continue
        hot = th[(th["scenario_id"] == s) & (th["available_step"] <= first) & value.between(0.5, 1)
                 & th["thermal_unit"].isin(["pct", "fraction"])]
        if hot.empty:
            raise ValueError(f"scenario {s!r}: no ignition cell given, and no hot reading to estimate it from")
        cell = hot.assign(v=value[hot.index]).sort_values(["event_step", "v"], ascending=[True, False])["cell_id"].iloc[0]
        found.append({"scenario_id": s, "initial_ignition_cell": cell})
        warn.append(f"scenario {s}: no ignition cell given, estimated from the earliest hot reading")
    if found:
        cat = pd.concat([cat, pd.DataFrame(found)], ignore_index=True) if len(cat) else pd.DataFrame(found)
    t["scenario_catalog"] = cat
