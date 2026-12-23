"""PS1 input cleaning + the leakage guard. One job: turn raw packets into trustworthy rows."""
from pathlib import Path
import numpy as np
import pandas as pd

import adapt
from safe_parquet import read_parquet

DATA = Path(__file__).resolve().parents[2] / "data" / "ps1"


def visible(packets: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Leakage guard: only packets available at or before the cutoff step."""
    return packets[packets["available_step"] <= cutoff]


def clean_thermal(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["thermal_value"] = pd.to_numeric(df["thermal_value"], errors="coerce")
    pct = df["thermal_unit"].str.lower().eq("pct")
    df.loc[pct, "thermal_value"] = df.loc[pct, "thermal_value"] / 100.0
    df = df[df["thermal_value"].between(0, 1)]  # drops NaN and out-of-range
    df = df.drop_duplicates(["scenario_id", "source_id", "cell_id", "event_step", "thermal_value"])
    return df


def clean_weather(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ms = df["speed_unit"].str.lower().isin(["m/s", "ms"])
    kmh = df["speed_unit"].str.lower().isin(["km/h", "kmh", "kph"])
    df.loc[kmh, "wind_speed"] = df.loc[kmh, "wind_speed"] / 3.6
    df = df[ms | kmh]
    df = df[df["wind_from_deg"].between(0, 360) & df["wind_speed"].between(0, 60)]
    return df.drop_duplicates(["scenario_id", "station_id", "event_step"])


def clean_terrain(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ft = df["elevation_unit"].str.lower().isin(["ft", "feet"])
    df.loc[ft, "elevation"] = df.loc[ft, "elevation"] * 0.3048
    df["fuel_density"] = df["fuel_density"].where(df["fuel_density"] >= 0)  # -999 -> NaN
    return df.drop_duplicates("cell_id").drop(columns="elevation_unit")


def load(name: str) -> pd.DataFrame:
    p = DATA / f"{name}.csv"
    return pd.read_csv(p if p.exists() else DATA / "core_reference" / f"{name}.csv")


GRID_N = 64
THERMAL_UNITS = {"fraction", "pct"}
SPEED_UNITS = {"m/s", "ms", "km/h", "kmh", "kph"}
ELEVATION_UNITS = {"m", "ft", "feet"}
TABLES = ("scenario_catalog", "checkpoints", "thermal_packets", "weather_packets", "terrain",
          "resources", "historical_transitions", "sensor_sources")


def _read(root, name):
    """The table as .csv, .tsv or .json, from the folder or its core_reference; None if there is no such file."""
    for p in (d / f"{name}{ext}" for ext in (".csv", ".tsv", ".json", ".jsonl", ".parquet") for d in (root, root / "core_reference")):
        if p.exists():
            if p.suffix == ".jsonl":
                return pd.read_json(p, lines=True)
            if p.suffix == ".parquet":
                return read_parquet(p)
            if p.suffix == ".json":
                return pd.read_json(p)
            with open(p, encoding="utf-8-sig") as f:
                head = f.readline()
            return pd.read_csv(p, sep=max(",;\t", key=head.count), encoding="utf-8-sig")
    return None


def read_tables(data_dir=None) -> dict:
    """Read the input tables and fit them to the expected shape. Truth is deliberately not one of them.

    Two extra keys: `warnings` lists every change or assumption, `cell_names` maps grid ids back to the
    input's own cell ids (None when they are the same).
    """
    root = Path(data_dir) if data_dir else DATA
    found = {name: _read(root, name) for name in TABLES}
    for name in TABLES:
        if found[name] is None and name not in adapt.OPTIONAL:
            raise FileNotFoundError(f"{name}.csv not found in {root} or {root / 'core_reference'}")
    out, warnings, names = adapt.adapt(found)
    return {**out, "warnings": warnings, "cell_names": names}


def _split_units(df, col, known):
    """Split rows into known and unknown units; unknown units are reported, never guessed."""
    unit = df[col].astype("string").str.strip().str.lower()
    ok = unit.isin(known).fillna(False).astype(bool)
    bad = unit[~ok].fillna("missing").value_counts()
    return df[ok].assign(**{col: unit[ok].astype(object)}), {str(k): int(v) for k, v in bad.items()}


def _check_grid(terrain):
    expected = {f"C{i:04d}" for i in range(GRID_N * GRID_N)}
    got = set(terrain["cell_id"])
    if got != expected:
        raise ValueError(f"terrain must cover a {GRID_N}x{GRID_N} grid (C0000-C{GRID_N * GRID_N - 1:04d}): "
                         f"{len(expected - got)} cells missing, {len(got - expected)} unknown")


def build_snapshot(tables: dict, scenario_id: str, cutoff_step: int) -> dict:
    """Everything known at one checkpoint, from in-memory tables.

    The cutoff filter runs BEFORE cleaning, so a late duplicate can never displace an
    earlier packet. Cells with no reading have no thermal row: missing is not zero.
    `report` lists dropped unknown units and conflicting terrain duplicates.
    """
    cat = tables["scenario_catalog"]
    cat = cat[cat["scenario_id"] == scenario_id]
    if cat.empty:
        raise ValueError(f"unknown scenario {scenario_id!r}")
    cp = tables["checkpoints"]
    cp = cp[(cp["scenario_id"] == scenario_id) & (cp["cutoff_step"] == cutoff_step)]
    if cp.empty:
        raise ValueError(f"unknown checkpoint {cutoff_step} for scenario {scenario_id!r}")
    if not (cp["cutoff_minute"] == cp["cutoff_step"] * 10).all():
        raise ValueError("checkpoints must use 10-minute steps")

    def packets(name):
        d = tables[name]
        return visible(d[d["scenario_id"] == scenario_id], cutoff_step)

    th, bad_th = _split_units(packets("thermal_packets"), "thermal_unit", THERMAL_UNITS)
    wx, bad_wx = _split_units(packets("weather_packets"), "speed_unit", SPEED_UNITS)
    ter, bad_ter = _split_units(tables["terrain"], "elevation_unit", ELEVATION_UNITS)
    _check_grid(ter)
    m = ter.assign(elevation=ter["elevation"].where(ter["elevation_unit"] == "m", ter["elevation"] * 0.3048))
    spread = m.groupby("cell_id")["elevation"].agg(lambda e: e.max() - e.min())
    return {
        "scenario_id": scenario_id,
        "cutoff_step": int(cutoff_step),
        "ignition_cell": cat["initial_ignition_cell"].iloc[0],
        "thermal": clean_thermal(th).reset_index(drop=True),
        "weather": clean_weather(wx).reset_index(drop=True),
        "terrain": clean_terrain(ter).sort_values("cell_id").reset_index(drop=True),
        "resources": tables["resources"].copy(),
        "history": tables["historical_transitions"].copy(),
        "sources": tables["sensor_sources"].copy(),
        "report": {"unknown_thermal_units": bad_th, "unknown_speed_units": bad_wx,
                   "unknown_elevation_units": bad_ter,
                   "conflicting_terrain_cells": sorted(spread[spread > 1.0].index)},
    }


def load_snapshot(scenario_id, cutoff_step, data_dir=None):
    """Read the organizer CSVs and return `build_snapshot` for one checkpoint."""
    return build_snapshot(read_tables(data_dir), scenario_id, cutoff_step)


if __name__ == "__main__":
    t, w, ter = load("thermal_packets"), load("weather_packets"), load("terrain")
    print("thermal", len(t), "->", len(clean_thermal(t)), "| units", t["thermal_unit"].unique())
    print("weather", len(w), "->", len(clean_weather(w)), "| units", w["speed_unit"].unique())
    print("terrain", len(ter), "->", len(clean_terrain(ter)), "| elev units", ter["elevation_unit"].unique())
    ct = clean_thermal(t)
    assert visible(ct, 30)["available_step"].max() <= 30
    print("visible() guard ok")
