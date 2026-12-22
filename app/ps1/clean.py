"""PS1 input cleaning + the leakage guard. One job: turn raw packets into trustworthy rows."""
from pathlib import Path
import numpy as np
import pandas as pd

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


def load_snapshot(scenario_id, cutoff_step):
    """Everything known at one checkpoint. Placeholder for S1 (Sai, issue #13).

    Returns a dict: scenario_id, cutoff_step, thermal, weather, terrain,
    resources, history. Only packets with available_step <= cutoff_step.
    """
    raise NotImplementedError("S1: see ONBOARDING.md section 4")


if __name__ == "__main__":
    t, w, ter = load("thermal_packets"), load("weather_packets"), load("terrain")
    print("thermal", len(t), "->", len(clean_thermal(t)), "| units", t["thermal_unit"].unique())
    print("weather", len(w), "->", len(clean_weather(w)), "| units", w["speed_unit"].unique())
    print("terrain", len(ter), "->", len(clean_terrain(ter)), "| elev units", ter["elevation_unit"].unique())
    ct = clean_thermal(t)
    assert visible(ct, 30)["available_step"].max() <= 30
    print("visible() guard ok")
