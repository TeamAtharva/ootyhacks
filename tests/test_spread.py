"""Physics sanity checks: fire goes downwind and uphill, and does not cross a firebreak."""
import numpy as np
import pandas as pd

from app.spread import ca
from app.spread import evaluate as spread_evaluate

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


def test_find_events_skips_events_whose_tomorrow_is_outside_the_season(monkeypatch):
    # A cluster on 31 May would look up 1 June, which is outside the Dec-May weather index.
    fires = pd.DataFrame({
        "latitude": [11.4] * 10,
        "longitude": [76.7] * 10,
        "date": pd.to_datetime(["2012-05-31"] * 5 + ["2012-06-01"] * 5),
    })
    days = pd.date_range("2011-12-01", "2012-05-31")
    weather = {name: np.zeros((len(days), 1)) for name in ("wind", "wind_from", "ffmc")}
    calls = []

    def fake_weather(year):
        calls.append(year)
        return days, weather, np.array([[11.4, 76.7]])

    monkeypatch.setattr(spread_evaluate, "weather_of", fake_weather)
    events = spread_evaluate.find_events([2012], fires, (400, 400), 700000, 1300000, limit=5)
    assert events == [] and calls == []
