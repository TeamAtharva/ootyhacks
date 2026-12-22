"""Wind per cell instead of one average for the whole grid. Issue #14, task C6."""
import numpy as np


def local_wind(weather, cells):
    """Wind u and v per cell, from cleaned weather rows already limited to the wanted time window.

    Averages u and v, never compass angles. Uses inverse squared distance to each station, and
    falls back to the grid-wide average when fewer than two stations report. `cells` has x_m, y_m.
    """
    n = len(cells)
    if not len(weather):
        return np.zeros(n), np.zeros(n)
    a = np.deg2rad(weather.wind_from_deg)
    w = weather.assign(u=-weather.wind_speed * np.sin(a), v=-weather.wind_speed * np.cos(a))
    if w.station_id.nunique() < 2:
        return np.full(n, w.u.mean()), np.full(n, w.v.mean())
    s = w.groupby("station_id")[["x_m", "y_m", "u", "v"]].mean()
    d2 = (cells.x_m.to_numpy()[:, None] - s.x_m.to_numpy()) ** 2 + (cells.y_m.to_numpy()[:, None] - s.y_m.to_numpy()) ** 2
    k = 1 / (d2 + 1.0)
    k /= k.sum(1, keepdims=True)
    return k @ s.u.to_numpy(), k @ s.v.to_numpy()
