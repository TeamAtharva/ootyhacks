"""Canadian Fire Weather Index system (Van Wagner 1987), vectorised over points.

Inputs: temperature (C), relative humidity (%), wind (km/h), 24 h rain (mm).
The standard uses noon readings. We only have daily extremes, so values run a little high.
"""
import numpy as np

# Day-length factors for the tropics (latitude 10N to 10S band uses near-constant values)
DMC_DAYLENGTH = 9.0
DC_DAYLENGTH = 1.4


def ffmc_step(prev, t, h, w, r):
    m = 147.2 * (101 - prev) / (59.5 + prev)
    rf = np.maximum(r - 0.5, 1e-6)
    add = 42.5 * rf * np.exp(-100 / (251 - m)) * (1 - np.exp(-6.93 / rf))
    extra = np.where(m > 150, 0.0015 * (m - 150) ** 2 * np.sqrt(rf), 0)
    m = np.where(r > 0.5, np.minimum(m + add + extra, 250), m)
    ed = 0.942 * h**0.679 + 11 * np.exp((h - 100) / 10) + 0.18 * (21.1 - t) * (1 - np.exp(-0.115 * h))
    ew = 0.618 * h**0.753 + 10 * np.exp((h - 100) / 10) + 0.18 * (21.1 - t) * (1 - np.exp(-0.115 * h))
    kd = (0.424 * (1 - (h / 100) ** 1.7) + 0.0694 * np.sqrt(w) * (1 - (h / 100) ** 8)) * 0.581 * np.exp(0.0365 * t)
    q = 1 - h / 100
    kw = (0.424 * (1 - q**1.7) + 0.0694 * np.sqrt(w) * (1 - q**8)) * 0.581 * np.exp(0.0365 * t)
    out = np.where(m > ed, ed + (m - ed) * 10.0**-kd, np.where(m < ew, ew - (ew - m) * 10.0**-kw, m))
    return np.clip(59.5 * (250 - out) / (147.2 + out), 0, 101)


def dmc_step(prev, t, h, r):
    k = 1.894 * (np.maximum(t, -1.1) + 1.1) * (100 - h) * DMC_DAYLENGTH * 1e-4
    re = 0.92 * r - 1.27
    m = 20 + np.exp(5.6348 - prev / 43.43)
    b = np.where(prev <= 33, 100 / (0.5 + 0.3 * prev),
                 np.where(prev <= 65, 14 - 1.3 * np.log(np.maximum(prev, 1)),
                          6.2 * np.log(np.maximum(prev, 1)) - 17.2))
    wet = m + 1000 * re / (48.77 + b * re)
    p = np.where(r > 1.5, np.maximum(244.72 - 43.43 * np.log(np.maximum(wet - 20, 1e-6)), 0), prev)
    return p + k


def dc_step(prev, t, r):
    rd = 0.83 * r - 1.27
    q = 800 * np.exp(-prev / 400) + 3.937 * rd
    d = np.where(r > 2.8, np.maximum(400 * np.log(800 / np.maximum(q, 1e-6)), 0), prev)
    return d + np.maximum(0.36 * (np.maximum(t, -2.8) + 2.8) + DC_DAYLENGTH, 0) * 0.5


def isi(ffmc, w):
    m = 147.2 * (101 - ffmc) / (59.5 + ffmc)
    return 0.208 * np.exp(0.05039 * w) * 91.9 * np.exp(-0.1386 * m) * (1 + m**5.31 / 4.93e7)


def bui(dmc, dc):
    low = 0.8 * dmc * dc / np.maximum(dmc + 0.4 * dc, 1e-6)
    high = dmc - (1 - 0.8 * dc / np.maximum(dmc + 0.4 * dc, 1e-6)) * (0.92 + (0.0114 * dmc) ** 1.7)
    return np.maximum(np.where(dmc <= 0.4 * dc, low, high), 0)


def fwi(i, b):
    fd = np.where(b <= 80, 0.626 * b**0.809 + 2, 1000 / (25 + 108.64 * np.exp(-0.023 * b)))
    x = 0.1 * i * fd
    return np.where(x > 1, np.exp(2.72 * (0.434 * np.log(np.maximum(x, 1.0001))) ** 0.647), x)


def run(t, h, w, r):
    """Arrays shaped (days, points). Returns dict of same-shaped arrays."""
    h = np.clip(h, 1, 100)
    f, p, d = (np.full(t.shape[1], v) for v in (85.0, 6.0, 15.0))
    cols = {"ffmc": [], "dmc": [], "dc": []}
    for i in range(len(t)):
        f, p, d = ffmc_step(f, t[i], h[i], w[i], r[i]), dmc_step(p, t[i], h[i], r[i]), dc_step(d, t[i], r[i])
        for k, v in zip(cols, (f, p, d)):
            cols[k].append(v)
    out = {k: np.array(v) for k, v in cols.items()}
    out["isi"] = isi(out["ffmc"], w)
    out["bui"] = bui(out["dmc"], out["dc"])
    out["fwi"] = fwi(out["isi"], out["bui"])
    return out
