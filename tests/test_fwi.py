"""Van Wagner & Pickett (1985) first test day: T=17, RH=42, wind=25, rain=0, start 85/6/15, April."""
import numpy as np

from app.data import fwi


def test_published_first_day():
    a = lambda v: np.array([float(v)])
    f = fwi.ffmc_step(a(85), a(17), a(42), a(25), a(0))
    assert abs(f[0] - 87.7) < 0.1
    i = fwi.isi(f, a(25))
    assert abs(i[0] - 10.9) < 0.1
    b = fwi.bui(a(8.5), a(19.0))
    assert abs(b[0] - 8.5) < 0.1
    assert abs(fwi.fwi(i, b)[0] - 10.1) < 0.2


def test_rain_lowers_danger():
    t, h, w = (np.full((10, 1), v) for v in (32.0, 25.0, 15.0))
    r = np.zeros((10, 1))
    dry = fwi.run(t, h, w, r)["fwi"][-1, 0]
    r[-1] = 30
    assert fwi.run(t, h, w, r)["fwi"][-1, 0] < dry / 3
