"""The patch table builder must keep the label causal and the geometry aligned."""
import numpy as np
import pandas as pd

from app.data import dataset
from app.data.patches import PATCHES


def test_around_sums_the_3x3_neighbourhood():
    a = np.zeros((1, 5, 5), bool)
    a[0, 2, 2] = True
    out = dataset.around(a)[0]
    assert out[1:4, 1:4].sum() == 9 and out.sum() == 9


def test_warm_up_month_is_dropped():
    days = pd.date_range("2013-11-01", "2014-03-31")
    kept = days[dataset.keep_days(days)]
    assert kept.min() == pd.Timestamp("2013-12-01") and kept.max() == days.max()


def test_frame_is_whole_kilometres_inside_the_box():
    for patch in PATCHES.values():
        x0, y0, x1, y1 = dataset.frame(patch)
        assert all(v % 1000 == 0 for v in (x0, y0, x1, y1))
        assert x1 > x0 and y1 > y0


def test_densify_leaves_no_long_gaps():
    pts = dataset.densify([[76.0, 11.0], [76.01, 11.0]])
    assert np.abs(np.diff(pts[:, 0])).max() <= 0.0008 + 1e-9
    assert pts[0, 0] == 76.0 and abs(pts[-1, 0] - 76.01) < 1e-9


def test_fire_cube_marks_the_cell_and_day():
    patch = PATCHES["nilgiris"]
    x0, y0, x1, y1 = dataset.frame(patch)
    shape = ((y1 - y0) // 1000, (x1 - x0) // 1000)
    lat, lon = patch.centre
    fires = pd.DataFrame({"latitude": [lat], "longitude": [lon], "date": [pd.Timestamp("2014-02-02")]})
    dates = pd.date_range("2014-02-01", "2014-02-03")
    cube = dataset.fire_cube(fires, dates, shape, patch, (x0, y1))
    assert cube.sum() == 1 and cube[1].sum() == 1
