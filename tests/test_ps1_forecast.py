"""Saved models and output constraints. Issue #14. Small made-up data only."""
import numpy as np
import pandas as pd
import pytest

from ps1_fixtures import make_tables

pytest.importorskip("torch")
pytest.importorskip("lightgbm")
import forecast  # noqa: E402
import models  # noqa: E402
import train  # noqa: E402
from clean import build_snapshot  # noqa: E402
from prior import evidence  # noqa: E402

N = 64


def make_truth(tables):
    ter = tables["terrain"]
    i = np.arange(N * N)
    d = np.hypot(i // N - 31, i % N - 31)
    rows = []
    for c in (6, 12):
        r = 1 + c / 2
        t = pd.DataFrame({"scenario_id": "TEST_A", "cell_id": ter.cell_id, "cutoff_step": c,
                          "burnable": (ter.land_cover != "rock").astype(int),
                          "burning_now": (abs(d - r) < 1).astype(int), "affected_now": (d < r + 1).astype(int),
                          "new_affected_3": ((d >= r + 1) & (d < r + 3)).astype(int),
                          "new_affected_6": ((d >= r + 1) & (d < r + 5)).astype(int)})
        t.loc[t.burnable == 0, forecast.OUT_COLS] = 0
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def world():
    tables = make_tables()
    return tables, train.fit(tables, make_truth(tables), ["TEST_A"], size=models.QUICK)


def test_saved_models_reproduce_predictions(world, tmp_path):
    tables, bundle = world
    snap = build_snapshot(tables, "TEST_A", 12)
    before = forecast.predict_snapshot(snap, bundle)
    train.save(bundle, tmp_path)
    after = forecast.predict_snapshot(snap, train.load(tmp_path))
    np.testing.assert_allclose(before[forecast.OUT_COLS], after[forecast.OUT_COLS], atol=1e-4)


def test_output_is_complete_and_valid(world):
    tables, bundle = world
    p = forecast.predict_snapshot(build_snapshot(tables, "TEST_A", 12), bundle)
    v = p[forecast.OUT_COLS].to_numpy()
    assert len(p) == p.cell_id.nunique() == N * N
    assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1


def test_deleting_thermal_changes_output(world):
    tables, bundle = world
    full = forecast.predict_snapshot(build_snapshot(tables, "TEST_A", 12), bundle)
    cut = {**tables, "thermal_packets": tables["thermal_packets"].query("event_step < 3")}
    less = forecast.predict_snapshot(build_snapshot(cut, "TEST_A", 12), bundle)
    assert not np.allclose(full[forecast.OUT_COLS], less[forecast.OUT_COLS])


def test_renamed_scenario_uses_full_model(world):
    tables, bundle = world
    a = forecast.predict_snapshot(build_snapshot(tables, "TEST_A", 12), bundle)
    b = forecast.predict_snapshot(build_snapshot(make_tables("NEVER_SEEN"), "NEVER_SEEN", 12), bundle)
    np.testing.assert_allclose(a[forecast.OUT_COLS], b[forecast.OUT_COLS])


def test_impossible_values_removed():
    ter = make_tables()["terrain"]
    pred = pd.DataFrame({"cell_id": ter.cell_id, "cutoff_step": 6, "burning_now": 0.9, "affected_now": 0.2,
                         "new_affected_3": 0.8, "new_affected_6": 0.1})
    out = forecast.apply_constraints(pred, ter)
    rock = (ter.land_cover == "rock").to_numpy()
    assert (out.loc[rock, forecast.OUT_COLS] == 0).all().all()
    assert (out.new_affected_6 >= out.new_affected_3).all() and (out.affected_now >= out.burning_now).all()
    assert (pred.affected_now == 0.2).all()  # the input is not changed


def test_fire_does_not_wrap_around_edges():
    th = make_tables()["thermal_packets"].iloc[:0]
    hot = pd.DataFrame([dict(scenario_id="TEST_A", packet_id=f"H{s}", source_id="DRONE_A", cell_id=f"C{10 * N + 63:04d}",
                             event_step=s, available_step=s, thermal_value=0.95, thermal_unit="fraction",
                             quality_hint=0.9) for s in range(7)])
    tables = make_tables()
    tables["thermal_packets"] = pd.concat([th, hot], ignore_index=True)
    snap = build_snapshot(tables, "TEST_A", 6)
    E = evidence(snap["thermal"], "TEST_A", 6)[6]
    assert E[10, 63] > 0
    assert E[8:13, 0].max() <= E[40, 30]


@pytest.mark.skip(reason="C5 not built")
def test_synthetic_train_and_test_do_not_overlap():
    """No scenario is in both training and test lists."""
    raise NotImplementedError
